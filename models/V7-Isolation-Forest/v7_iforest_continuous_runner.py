#!/usr/bin/env python3
"""Run the existing V7 feature builder, score unseen minutes, and persist them."""

import json
import logging
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE = Path("/home/ubuntu/v7-iforest-api")
LOG_DIR = BASE / "logs"
BUILDER = BASE / "v7_iforest_live_pipeline.py"
PREVIEW = LOG_DIR / "v7_model_input_preview.csv"
LEGACY_CSV = LOG_DIR / "v7_live_scores.csv"
DB_PATH = LOG_DIR / "v7_live_scores.sqlite3"
ERRORS_PATH = LOG_DIR / "v7_pipeline_errors.jsonl"

API_URL = os.getenv("V7_API_URL", "http://127.0.0.1:8101").rstrip("/")
API_KEY = os.getenv("V7_API_KEY", "").strip()
API_TIMEOUT = float(os.getenv("V7_API_TIMEOUT", "30"))
MAX_CATCHUP = int(os.getenv("V7_MAX_CATCHUP_MINUTES", "240"))

NODES = ("compute001", "compute002", "compute003", "headnode")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
LOG = logging.getLogger("v7-live-runner")

sys.path.insert(0, str(BASE))
from v7_iforest_live_pipeline import FEATURE_COLUMNS, score_model_input


def ts(value):
    return pd.Timestamp(pd.to_datetime(value, utc=True)).isoformat()


def open_db():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA busy_timeout=30000")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS score_history (
            node_id TEXT NOT NULL,
            timestamp_utc TEXT NOT NULL,
            status TEXT NOT NULL,
            model_version TEXT NOT NULL,
            anomaly_score REAL NOT NULL,
            threshold REAL NOT NULL,
            is_anomaly INTEGER NOT NULL,
            classification TEXT NOT NULL,
            feature_count INTEGER NOT NULL,
            features_json TEXT,
            recorded_at_utc TEXT NOT NULL,
            PRIMARY KEY (node_id, timestamp_utc)
        )
    """)
    conn.commit()
    return conn


def seed_old_csv(conn):
    """Import the existing one-off CSV; duplicate records are ignored."""
    if not LEGACY_CSV.exists():
        return

    old = pd.read_csv(LEGACY_CSV)
    required = {
        "node_id", "timestamp_utc", "status", "model_version",
        "anomaly_score", "threshold", "is_anomaly", "classification",
        "feature_count",
    }

    if not required.issubset(old.columns):
        LOG.warning("Existing score CSV has unexpected columns; not importing it")
        return

    now = datetime.now(timezone.utc).isoformat()

    for row in old.to_dict(orient="records"):
        raw = row["is_anomaly"]
        flag = (
            str(raw).strip().lower() in {"1", "true", "yes"}
            if isinstance(raw, str)
            else bool(raw)
        )

        conn.execute("""
            INSERT OR IGNORE INTO score_history
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
        """, (
            str(row["node_id"]),
            ts(row["timestamp_utc"]),
            str(row["status"]),
            str(row["model_version"]),
            float(row["anomaly_score"]),
            float(row["threshold"]),
            int(flag),
            str(row["classification"]),
            int(row["feature_count"]),
            now,
        ))

    conn.commit()


def last_common_minute(conn):
    rows = conn.execute(
        "SELECT node_id, MAX(timestamp_utc) "
        "FROM score_history GROUP BY node_id"
    ).fetchall()

    latest = {node: value for node, value in rows}

    if not all(latest.get(node) for node in NODES):
        return None

    return min(pd.Timestamp(latest[node]) for node in NODES)


def log_errors(errors):
    if errors:
        with ERRORS_PATH.open("a", encoding="utf-8") as f:
            for error in errors:
                f.write(json.dumps(error, default=str) + "\n")


def main():
    if not API_KEY:
        LOG.error("V7_API_KEY is missing from the service environment")
        return 2

    if API_TIMEOUT <= 0 or not 15 <= MAX_CATCHUP <= 360:
        LOG.error("Check V7_API_TIMEOUT and V7_MAX_CATCHUP_MINUTES (15–360)")
        return 2

    conn = open_db()

    try:
        seed_old_csv(conn)

        latest_complete = (
            pd.Timestamp.now(tz="UTC").floor("min")
            - pd.Timedelta(minutes=1)
        )

        last_scored = last_common_minute(conn)

        gap = (
            int((latest_complete - last_scored).total_seconds() // 60)
            if last_scored is not None
            else 15
        )

        output_minutes = max(15, gap)

        if output_minutes > MAX_CATCHUP:
            LOG.error(
                "Backlog is %d minutes (limit %d). Refusing to skip older "
                "observations. Increase V7_MAX_CATCHUP_MINUTES only after "
                "checking Prometheus retention.",
                output_minutes,
                MAX_CATCHUP,
            )
            return 2

        lookback = 60 + output_minutes

        command = [
            sys.executable,
            str(BUILDER),
            "--lookback-minutes", str(lookback),
            "--output-minutes", str(output_minutes),
            "--output-dir", str(LOG_DIR),
        ]

        LOG.info(
            "Building V7 features: output=%d min, lookback=%d min",
            output_minutes,
            lookback,
        )

        try:
            run = subprocess.run(
                command,
                cwd=BASE,
                capture_output=True,
                text=True,
                timeout=900,
                check=False,
            )
        except subprocess.TimeoutExpired:
            LOG.error("V7 feature builder timed out after 15 minutes")
            return 1

        if run.returncode:
            LOG.error(
                "Feature builder failed (%d): %s",
                run.returncode,
                run.stderr[-4000:],
            )
            return run.returncode

        if not PREVIEW.exists():
            LOG.error("Feature preview was not created: %s", PREVIEW)
            return 1

        model = pd.read_csv(PREVIEW)

        required = {"node_id", "minute_utc", *FEATURE_COLUMNS}
        missing = required - set(model.columns)

        if missing:
            LOG.error("Preview missing columns: %s", sorted(missing))
            return 1

        stored = {
            (str(node), str(timestamp))
            for node, timestamp in conn.execute(
                "SELECT node_id, timestamp_utc FROM score_history"
            ).fetchall()
        }

        new_indices = []

        for index, row in model.iterrows():
            key = (str(row["node_id"]), ts(row["minute_utc"]))
            if key not in stored:
                new_indices.append(index)

        new_model = model.loc[new_indices].copy()

        if new_model.empty:
            LOG.info("No new completed minute observations; checkpoint is current")
            return 0

        inserted = 0
        batch_size = 500

        for offset in range(0, len(new_model), batch_size):
            chunk = new_model.iloc[offset:offset + batch_size].copy()
            feature_json = {}

            for row in chunk.to_dict(orient="records"):
                key = (str(row["node_id"]), ts(row["minute_utc"]))
                feature_json[key] = json.dumps(
                    {name: float(row[name]) for name in FEATURE_COLUMNS},
                    sort_keys=True,
                    allow_nan=False,
                )

            results, errors, meta = score_model_input(
                model_out=chunk,
                api_url=API_URL,
                api_key=API_KEY,
                timeout=API_TIMEOUT,
            )

            if not meta.get("success"):
                log_errors(errors)
                LOG.error("V7 API scoring failed: %s", meta)
                return 1

            records = results.to_dict(orient="records")
            result_keys = [
                (str(row["node_id"]), ts(row["timestamp_utc"]))
                for row in records
            ]

            if (
                len(result_keys) != len(feature_json)
                or set(result_keys) != set(feature_json)
            ):
                LOG.error(
                    "API response did not match submitted node/minute keys; "
                    "batch not saved"
                )
                return 1

            recorded_at = datetime.now(timezone.utc).isoformat()

            for row, key in zip(records, result_keys):
                cur = conn.execute("""
                    INSERT OR IGNORE INTO score_history
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    key[0],
                    key[1],
                    str(row["status"]),
                    str(row["model_version"]),
                    float(row["anomaly_score"]),
                    float(row["threshold"]),
                    int(bool(row["is_anomaly"])),
                    str(row["classification"]),
                    int(row["feature_count"]),
                    feature_json[key],
                    recorded_at,
                ))
                inserted += max(cur.rowcount, 0)

            conn.commit()
            LOG.info(
                "Saved batch: %d observations; total submitted so far: %d",
                len(records),
                min(offset + len(chunk), len(new_model)),
            )

        total = conn.execute(
            "SELECT COUNT(*) FROM score_history"
        ).fetchone()[0]

        LOG.info(
            "V7 scoring cycle complete: submitted=%d, saved=%d, "
            "total_history=%d, db=%s",
            len(new_model),
            inserted,
            total,
            DB_PATH,
        )

        return 0

    except Exception:
        LOG.exception("Unexpected V7 collector-runner failure")
        return 1

    finally:
        conn.close()


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
