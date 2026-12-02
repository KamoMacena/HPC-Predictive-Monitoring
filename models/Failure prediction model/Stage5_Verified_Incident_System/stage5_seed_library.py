"""Seed the live Stage 5 SQLite library from the batch notebook fingerprints.

Run this once after 06_incident_library.ipynb completes and before starting the API.
Repeated runs refresh the seeded historical entries without touching live entries.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pandas as pd

BASE = Path(os.environ.get("HPC_DATA_BASE", r"C:\Users\Admin\Documents\chpc\capstone project\data")).expanduser()
FINGERPRINTS = BASE / "curated" / "stage5" / "incident_fingerprints.parquet"


def _iso(value: Any, fallback: pd.Timestamp | None = None) -> str:
    if value is None or pd.isna(value):
        if fallback is None:
            raise ValueError("Missing timestamp and no fallback was supplied")
        ts = pd.to_datetime(fallback, utc=True)
    else:
        ts = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(ts):
        if fallback is None:
            raise ValueError(f"Invalid timestamp: {value!r}")
        ts = pd.to_datetime(fallback, utc=True)
    return ts.isoformat()


def seed_library_frame(frame: pd.DataFrame) -> dict[str, int]:
    """Insert verified historical rows; `candidate_id=NULL` marks batch-seeded cases."""
    import stage5_api as api

    required = {
        "incident_id", "node_id", "node_role", "scope", "event_class", "event_family", "cause",
        "verification_status", "anchor_utc", "end_utc", "available_utc", "pre_signature_json",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Fingerprint file is missing required columns: {sorted(missing)}")

    inserted = 0
    skipped = 0
    refreshed = 0
    allowed = {"infrastructure": {"confirmed", "auto_verified"},
               "controlled_fault": {"confirmed_test", "auto_verified"}}

    with api.db_session() as con:
        for _, row in frame.iterrows():
            scope = str(row.get("scope", "")).strip().lower()
            status = str(row.get("verification_status", "")).strip().lower()
            node = str(row.get("node_id", "")).strip().lower()
            role = str(row.get("node_role", "")).strip().lower()
            if scope not in allowed or status not in allowed[scope] or role not in {"headnode", "compute"}:
                skipped += 1
                continue
            pre_json = row.get("pre_signature_json")
            if pre_json is None or pd.isna(pre_json) or not str(pre_json).strip():
                skipped += 1
                continue
            try:
                import json
                pre_signature = json.loads(str(pre_json))
            except Exception:
                skipped += 1
                continue
            if not isinstance(pre_signature, dict) or not pre_signature:
                skipped += 1
                continue

            anchor = _iso(row.get("anchor_utc"))
            anchor_ts = pd.to_datetime(anchor, utc=True)
            end = _iso(row.get("end_utc"), anchor_ts)
            available = _iso(row.get("available_utc"), pd.to_datetime(end, utc=True) + pd.Timedelta(minutes=30))
            verified = _iso(row.get("verification_time_utc"), pd.to_datetime(available, utc=True)) if "verification_time_utc" in row else available
            full_json = row.get("full_signature_json")
            full_json = None if full_json is None or pd.isna(full_json) or not str(full_json).strip() else str(full_json)
            original_id = str(row.get("incident_id", "incident"))
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", original_id).strip("-")[:100]
            incident_id = f"BATCH-{safe_id}-{node}"
            cause = str(row.get("cause", "")).strip()
            event_class = str(row.get("event_class", "unclassified")).strip()
            source = "batch_stage5_initial_library"
            try:
                result = con.execute(
                    "INSERT INTO incident_library(incident_id,candidate_id,node_id,node_role,scope,event_class,event_family,cause,verification_status,anchor_utc,end_utc,verified_utc,available_utc,pre_signature_json,full_signature_json,context_complete,source) "
                    "VALUES(?,NULL,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(incident_id) DO UPDATE SET node_id=excluded.node_id,node_role=excluded.node_role,scope=excluded.scope,event_class=excluded.event_class,event_family=excluded.event_family,cause=excluded.cause,verification_status=excluded.verification_status,anchor_utc=excluded.anchor_utc,end_utc=excluded.end_utc,verified_utc=excluded.verified_utc,available_utc=excluded.available_utc,pre_signature_json=excluded.pre_signature_json,full_signature_json=excluded.full_signature_json,context_complete=excluded.context_complete,source=excluded.source",
                    (incident_id, node, role, scope, event_class, str(row.get("event_family", "unclassified")),
                     cause, status, anchor, end, verified, available, str(pre_json), full_json, int(full_json is not None), source),
                )
                inserted += 1
            except Exception as exc:
                raise RuntimeError(f"Could not seed historical fingerprint {incident_id}: {exc}") from exc

    return {"seeded_or_refreshed": inserted, "skipped": skipped}


def main() -> None:
    if not FINGERPRINTS.exists():
        raise FileNotFoundError(
            f"Missing {FINGERPRINTS}. Run 06_incident_library.ipynb first so it creates incident_fingerprints.parquet."
        )
    frame = pd.read_parquet(FINGERPRINTS)
    counts = seed_library_frame(frame)
    import stage5_api as api
    with api.db_session() as con:
        summary = pd.read_sql_query(
            "SELECT node_role,scope,event_family,COUNT(*) AS incidents FROM incident_library GROUP BY node_role,scope,event_family ORDER BY node_role,scope,event_family",
            con,
        )
    print("Historical fingerprints imported into:", api.DB_PATH)
    print(counts)
    print(summary.to_string(index=False) if not summary.empty else "No eligible historical fingerprints found.")


if __name__ == "__main__":
    main()
