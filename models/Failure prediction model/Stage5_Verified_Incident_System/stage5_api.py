"""Optional live capture API for Stage 5.

The existing monitoring collector/dashboard must POST one minute of per-node
metrics to /api/v1/telemetry/minute. This service does not scrape Prometheus
on its own. It keeps a rolling local buffer, freezes event windows, requires
operator verification, and serves time-aware KNN results.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
import json
import os
import secrets
import sqlite3
import uuid
from contextlib import contextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Query, Depends
from pydantic import BaseModel, Field

from stage5_core import (
    NODE_NAMES, PREFERRED_FEATURES, build_event_signature, correlate_logs_with_jobs,
    groq_explanation_package, node_role, retrieve_knn, utc_timestamp,
)

BASE = Path(os.environ.get("HPC_DATA_BASE", r"C:\Users\Admin\Documents\chpc\capstone project\data")).expanduser()
DEFAULT_DB = BASE / "curated" / "stage5" / "live_capture.sqlite"
DB_PATH = Path(os.environ.get("STAGE5_DB_PATH", str(DEFAULT_DB))).expanduser()
API_TOKEN = os.environ.get("STAGE5_API_TOKEN", "").strip()
PRE_EVENT_MINUTES = int(os.environ.get("STAGE5_PRE_MINUTES", "180"))
POST_EVENT_MINUTES = int(os.environ.get("STAGE5_POST_MINUTES", "30"))
BUFFER_RETENTION_HOURS = int(os.environ.get("STAGE5_BUFFER_RETENTION_HOURS", "8"))
MIN_PRE_ROWS = int(os.environ.get("STAGE5_MIN_PRE_ROWS", "60"))
MIN_POST_ROWS = int(os.environ.get("STAGE5_MIN_POST_ROWS", "10"))

FEATURES = PREFERRED_FEATURES
DECISION_MAP = {
    "confirmed_infrastructure": ("infrastructure", "confirmed"),
    "confirmed_controlled_test": ("controlled_fault", "confirmed_test"),
    "workload_failure": ("workload", "excluded"),
    "maintenance": ("maintenance", "excluded"),
    "false_positive": ("false_positive", "excluded"),
    "unresolved": ("unknown", "pending"),
}


def _iso(value: Any) -> str:
    ts = utc_timestamp(value)
    if pd.isna(ts):
        raise ValueError("Invalid UTC timestamp")
    return ts.isoformat()


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, datetime)): return value.isoformat()
    if isinstance(value, dict): return {str(k): _json_safe(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)): return [_json_safe(v) for v in value]
    return value


class TelemetryMinute(BaseModel):
    node_id: str
    timestamp_utc: datetime
    metrics: dict[str, float] = Field(default_factory=dict)
    telemetry_present: bool = True


class CandidateInput(BaseModel):
    node_id: str
    alert_id: str
    trigger_utc: datetime
    alert_sources: list[str] = Field(default_factory=list)
    severity: str = "warning"
    message: str = ""
    log_evidence: list[dict[str, Any]] = Field(default_factory=list)
    job_evidence: list[dict[str, Any]] = Field(default_factory=list)


class DecisionInput(BaseModel):
    decision: Literal["confirmed_infrastructure", "confirmed_controlled_test", "workload_failure", "maintenance", "false_positive", "unresolved"]
    event_class: str = "unclassified"
    cause: str = ""
    event_start_utc: datetime | None = None
    event_end_utc: datetime | None = None
    reviewer: str = "operator"
    notes: str = ""


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    return con


@contextmanager
def db_session():
    """Commit/rollback and always close each per-request SQLite connection."""
    con = connect()
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_db() -> None:
    with db_session() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS telemetry_minute (
            node_id TEXT NOT NULL,
            timestamp_utc TEXT NOT NULL,
            metrics_json TEXT NOT NULL,
            telemetry_present INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY (node_id, timestamp_utc)
        );
        CREATE TABLE IF NOT EXISTS candidates (
            candidate_id TEXT PRIMARY KEY,
            node_id TEXT NOT NULL,
            alert_id TEXT NOT NULL,
            trigger_utc TEXT NOT NULL,
            alert_sources_json TEXT NOT NULL,
            severity TEXT NOT NULL,
            message TEXT NOT NULL,
            evidence_json TEXT NOT NULL,
            capture_state TEXT NOT NULL,
            created_utc TEXT NOT NULL,
            UNIQUE(node_id, alert_id)
        );
        CREATE TABLE IF NOT EXISTS contexts (
            candidate_id TEXT PRIMARY KEY REFERENCES candidates(candidate_id),
            context_json TEXT NOT NULL,
            captured_utc TEXT NOT NULL,
            pre_rows INTEGER NOT NULL,
            post_rows INTEGER NOT NULL,
            pre_complete INTEGER NOT NULL,
            post_complete INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS incident_library (
            incident_id TEXT PRIMARY KEY,
            candidate_id TEXT UNIQUE,
            node_id TEXT NOT NULL,
            node_role TEXT NOT NULL,
            scope TEXT NOT NULL,
            event_class TEXT NOT NULL,
            event_family TEXT NOT NULL,
            cause TEXT NOT NULL,
            verification_status TEXT NOT NULL,
            anchor_utc TEXT NOT NULL,
            end_utc TEXT NOT NULL,
            verified_utc TEXT NOT NULL,
            available_utc TEXT NOT NULL,
            pre_signature_json TEXT NOT NULL,
            full_signature_json TEXT,
            context_complete INTEGER NOT NULL,
            source TEXT NOT NULL DEFAULT 'live_operator_verified'
        );
        CREATE TABLE IF NOT EXISTS review_audit (
            review_id INTEGER PRIMARY KEY AUTOINCREMENT,
            candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id),
            decision TEXT NOT NULL,
            scope TEXT NOT NULL,
            verification_status TEXT NOT NULL,
            event_class TEXT NOT NULL,
            cause TEXT NOT NULL,
            event_start_utc TEXT,
            event_end_utc TEXT,
            reviewer TEXT NOT NULL,
            notes TEXT NOT NULL,
            reviewed_utc TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_telemetry_ts ON telemetry_minute(node_id, timestamp_utc);
        CREATE INDEX IF NOT EXISTS idx_library_role_scope_time ON incident_library(node_role, scope, available_utc);
        CREATE INDEX IF NOT EXISTS idx_review_candidate ON review_audit(candidate_id, reviewed_utc);
        """)
        # Migrate a database created by the first Stage 5 API draft: historical seed
        # entries need a nullable candidate_id, and every library entry needs source.
        cols = {row[1]: row for row in con.execute("PRAGMA table_info(incident_library)").fetchall()}
        if cols.get("candidate_id", (None, None, None, 0))[3] == 1 or "source" not in cols:
            con.execute("PRAGMA foreign_keys=OFF")
            con.execute("DROP INDEX IF EXISTS idx_library_role_scope_time")
            con.execute("""CREATE TABLE incident_library_new (
                incident_id TEXT PRIMARY KEY, candidate_id TEXT UNIQUE, node_id TEXT NOT NULL,
                node_role TEXT NOT NULL, scope TEXT NOT NULL, event_class TEXT NOT NULL,
                event_family TEXT NOT NULL, cause TEXT NOT NULL, verification_status TEXT NOT NULL,
                anchor_utc TEXT NOT NULL, end_utc TEXT NOT NULL, verified_utc TEXT NOT NULL,
                available_utc TEXT NOT NULL, pre_signature_json TEXT NOT NULL, full_signature_json TEXT,
                context_complete INTEGER NOT NULL, source TEXT NOT NULL DEFAULT 'live_operator_verified'
            )""")
            source_expr = "source" if "source" in cols else "'live_operator_verified'"
            con.execute(f"""INSERT INTO incident_library_new
                (incident_id,candidate_id,node_id,node_role,scope,event_class,event_family,cause,verification_status,
                 anchor_utc,end_utc,verified_utc,available_utc,pre_signature_json,full_signature_json,context_complete,source)
                SELECT incident_id,candidate_id,node_id,node_role,scope,event_class,event_family,cause,verification_status,
                       anchor_utc,end_utc,verified_utc,available_utc,pre_signature_json,full_signature_json,context_complete,{source_expr}
                FROM incident_library""")
            con.execute("DROP TABLE incident_library")
            con.execute("ALTER TABLE incident_library_new RENAME TO incident_library")
            con.execute("PRAGMA foreign_keys=ON")
        con.execute("CREATE INDEX IF NOT EXISTS idx_library_role_scope_time ON incident_library(node_role, scope, available_utc)")


def require_token(authorization: str | None = Header(default=None)) -> None:
    if not API_TOKEN:
        return  # Development/local-only mode. Set STAGE5_API_TOKEN before binding beyond localhost.
    expected = f"Bearer {API_TOKEN}"
    if not authorization or not secrets.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Missing or invalid Stage 5 API token")


def read_node_window(node: str, start: datetime | pd.Timestamp, end: datetime | pd.Timestamp) -> pd.DataFrame:
    with db_session() as con:
        rows=con.execute("SELECT timestamp_utc, metrics_json, telemetry_present FROM telemetry_minute WHERE node_id=? AND timestamp_utc>=? AND timestamp_utc<? ORDER BY timestamp_utc",
                         (node, _iso(start), _iso(end))).fetchall()
    records=[]
    for r in rows:
        metrics=json.loads(r["metrics_json"])
        records.append({"node_id":node,"timestamp_utc":pd.to_datetime(r["timestamp_utc"],utc=True),
                        "telemetry_present_norm":bool(r["telemetry_present"]),**metrics})
    return pd.DataFrame(records)


def capture_candidate(candidate_id: str) -> dict[str, Any]:
    with db_session() as con:
        c=con.execute("SELECT * FROM candidates WHERE candidate_id=?",(candidate_id,)).fetchone()
    if c is None: raise KeyError(candidate_id)
    anchor=pd.to_datetime(c["trigger_utc"],utc=True)
    latest_window=read_node_window(c["node_id"],anchor-timedelta(minutes=PRE_EVENT_MINUTES),anchor+timedelta(minutes=POST_EVENT_MINUTES))
    feature_cols=[f for f in FEATURES if f in latest_window.columns]
    signature=build_event_signature(latest_window,c["node_id"],anchor,feature_cols,PRE_EVENT_MINUTES,POST_EVENT_MINUTES,MIN_PRE_ROWS,MIN_POST_ROWS)
    context={"candidate_id":candidate_id,"node_id":c["node_id"],"node_role":node_role(c["node_id"]),
             "alert_id":c["alert_id"],"trigger_utc":anchor.isoformat(),"start_utc":(anchor-timedelta(minutes=PRE_EVENT_MINUTES)).isoformat(),
             "end_utc":(anchor+timedelta(minutes=POST_EVENT_MINUTES)).isoformat(),"feature_columns":feature_cols,
             "signature":{k:v for k,v in signature.items() if k!="context_window"},
             "telemetry_rows":signature["context_window"],"alert_evidence":json.loads(c["evidence_json"]),
             "capture_policy":{"pre_minutes":PRE_EVENT_MINUTES,"post_minutes":POST_EVENT_MINUTES},
             "capture_quality":{"pre_rows":signature["pre_rows"],"post_rows":signature["post_rows"],
                                "pre_complete":signature["pre_complete"],"post_sufficient":signature["post_sufficient"],
                                "post_complete":signature["post_complete"]}}
    captured=_iso(datetime.now(timezone.utc))
    with db_session() as con:
        con.execute("INSERT INTO contexts(candidate_id,context_json,captured_utc,pre_rows,post_rows,pre_complete,post_complete) VALUES(?,?,?,?,?,?,?) "
                    "ON CONFLICT(candidate_id) DO UPDATE SET context_json=excluded.context_json,captured_utc=excluded.captured_utc,pre_rows=excluded.pre_rows,post_rows=excluded.post_rows,pre_complete=excluded.pre_complete,post_complete=excluded.post_complete",
                    (candidate_id,json.dumps(_json_safe(context)),captured,signature["pre_rows"],signature["post_rows"],int(signature["pre_complete"]),int(signature["post_complete"])))
        con.execute("UPDATE candidates SET capture_state=? WHERE candidate_id=?",("captured" if signature["post_complete"] else "captured_incomplete",candidate_id))
    return context


def finalize_ready_candidates(node: str | None = None) -> int:
    """Freeze after the +30m wall-clock boundary, even if a failed node stopped reporting."""
    with db_session() as con:
        if node:
            rows=con.execute("SELECT candidate_id,node_id,trigger_utc FROM candidates WHERE capture_state='awaiting_post' AND node_id=?",(node,)).fetchall()
        else:
            rows=con.execute("SELECT candidate_id,node_id,trigger_utc FROM candidates WHERE capture_state='awaiting_post'").fetchall()
    done=0
    now=pd.Timestamp.now(tz="UTC")
    for r in rows:
        anchor=pd.to_datetime(r["trigger_utc"],utc=True)
        # Wall clock is authoritative for window closure; missing metrics remain missing.
        if now >= anchor + pd.Timedelta(minutes=POST_EVENT_MINUTES):
            capture_candidate(r["candidate_id"]); done+=1
    return done


def _library_frame(scope: str) -> pd.DataFrame:
    with db_session() as con:
        rows=con.execute("SELECT incident_id,candidate_id,node_id,node_role,scope,event_class,event_family,cause,verification_status,anchor_utc,end_utc,verified_utc,available_utc,pre_signature_json,full_signature_json,context_complete,source FROM incident_library WHERE scope=?",(scope,)).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def get_matches(node: str, alert_time: Any, mode: str="pre", top_k: int=3) -> dict[str,Any]:
    node=node.strip().lower()
    if node not in NODE_NAMES: raise ValueError(f"Unsupported node: {node}")
    when=utc_timestamp(alert_time)
    if pd.isna(when): raise ValueError("Invalid alert_time")
    if mode not in {"pre","full"}: raise ValueError("mode must be 'pre' or 'full'")
    lo=when-pd.Timedelta(minutes=PRE_EVENT_MINUTES)
    hi=when if mode=="pre" else when+pd.Timedelta(minutes=POST_EVENT_MINUTES)
    telem=read_node_window(node,lo,hi+pd.Timedelta(microseconds=1))
    feature_cols=[f for f in FEATURES if f in telem.columns]
    sig=build_event_signature(telem,node,when,feature_cols,PRE_EVENT_MINUTES,POST_EVENT_MINUTES,MIN_PRE_ROWS,MIN_POST_ROWS)
    if not sig["pre_complete"]:
        return {"status":"insufficient_query_history","node_id":node,"node_role":node_role(node),"mode":mode,
                "query_pre_rows":sig["pre_rows"],"query_post_rows":sig["post_rows"],"infrastructure":{"status":"not_run","matches":[]},"controlled_tests":{"status":"not_run","matches":[]}}
    query_sig=sig["pre_signature"] if mode=="pre" else sig["full_signature"]
    if mode=="full" and not sig["post_complete"]:
        return {"status":"post_window_incomplete","node_id":node,"node_role":node_role(node),"mode":mode,
                "query_pre_rows":sig["pre_rows"],"query_post_rows":sig["post_rows"],"infrastructure":{"status":"not_run","matches":[]},"controlled_tests":{"status":"not_run","matches":[]}}
    infra=retrieve_knn(query_sig,_library_frame("infrastructure"),node_role_filter=node_role(node),scope_filter="infrastructure",query_time=when,mode=mode,top_k=top_k)
    tests=retrieve_knn(query_sig,_library_frame("controlled_fault"),node_role_filter=node_role(node),scope_filter="controlled_fault",query_time=when,mode=mode,top_k=top_k)
    return {"status":"completed","node_id":node,"node_role":node_role(node),"alert_time_utc":when.isoformat(),"mode":mode,
            "query_pre_rows":sig["pre_rows"],"query_post_rows":sig["post_rows"],"infrastructure":infra,"controlled_tests":tests,
            "note":"Workload/maintenance records are not used as infrastructure failure matches."}


app=FastAPI(title="Stage 5 Incident Library API",version="1.0.0",description="Rolling telemetry capture, verified incident library and time-aware KNN retrieval.")

@app.get("/health")
def health():
    init_db()
    return {"status":"ok","service":"stage5-incident-library","db_path":str(DB_PATH),"auth_enabled":bool(API_TOKEN)}

@app.post("/api/v1/telemetry/minute",dependencies=[Depends(require_token)])
def ingest_telemetry(point: TelemetryMinute):
    node=point.node_id.strip().lower()
    if node not in NODE_NAMES: raise HTTPException(400,detail=f"Unknown node_id {node}")
    ts=_iso(point.timestamp_utc)
    metrics={}
    for k,v in point.metrics.items():
        try:
            value=float(v)
            if np.isfinite(value): metrics[str(k)]=value
        except (TypeError,ValueError):
            continue
    with db_session() as con:
        con.execute("INSERT INTO telemetry_minute(node_id,timestamp_utc,metrics_json,telemetry_present) VALUES(?,?,?,?) "
                    "ON CONFLICT(node_id,timestamp_utc) DO UPDATE SET metrics_json=excluded.metrics_json,telemetry_present=excluded.telemetry_present",
                    (node,ts,json.dumps(metrics),int(point.telemetry_present)))
        cutoff=_iso(datetime.now(timezone.utc)-timedelta(hours=BUFFER_RETENTION_HOURS))
        con.execute("DELETE FROM telemetry_minute WHERE timestamp_utc<?",(cutoff,))
    finalized=finalize_ready_candidates(node)
    return {"stored":True,"node_id":node,"timestamp_utc":ts,"numeric_metrics":len(metrics),"candidates_finalized":finalized}

@app.post("/api/v1/incidents/candidates",dependencies=[Depends(require_token)])
def create_candidate(candidate: CandidateInput):
    node=candidate.node_id.strip().lower()
    if node not in NODE_NAMES: raise HTTPException(400,detail=f"Unknown node_id {node}")
    candidate_id=str(uuid.uuid4())
    # Correlate the submitted log episode with the submitted Slurm intervals at ingestion.
    # Overlap is context, not final classification: only explicit job IDs or an identified
    # controlled-test interval produce stronger suggestions, and all admissions stay manual.
    log_times = [utc_timestamp(item.get("timestamp_utc", item.get("timestamp")))
                 for item in candidate.log_evidence]
    log_times = [value for value in log_times if not pd.isna(value)]
    episode_start = min(log_times) if log_times else utc_timestamp(candidate.trigger_utc)
    episode_end = max(log_times) if log_times else utc_timestamp(candidate.trigger_utc)
    messages = " ".join(str(item.get("message", item.get("MESSAGE", ""))) for item in candidate.log_evidence)
    episode_frame = pd.DataFrame([{"event_id": candidate.alert_id, "node_id": node,
                                   "start_utc": episode_start, "end_utc": episode_end,
                                   "messages": messages}])
    try:
        correlation = correlate_logs_with_jobs(episode_frame, pd.DataFrame(candidate.job_evidence))
    except ValueError as exc:
        raise HTTPException(422, detail=f"job_evidence schema is incomplete: {exc}") from exc
    evidence={"log_evidence":candidate.log_evidence,"job_evidence":candidate.job_evidence,
              "job_correlations":correlation.to_dict("records") if not correlation.empty else []}
    with db_session() as con:
        existing=con.execute("SELECT candidate_id,capture_state FROM candidates WHERE node_id=? AND alert_id=?",(node,candidate.alert_id)).fetchone()
        if existing:
            return {"candidate_id":existing["candidate_id"],"capture_state":existing["capture_state"],"duplicate":True}
        con.execute("INSERT INTO candidates(candidate_id,node_id,alert_id,trigger_utc,alert_sources_json,severity,message,evidence_json,capture_state,created_utc) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (candidate_id,node,candidate.alert_id,_iso(candidate.trigger_utc),json.dumps(candidate.alert_sources),candidate.severity,candidate.message,json.dumps(_json_safe(evidence)),"awaiting_post",_iso(datetime.now(timezone.utc))))
    return {"candidate_id":candidate_id,"capture_state":"awaiting_post","pre_window_minutes":PRE_EVENT_MINUTES,"post_window_minutes":POST_EVENT_MINUTES,"duplicate":False}

@app.post("/api/v1/captures/finalize",dependencies=[Depends(require_token)])
def finalize_captures(node_id: str | None=Query(default=None)):
    return {"finalized":finalize_ready_candidates(node_id)}

@app.get("/api/v1/incidents/review-queue",dependencies=[Depends(require_token)])
def review_queue(limit: int = Query(default=100, ge=1, le=500)):
    """List captured candidates awaiting an operator decision, including unresolved cases."""
    with db_session() as con:
        rows=con.execute(
            "SELECT c.candidate_id,c.node_id,c.alert_id,c.trigger_utc,c.alert_sources_json,c.severity,c.message,"
            "c.evidence_json,c.capture_state,c.created_utc,x.pre_rows,x.post_rows,x.pre_complete,x.post_complete,"
            "(SELECT a.decision FROM review_audit a WHERE a.candidate_id=c.candidate_id ORDER BY a.reviewed_utc DESC LIMIT 1) AS last_decision,"
            "(SELECT a.reviewed_utc FROM review_audit a WHERE a.candidate_id=c.candidate_id ORDER BY a.reviewed_utc DESC LIMIT 1) AS last_reviewed_utc "
            "FROM candidates c LEFT JOIN contexts x USING(candidate_id) "
            "WHERE c.capture_state IN ('awaiting_post','captured','captured_incomplete','reviewed_unresolved') "
            "ORDER BY c.trigger_utc DESC LIMIT ?",(limit,)
        ).fetchall()
    items=[]
    for row in rows:
        item=dict(row)
        evidence=json.loads(item.pop("evidence_json") or "{}")
        item["alert_sources"]=json.loads(item.pop("alert_sources_json") or "[]")
        item["node_role"]=node_role(item["node_id"])
        item["log_evidence_count"]=len(evidence.get("log_evidence",[]))
        item["job_evidence_count"]=len(evidence.get("job_evidence",[]))
        item["job_correlations"]=evidence.get("job_correlations",[])
        for key in ("pre_complete","post_complete"):
            item[key]=bool(item[key]) if item[key] is not None else False
        items.append(item)
    return {"count":len(items),"items":items,
            "note":"Candidates remain outside the incident library until an operator confirms infrastructure or controlled-test scope."}


@app.get("/api/v1/incidents/candidates/{candidate_id}/context",dependencies=[Depends(require_token)])
def candidate_context(candidate_id: str):
    with db_session() as con:
        row=con.execute("SELECT c.*,x.context_json,x.pre_rows,x.post_rows,x.pre_complete,x.post_complete FROM candidates c LEFT JOIN contexts x USING(candidate_id) WHERE c.candidate_id=?",(candidate_id,)).fetchone()
    if row is None: raise HTTPException(404,detail="Candidate not found")
    context=json.loads(row["context_json"]) if row["context_json"] else None
    return {"candidate_id":candidate_id,"capture_state":row["capture_state"],"context":context,
            "pre_rows":row["pre_rows"],"post_rows":row["post_rows"],"pre_complete":bool(row["pre_complete"]) if row["pre_complete"] is not None else False,
            "post_complete":bool(row["post_complete"]) if row["post_complete"] is not None else False}

@app.post("/api/v1/incidents/candidates/{candidate_id}/decision",dependencies=[Depends(require_token)])
def decide_candidate(candidate_id: str, decision: DecisionInput):
    scope,status=DECISION_MAP[decision.decision]
    with db_session() as con:
        cand=con.execute("SELECT * FROM candidates WHERE candidate_id=?",(candidate_id,)).fetchone()
        ctx=con.execute("SELECT * FROM contexts WHERE candidate_id=?",(candidate_id,)).fetchone()
    if cand is None: raise HTTPException(404,detail="Candidate not found")

    trigger=utc_timestamp(cand["trigger_utc"])
    anchor=utc_timestamp(decision.event_start_utc or cand["trigger_utc"])
    end=utc_timestamp(decision.event_end_utc or decision.event_start_utc or cand["trigger_utc"])
    if pd.isna(anchor) or pd.isna(end) or end < anchor:
        raise HTTPException(422,detail="Event end must be at or after the event start; timestamps must be valid UTC/offset-aware values.")

    # If the operator corrects the incident onset, rebuild the fingerprint around that
    # onset rather than saving a trigger-centred fingerprint under a different anchor.
    context_obj=None
    signature=None
    if decision.decision in {"confirmed_infrastructure","confirmed_controlled_test"}:
        if pd.Timestamp.now(tz="UTC") < anchor + pd.Timedelta(minutes=POST_EVENT_MINUTES):
            raise HTTPException(409,detail="The +30-minute post-event window has not elapsed yet.")
        if ctx is None or anchor != trigger:
            window=read_node_window(cand["node_id"],anchor-pd.Timedelta(minutes=PRE_EVENT_MINUTES),
                                    anchor+pd.Timedelta(minutes=POST_EVENT_MINUTES))
            feature_cols=[f for f in FEATURES if f in window.columns]
            signature=build_event_signature(window,cand["node_id"],anchor,feature_cols,
                                             PRE_EVENT_MINUTES,POST_EVENT_MINUTES,MIN_PRE_ROWS,MIN_POST_ROWS)
            context_obj={"candidate_id":candidate_id,"node_id":cand["node_id"],"node_role":node_role(cand["node_id"]),
                         "alert_id":cand["alert_id"],"trigger_utc":anchor.isoformat(),
                         "start_utc":(anchor-pd.Timedelta(minutes=PRE_EVENT_MINUTES)).isoformat(),
                         "end_utc":(anchor+pd.Timedelta(minutes=POST_EVENT_MINUTES)).isoformat(),
                         "feature_columns":feature_cols,
                         "signature":{k:v for k,v in signature.items() if k!="context_window"},
                         "telemetry_rows":signature["context_window"],
                         "alert_evidence":json.loads(cand["evidence_json"]),
                         "capture_policy":{"pre_minutes":PRE_EVENT_MINUTES,"post_minutes":POST_EVENT_MINUTES},
                         "capture_quality":{"pre_rows":signature["pre_rows"],"post_rows":signature["post_rows"],
                                            "pre_complete":signature["pre_complete"],"post_sufficient":signature["post_sufficient"],
                                            "post_complete":signature["post_complete"]}}
            if not signature["pre_complete"]:
                raise HTTPException(409,detail="The corrected event onset does not have at least 60 valid pre-event telemetry minutes.")
            captured=_iso(datetime.now(timezone.utc))
            with db_session() as con:
                con.execute("INSERT INTO contexts(candidate_id,context_json,captured_utc,pre_rows,post_rows,pre_complete,post_complete) VALUES(?,?,?,?,?,?,?) "
                            "ON CONFLICT(candidate_id) DO UPDATE SET context_json=excluded.context_json,captured_utc=excluded.captured_utc,pre_rows=excluded.pre_rows,post_rows=excluded.post_rows,pre_complete=excluded.pre_complete,post_complete=excluded.post_complete",
                            (candidate_id,json.dumps(_json_safe(context_obj)),captured,signature["pre_rows"],signature["post_rows"],
                             int(signature["pre_complete"]),int(signature["post_complete"])))
        else:
            if not bool(ctx["pre_complete"]):
                raise HTTPException(409,detail="At least 60 valid pre-event telemetry minutes are required for a fingerprint; review the evidence window first.")
            context_obj=json.loads(ctx["context_json"])
            signature=context_obj["signature"]

    verified=datetime.now(timezone.utc)
    reviewer=(decision.reviewer or "operator").strip()[:128]
    cause=(decision.cause.strip() or decision.event_class.replace("_"," "))[:500]
    audit_values=(candidate_id,decision.decision,scope,status,decision.event_class[:128],cause,
                  anchor.isoformat(),end.isoformat(),reviewer,decision.notes[:4000],verified.isoformat())
    with db_session() as con:
        con.execute("INSERT INTO review_audit(candidate_id,decision,scope,verification_status,event_class,cause,event_start_utc,event_end_utc,reviewer,notes,reviewed_utc) VALUES(?,?,?,?,?,?,?,?,?,?,?)",audit_values)
        if decision.decision not in {"confirmed_infrastructure","confirmed_controlled_test"}:
            # A later correction can remove a previously admitted case from retrieval.
            con.execute("DELETE FROM incident_library WHERE candidate_id=?",(candidate_id,))
            con.execute("UPDATE candidates SET capture_state=? WHERE candidate_id=?",(f"reviewed_{decision.decision}",candidate_id))
            return {"recorded":True,"candidate_id":candidate_id,"decision":decision.decision,"library_admitted":False}

        # The entry is visible to future queries only after verification and the +30m window.
        available=max(anchor+pd.Timedelta(minutes=POST_EVENT_MINUTES),pd.Timestamp(verified))
        event_id=f"LIVE-{candidate_id[:12]}"
        full_sig=signature.get("full_signature") if signature.get("post_complete") else None
        con.execute("INSERT OR REPLACE INTO incident_library(incident_id,candidate_id,node_id,node_role,scope,event_class,event_family,cause,verification_status,anchor_utc,end_utc,verified_utc,available_utc,pre_signature_json,full_signature_json,context_complete,source) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (event_id,candidate_id,cand["node_id"],node_role(cand["node_id"]),scope,decision.event_class,
                     _event_family(decision.event_class),cause,status,anchor.isoformat(),end.isoformat(),verified.isoformat(),available.isoformat(),
                     json.dumps(signature["pre_signature"]),json.dumps(full_sig) if full_sig else None,int(bool(signature.get("post_complete"))),"live_operator_verified"))
        con.execute("UPDATE candidates SET capture_state=? WHERE candidate_id=?",("admitted_to_library",candidate_id))
    return {"recorded":True,"candidate_id":candidate_id,"incident_id":event_id,"scope":scope,
            "verification_status":status,"reviewer":reviewer,"available_utc":available.isoformat(),
            "pre_fingerprint_saved":True,"full_fingerprint_saved":bool(full_sig)}


def _event_family(event_class: str) -> str:
    x=event_class.lower()
    if "nfs" in x or "ganesha" in x or "shared" in x: return "shared_storage"
    if "oom" in x or "memory" in x: return "memory_pressure"
    if "disk" in x or "storage" in x or "filesystem" in x: return "storage_io"
    if "slurm" in x or "communication" in x: return "cluster_control_or_communication"
    if "kernel" in x or "crash" in x or "segfault" in x: return "kernel_or_process_failure"
    return "other"

@app.get("/api/v1/incidents/matches",dependencies=[Depends(require_token)])
def matches(node_id: str, alert_time: datetime, mode: Literal["pre","full"]="pre", top_k: int=Query(default=3,ge=1,le=10)):
    try: return get_matches(node_id,alert_time,mode,top_k)
    except ValueError as e: raise HTTPException(400,detail=str(e))

@app.get("/api/v1/incidents/candidates/{candidate_id}/groq-context",dependencies=[Depends(require_token)])
def groq_context(candidate_id: str):
    with db_session() as con:
        c=con.execute("SELECT * FROM candidates WHERE candidate_id=?",(candidate_id,)).fetchone()
        x=con.execute("SELECT context_json FROM contexts WHERE candidate_id=?",(candidate_id,)).fetchone()
    if c is None: raise HTTPException(404,detail="Candidate not found")
    logs=[]; jobs=[]
    ev=json.loads(c["evidence_json"])
    logs=ev.get("log_evidence",[]); jobs=ev.get("job_evidence",[])
    match_result=get_matches(c["node_id"],c["trigger_utc"],mode="pre",top_k=3)
    alert={"alert_id":c["alert_id"],"node_id":c["node_id"],"node_role":node_role(c["node_id"]),
           "trigger_utc":c["trigger_utc"],"sources":json.loads(c["alert_sources_json"]),"severity":c["severity"],"message":c["message"]}
    pkg=groq_explanation_package(alert,match_result.get("infrastructure",{}),match_result.get("controlled_tests",{}),logs,jobs)
    pkg["job_correlation"] = ev.get("job_correlations", [])
    if x:
        ctx=json.loads(x["context_json"])
        pkg["capture_quality"]=ctx.get("capture_quality")
    return pkg

@app.get("/api/v1/incidents/candidates/{candidate_id}/review-history",dependencies=[Depends(require_token)])
def review_history(candidate_id: str):
    with db_session() as con:
        exists=con.execute("SELECT 1 FROM candidates WHERE candidate_id=?",(candidate_id,)).fetchone()
        if not exists: raise HTTPException(404,detail="Candidate not found")
        rows=con.execute("SELECT decision,scope,verification_status,event_class,cause,event_start_utc,event_end_utc,reviewer,notes,reviewed_utc FROM review_audit WHERE candidate_id=? ORDER BY reviewed_utc",(candidate_id,)).fetchall()
    return {"candidate_id":candidate_id,"reviews":[dict(r) for r in rows]}

@app.get("/api/v1/library/summary",dependencies=[Depends(require_token)])
def library_summary():
    with db_session() as con:
        rows=con.execute("SELECT node_role,scope,event_family,COUNT(DISTINCT incident_id) AS incidents FROM incident_library GROUP BY node_role,scope,event_family ORDER BY node_role,scope,event_family").fetchall()
        pending=con.execute("SELECT capture_state,COUNT(*) AS candidates FROM candidates GROUP BY capture_state").fetchall()
        reviews=con.execute("SELECT decision,COUNT(*) AS decisions FROM review_audit GROUP BY decision ORDER BY decision").fetchall()
    return {"library": [dict(r) for r in rows],"candidates":[dict(r) for r in pending],"review_decisions":[dict(r) for r in reviews]}

# Initialize when executed as an ASGI module or imported into test runner.
init_db()
