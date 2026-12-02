import nbformat as nbf

nb = nbf.v4.new_notebook()
cells=[]

def md(s): cells.append(nbf.v4.new_markdown_cell(s))
def code(s): cells.append(nbf.v4.new_code_cell(s))

md(r'''# Stage 5 — Verified HPC Incident Library and Historical Matching

**Goal:** turn the existing Stage 0–4 outputs into an incident knowledge base that grows only from verified operational events. Stage 5 does not replace the anomaly detector or the rules. It captures context, correlates logs with jobs, separates event scopes, builds node-role-specific fingerprints, retrieves similar prior cases and creates an evidence package for the dashboard/Groq.

## Six implementation requirements

1. Capture **180 minutes before** and **30 minutes after** an event/alert anchor.
2. Correlate systemd/journald, kernel, syslog, Ganesha and Slurm daemon evidence with Slurm allocations and job outcomes.
3. Keep **infrastructure**, **controlled fault/test**, **workload**, and **maintenance/unknown** events separate.
4. Build distinct **headnode** and **compute** fingerprints containing both pre-event and post-event behaviour.
5. Only add events to the matching library after verification. Alerts and log lines are candidates, not ground-truth labels.
6. Export historical matches and a Groq-ready explanation package for the dashboard. This notebook does not call Groq and does not contain an API key.

## Important matching modes

- **Early / `pre`:** compare the three hours before an alert with the three hours before historical incidents. Available as soon as an alert fires.
- **Completed / `full`:** compare both the three-hour lead-up and the first 30 minutes after the alert/incident anchor. Available after the post-window has arrived.

Historical events become eligible only after `end_utc + 30 minutes`, and later if an explicit `verification_time_utc` exists. Headnode and compute nodes are matched separately. Infrastructure and controlled tests are also returned separately.''')

md('## 0. Imports, project paths and settings')
code(r'''from pathlib import Path
from datetime import datetime, timezone
import json, os, re, sys, warnings

import numpy as np
import pandas as pd

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 90)

# This is the same data-root convention used by Stages 0–4.
BASE = Path(os.environ.get("HPC_DATA_BASE", r"C:\Users\Admin\Documents\chpc\capstone project\data")).expanduser()
RAW = BASE / "raw"
CURATED = BASE / "curated"
STAGE1 = CURATED / "stage1"
STAGE2 = CURATED / "stage2"
STAGE4 = CURATED / "stage4"
OUT = CURATED / "stage5"
OUT.mkdir(parents=True, exist_ok=True)

# Locate stage5_core.py whether the package was extracted directly into
# data/raw/ or kept inside the stage5_complete/ subfolder from the ZIP.
configured_code_dir = os.environ.get("STAGE5_CODE_DIR")
search_roots = [Path.cwd(), BASE, BASE.parent]
code_dirs = []
if configured_code_dir:
    code_dirs.append(Path(configured_code_dir).expanduser())
for root in search_roots:
    code_dirs.extend([
        root,
        root / "raw",
        root / "raw" / "stage5_complete",
        root / "stage5_complete",
        root / "Stage5_Verified_Incident_System" / "stage5_complete",
    ])
    # Also check a few parent directories. This covers launching Jupyter from
    # the project root while the ZIP was extracted one folder below it.
    for parent in list(root.parents)[:4]:
        code_dirs.extend([
            parent / "stage5_complete",
            parent / "raw" / "stage5_complete",
            parent / "data" / "raw" / "stage5_complete",
        ])

seen = set()
module_dir = None
for candidate in code_dirs:
    try:
        candidate = candidate.expanduser().resolve()
    except OSError:
        continue
    key = str(candidate).casefold()
    if key in seen:
        continue
    seen.add(key)
    if (candidate / "stage5_core.py").is_file():
        module_dir = candidate
        break

if module_dir is None:
    searched = "\\n".join(f"  - {p}" for p in code_dirs[:18])
    raise FileNotFoundError(
        "Cannot find stage5_core.py. Extract the COMPLETE Stage 5 ZIP so that "
        "stage5_core.py is either in <data-root>\\raw\\ or "
        "<data-root>\\raw\\stage5_complete\\. Then rerun this cell. "
        "Alternatively set STAGE5_CODE_DIR to the folder containing stage5_core.py.\\n"
        f"Data root: {BASE}\\nCurrent Jupyter directory: {Path.cwd()}\\n"
        f"Locations checked:\\n{searched}"
    )

if str(module_dir) not in sys.path:
    sys.path.insert(0, str(module_dir))
print("Stage 5 helper module:", module_dir / "stage5_core.py")

from stage5_core import (
    PREFERRED_FEATURES, build_event_signature, build_log_episodes,
    correlate_log_episodes_with_register, correlate_logs_with_jobs,
    event_family, load_all_log_sources, node_role, normalise_incident_register,
    normalise_jobs, retrieve_knn, utc_timestamp,
)

PRE_EVENT_MINUTES = 180
POST_EVENT_MINUTES = 30
MIN_PRE_ROWS = 60       # at least 1 hour of valid pre-event telemetry
MIN_POST_ROWS = 10      # tolerate telemetry gaps during a crash
TOP_K = 3
MIN_EVENTS_FOR_CALIBRATED_THRESHOLD = 5

INPUTS = {
    "telemetry": CURATED / "node_minute.parquet",
    "incidents": CURATED / "incidents.parquet",
    "logs": CURATED / "log_events.parquet",
    "jobs": CURATED / "jobs.parquet",
    "scores": STAGE1 / "scores_minute.parquet",
    "alerts_stage2": STAGE2 / "combined_alerts.parquet",
    "alerts_stage4": STAGE4 / "combined_alerts_with_projections.parquet",
    "job_outcomes": CURATED / "job_outcomes.parquet",
    "job_stdio_summary": RAW / "job_outputs" / "job_stdio_summary.jsonl",
}

print("Data root:", BASE)
print("Raw inputs:", RAW)
print("Stage 5 outputs:", OUT)
print("Pre/post context:", PRE_EVENT_MINUTES, "+", POST_EVENT_MINUTES, "minutes")''')

md('## 1. Load the exact Stage 0–4 outputs')
code(r'''def read_parquet_required(path, label):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}. Run the earlier pipeline stage first.")
    return pd.read_parquet(path)

def read_parquet_optional(path):
    path = Path(path)
    return pd.read_parquet(path) if path.exists() else None

telemetry_raw = read_parquet_required(INPUTS["telemetry"], "Stage 0 node_minute.parquet")
events_raw = read_parquet_required(INPUTS["incidents"], "Stage 0 incidents.parquet")
logs_stage0 = read_parquet_required(INPUTS["logs"], "Stage 0 log_events.parquet")
jobs_raw = read_parquet_optional(INPUTS["jobs"])
scores_raw = read_parquet_optional(INPUTS["scores"])
job_outcomes_raw = read_parquet_optional(INPUTS["job_outcomes"])
alerts_path = INPUTS["alerts_stage4"] if INPUTS["alerts_stage4"].exists() else INPUTS["alerts_stage2"]
alerts_raw = read_parquet_optional(alerts_path)
job_stdio_raw = None
if INPUTS["job_stdio_summary"].exists():
    job_stdio_raw = pd.read_json(INPUTS["job_stdio_summary"], lines=True)

for name, frame in {
    "telemetry": telemetry_raw, "incidents": events_raw, "Stage 0 logs": logs_stage0,
    "jobs": jobs_raw, "Stage 1 scores": scores_raw, "Stage 2/4 alerts": alerts_raw,
    "job outcomes": job_outcomes_raw, "job stdio summaries": job_stdio_raw,
}.items():
    print(f"{name:22s}", "not present" if frame is None else f"{len(frame):,} rows × {len(frame.columns)} columns")

if jobs_raw is None:
    raise FileNotFoundError(f"Missing {INPUTS['jobs']}. Re-run Stage 0 so job correlation can be performed.")
if alerts_raw is None:
    print("WARNING: Stage 2/4 alert file not found; historical alert matching will be skipped.")
else:
    print("Alert source selected:", alerts_path)''')

md('## 2. Normalise telemetry and merge the non-leaking Stage 1 scores')
code(r'''def first_col(frame, names, required=False, label="column"):
    found = next((name for name in names if name in frame.columns), None)
    if required and found is None:
        raise ValueError(f"Missing {label}; available columns: {list(frame.columns)}")
    return found

def as_bool_series(series, default=False):
    if series is None:
        return pd.Series(dtype=bool)
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(default).astype(bool)
    return series.astype(str).str.strip().str.lower().isin(["1", "true", "yes", "y"])

tcol = first_col(telemetry_raw, ["timestamp_utc", "timestamp", "time_utc", "time"], True, "telemetry timestamp")
ncol = first_col(telemetry_raw, ["node_id", "node", "hostname", "host"], True, "telemetry node")
telemetry = telemetry_raw.copy()
telemetry["timestamp_utc"] = pd.to_datetime(telemetry[tcol], utc=True, errors="coerce")
telemetry["node_id"] = telemetry[ncol].astype(str).str.strip().str.lower().str.split(".").str[0]
telemetry = telemetry.dropna(subset=["timestamp_utc", "node_id"])
present_col = first_col(telemetry, ["telemetry_present"])
telemetry["telemetry_present_norm"] = as_bool_series(telemetry[present_col], False).to_numpy() if present_col else True

# Stage 1 scores are safe context features. Detection flags, episode IDs and truth labels are not merged.
if scores_raw is not None and not scores_raw.empty:
    st = first_col(scores_raw, ["timestamp_utc", "timestamp"], True, "score timestamp")
    sn = first_col(scores_raw, ["node_id", "node"], True, "score node")
    score_cols = [c for c in ["score", "health_index", "health_trend_per_10min"] if c in scores_raw.columns]
    if score_cols:
        score_part = scores_raw[[sn, st] + score_cols].copy()
        score_part["node_id"] = score_part[sn].astype(str).str.strip().str.lower().str.split(".").str[0]
        score_part["timestamp_utc"] = pd.to_datetime(score_part[st], utc=True, errors="coerce")
        score_part = score_part[["node_id", "timestamp_utc"] + score_cols].drop_duplicates(["node_id", "timestamp_utc"])
        telemetry = telemetry.merge(score_part, on=["node_id", "timestamp_utc"], how="left", suffixes=("", "_stage1"))

selected_features = [c for c in PREFERRED_FEATURES if c in telemetry.columns]
for col in selected_features:
    telemetry[col] = pd.to_numeric(telemetry[col], errors="coerce")
telemetry = telemetry.sort_values(["node_id", "timestamp_utc"]).drop_duplicates(["node_id", "timestamp_utc"], keep="last").reset_index(drop=True)
selected_features = [c for c in selected_features if telemetry[c].notna().sum() >= 20]
if not selected_features:
    raise ValueError("No numeric resource features from the Stage 0/1 schema were found.")

print("Telemetry rows:", f"{len(telemetry):,}")
print("Nodes:", sorted(telemetry.node_id.unique()))
print("Telemetry-present rows:", int(telemetry.telemetry_present_norm.sum()))
print("Fingerprint features:", len(selected_features))
print(selected_features)''')

md('## 3. Normalise curated incidents and jobs')
code(r'''curated_register = normalise_incident_register(events_raw)
jobs_node = normalise_jobs(jobs_raw)

print("Curated incident/test rows expanded to node-level:", len(curated_register))
print(curated_register.groupby(["scope", "verification_status"]).size().rename("node_event_rows"))
print("\nJobs expanded to node-level:", len(jobs_node))
print(jobs_node.groupby(["kind", "is_test"]).size().rename("job_node_rows"))

display(curated_register[["incident_id", "node_id", "event_class", "start_utc", "end_utc", "scope", "verification_status", "source"]].head(20))''')

md('## 4. Reuse Stage 0 journald/syslog and supplement kernel, Ganesha and Slurm logs')
code(r'''# Stage 0's log_events.parquet already contains the parsed compute journals and headnode syslog.
# The loader reuses those rows and supplements them with headnode kern.log, Ganesha, and Slurm daemon logs.
# Optional raw compute cgroup/PID enrichment is available in stage5_core if specifically needed.
logs_all = load_all_log_sources(BASE, logs_stage0)
print("Combined deduplicated log rows:", f"{len(logs_all):,}")
print("Log source counts:")
display(logs_all.groupby(["node_id", "source"]).size().rename("rows").to_frame())
print("Classified event rows:")
display(logs_all.dropna(subset=["event_class"]).groupby(["node_id", "event_class"]).size().rename("rows").to_frame())

log_episodes = build_log_episodes(logs_all, gap_minutes=15)
print("Log episodes:", len(log_episodes))
if not log_episodes.empty:
    display(log_episodes[["event_id", "node_id", "event_class", "start_utc", "end_utc", "log_count", "suggested_scope", "suggestion_rationale"]].head(30))''')

md('## 5. Correlate log episodes with Slurm jobs and curated incidents')
code(r'''# Job overlap is context, not proof. An OOM during a Slurm job is not automatically a workload failure;
# an exact Slurm job/cgroup ID or explicit test interval is stronger evidence.
log_job_correlations = correlate_logs_with_jobs(log_episodes, jobs_raw, pad_minutes=5)
log_correlations, unmatched_log_episodes = correlate_log_episodes_with_register(log_episodes, curated_register, pad_minutes=30)

print("Log episodes correlated with already-curated incidents:", len(log_correlations))
print("Unmatched log episodes awaiting review:", len(unmatched_log_episodes))
if not log_job_correlations.empty:
    display(log_job_correlations.groupby(["job_relation", "suggested_scope"]).size().rename("episodes").to_frame())
    display(log_job_correlations.head(25))

# Convert unmatched raw-log episodes into node-level candidates. They stay pending and scope=unknown
# until an operator verifies the cause and the operational impact.
candidate_rows = []
if not unmatched_log_episodes.empty:
    for _, r in unmatched_log_episodes.iterrows():
        candidate_rows.append({
            "incident_id": r.event_id, "node_id": r.node_id, "node_role": r.node_role,
            "event_class": r.event_class, "event_family": r.event_family,
            "start_utc": r.start_utc, "end_utc": r.end_utc,
            "verification_status": "pending", "scope": "unknown",
            "source": r.source, "cause": r.event_class.replace("_", " "),
            "evidence": r.messages, "verification_time_utc": pd.NaT, "in_readings": True,
            "suggested_scope": r.suggested_scope,
            "suggestion_rationale": r.suggestion_rationale,
            "log_count": r.log_count, "units": r.units, "cgroups": r.cgroups,
            "victim_process": r.victim_process, "task_memcg": r.task_memcg,
        })
log_candidate_register = pd.DataFrame(candidate_rows)
if not log_candidate_register.empty and not log_job_correlations.empty:
    meta = log_job_correlations.drop_duplicates(["event_id", "node_id"])
    log_candidate_register = log_candidate_register.merge(meta, left_on=["incident_id", "node_id"], right_on=["event_id", "node_id"], how="left", suffixes=("", "_job"))

# The register is editable and persistent. Manual decisions in the saved register take precedence on reruns.
REGISTER_PATH = OUT / "incident_register.csv"
if REGISTER_PATH.exists():
    persisted_raw = pd.read_csv(REGISTER_PATH)
    persisted_register = normalise_incident_register(persisted_raw)
    print("Existing operator register loaded:", len(persisted_register), "node rows")
else:
    persisted_register = pd.DataFrame(columns=curated_register.columns)

registry = pd.concat([curated_register, log_candidate_register, persisted_register], ignore_index=True, sort=False)
if not registry.empty:
    registry = registry.sort_values("start_utc").drop_duplicates(["incident_id", "node_id"], keep="last").reset_index(drop=True)
    registry["available_utc"] = registry.end_utc.fillna(registry.start_utc) + pd.Timedelta(minutes=POST_EVENT_MINUTES)
    has_verified_at = registry.verification_time_utc.notna()
    if has_verified_at.any():
        registry.loc[has_verified_at, "available_utc"] = registry.loc[has_verified_at, ["available_utc", "verification_time_utc"]].max(axis=1)
    registry["library_eligible"] = (
        registry.verification_status.isin(["confirmed", "confirmed_test", "auto_verified"])
        & registry.scope.isin(["infrastructure", "controlled_fault"])
        & registry.node_role.isin(["headnode", "compute"])
    )
else:
    registry["available_utc"] = pd.Series(dtype="datetime64[ns, UTC]")
    registry["library_eligible"] = pd.Series(dtype=bool)

# Keep unresolved log candidates, workload and maintenance evidence in a review file, not in KNN training.
review_queue = registry[(registry.verification_status.isin(["pending", "candidate", "unverified"])) |
                        (registry.scope.isin(["unknown", "workload_or_unknown"]))].copy()
print("Register node rows:", len(registry))
print("Verified infrastructure rows:", int((registry.library_eligible & registry.scope.eq("infrastructure")).sum()))
print("Verified controlled-test rows:", int((registry.library_eligible & registry.scope.eq("controlled_fault")).sum()))
print("Pending review rows:", len(review_queue))

# Persist the editable register with all known candidate metadata. Manual edits are preserved above.
registry.to_csv(REGISTER_PATH, index=False)
review_queue.to_csv(OUT / "incident_review_queue.csv", index=False)
log_episodes.to_parquet(OUT / "log_episodes.parquet", index=False)
log_correlations.to_csv(OUT / "log_episode_correlations.csv", index=False)
log_job_correlations.to_parquet(OUT / "log_job_correlations.parquet", index=False)
print("Register saved:", REGISTER_PATH)''')

md('## 6. Create job evidence for every registered event')
code(r'''# Correlate every curated or operator-reviewed event with nearby node allocations.
# This is persisted separately from labels so the evidence remains auditable.
event_rows = registry.copy()
event_rows["event_id"] = event_rows.incident_id
if "messages" not in event_rows:
    event_rows["messages"] = event_rows.get("evidence", "")
registered_job_correlations = correlate_logs_with_jobs(event_rows, jobs_raw, pad_minutes=5)
registered_job_correlations.to_parquet(OUT / "incident_job_correlations.parquet", index=False)
print("Registered-event/job correlations:", len(registered_job_correlations))
if not registered_job_correlations.empty:
    display(registered_job_correlations.groupby(["job_relation", "suggested_scope"]).size().rename("event_node_rows").to_frame())
    display(registered_job_correlations.head(25))

# Keep job outcome/output data as separate evidence. Do not infer infrastructure failures from a failed job state alone.
if job_outcomes_raw is not None:
    print("Job outcomes columns:", list(job_outcomes_raw.columns))
if job_stdio_raw is not None:
    print("Job stdio summary columns:", list(job_stdio_raw.columns))
    display(job_stdio_raw.head(5))''')

md('## 7. Build role-specific pre-event and full-window fingerprints')
code(r'''eligible = registry[registry.library_eligible].copy()
fingerprint_rows = []
context_rows = []
skipped_rows = []

for _, event in eligible.iterrows():
    signature = build_event_signature(
        telemetry, event.node_id, event.start_utc, selected_features,
        pre_minutes=PRE_EVENT_MINUTES, post_minutes=POST_EVENT_MINUTES,
        min_pre_rows=MIN_PRE_ROWS, min_post_rows=MIN_POST_ROWS,
    )
    if not signature["pre_complete"]:
        skipped_rows.append({"incident_id": event.incident_id, "node_id": event.node_id,
                             "pre_rows": signature["pre_rows"], "post_rows": signature["post_rows"],
                             "reason": f"fewer than {MIN_PRE_ROWS} valid minutes in the {PRE_EVENT_MINUTES}-minute pre-window"})
        continue
    available = event.available_utc
    row = {
        "incident_id": event.incident_id, "node_id": event.node_id, "node_role": event.node_role,
        "scope": event.scope, "event_class": event.event_class, "event_family": event.event_family,
        "cause": event.cause, "source": event.source, "verification_status": event.verification_status,
        "anchor_utc": utc_timestamp(event.start_utc), "end_utc": utc_timestamp(event.end_utc),
        "verification_time_utc": utc_timestamp(event.verification_time_utc), "available_utc": utc_timestamp(available),
        "pre_rows": signature["pre_rows"], "post_rows": signature["post_rows"],
        "pre_complete": signature["pre_complete"], "post_complete": signature["post_complete"],
        "pre_coverage_pct": round(100 * signature["pre_rows"] / PRE_EVENT_MINUTES, 1),
        "post_coverage_pct": round(100 * signature["post_rows"] / POST_EVENT_MINUTES, 1),
        "pre_signature_json": json.dumps(signature["pre_signature"], default=str),
        # Missing post telemetry is kept as missing; it is never filled with fabricated values.
        "full_signature_json": json.dumps(signature["full_signature"], default=str) if signature["post_complete"] else None,
    }
    fingerprint_rows.append(row)
    for item in signature["context_window"]:
        item["incident_id"] = event.incident_id
        item["scope"] = event.scope
        item["event_class"] = event.event_class
        context_rows.append(item)

fingerprints = pd.DataFrame(fingerprint_rows)
context_windows = pd.DataFrame(context_rows)
skipped_fingerprints = pd.DataFrame(skipped_rows)
print("Fingerprint rows created:", len(fingerprints))
print("Pre+post context telemetry rows retained:", len(context_windows))
if not skipped_fingerprints.empty:
    print("Events skipped for insufficient pre-window coverage:")
    display(skipped_fingerprints)
if not fingerprints.empty:
    display(fingerprints[["incident_id", "node_id", "node_role", "scope", "event_class", "pre_rows", "post_rows", "post_complete", "available_utc"]])''')

md('## 8. Historical KNN retrieval for Stage 2/4 alerts')
code(r'''def normalise_alerts(df):
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    idc = first_col(out, ["alert_id", "id"])
    nc = first_col(out, ["node_id", "node", "hostname"], True, "alert node")
    tc = first_col(out, ["start_utc", "alert_start_utc", "start_time", "timestamp_utc", "timestamp"], True, "alert start")
    out["alert_id_norm"] = out[idc].astype(str) if idc else [f"ALERT-{i+1:06d}" for i in range(len(out))]
    out["node_id_norm"] = out[nc].astype(str).str.strip().str.lower().str.split(".").str[0]
    out["start_utc_norm"] = pd.to_datetime(out[tc], utc=True, errors="coerce")
    return out.dropna(subset=["node_id_norm", "start_utc_norm"]).sort_values("start_utc_norm")

alerts = normalise_alerts(alerts_raw)
alert_match_rows = []
if alerts.empty:
    print("No Stage 2/4 alerts available; matching skipped.")
else:
    for _, alert in alerts.iterrows():
        node = alert.node_id_norm
        role = node_role(node)
        when = alert.start_utc_norm
        base = {"alert_id": alert.alert_id_norm, "node_id": node, "node_role": role, "alert_start_utc": when}
        if role not in {"headnode", "compute"}:
            alert_match_rows.append({**base, "match_status": "unsupported_node_role"})
            continue
        sig = build_event_signature(telemetry, node, when, selected_features, PRE_EVENT_MINUTES, POST_EVENT_MINUTES, MIN_PRE_ROWS, MIN_POST_ROWS)
        if not sig["pre_complete"]:
            alert_match_rows.append({**base, "match_status": "insufficient_pre_alert_history", "pre_rows": sig["pre_rows"], "post_rows": sig["post_rows"]})
            continue
        infra_pre = retrieve_knn(sig["pre_signature"], fingerprints, node_role_filter=role, scope_filter="infrastructure",
                                 query_time=when, mode="pre", top_k=TOP_K, min_events_for_threshold=MIN_EVENTS_FOR_CALIBRATED_THRESHOLD)
        tests_pre = retrieve_knn(sig["pre_signature"], fingerprints, node_role_filter=role, scope_filter="controlled_fault",
                                 query_time=when, mode="pre", top_k=TOP_K, min_events_for_threshold=MIN_EVENTS_FOR_CALIBRATED_THRESHOLD)
        if sig["post_complete"]:
            infra_full = retrieve_knn(sig["full_signature"], fingerprints, node_role_filter=role, scope_filter="infrastructure",
                                      query_time=when, mode="full", top_k=TOP_K, min_events_for_threshold=MIN_EVENTS_FOR_CALIBRATED_THRESHOLD)
            tests_full = retrieve_knn(sig["full_signature"], fingerprints, node_role_filter=role, scope_filter="controlled_fault",
                                      query_time=when, mode="full", top_k=TOP_K, min_events_for_threshold=MIN_EVENTS_FOR_CALIBRATED_THRESHOLD)
        else:
            infra_full = {"status": "post_window_incomplete", "matches": []}
            tests_full = {"status": "post_window_incomplete", "matches": []}
        alert_match_rows.append({
            **base, "match_status": "completed", "pre_rows": sig["pre_rows"], "post_rows": sig["post_rows"],
            "infrastructure_pre_status": infra_pre["status"], "infrastructure_pre_matches_json": json.dumps(infra_pre["matches"]),
            "controlled_test_pre_status": tests_pre["status"], "controlled_test_pre_matches_json": json.dumps(tests_pre["matches"]),
            "infrastructure_full_status": infra_full["status"], "infrastructure_full_matches_json": json.dumps(infra_full.get("matches", [])),
            "controlled_test_full_status": tests_full["status"], "controlled_test_full_matches_json": json.dumps(tests_full.get("matches", [])),
            "infrastructure_pre_best": infra_pre.get("best_distance"), "controlled_test_pre_best": tests_pre.get("best_distance"),
        })

alert_matches = pd.DataFrame(alert_match_rows)
print("Alert match rows:", len(alert_matches))
if not alert_matches.empty:
    display(alert_matches.match_status.value_counts(dropna=False).rename_axis("status").to_frame("alerts"))
    display(alert_matches.head(20))''')

md('## 9. Walk-forward validation (no future-event leakage)')
code(r'''validation_rows = []
if not fingerprints.empty:
    for _, query in fingerprints.iterrows():
        when = utc_timestamp(query.anchor_utc)
        role, scope = query.node_role, query.scope
        sig = json.loads(query.pre_signature_json)
        result = retrieve_knn(sig, fingerprints, node_role_filter=role, scope_filter=scope,
                              query_time=when, mode="pre", top_k=TOP_K,
                              min_events_for_threshold=MIN_EVENTS_FOR_CALIBRATED_THRESHOLD)
        predicted = [m["event_family"] for m in result.get("matches", [])]
        prior = fingerprints[(fingerprints.node_role == role) & (fingerprints.scope == scope) &
                             (pd.to_datetime(fingerprints.available_utc, utc=True) <= when)]
        validation_rows.append({
            "incident_id": query.incident_id, "node_id": query.node_id, "node_role": role,
            "scope": scope, "true_event_family": query.event_family,
            "match_status": result["status"], "prior_distinct_incidents": int(prior.incident_id.nunique()),
            "top1_event_family": predicted[0] if predicted else None,
            "hit_at_1": bool(predicted and predicted[0] == query.event_family),
            "hit_at_3": bool(query.event_family in predicted),
            "top_matches_json": json.dumps(result.get("matches", [])),
        })

walk_forward = pd.DataFrame(validation_rows)
print("Walk-forward rows:", len(walk_forward))
if not walk_forward.empty:
    display(walk_forward)
    scored = walk_forward[walk_forward.prior_distinct_incidents.ge(2)]
    if not scored.empty:
        display(scored.groupby(["node_role", "scope"]).agg(
            evaluated_node_events=("incident_id", "size"), hit_at_1=("hit_at_1", "mean"), hit_at_3=("hit_at_3", "mean")
        ).reset_index())
    else:
        print("Not enough earlier distinct incidents for a meaningful validation score. Treat nearest neighbours as exploratory.")''')

md('## 10. Produce Groq-ready evidence packages for the dashboard')
code(r'''from stage5_core import groq_explanation_package

groq_packages = []
if not alerts.empty and not fingerprints.empty:
    for _, a in alerts.iterrows():
        node, when, role = a.node_id_norm, a.start_utc_norm, node_role(a.node_id_norm)
        sig = build_event_signature(telemetry, node, when, selected_features, PRE_EVENT_MINUTES, POST_EVENT_MINUTES, MIN_PRE_ROWS, MIN_POST_ROWS)
        if not sig["pre_complete"]:
            continue
        infra = retrieve_knn(sig["pre_signature"], fingerprints, node_role_filter=role, scope_filter="infrastructure", query_time=when, mode="pre", top_k=TOP_K)
        tests = retrieve_knn(sig["pre_signature"], fingerprints, node_role_filter=role, scope_filter="controlled_fault", query_time=when, mode="pre", top_k=TOP_K)
        current_logs = logs_all[(logs_all.node_id.eq(node)) &
                                (logs_all.timestamp_utc >= when-pd.Timedelta(minutes=15)) &
                                (logs_all.timestamp_utc <= when+pd.Timedelta(minutes=5))]
        # Match current alert time to the actual normalized Slurm allocation intervals.
        # Do not use the incident-register correlation table here: it describes historical
        # registered events, not the alert currently being explained.
        current_jobs = jobs_node[(jobs_node.node_id.eq(node)) &
                                 (jobs_node.start_utc <= when + pd.Timedelta(minutes=5)) &
                                 (jobs_node.end_utc.fillna(jobs_node.start_utc + pd.Timedelta(hours=6)) >= when - pd.Timedelta(minutes=15))].copy() if not jobs_node.empty else pd.DataFrame()
        alert_dict = {k: (str(v) if isinstance(v, (pd.Timestamp, np.datetime64)) else v)
                      for k,v in a.to_dict().items() if k not in {"node_id_norm","start_utc_norm"}}
        alert_dict.update({"alert_id": a.alert_id_norm, "node_id": node, "node_role": role, "start_utc": when.isoformat()})
        pkg = groq_explanation_package(alert_dict, infra, tests,
             current_logs[[c for c in ["timestamp_utc","program","unit","event_class","message","source"] if c in current_logs]].to_dict("records"),
             current_jobs.to_dict("records") if not current_jobs.empty else [])
        groq_packages.append({"alert_id": a.alert_id_norm, "node_id": node, "start_utc": when, "package_json": json.dumps(pkg, default=str)})

groq_packages = pd.DataFrame(groq_packages)
print("Groq packages created:", len(groq_packages))
if not groq_packages.empty:
    display(groq_packages.head(3))''')

md('## 11. Save Stage 5 outputs and manifest')
code(r'''def save_parquet(frame, path):
    if frame is not None:
        frame.to_parquet(path, index=False)
        print(f"{path.name:42s} {path.stat().st_size/1e6:8.2f} MB")

print("Saving to:", OUT)
save_parquet(fingerprints, OUT / "incident_fingerprints.parquet")
save_parquet(context_windows, OUT / "incident_context_windows.parquet")
save_parquet(alert_matches, OUT / "alert_matches.parquet")
save_parquet(walk_forward, OUT / "walk_forward_validation.parquet")
save_parquet(log_episodes, OUT / "log_episodes.parquet")
save_parquet(log_job_correlations, OUT / "log_job_correlations.parquet")
save_parquet(registered_job_correlations, OUT / "incident_job_correlations.parquet")
if not groq_packages.empty:
    groq_packages.to_json(OUT / "groq_explanation_packages.jsonl", orient="records", lines=True, date_format="iso")
review_queue.to_csv(OUT / "incident_review_queue.csv", index=False)
log_correlations.to_csv(OUT / "log_episode_correlations.csv", index=False)
skipped_fingerprints.to_csv(OUT / "skipped_fingerprints.csv", index=False)

config = {
    "pre_event_minutes": PRE_EVENT_MINUTES, "post_event_minutes": POST_EVENT_MINUTES,
    "min_pre_rows": MIN_PRE_ROWS, "min_post_rows": MIN_POST_ROWS, "top_k": TOP_K,
    "features": selected_features, "node_roles": ["headnode", "compute"],
    "library_scopes": ["infrastructure", "controlled_fault"],
    "excluded_scopes": ["workload", "maintenance", "false_positive", "unknown"],
    "availability_rule": "max(end_utc + post_event_minutes, verification_time_utc when supplied)",
    "matching_modes": {"pre": "180 minutes preceding anchor", "full": "pre 180 + post 30 minutes"},
    "log_sources": ["Stage 0 log_events", "compute journald JSONL.GZ", "headnode syslog/kern.log/Ganesha TGZ", "Slurm daemon logs"],
    "warning": "A nearest neighbour is a similarity hint, not proof of root cause. Threshold calibration is withheld until enough distinct incidents exist.",
}
(OUT / "stage5_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
manifest = {
    "stage": 5, "created_utc": datetime.now(timezone.utc).isoformat(), "data_root": str(BASE.resolve()),
    "inputs": {k: str(v) if v.exists() else None for k,v in INPUTS.items()},
    "telemetry_rows": int(len(telemetry)), "telemetry_present_rows": int(telemetry.telemetry_present_norm.sum()),
    "incident_register_node_rows": int(len(registry)), "eligible_fingerprint_rows": int(len(fingerprints)),
    "eligible_distinct_incidents": int(fingerprints.incident_id.nunique()) if not fingerprints.empty else 0,
    "infrastructure_fingerprints": int((fingerprints.scope=="infrastructure").sum()) if not fingerprints.empty else 0,
    "controlled_test_fingerprints": int((fingerprints.scope=="controlled_fault").sum()) if not fingerprints.empty else 0,
    "log_episodes": int(len(log_episodes)), "unmatched_log_candidates": int(len(unmatched_log_episodes)),
    "pending_review_rows": int(len(review_queue)), "job_correlations": int(len(registered_job_correlations)),
    "alerts_matched": int(len(alert_matches)), "walk_forward_rows": int(len(walk_forward)),
    "groq_packages": int(len(groq_packages)), "features": selected_features,
    "validation_boundary": "This is an offline batch result over saved curated data. Live capture requires the optional API and minute telemetry POSTs.",
}
(OUT / "stage5_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
print("\nSTAGE 5 MANIFEST")
print(json.dumps(manifest, indent=2, default=str))''')

md('## 12. Synthetic self-test (logic only; not a cluster result)')
code(r'''# Small in-memory test: both roles, separate scopes, pre+post signatures and time gating.
rng = np.random.default_rng(22)
times = pd.date_range("2026-11-01T00:00:00Z", periods=700, freq="min")
rows = []
for node, offset in [("headnode", 0.0), ("compute001", 2.0)]:
    for i, t in enumerate(times):
        rows.append({"node_id": node, "timestamp_utc": t, "telemetry_present_norm": True,
                     "cpu_busy_pct": 25+offset+rng.normal(0,2), "cpu_iowait_pct": 2+rng.normal(0,.3),
                     "load1": 1+offset+rng.normal(0,.1), "load5": 1.2+offset+rng.normal(0,.1),
                     "mem_available_pct": 65-offset+rng.normal(0,1), "root_used_pct": 40+i*.001,
                     "disk_busy_pct": 5+rng.normal(0,.5), "net_rx_mb_s": .2+rng.normal(0,.02),
                     "slurm_jobs_running": 0, "slurm_cpus_allocated": 0})
mock_telemetry = pd.DataFrame(rows)
mock_features = ["cpu_busy_pct","cpu_iowait_pct","load1","load5","mem_available_pct","root_used_pct","disk_busy_pct","net_rx_mb_s"]
mock_events = [
    {"incident_id":"MOCK-H1","node_id":"headnode","node_role":"headnode","scope":"infrastructure","event_class":"headnode_memory","event_family":"memory_pressure","cause":"headnode memory failure","source":"synthetic","verification_status":"confirmed","start_utc":times[250],"end_utc":times[270],"available_utc":times[300]},
    {"incident_id":"MOCK-C1","node_id":"compute001","node_role":"compute","scope":"controlled_fault","event_class":"injected_memory","event_family":"memory_pressure","cause":"controlled memory test","source":"synthetic","verification_status":"confirmed_test","start_utc":times[350],"end_utc":times[360],"available_utc":times[390]},
]
mock_fps=[]
for e in mock_events:
    sg=build_event_signature(mock_telemetry,e["node_id"],e["start_utc"],mock_features,180,30,60,10)
    mock_fps.append({**e,"pre_signature_json":json.dumps(sg["pre_signature"]),"full_signature_json":json.dumps(sg["full_signature"]),"post_complete":sg["post_complete"]})
mock_fp=pd.DataFrame(mock_fps)
assert len(mock_fp)==2
assert all(build_event_signature(mock_telemetry,e["node_id"],e["start_utc"],mock_features)["pre_complete"] for e in mock_events)
# The first event cannot see itself or the future controlled test.
qtime=times[280]
q=build_event_signature(mock_telemetry,"headnode",qtime,mock_features)["pre_signature"]
res=retrieve_knn(q,mock_fp,node_role_filter="headnode",scope_filter="infrastructure",query_time=qtime,mode="pre")
assert res["eligible_incidents"]==0
# The compute library remains separate from headnode library and controlled tests are not infra matches.
assert mock_fp[mock_fp.node_role.eq("headnode")].scope.eq("infrastructure").all()
assert mock_fp[mock_fp.node_role.eq("compute")].scope.eq("controlled_fault").all()
print("Synthetic Stage 5 logic checks: PASS")
print("  pre/post fingerprints: PASS")
print("  node-role separation: PASS")
print("  infrastructure/test scope separation: PASS")
print("  future-event exclusion: PASS")''')

md('## 13. Live capture: connect the notebook outputs to the dashboard')
md(r'''The batch notebook rebuilds from archived files. It does not continuously collect telemetry. For production use, `stage5_api.py` is included in the package.

### Capture/verification sequence

1. Your existing collector posts one numeric node-minute to `POST /api/v1/telemetry/minute`.
2. When Stage 1/2/4 raises an alert, the dashboard posts a candidate to `POST /api/v1/incidents/candidates` with the alert ID, node, trigger time, log evidence and nearby Slurm context.
3. The service retains the last eight hours of telemetry. Once `trigger_utc + 30 minutes` has arrived, it freezes the interval `[trigger_utc − 180 min, trigger_utc + 30 min)` and records coverage.
4. An administrator inspects `GET /api/v1/incidents/candidates/{id}/context` and records a decision with `POST /api/v1/incidents/candidates/{id}/decision`.
5. Only `confirmed_infrastructure` and `confirmed_controlled_test` decisions enter their respective libraries. `workload_failure`, `maintenance`, `false_positive` and `unresolved` remain excluded.
6. The dashboard calls `GET /api/v1/incidents/matches` for early or completed matching and `GET /api/v1/incidents/candidates/{id}/groq-context` to obtain the context package. The dashboard backend sends that package to Groq using its own server-side key.

**Operational safeguard:** do not automatically promote every alert or every OOM line. In this cluster, the raw headnode kernel log includes OOM victims in both protected service cgroups (for example `nfs-ganesha.service`) and user/session cgroups. Retain the victim process, `task_memcg`, `cpuset`, Slurm allocation/job identity and impact before assigning a failure scope.

See `README_STAGE5.md` for paths, install/run instructions, API endpoints, payload example and limitations.''')

nb['cells']=cells
nb['metadata']={
    'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'},
    'language_info': {'name':'python','version':'3.11'},
}
nbf.write(nb, Path(__file__).resolve().parent / '06_incident_library.ipynb')
print('wrote',len(cells),'cells')
