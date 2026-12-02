# Stage 5 — Verified HPC Incident Library

## What Stage 5 adds

Stage 5 extends the existing Stage 0–4 detector and alert pipeline. It does not replace the Isolation Forest models, rule engine, projections or Groq explanation workflow. Its job is to preserve incident context, use Slurm and operating-system logs to support classification, retrieve comparable historical incidents, and keep a reviewed incident library that can grow over time.

The implementation has two parts:

- **Batch notebook:** rebuilds historical fingerprints and evaluation outputs from your Stage 0–4 Parquet artefacts.
- **Live API:** receives one-minute telemetry and alert evidence from your existing dashboard/collector, captures the event window, records operator decisions and serves KNN matches plus a Groq-ready context package.

## Package files

- `06_incident_library.ipynb` — batch incident library and historical matching.
- `stage5_core.py` — common log parsing, Slurm correlation, event classification, fingerprints and KNN.
- `stage5_api.py` — optional FastAPI service for live capture and retrieval.
- `stage5_seed_library.py` — imports verified historical fingerprints from the batch output into the live SQLite library.
- `build_notebook.py` — reproducible notebook generator.
- `test_stage5.py` — synthetic unit/integration tests.
- `dashboard_groq_contract.json` — dashboard request examples and Groq context contract.
- `requirements_stage5.txt` — Python dependencies.
- `stage5_api.env.example` — environment variable template; no API keys are included.

## How it fits your current data layout

Set `HPC_DATA_BASE` to the `data` directory that contains both `raw/` and `curated/`:

```text
<data-root>/
├── raw/
│   ├── telemetry/oct/raw_hpc_full.parquet
│   ├── telemetry/nov/raw_hpc_YYYYMMDD.parquet
│   ├── logs/compute00*_journal.jsonl.gz
│   ├── extra/extra_export/headnode_varlog.tgz
│   ├── slurm/
│   └── job_outputs/
└── curated/
    ├── node_minute.parquet
    ├── incidents.parquet
    ├── jobs.parquet
    ├── log_events.parquet
    ├── job_outcomes.parquet          (optional)
    ├── stage1/scores_minute.parquet
    ├── stage2/combined_alerts.parquet
    ├── stage4/combined_alerts_with_projections.parquet
    └── stage5/                       (created by Stage 5)
```

The raw ZIP you supplied contains the `raw/` materials and Stage 0–4 notebooks, not the generated `curated/` Parquet files. Extract its `raw/` directory into your existing data root, then run Stage 0, Stage 1, Stage 2 and Stage 4 to regenerate the required artefacts. Stage 3 is not a prerequisite for Stage 5.

**Extract the contents of the Stage 5 ZIP directly into `<data-root>/raw/`**, alongside your raw project files. The notebook searches both `<data-root>/raw/` and `<data-root>/raw/stage5_complete/` for `stage5_core.py`, so either a flattened extraction or the original nested `stage5_complete/` folder works. Keep `06_incident_library.ipynb` and `stage5_core.py` together in the extracted package. You can also set `STAGE5_CODE_DIR` to the folder containing `stage5_core.py` if you store the package elsewhere.

## Six implementation requirements

1. **Capture context:** preserve 180 minutes before and 30 minutes after the event anchor.
2. **Correlate evidence:** reuse Stage 0's parsed compute journald and headnode syslog events; supplement them with headnode kernel/Ganesha logs, Slurm daemon events, and overlapping Slurm job intervals. An optional raw compute-journal enrichment pass can recover cgroup/PID fields for critical events.
3. **Keep event scope separate:** infrastructure, controlled fault/test, workload, maintenance and unknown/pending are distinct. A detector alert, OOM line or job overlap is not itself proof of root cause.
4. **Build role-specific fingerprints:** headnode and compute cases are matched separately. Fingerprints summarise the lead-up and post-event behaviour.
5. **Admit only verified cases:** unreviewed log-derived candidates remain pending. Operator decisions are audited; a later correction removes an event from the retrieval library.
6. **Expose results:** dashboard endpoints return historical matches and a Groq-ready JSON package. Stage 5 itself does not make Groq calls or store `GROQ_API_KEY`.

### Why pre and post matching are separate

- **Early / `pre`:** compares the 180-minute lead-up. This can be queried when an alert fires.
- **Completed / `full`:** compares the lead-up and the first 30 minutes after the anchor. It is only available if all expected post-event minute slots are present.

For capture quality, the default admission requirement is at least 60 valid pre-event minutes. At least 10 post-event rows mark the post-window as usable for review, but a full fingerprint requires all 30 expected post rows. If a node stops reporting, Stage 5 closes the window after the wall-clock +30-minute boundary and marks the post window incomplete; it does not invent missing telemetry.

## Batch notebook workflow

1. Install dependencies:

   ```powershell
   pip install -r requirements_stage5.txt
   ```

2. Set the data root in the same PowerShell session used to launch Jupyter:

   ```powershell
   $env:HPC_DATA_BASE = "C:\Users\Admin\Documents\chpc\capstone project\data"
   jupyter notebook
   ```

3. Run Stage 0, Stage 1, Stage 2 and Stage 4 first.
4. Open `06_incident_library.ipynb` from `<data-root>/raw/` (or `<data-root>/raw/stage5_complete/` if you kept the ZIP subfolder) and select **Run All**.
5. Review the outputs under `<data-root>/curated/stage5/`, particularly:
   - `incident_review_queue.csv` — log candidates awaiting review.
   - `incident_register.csv` — persisted node-level incident classifications.
   - `incident_fingerprints.parquet` — pre and full fingerprints.
   - `alert_matches.parquet` — Stage 2/4 alert retrieval results.
   - `groq_context_packages.jsonl` — explanation context packages.
   - `walk_forward_evaluation.csv` — time-aware offline evaluation.
6. For a log-derived candidate, inspect the original log records, cgroup/process identity, Slurm job evidence and cluster impact before editing its row in `incident_register.csv`:
   - verified infrastructure: `verification_status=confirmed`, `scope=infrastructure`;
   - verified controlled stress/fault test: `verification_status=confirmed_test`, `scope=controlled_fault`;
   - workload failure: `verification_status=excluded`, `scope=workload`;
   - maintenance: `verification_status=excluded`, `scope=maintenance`;
   - false positive: `verification_status=excluded`, `scope=false_positive`.
7. For manually reviewed candidates, enter `verification_time_utc`. Re-run Stage 5 to rebuild the eligible library and alert matches.

The batch notebook uses the efficient default log-loading path: it reuses Stage 0 `log_events.parquet`, then adds raw headnode kernel/Ganesha and Slurm daemon detail. It does not re-read all three raw compute journals by default because Stage 0 already parsed them. The optional `include_compute_enrichment=True` argument is available in `stage5_core.load_all_log_sources(...)` when raw `_SYSTEMD_CGROUP`, PID and process enrichment is specifically required.

Stage 0's curated incident records are mapped according to their existing labels: `kind=real` becomes a confirmed infrastructure record; `kind=injected` becomes a confirmed controlled-test record; `maintenance` and `workload` are retained but excluded from infrastructure matching. The Stage 5 operator register overrides are preserved across reruns.

## Import historical cases into the live SQLite library

After the notebook has generated `incident_fingerprints.parquet`, seed the live library:

```powershell
cd "$env:HPC_DATA_BASE\raw"
python stage5_seed_library.py
```

If you kept the nested package folder, use `cd "$env:HPC_DATA_BASE\raw\stage5_complete"` instead. The utility imports only node-role-specific historical fingerprints whose scope and verification status qualify for infrastructure or controlled-test retrieval. It is safe to rerun: it refreshes the same stable historical IDs rather than duplicating them. It does not import workload, maintenance, pending or unverified cases.

Default SQLite location:

```text
<data-root>/curated/stage5/live_capture.sqlite
```

You can override it with `STAGE5_DB_PATH`.

## Live dashboard/API workflow

The API is an adapter for your existing collector. It **does not scrape Prometheus or parse the cluster's journals by itself**. Your trusted dashboard/backend collector should:

1. POST one numeric node-minute per node to `/api/v1/telemetry/minute` continuously.
2. When the model/rules raise an alert, POST a candidate to `/api/v1/incidents/candidates`, including structured systemd/kernel log evidence and current Slurm job intervals.
3. Stage 5 correlates the submitted log evidence with the supplied Slurm job intervals. Job overlap is contextual evidence only; it does not automatically make an event a workload failure.
4. Call `/api/v1/captures/finalize` periodically. Candidate capture closes after `trigger_utc + 30 minutes`, including when telemetry stops arriving.
5. An operator reviews the candidate and submits a decision. Only `confirmed_infrastructure` and `confirmed_controlled_test` enter their separate matching libraries.
6. Query `/api/v1/incidents/matches` when an alert fires and again after the +30-minute window, where appropriate.
7. Fetch `/api/v1/incidents/candidates/{candidate_id}/groq-context` from the trusted backend and pass that JSON package to Groq using the backend's own `GROQ_API_KEY`.

### API setup (local development)

```powershell
pip install -r requirements_stage5.txt
$env:HPC_DATA_BASE = "C:\Users\Admin\Documents\chpc\capstone project\data"
$env:STAGE5_API_TOKEN = "choose-a-long-random-token"
cd "$env:HPC_DATA_BASE\raw"
python stage5_seed_library.py
uvicorn stage5_api:app --host 127.0.0.1 --port 8765
```

Call `/api/v1/captures/finalize` from a scheduled dashboard/backend task (for example, once per minute) so candidates still close if the node has stopped sending telemetry. If the package is nested, first change into `$env:HPC_DATA_BASE\raw\stage5_complete` instead of `$env:HPC_DATA_BASE\raw`. Keep the service on localhost during initial testing. For network access, use a trusted backend/reverse proxy, TLS, firewall rules and token authentication. Do not put the API token or Groq key in browser JavaScript.

### API endpoints

- `GET /health` — service and database health (does not require the bearer token).
- `POST /api/v1/telemetry/minute` — one node-minute of numeric telemetry.
- `POST /api/v1/incidents/candidates` — alert candidate plus log and Slurm evidence; calculates the job correlation.
- `POST /api/v1/captures/finalize` — close elapsed candidate windows.
- `GET /api/v1/incidents/review-queue` — captured/pending candidates and evidence counts for the operator dashboard.
- `GET /api/v1/incidents/candidates/{candidate_id}/context` — captured telemetry window and completeness flags.
- `POST /api/v1/incidents/candidates/{candidate_id}/decision` — record verification, cause, reviewer and notes.
- `GET /api/v1/incidents/candidates/{candidate_id}/review-history` — decision audit history.
- `GET /api/v1/incidents/matches?node_id=...&alert_time=...&mode=pre|full` — up to three headnode/compute and infrastructure/test matches.
- `GET /api/v1/incidents/candidates/{candidate_id}/groq-context` — evidence package for the dashboard backend to send to Groq.
- `GET /api/v1/library/summary` — counts by node role, scope and event family.

Request examples and the Groq context structure are in `dashboard_groq_contract.json`.

## Matching semantics and limits

- Headnode and compute nodes have separate libraries. Infrastructure failures and controlled tests are also matched separately.
- Historical records become queryable only at `available_utc`, which is no earlier than the end of their 30-minute post-event window and their verification time.
- Matching is causal/time-aware: a case that was not yet available at the alert time cannot be returned for that alert.
- Multi-node events create node-level fingerprints, while the retrieval result avoids treating duplicate node records as multiple independent incidents.
- `no_close_match` is reported only after enough eligible incidents exist to calibrate a leave-one-incident-out threshold. With a small library, nearest neighbours are explicitly provisional.
- A nearest neighbour is supporting evidence, not proof of cause. New event types may not resemble anything in the library.
- Job overlap is not sufficient to call an event a workload failure. Exact job/cgroup evidence or an identified controlled-test interval is stronger, but operator verification is still required.

## Tests and validation boundary

Run the synthetic tests:

```powershell
python -m unittest -v test_stage5.py
```

The suite covers parsing/classification, Slurm nodelist and job correlation, partial/full fingerprints, time/role/scope-aware KNN, batch seeding, live API capture, review/admission and reclassification. The notebook is also validated as a 29-cell Jupyter notebook with all code cells syntax-compiled.

The actual ZIP contained raw inputs and saved notebook outputs, but not the generated Stage 0–4 Parquet datasets. This environment did not have a Parquet engine installed, so I have **not** claimed a full Stage 5 run on your complete Parquet data. After you regenerate the curated files on Windows, run the notebook and inspect the actual review queue, fingerprint count, walk-forward evaluation and API responses. Synthetic tests passing is not evidence that your real-world retrieval quality has been validated.
