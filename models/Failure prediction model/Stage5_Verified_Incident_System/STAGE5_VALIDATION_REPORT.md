# Stage 5 implementation and validation report

Date: 29 November 2026

## Delivered

This package contains a batch notebook and a live API adapter implementing the requested Stage 5 design:

1. A 180-minute pre-event and 30-minute post-event telemetry capture policy.
2. Correlation of Stage 0 journal/syslog events, raw headnode kernel and Ganesha logs, Slurm daemon logs, and Slurm allocation intervals.
3. Separate infrastructure, controlled-fault/test, workload, maintenance, false-positive and unresolved classifications.
4. Separate headnode and compute fingerprints, with independent early (`pre`) and completed (`full`) matching modes.
5. Manual verification before admission, review audit history, and removal from retrieval after a later reclassification.
6. Dashboard endpoints for the operator review queue, historical matches and a Groq-ready JSON context package. The API does not call Groq or store a Groq key.

## Validation actually performed here

### Code and notebook checks

- `python -m py_compile` passed for `stage5_core.py`, `stage5_api.py`, `stage5_seed_library.py`, `stage5_log_worker.py`, `build_notebook.py` and `test_stage5.py`.
- The notebook passes `nbformat.validate` and all 13 code cells compile; it contains 29 cells total.
- `python -m unittest -v test_stage5.py`: 9 tests passed.
- The tests cover partial and full fingerprints, log classification, service-vs-user OOM separation, Slurm node-list expansion, job overlap interpretation, time/role/scope-aware KNN, batch seeding, live capture finalisation, operator review-queue visibility, admission and reclassification, and Groq-context job correlation.

### Real raw-log files from the supplied ZIP

The standalone raw parsers were exercised against the archive contents:

- Headnode kernel and Ganesha archive: 811 selected records (654 `headnode_varlog` records and 157 Ganesha records).
- Slurm daemon logs: 25,264 selected records.
- Integrated Stage 5 log loader: 26,076 combined rows when supplied those two raw sources plus a representative Stage 0 log row. The 26,076 is a log-record count, not an incident count.
- The high-signal episode builder grouped this test set into 56 log episodes. Because the actual curated `log_events.parquet` was not present in the ZIP, that run used one representative Stage 0 row; the 56 episodes are not a full Stage 0–5 incident result.

The archive's 23 November headnode kernel logs contain several concurrent OOM-victim records, including a protected `nfs-ganesha.service`/`ganesha.nfsd` victim and separate user/application victims such as `uvicorn` and `python`. The grouping preserves these as separate evidence buckets so they cannot be casually collapsed into one workload or infrastructure label. The parser also finds storage I/O and Ganesha service events.

### Why the default log path was adjusted

Stage 0 already reads the three compute journald exports and headnode syslog into `curated/log_events.parquet`. Re-reading all raw compute journals by default was redundant and caused an integrated chained-reader stall in this environment, even though each parser worked alone. The default Stage 5 loader therefore reuses Stage 0 logs and supplements them with the missing raw headnode kernel/Ganesha and Slurm daemon evidence. An optional `include_compute_enrichment=True` argument remains available when raw compute `_SYSTEMD_CGROUP`, PID and process detail is specifically required.

## Not yet validated against your complete dataset

The supplied ZIP includes the raw inputs and notebook files, but not the generated `data/curated/*.parquet` outputs. The current execution environment also did not have a Parquet engine available to rebuild the previous stages from the raw telemetry Parquet files. Therefore:

- I have **not** run the Stage 5 notebook end-to-end against your real `node_minute.parquet`, `incidents.parquet`, `jobs.parquet`, `log_events.parquet` and Stage 1/2/4 outputs.
- I have **not** measured real KNN retrieval quality, the actual pending review queue, or the real number of eligible historical fingerprints.
- The live API has been tested with synthetic telemetry and evidence, not deployed against your existing dashboard or cluster collector.
- The dashboard must still send each node's numeric telemetry minute, structured log evidence and active Slurm job intervals to the API. This package defines the interface; it does not silently modify your dashboard or cluster services.

After extracting the project and rerunning Stages 0, 1, 2 and 4 on your Windows environment, execute `06_incident_library.ipynb`, review the generated `incident_review_queue.csv`, inspect the walk-forward evaluation, and only then seed the verified cases into SQLite with `stage5_seed_library.py`.

## Security

No Groq or xAI key is included in this Stage 5 package. Keep `GROQ_API_KEY` and `STAGE5_API_TOKEN` on the trusted backend, not in notebooks, exported HTML or browser JavaScript. The earlier archive contains an older Grok/xAI notebook previously identified as containing a key-shaped credential; ensure that credential was revoked before sharing the archive.


## Import-path packaging correction

The notebook bootstrap now searches the configured code directory, `<data-root>/raw/`, `<data-root>/raw/stage5_complete/`, the Jupyter working directory and nearby project directories for `stage5_core.py`. The ZIP is also provided in a flattened layout so extracting it directly into `<data-root>/raw/` places the helper beside the notebook. This specifically fixes `ModuleNotFoundError: No module named 'stage5_core'` caused by the earlier ZIP's nested folder not being added to `sys.path`.
