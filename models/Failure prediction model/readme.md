# HPC Failure Prediction and Early-Warning System

A machine-learning-based failure-prediction and early-warning system for a four-node HPC cluster.

The system learns what normal cluster behaviour looks like, identifies unusual node behaviour, explains potential problems, estimates how much time remains before resources are exhausted, and maintains a library of confirmed historical incidents.

The project is organised into sequential notebooks. Each stage uses the outputs of previous stages and writes its results into its own directory under `curated/`.

**Project pipeline:** Stages 0–6 build the historical dataset, detection system and incident knowledge base. Stage 7 introduces failure forecasting, while Stage 8 provides live monitoring.

---

# 1. Cluster Architecture

The system was developed and evaluated using a four-node HPC cluster.

| Node | CPUs | Memory | Role |
|---|---:|---:|---|
| `headnode` | 4 | 7.8 GB | SLURM controller, Prometheus and shared storage |
| `compute001` | 8 | 15 GB | Compute workloads |
| `compute002` | 8 | 15 GB | Compute workloads |
| `compute003` | 8 | 15 GB | Compute workloads |

**Cluster software:**

- Ubuntu-based Linux environment
- SLURM 21.08
- NFS-Ganesha
- Prometheus
- Node Exporter installed on every node

The head node manages the cluster and provides shared storage through NFS-Ganesha. The compute nodes execute HPC workloads.

---

# 2. Data Collection and Coverage

The project uses historical telemetry, SLURM job information and system logs to understand normal operation and investigate infrastructure failures.

## 2.1 Available Data

| Period (UTC) | Collected information |
|---|---|
| 18–31 October | Telemetry collected every 15 seconds, SLURM jobs and compute-node logs |
| 6 November 18:00 – 28 November | Telemetry, SLURM jobs, compute-node journals and headnode system logs |
| 1–6 November | No data available because collection was not running |

All timestamps are stored in UTC.

The cluster's local timezone is Africa/Johannesburg (UTC+2).

## 2.2 Data Sources

The system uses several types of operational data:

- **Prometheus telemetry:** CPU, memory, disk, network and system performance metrics.
- **SLURM records:** job allocations, job execution periods and job outcomes.
- **System journals:** kernel messages, memory events, filesystem problems and service failures.
- **Headnode logs:** system events and NFS-Ganesha-related failures.
- **Job output files:** additional evidence from application execution.
- **Controlled fault tests:** injected workloads and fault scenarios used to evaluate detection.

## 2.3 Data Directory Structure

The project expects a data directory configured through the `HPC_DATA_BASE` environment variable.

```text
data/
│
├── raw/
│   │
│   ├── telemetry/
│   │   ├── oct/
│   │   │   └── raw_hpc_full.parquet
│   │   │
│   │   └── nov/
│   │       └── raw_hpc_YYYYMMDD.parquet
│   │
│   ├── slurm/
│   │   └── slurm_export/
│   │       └── slurm_jobs_*.psv
│   │
│   ├── extra/
│   │   └── extra_export/
│   │       ├── slurmctld/slurmd logs
│   │       ├── headnode_varlog.tgz
│   │       └── job_output_files.psv
│   │
│   ├── logs/
│   │   └── <node>_journal.jsonl.gz
│   │
│   └── job_outputs/
│       └── job_stdio_summary.jsonl
│
└── curated/
    │
    ├── node_minute.parquet
    ├── jobs.parquet
    ├── log_events.parquet
    ├── incidents.parquet
    │
    ├── stage1/
    ├── stage2/
    ├── stage3/
    ├── stage4/
    ├── stage5/
    ├── stage6/
    ├── stage7/
    └── stage8/
```

The `raw/` directory contains the original collected data. The `curated/` directory is created and populated by the notebooks and later monitoring components.

---

# 3. Environment Setup

The notebooks use Python and several data science and machine-learning libraries.

Install the main dependencies:

```powershell
pip install pandas pyarrow duckdb numpy scikit-learn joblib matplotlib nbformat nbclient
```

Configure the data directory:

```powershell
$env:HPC_DATA_BASE = "C:\Users\Admin\Documents\chpc\capstone project\data"
```

Launch JupyterLab:

```powershell
jupyter lab
```

Stage 5 also has a separate dependency file:

```powershell
pip install -r requirements_stage5.txt
```

Stage 3 requires a Groq API key for its optional explanation functionality. See the Stage 3 section.

---

# 4. Notebook Execution Order

Run the notebooks in the following order.

| Order | Notebook | Stage | Required inputs |
|---:|---|---|---|
| 1 | `01_build_dataset.ipynb` | Stage 0: Dataset construction | Raw data |
| 2 | `02_detector.ipynb` | Stage 1: Isolation Forest detector | Stage 0 |
| 3 | `03_rules.ipynb` | Stage 2: Rule-based detection | Stages 0–1 |
| 4 | `04_explain_groq.ipynb` | Stage 3: Alert explanations | Stages 0–2 |
| 5 | `05_projections.ipynb` | Stage 4: Resource projections | Stages 0–2 |
| 6 | `06_incident_library.ipynb` | Stage 5: Verified incident library | Stages 0, 1, 2 and 4 |
| 7 | `Stage6_Incident_Similarity_Advisory_and_Verified_Incident_Persistence.ipynb` | Stage 6: Similarity advisory and incident database | Stage 5 |

**Execution guidelines:**

1. Run the notebooks in the specified order.
2. Use a fresh Jupyter kernel for each notebook.
3. Re-run from the earliest stage whose input data or configuration has changed.
4. Do not assume that changing a previous stage automatically updates later-stage outputs.
5. Preserve the generated `curated/` outputs for reproducibility.

---

# 5. Stage 0 — Dataset Construction

**Notebook:** `01_build_dataset.ipynb`

## Purpose

Stage 0 transforms the raw cluster exports into structured datasets that can be used by the detection, forecasting and incident-analysis stages.

The primary telemetry dataset contains one row per node per minute.

## What It Does

### 5.1 Telemetry Processing

The original telemetry is collected every 15 seconds.

Stage 0 converts these readings into per-minute measurements, including:

- CPU utilisation.
- CPU time waiting for disk operations.
- CPU steal time.
- System load.
- Process counts.
- Memory utilisation.
- Swap activity.
- Disk reads and writes.
- Root filesystem utilisation.
- Network activity.
- System response time.
- Shared-drive mount visibility.

Counter metrics are converted into per-second rates.

When a counter moves backwards, indicating a possible restart, the corresponding rate is left blank rather than producing a negative value.

### 5.2 Workload Classification

The system identifies what each node was doing during every minute.

Possible activity classifications include:

- Idle.
- Running a SLURM job.
- Running a process outside SLURM.
- Running a stress test.
- Unknown activity.

Processes outside SLURM are matched against SSH login information where possible.

### 5.3 Log Processing

Stage 0 reads compute-node journals and headnode system logs.

The system identifies operational events such as:

- Out-of-memory kills.
- NFS server not responding.
- NFS-Ganesha failures.
- Hung tasks.
- Disk-full events.
- SLURM errors.
- Node boots.
- System crashes.

### 5.4 Incident Construction

The incident dataset distinguishes between:

- Real infrastructure incidents.
- Maintenance events.
- Workload-related problems, including job out-of-memory events.
- Controlled fault-injection tests.

### 5.5 Minute-Level Labels

Each minute receives relevant labels, including:

- Incident periods.
- The three hours preceding an incident.
- Controlled test periods, using a ±10-minute window.
- Known operational issues.
- Whether the observation is clean enough to use for normal-behaviour training.

A known issue affecting `compute001` from 23 November at 10:54 is also identified.

## Outputs

The main outputs are written to `curated/`.

| Output | Description |
|---|---|
| `node_minute.parquet` | Per-node, per-minute telemetry dataset |
| `jobs.parquet` | SLURM and workload information |
| `log_events.parquet` | Structured system log events |
| `incidents.parquet` | Incident records |
| `coverage_by_day.parquet` | Daily data coverage |
| `job_outcomes.parquet` | Job outcome information |

The resulting `node_minute.parquet` dataset contains **208,800 rows**.

## Main Finding

Most of the observed shared-drive outages were associated with the headnode running out of memory.

Important incidents occurred on:

- 27 October.
- 21 November.
- 23 November.

These events affected or killed the NFS-Ganesha service, disrupting shared storage access.

---

# 6. Stage 1 — Isolation Forest Anomaly Detection

**Notebook:** `02_detector.ipynb`

## Purpose

Stage 1 learns what normal cluster behaviour looks like and identifies observations that differ significantly from normal operating conditions.

It uses Isolation Forest models to detect unusual telemetry patterns.

## 6.1 Model Architecture

The system uses four separate Isolation Forest models.

| Node group | Model | Purpose |
|---|---|---|
| Headnode | Idle model | Learns normal idle behaviour |
| Headnode | Busy model | Learns normal busy behaviour |
| Compute nodes | Idle model | Learns normal idle behaviour |
| Compute nodes | Busy model | Learns normal busy behaviour |

Each model uses 500 trees.

The system separates headnode and compute-node behaviour because their responsibilities and expected telemetry patterns are different.

Busy activity includes:

- A running SLURM job.
- A process running outside SLURM.
- The 15 minutes following one of these activities.

## 6.2 Training Strategy

The models are trained using clean observations from selected training days:

- 18–25 October.
- 28–30 October.
- 7–9 November.
- 12–14 November.

Separate days are used to establish alert thresholds:

- 26 October.
- 31 October.
- 15 November.
- 25 November.

The thresholds are selected to keep alerts at approximately two or fewer per node per day on the calibration days.

## 6.3 Alert Generation

A node is flagged when its anomaly score crosses the threshold associated with its current activity.

Alert episodes are constructed using the following logic:

- At least three flagged minutes are required.
- Episodes separated by gaps of up to two minutes are merged.

## 6.4 Health Index

The detector also produces a health index ranging from 0 to 100.

| Health index | Interpretation |
|---:|---|
| 100 | Typical behaviour |
| 70 | 95th percentile of normal observations |
| 40 | 99th percentile of normal observations |
| 0 | Alert threshold |

The health index provides a more interpretable representation of the detector's output.

## 6.5 Evaluation

Each incident is evaluated on the node where it occurred.

An incident is considered caught early when the detector identifies unusual behaviour more than 15 minutes before the first corresponding log evidence.

Alerts that were already active before the evaluation window are not credited as early detections.

The evaluation also estimates how many alerts could occur by chance.

## Outputs

Written to `curated/stage1/`:

```text
stage1/
│
├── scores_minute.parquet
├── episodes.parquet
├── detector_config.json
│
├── iforest_headnode_idle.joblib
├── iforest_headnode_busy.joblib
├── iforest_compute_idle.joblib
├── iforest_compute_busy.joblib
│
├── scorecards
└── timelines.png
```

## Results

| Evaluation | Result |
|---|---|
| INC-01 | Caught at onset |
| INC-06 | Caught at onset |
| INC-04 | Detected 37 minutes late |
| INC-02 | Missed |
| INC-05 | Missed |
| INC-08 | Missed |
| INC-09 | Missed |
| Controlled tests caught | 20 of 52 |
| False alarms | 3.35 per node per day on unseen healthy days |

## Limitation

Isolation Forest has limitations when dealing with operational failures.

For example:

- It cannot score a value beyond its training range higher than the most extreme value it has already observed.
- A metric that stops changing can be difficult for the model to recognise as abnormal.

Stage 2 introduces explicit rules to cover some of these limitations.

---

# 7. Stage 2 — Rule-Based Detection

**Notebook:** `03_rules.ipynb`

## Purpose

Stage 2 adds explainable operational rules to detect conditions that the anomaly detector may overlook.

The rules use specific system thresholds and persistence conditions.

## 7.1 Detection Rules

| Rule | Trigger condition | Duration | Severity |
|---|---|---:|---|
| `stuck_waiting` | Load is at least 2 above what busy CPUs explain, while CPU utilisation is below 20% | 10 min | Critical |
| `shared_drive_missing` | A shared-drive mount stops reporting on a compute node | 3 min | Critical |
| `not_reporting` | A node stops reporting while other nodes continue reporting | 3 min | Critical |
| `memory_low` | Available memory falls below 10% | 3 min | Critical |
| `memory_thrashing` | Heavy disk reads, CPU waiting and memory below 20% on a compute node | 2 min | Critical |
| `slow_to_answer` | System readings take at least 5 seconds | 2 min | Warning |
| `memory_falling_fast` | Memory drops by at least 20 percentage points within an hour and falls below 40% | 5 min | Warning |
| `disk_filling_fast` | Root disk utilisation increases by at least 5 percentage points within an hour | 5 min | Warning |
| `disk_nearly_full` | Root disk utilisation reaches at least 90% | 5 min | Warning |
| `cpu_busy_no_job` | CPU utilisation reaches at least 50% without a job on a compute node | 5 min | Information |

## 7.2 Alert Combination

Model alerts and rule alerts occurring within five minutes of each other are merged into one combined alert.

This avoids presenting two separate alerts when the anomaly detector and an operational rule identify the same event.

## Outputs

Written to `curated/stage2/`:

```text
stage2/
│
├── rule_alerts.parquet
├── combined_alerts.parquet
├── scorecard_by_source.csv
├── false_alarms_by_source.csv
├── rules_config.json
└── rule_timelines.png
```

The combined alert dataset contains **293 alerts**.

## Results

Combining Isolation Forest and rule-based detection improved incident coverage.

| Incident | Result |
|---|---|
| INC-01 | Caught at onset |
| INC-02 | Caught at onset |
| INC-04 | Caught at onset |
| INC-05 | Caught 95 minutes early |
| INC-06 | Caught at onset |
| INC-08 | Missed |
| INC-09 | Caught at onset |

The early warning for INC-05 was generated by the disk-filling rule.

Rules alone produced approximately **1.76 false alarms per node per day** on unseen days.

---

# 8. Stage 3 — Alert Explanations Using Groq

**Notebook:** `04_explain_groq.ipynb`

## Purpose

Stage 3 converts technical alerts into understandable explanations.

The objective is to explain:

- What appears to be wrong.
- Which measurements support the alert.
- Why the system believes the condition is abnormal.
- What an administrator should investigate.

Groq is used to generate explanations from evidence already collected by the detection pipeline.

**Important:** Groq explains the evidence. It does not make the original detection decision.

## 8.1 Explanation Process

The notebook performs the following operations:

1. Ranks unusual telemetry measurements from the first 30 minutes of an alert.
2. Measures how far each metric is outside its normal range.
3. Generates an initial explanation using the rule that raised the alert first.
4. Increases confidence when relevant log events support the same explanation.
5. Sends the evidence to Groq for a natural-language explanation.

The primary model is:

```text
openai/gpt-oss-120b
```

Fallback models are also configured.

## 8.2 API Key Configuration

Set the Groq API key as an environment variable.

In PowerShell:

```powershell
setx GROQ_API_KEY "gsk_..."
```

Open a new PowerShell window after setting the variable.

Alternatively, use the notebook's hidden prompt.

Never place the API key directly inside the notebook or commit it to a repository.

## Outputs

Written to `curated/stage3/`:

```text
stage3/
│
├── explanations.parquet
├── explanation_check.csv
├── example_alert_cards.md
└── groq_system_prompt.txt
```

## Results

The first alert identified the correct cause for **6 of 7 evaluated incidents**.

| Explanation method | Correct explanations |
|---|---:|
| Groq | 9/15 |
| Plain explanation | 7/15 |

Groq correctly explained compute-node out-of-memory cases where the plain explanation described the problem as slow performance.

---

# 9. Stage 4 — Resource Projections

**Notebook:** `05_projections.ipynb`

## Purpose

Stage 4 estimates how much time remains before a resource reaches a critical limit.

For example:

> At the current rate of disk consumption, how long will it take before the filesystem becomes full?

This stage provides time-to-exhaustion estimates alongside existing alerts.

## 9.1 Projection Method

The system fits straight lines through recent telemetry measurements.

| Resource | Historical window |
|---|---:|
| Root disk utilisation | 60 minutes |
| Memory utilisation | 15 minutes |
| Health index | 30 minutes |

A projection is accepted only when the readings follow the fitted trend sufficiently well.

The minimum steadiness value is:

```text
0.8
```

## 9.2 Projection Alert Conditions

The following conditions are evaluated:

| Condition | Severity |
|---|---|
| Disk projected to become full within 6 hours | Warning |
| Disk projected to become full within 1 hour | Critical |
| Memory projected to fall to 5% within 30 minutes | Critical |
| Disk projected to become full within 3 days based on its daily growth rate | Long-term watch |

A health-index projection is displayed but is not used to generate alerts because it is too noisy.

The system also adds time-left estimates to existing alerts and produces a current resource outlook for each node.

## Outputs

Written to `curated/stage4/`:

```text
stage4/
│
├── projection_alerts.parquet
├── combined_alerts_with_projections.parquet
├── scorecard_projections.csv
├── false_alarms_projections.csv
├── outlook_end_of_data.csv
├── projections_config.json
└── charts
```

## Results

- No incident was detected earlier by projections than by the combined model and rule system.
- The disk projection warned 72 minutes before INC-05, while the disk-filling rule had already warned 95 minutes before the incident.
- 141 of 295 alerts included a time-left estimate.
- Memory failures could not be reliably projected because memory sometimes dropped from normal to near zero within 2–4 minutes.
- Compute-node root disk utilisation increased from approximately 5% to between 60% and 73% from 21–27 November.

The main contribution of Stage 4 is therefore the estimation of remaining resource time, rather than improved incident detection.

---

# 10. Stage 5 — Verified Incident Library

**Notebook:** `06_incident_library.ipynb` and the Stage 5 package

## Purpose

Stage 5 creates a verified historical incident library.

It captures the operational context surrounding incidents and allows new alerts to be compared with previously confirmed problems.

The objective is to build an incident knowledge base that grows only when operational events have been reviewed and verified.

## 10.1 Historical Context Capture

For each event, the system captures:

| Window | Duration |
|---|---:|
| Before the incident | 180 minutes |
| After the incident | 30 minutes |

This allows the system to investigate the conditions leading up to an incident as well as the operational state after it occurred.

## 10.2 Evidence Correlation

Stage 5 correlates several types of evidence:

- Compute-node journals.
- Headnode system logs.
- Kernel events.
- NFS-Ganesha logs.
- SLURM daemon events.
- Jobs running during the incident.

A detector alert, out-of-memory log entry or job overlap does not independently prove the cause of an infrastructure failure.

Evidence must be reviewed in context.

## 10.3 Event Classification

The system keeps different event types separate:

| Event type | Meaning |
|---|---|
| Infrastructure failure | A genuine infrastructure or system failure |
| Controlled fault | An intentionally injected test |
| Workload | A problem associated with an application or job |
| Maintenance | Planned operational work |
| Pending | An event that has not yet been verified |

Only verified cases enter the incident library.

Unreviewed log candidates remain pending.

## 10.4 Node-Role-Specific Fingerprints

The system builds separate fingerprints for:

- Headnode incidents.
- Compute-node incidents.

This is important because the headnode and compute nodes have different responsibilities and normal operating patterns.

Two fingerprint types are generated:

**Pre-event fingerprints**

Use the 180-minute period before the incident.

These can be matched as soon as a new alert is generated because they do not require future telemetry.

**Full fingerprints**

Include the 180-minute pre-event context and the 30-minute post-event context.

## 10.5 KNN Similarity Matching

The incident library uses K-Nearest Neighbours (KNN) to identify historical incidents with similar operational fingerprints.

The system compares new evidence against previously verified cases.

The purpose is to provide administrators with relevant historical examples, not to independently declare that a failure has occurred.

## 10.6 Stage 5 Package

The package includes:

```text
stage5_core.py
stage5_api.py
stage5_seed_library.py
test_stage5.py
requirements_stage5.txt
dashboard_groq_contract.json
stage5_api.env.example
README_STAGE5.md
```

The optional `stage5_api.py` provides access to historical matches and context packages that can be passed to Groq for explanation.

## Outputs

Written to `curated/stage5/`:

- Historical fingerprints.
- KNN similarity matches.
- Evaluation tables.
- `incident_registry.parquet`.

The incident registry contains **150 confirmed node-level rows**.

The registry is exported using the bridge cell in the Stage 5 notebook.

---

# 11. Stage 6 — Similarity Advisory and Incident Database

**Notebook:** `Stage6_Incident_Similarity_Advisory_and_Verified_Incident_Persistence.ipynb`

## Purpose

Stage 6 turns the Stage 5 incident library into a permanent, auditable database.

It also provides similarity advisories that allow administrators to investigate new alerts using previously confirmed incidents.

## 11.1 SQLite Incident Database

The system creates:

```text
curated/stage6/incident_library.sqlite3
```

Two types of information are stored separately.

**Confirmed incident records**

These records can be saved even when the telemetry window is incomplete.

**Fingerprints**

A confirmed incident only joins the KNN matching library once a valid pre-event fingerprint has been attached.

This prevents incomplete telemetry from being treated as a valid similarity record.

## 11.2 Database Seeding

The database is initially populated from Stage 5.

The preferred input is:

```text
incident_registry.parquet
```

If this is unavailable, the system can use the verified fingerprints.

## 11.3 Telemetry Persistence

The database stores the context surrounding each incident:

- 180 minutes before the incident.
- 30 minutes after the incident.

Pending candidates are stored in a separate review queue.

They are not added to the verified incident library.

## 11.4 Similarity Advisories

For each alert, the system retrieves the most similar historical incidents.

Matching is performed according to event scope.

Infrastructure incidents and controlled-fault tests are matched separately. Their similarity distances are never mixed.

Each match receives one of the following classifications:

- Calibrated.
- Exploratory.
- Outside the threshold.

This allows administrators to understand whether a similarity result meets the configured matching criteria.

## 11.5 Administrator Confirmation Workflow

Stage 6 provides two important operations.

### `confirm_incident()`

Saves a confirmed incident into the database immediately.

### `capture_and_persist_fingerprint()`

Attaches the incident fingerprint once enough telemetry has become available.

Missing information is not invented or filled with assumed values.

## 11.6 Database Integrity and Exports

The system checks database integrity and exports information for dashboard integration.

Supported export formats include:

- Parquet.
- CSV.
- JSON.
- Database manifest.

## Outputs

Written to `curated/stage6/`:

```text
stage6/
│
├── incident_library.sqlite3
├── advisory tables
├── database manifest
└── final validation checklist
```

The final validation checklist reports all checks as PASS.

## Current Incident Library

| Event category | Records available for matching |
|---|---:|
| Infrastructure | 18 |
| Controlled tests | 103 |

The compute001 out-of-memory events classified as workload problems and the maintenance events are stored but are not used for similarity matching.

Job-evidence tables are empty because Stage 5 did not build them.

> **Important:** A KNN distance measures similarity to previous cases. It is not a probability of failure.

A historical incident may be similar to a new observation without the new observation necessarily developing into a failure.

---

# 12. Stage 7 — Failure Forecasting

**Notebook:** `07_failure_forecast.ipynb`

## Purpose

Stage 7 introduces predictive failure forecasting.

Unlike the anomaly detector, which identifies unusual current behaviour, the forecasting stage learns from telemetry preceding confirmed real infrastructure failures.

Its purpose is to estimate whether a specific infrastructure failure is likely to occur within a future time window.

## 12.1 Forecasting Models

The current design contains separate forecasting models for different infrastructure scopes.

| Model | Forecast target | Forecast horizon |
|---|---|---|
| Headnode model | Headnode memory failures | 30 minutes ahead |
| Compute model | Shared drive lost | 30 minutes ahead |
| Disk forecast | Disk exhaustion | Up to 6 hours ahead |

The disk forecast uses the resource projection functionality developed in Stage 4.

## 12.2 Evaluation Strategy

Stage 7 uses two evaluation approaches:

**Leave-one-incident-out evaluation**

One incident is hidden from training while the model is evaluated against it.

This helps investigate whether the system can recognise an unseen incident from patterns observed before other incidents.

**Time-ordered replay**

The system replays observations in chronological order to evaluate forecasting behaviour without using information from the future.

## 12.3 Model Persistence

The trained model is saved as:

```text
forecast_model.joblib
```

The model is saved together with its evaluation track record.

Stage 7 also reads:

```text
confirmed_failures.csv
```

This allows newly confirmed failures to become available as training data.

> **Important:** Forecasting performance depends on the number and quality of confirmed infrastructure failures. The limited number of real incidents means that evaluation results should be interpreted cautiously.

---

# 13. Stage 8 — Live HPC Monitoring

**Main components:**

```text
live_monitor.py
hpc_live_core.py
```

Stage 8 takes the historical detection and forecasting pipeline and applies it to live cluster telemetry.

The monitoring service is designed to run as:

```text
hpc-monitor
```

on `compute003`.

## 13.1 Live Monitoring Process

Every minute, the live monitor collects and evaluates information from:

- Prometheus.
- SLURM.
- System logs.

It then applies the relevant components developed in earlier stages.

| Stage | Function in live monitoring |
|---|---|
| Stage 1 | Isolation Forest anomaly scores |
| Stage 2 | Operational rule alerts |
| Stage 4 | Resource projections |
| Stage 7 | Infrastructure failure forecasts |

The system combines current telemetry, rules, projections and forecasting evidence to estimate the likelihood of a future infrastructure failure.

## 13.2 High-Confidence Predictions

The system only generates a failure prediction when:

- The predicted chance of failure is at least 85%.
- Other supporting evidence agrees with the prediction.

This is intended to reduce unnecessary failure warnings.

Groq is used to explain each prediction using the supporting evidence.

## 13.3 Live Monitoring Outputs

Written to:

```text
/opt/hpc-monitor/data/curated/stage8/
```

The main outputs are:

```text
stage8/
│
├── minute_log.csv
├── warnings.csv
└── detected_failures.csv
```

| File | Purpose |
|---|---|
| `minute_log.csv` | Records minute-level monitoring information |
| `warnings.csv` | Stores generated warnings |
| `detected_failures.csv` | Stores detected failure predictions |

## 13.4 Monitoring Commands

The live monitoring component supports the following commands:

| Command | Purpose |
|---|---|
| `run` | Run live monitoring |
| `replay` | Replay historical monitoring data |
| `confirm` | Confirm a failure |
| `review` | Review monitoring events |
| `summary` | Display a monitoring summary |

These operations support the administrator review and incident-confirmation process.

---

# 14. System Limitations

The limitations of the dataset and the failure-prediction system must be considered when interpreting the results.

## 14.1 Limited Number of Real Failures

The historical dataset contains only **seven distinct real infrastructure incidents**, with some incidents recorded across multiple nodes.

This creates a limited amount of verified failure data for model training and evaluation.

Consequently:

- Forecast lead times are preliminary.
- False-alarm estimates are preliminary.
- One additional failure can significantly change evaluation results.
- Performance on historical incidents does not guarantee performance on future incidents.

## 14.2 Sudden Failures Cannot Always Be Predicted

Some failures occur too quickly for the available telemetry to provide a meaningful warning.

Examples include:

- Headnode memory crashes.
- Sudden disk-usage bursts.

Headnode memory can move from normal conditions to near-zero availability within approximately 2–4 minutes.

These events may be detected quickly, but the current telemetry does not necessarily provide enough warning to predict them reliably.

Prevention therefore also requires operational safeguards, including:

- Memory limits on large jobs.
- Protecting NFS-Ganesha from being killed by memory exhaustion.
- Keeping headnode disk utilisation below 80%.

## 14.3 Slow Resource Exhaustion Can Be Forecast

Slowly developing problems offer more opportunities for forecasting.

Examples include:

- A filesystem gradually filling.
- A memory leak.
- A steadily deteriorating resource condition.

A live injected disk-fill test on `compute002` on 2 December was predicted with a **91% failure probability**, while disk utilisation was at 78%.

This demonstrates the potential of the forecasting approach for gradual resource exhaustion. It is a controlled test result, not proof of equivalent performance on real infrastructure failures.

## 14.4 Controlled Tests Are Not Real Failures

Controlled fault-injection tests are kept separate from confirmed infrastructure incidents.

This distinction is maintained throughout the pipeline.

A test should not automatically become a verified infrastructure incident or be treated as evidence of real-world failure behaviour.

## 14.5 Known Issue on compute001

Telemetry collected from `compute001` since its 23 November reboot is affected by a duplicate Node Exporter.

These readings are excluded from model training because the duplicate exporter can distort the collected measurements.

## 14.6 The System Requires Confirmed Incidents

The incident library and forecasting model improve when new failures are properly reviewed and confirmed.

Administrators should:

1. Review generated warnings.
2. Confirm genuine infrastructure failures.
3. Mark incorrect warnings.
4. Preserve the associated telemetry and logs.
5. Update the incident library.
6. Retrain the forecasting model when sufficient new data becomes available.

The system must not automatically treat every warning as a confirmed failure.

---

# 15. Security

The project uses external API access for natural-language explanations.

API credentials must be protected.

Security requirements:

- Never hardcode API keys in notebooks.
- Never commit API keys to GitHub.
- Do not include secrets in shared project files.
- Use environment variables or protected configuration files.
- Restrict access to production credentials.

For local development, Groq keys can be provided through:

```text
GROQ_API_KEY
```

On the cluster, the key is stored in a root-only configuration file:

```text
/opt/hpc-monitor/groq.env
```

Ensure that this file is not accessible to ordinary users.

---

# 16. Project Pipeline Summary

The complete system is organised into nine stages, from historical data preparation to live monitoring.

| Stage | Component | Main responsibility |
|---|---|---|
| 0 | Dataset construction | Converts raw cluster data into structured datasets |
| 1 | Isolation Forest | Detects unusual node behaviour |
| 2 | Rule-based detection | Detects specific operational problems |
| 3 | Groq explanations | Explains alerts in natural language |
| 4 | Resource projections | Estimates time remaining before resource exhaustion |
| 5 | Verified incident library | Builds historical incident fingerprints and KNN matching |
| 6 | Incident database | Persists confirmed incidents and produces similarity advisories |
| 7 | Failure forecasting | Estimates the likelihood of future infrastructure failures |
| 8 | Live monitoring | Applies detection, projections and forecasting to live telemetry |

## Overall Architecture

```text
                HPC CLUSTER
                     |
                     v
        Prometheus / SLURM / System Logs
                     |
                     v
          STAGE 0: DATASET CONSTRUCTION
                     |
                     v
          STAGE 1: ISOLATION FOREST
                     |
                     v
          STAGE 2: RULE-BASED DETECTION
                     |
             +-------+-------+
             |               |
             v               v
      STAGE 3: GROQ     STAGE 4: RESOURCE
      EXPLANATIONS       PROJECTIONS
             |               |
             +-------+-------+
                     |
                     v
          STAGE 5: INCIDENT LIBRARY
                     |
                     v
          STAGE 6: INCIDENT DATABASE
                     |
                     v
          STAGE 7: FAILURE FORECAST
                     |
                     v
             STAGE 8: LIVE MONITOR
                     |
             +-------+-------+
             |               |
             v               v
         WARNINGS       FAILURE PREDICTIONS
             |               |
             +-------+-------+
                     |
                     v
           ADMINISTRATOR REVIEW
                     |
                     v
          CONFIRMED INCIDENTS
                     |
             +-------+-------+
             |               |
             v               v
       INCIDENT LIBRARY   MODEL RETRAINING
```

---

# 17. Project Objective

The main objective of this project is to develop a practical predictive monitoring system for HPC infrastructure.

Instead of relying on a single anomaly detector, the system combines several techniques:

- Machine-learning-based anomaly detection.
- Explainable operational rules.
- Resource exhaustion projections.
- Historical incident correlation.
- KNN-based similarity matching.
- High-confidence infrastructure failure forecasting.
- Live cluster monitoring.

The system distinguishes between abnormal behaviour, confirmed incidents and predicted future failures.

This distinction is important because a node can be busy without being unhealthy, an anomaly does not necessarily indicate an infrastructure failure, and similarity to a historical incident does not establish that a new failure will occur.

The ultimate goal is to provide HPC administrators with earlier warnings, supporting evidence and useful historical context so they can investigate and address infrastructure problems before they cause significant disruption.
