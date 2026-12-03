<div align="center">

# HPC Predictive Monitoring Using Machine Learning

**Detecting abnormal behaviour on HPC compute nodes in real time, and warning administrators before a node fails.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Isolation%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-LSTM-EE4C2C?logo=pytorch&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-Node%20Exporter-E6522C?logo=prometheus&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-feature%20pipeline-FFF000?logo=duckdb&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-dashboard-61DAFB?logo=react&logoColor=black)
![Slurm](https://img.shields.io/badge/Slurm-scheduler-1f6feb)

Sol Plaatje University · SCC / CSIR capstone project · 2026

Research Project Supervisor: Mr Shadley Wentzel SWentzel@csir.co.za

Team Mentor: MR Gift Nemakonde 202304063@SPU.AC.ZA


**📄 Final report: [reports/Research_Report.md](reports/Research_Report.md)**

![Backend tests](https://github.com/KamoMacena/HPC-Predictive-Monitoring/actions/workflows/tests.yml/badge.svg)

</div>

---

## Team - Sol Plaatje A

| Member |
|---|
| Patrick Mamela Abbi 202418674@spu.ac.za (Team Captain) |
| Kamogelo Macena  202424481@spu.ac.za |
| Lethabo Mafoko 202563776@spu.ac.za |
| Lehlohonolo Phomane 202526119@spu.ac.za |


---

## Contents

1. [Project at a glance](#1-project-at-a-glance)
2. [System architecture](#2-system-architecture)
3. [The cluster and the data](#3-the-cluster-and-the-data)
4. [Models](#4-models)
5. [Results - real cluster](#5-results--real-cluster)
6. [Results - SCC synthetic dataset](#6-results--scc-synthetic-dataset)
7. [Fault-injection experiments](#7-fault-injection-experiments)
8. [Monitoring dashboard](#8-monitoring-dashboard)
9. [Repository structure](#9-repository-structure)
10. [Reproducing the work](#10-reproducing-the-work)
11. [Reports and documentation](#11-reports-and-documentation)
12. [Scope and next steps](#12-scope-and-next-steps)
13. [Acknowledgements](#13-acknowledgements)

---

## 1. Project at a glance

HPC clusters fail in expensive ways: a node that runs out of memory, a disk that saturates or a network link that degrades can kill long-running jobs and waste many core-hours. Fixed thresholds such as "CPU ≥ 90 %" cannot tell a healthy, busy node from an unhealthy one, so they either flood administrators with alerts or miss slow failures.

The project develops two capabilities:

| Capability | Goal | How we approached it |
|---|---|---|
| **A - Anomaly detection** | Flag abnormal node behaviour in real time without needing labelled failures | Isolation Forest trained on clean, normal telemetry, with node-specific alert thresholds |
| **B - Failure early warning** | Warn administrators at least **60 minutes** before a node fails | LSTM forecaster of next-step telemetry, persistence rules and lead-time evaluation against recorded failures |

**What we built and delivered**

- **A working telemetry stack on our own cluster.** Prometheus and Node Exporter on a four-node, Slurm-managed virtual cluster. Over 18–31 October 2026 it collected **49.6 million samples** from 27 metrics.
- **A reproducible DuckDB feature pipeline (V6).** It handles counter resets and scrape gaps, then produces **28 engineered features** at a 1-minute resolution.
- **Models trained on two datasets:**
  - our **real cluster**: Isolation Forest V6/V7, LSTM V8 and ARIMA;
  - the **SCC synthetic 12-node dataset**: six detectors compared on a held-out month.
- **A controlled fault-injection programme.** Nine fault types and two workload profiles, run on 2–11 November 2026.
- **A deployed monitoring dashboard** with live telemetry, model integration, incident triage, Slurm workload context, reports and role-based access.

**Headline results**

| | Real cluster | SCC synthetic dataset |
|---|---|---|
| Anomaly separation | ROC-AUC **0.83–0.95** for each anomalous operating class vs idle | Average precision **0.914**, F1 **0.842** (Isolation Forest) |
| Event coverage | Alert raised in **all 7** registered event windows and all **29** verified workload runs | **72 / 72** observable September fault incidents detected |
| Early warning | LSTM beats persistence at a 60-min horizon by up to **44 %** (network) and **33 %** (CPU) | **36 / 36** gradual failures warned **115–495 min** ahead |
| Alert burden | Per-node thresholds raised event sensitivity from **0.17 → 0.58** | **5.5 notifications/day** for 12 nodes, against **29 false alarms/day** from a CPU rule |

---

## 2. System architecture

![End-to-end architecture: cluster telemetry, offline research pipeline and live monitoring platform](readme/system_architecture.png)

The work is organised in three layers:

1. **Cluster and telemetry.** Node Exporter on every node is scraped by Prometheus on the head node every 15 s. Workloads and controlled fault-injection experiments are submitted through Slurm, so their effects show up in the same telemetry.
2. **Research pipeline (offline).**
   - History is extracted through the Prometheus HTTP API.
   - It is cleaned and featurised in DuckDB.
   - Models are trained on chronological splits and evaluated at row, event and alert-episode level.
3. **Live monitoring platform (online).**
   - A FastAPI backend computes the same rolling features on live data.
   - It polls the deployed Isolation Forest (V7) and LSTM (V8) services.
   - It raises grouped alerts and serves a React dashboard over an authenticated WebSocket.

---

## 3. The cluster and the data

### 3.1 Experimental cluster

| Node | Role | Notes |
|---|---|---|
| `headnode` | Management | Slurm controller, Prometheus, Grafana, NFS `/scratch` |
| `compute001` | Compute | 8 vCPU, KVM guest |
| `compute002` | Compute | 8 vCPU, KVM guest |
| `compute003` | Compute | 8 vCPU, KVM guest |

![Cluster topology as shown in the dashboard](readme/dashboard_topology.jpg)

### 3.2 Datasets

| Dataset | Source | Size | Used for |
|---|---|---|---|
| **Real cluster telemetry** | Prometheus on our cluster, 18–31 Oct 2026, 15 s scrape | 49,616,574 raw samples → 80,640 one-minute rows × 28 features | Isolation Forest V6/V7, LSTM V8, ARIMA, algorithm benchmark |
| **SCC synthetic dataset** | Supplied 12-node dataset, Jul–Sep, 5-min readings (`data/scc_synthetic_data/`) | 317,952 readings × 13 features, 474 labelled events | Controlled comparison of six detectors with complete failure ground truth |
| **Fault-injection runs** | Our own experiments, 2–11 Nov 2026 | 9 fault types + workload profiles | Characterising fault signatures and validating detections |

**Metric domains collected:** CPU (utilisation, iowait, run queue, context switches), memory and swap, disk I/O, network and TCP, filesystem capacity (local root and NFS `/scratch`) and node/collector availability.

Full details are in [data/HPC_Data_Collection_Methodology_v1.md](data/HPC_Data_Collection_Methodology_v1.md).

---

## 4. Models

| Model | Type | What it does | Where |
|---|---|---|---|
| **Isolation Forest V6** | Unsupervised anomaly detector | Global model and global threshold on 28 real-cluster features | [`models/V7 model 1/`](models/V7%20model%201/) |
| **Isolation Forest V7** | Unsupervised anomaly detector | Same model with **per-node thresholds** (q99 of each node's clean training scores) | [`models/V7 model 1/Isolation Forest.ipynb`](models/V7%20model%201/Isolation%20Forest.ipynb) |
| **LSTM V8** | Multi-horizon forecaster | Forecasts each node's telemetry; large forecast errors become warning scores | [`models/V7 model 1/LSTM.ipynb`](models/V7%20model%201/LSTM.ipynb) |
| **ARIMA(2,1,1)** | Time-series model | Forecasts the hourly cluster anomaly score | Real-cluster findings report |
| **Isolation Forest (synthetic)** | Unsupervised anomaly detector | 150 trees, trained on July normal data, threshold frozen on August | [`models/V5 model/`](models/V5%20model/) notebooks 01–04 |
| **LSTM forecaster (synthetic)** | Next-step forecaster | Predicts the next 5-min reading of all 13 features; the forecast error is the anomaly score | [`models/V5 model/05_lstm_and_model_comparison.ipynb`](models/V5%20model/05_lstm_and_model_comparison.ipynb) |
| **Baselines** | Rules and statistics | CPU threshold rules, health-threshold rules, robust IQR, telemetry-loss rule | Notebooks 02 and 05 |

**Design principles used throughout:**
- train only on clean-normal data;
- calibrate thresholds on a separate validation period;
- evaluate once on a held-out period that no model or threshold has seen;
- report results at three levels: per row, per incident, and per alert notification an administrator would actually receive.

---

## 5. Results - real cluster

### 5.1 Pipeline

![Real-cluster data and analysis pipeline](readme/real_pipeline.png)

### 5.2 Anomaly separation

The Isolation Forest score separates benchmark workloads and broad anomalies from normal operation on the held-out test period. On the compute nodes it reaches ROC-AUC **0.879** for workload anomalies.

![ROC curves of the Isolation Forest score on the held-out test period](readme/real_roc.png)

### 5.3 Test-period behaviour per node

Per-node thresholds (dashed lines) adapt to each node's own baseline.

The model also found an **unregistered incident** on its own. After the exporter restarts on 31 October, two compute nodes showed:
- two lost collectors;
- about 7× more runnable processes;
- about 3× longer scrape times.

![Per-node anomaly scores during the test period](readme/real_test_timeline.png)

### 5.4 Choosing the algorithm

Six unsupervised algorithms were trained on the same features. The Isolation Forest was the most stable when the data shifted between validation and test: it flagged **6.7 %** of test minutes, while the alternatives flagged about **25 %** and above.

![Alert-rate stability of six unsupervised detectors](readme/real_algorithm_benchmark.png)

### 5.5 Summary

| Finding | Result |
|---|---|
| Class separation vs idle | ROC-AUC 0.83–0.95, Mann–Whitney p < 10⁻²⁷ |
| Registered event windows with an alert | 7 / 7, first alert at or about 1 min before recorded onset |
| Verified scientific-workload runs with an alert | 29 / 29 |
| Per-node vs global thresholds | Event sensitivity 0.17 → 0.58; balanced accuracy 0.54 → 0.72 |
| LSTM residual detector | Balanced accuracy 0.95, Cohen's κ 0.46 |
| LSTM forecast skill, 60-min horizon | Up to 44 % (network), 33 % (CPU), 27 % (load) better than persistence |
| ARIMA(2,1,1), hourly anomaly score | One-step MAPE 5.1 %, white-noise residuals (Ljung–Box p = 0.18) |

Full study: [reports/Findings/HPC_Real_Cluster_Findings_Report_v2_embedded.md](reports/Findings/HPC_Real_Cluster_Findings_Report_v2_embedded.md)

---

## 6. Results - SCC synthetic dataset

The synthetic dataset has complete ground truth: every fault has a recorded start, failure time and recovery. This allows exact measurement of detection, false alarms and warning time. Models were trained on **July**, thresholds were set on **August**, and everything was evaluated once on **September**.

### 6.1 Six detectors compared

![Detection performance and false alarms of six detectors on September](readme/synthetic_model_comparison.png)

| Detector | Precision | Recall | F1 | False alarms / day (12 nodes, k = 2) |
|---|---:|---:|---:|---:|
| **Isolation Forest** | 0.836 | 0.848 | **0.842** | 4.1 |
| Isolation Forest + LSTM | 0.745 | 0.852 | 0.795 | 5.0 |
| Health-threshold rules | 0.999 | 0.597 | 0.748 | 0.03 |
| LSTM forecaster | 0.752 | 0.499 | 0.600 | **0.73** |
| Robust IQR baseline | 0.709 | 0.397 | 0.509 | 2.5 |
| CPU-threshold rules (CPU ≥ 90 %) | 0.191 | 0.621 | 0.292 | 29.3 |

### 6.2 Early warning before failure

The Isolation Forest warned of **all 36** gradually developing September failures, from **115 to 495 minutes** ahead. Every warning exceeds the 60-minute target. The example below shows a disk failure on `compute-01`:

![Early-warning timeline for a disk failure on compute-01](readme/synthetic_early_warning_disk.png)

![Administrator response time before each failure, by detector](readme/synthetic_response_times.png)

### 6.3 Busy is not broken

A CPU-utilisation rule alerts on **35 %** of healthy, heavily loaded readings. The machine-learning detectors alert on **at most 0.11 %** of the same readings, so busy nodes no longer generate noise.

![Alert rate during healthy busy workloads](readme/synthetic_healthy_busy.png)

### 6.4 What an administrator would receive

The alerting design has three parts:
- an alert needs **3 consecutive flagged readings**;
- repeat alerts on the same node within **30 minutes** are grouped into one notification;
- a separate **telemetry-loss rule** catches nodes that stop reporting, such as the six rack power losses.

With this design the 12-node cluster would generate about **5.5 notifications per day**, of which **1.7 are false**.

![Notifications per day by detector and persistence rule](readme/synthetic_alerts_per_day.png)

Full study: [reports/Findings/Synthetic_Dataset_Findings_Report_embedded.md](reports/Findings/Synthetic_Dataset_Findings_Report_embedded.md)

---

## 7. Fault-injection experiments

To learn what real faults look like in our telemetry, we injected controlled faults into the cluster through Slurm jobs and recorded their onset, impact and recovery.

![Overview of the fault and stress scenarios](Fault%20Injections/images/00_visual_overview.png)

| Category | Scenarios |
|---|---|
| Compute | CPU contention and starvation |
| Memory | Memory pressure, progressive memory leak, cgroup out-of-memory termination |
| Storage | Disk I/O pressure, filesystem capacity, NFS metadata pressure |
| Network / runtime | Network grey failure, file-descriptor exhaustion, MPI stall, SIGSEGV |

Scripts are in [`Fault Injections/scripts/`](Fault%20Injections/scripts/). The full write-up is [Fault Injections/README.md](Fault%20Injections/README.md).

---

## 8. Monitoring dashboard

The dashboard brings telemetry, model outputs, incidents and Slurm context together in one place for cluster administrators.

**Live deployment:** <https://spu-a-hpc-dashboard.duckdns.org/>. 
Access is restricted to invited, authorised users.

### Overview

Cluster health score, node status, live CPU and memory, integration status and recent alerts.

![Dashboard overview](readme/dashboard_overview.jpg)

### Live telemetry

Per-node CPU, iowait, memory, swap, filesystem, disk and network throughput, Linux pressure-stall information and collector health. Data can be exported as CSV.

![Live telemetry](readme/dashboard_live_telemetry.jpg)

### Alerts and incidents

Each alert shows:
- the **node**, **time**, **severity** and **reason**;
- the supporting telemetry and model evidence;
- a **recommended diagnostic command**.

Administrators can acknowledge, silence for 30 minutes, resolve or drain the node.

![Alerts and incidents](readme/dashboard_alerts_incidents.jpg)

### AI assistant

An evidence-grounded assistant answers questions about the current cluster state. It uses a live context snapshot: online nodes, incidents, V7 anomalies, LSTM warnings and running Slurm jobs. Its answers are advisory.

![AI assistant](readme/dashboard_ai_assistant.jpg)

### Performance analytics and reports

Shows historical utilisation, a node-to-node comparison and bottleneck analysis. Reports can be exported as CSV, PDF or a diagnostic ZIP.

![Performance analytics](readme/dashboard_performance.jpg)

![Reports](readme/dashboard_reports.jpg)

**Platform features**
- Invitation-only accounts with email one-time-code sign-in.
- Roles `super_admin`, `admin` and `viewer`, with an authentication audit trail.
- A Models Centre with model health and freshness.
- Slurm workload intelligence.
- Node logs and diagnostics.
- A policy-controlled operations terminal.

Technical documentation:
- [dashboard/dashboard_README.md](dashboard/dashboard_README.md)
- [dashboard/docs/SYSTEM_OVERVIEW_REQUIREMENTS.md](dashboard/docs/SYSTEM_OVERVIEW_REQUIREMENTS.md)
- [dashboard/docs/DEPLOYMENT.md](dashboard/docs/DEPLOYMENT.md)

---

## 9. Repository structure

```text
HPC-Predictive-Monitoring/
├── README.md
├── LICENSE
├── .github/workflows/tests.yml       # Runs the dashboard backend tests on every push
├── readme/                           # Figures and screenshots used in this README
├── System Information/               # Cluster inventory notebook and its README
├── data/
│   ├── README.md                     # Dataset provenance, exclusions, how to regenerate
│   ├── HPC_Data_Collection_Methodology_v1.md
│   ├── events_november_2026.csv      # Labelled November fault-injection register
│   └── scc_synthetic_data/           # SCC synthetic dataset (metrics, labels, events, nodes)
├── models/
│   ├── HPC_Machine_Learning_Model_Research_v2_embedded.md
│   ├── V5 model/                     # Synthetic-dataset pipeline: notebooks 01–05
│   └── V7 model 1/                   # Real-cluster models
│       ├── Feature engineering/      # DuckDB feature pipeline (V6)
│       ├── feature_engineering_duckdb_v6/   # Engineered features, labels, diagnostics
│       ├── Isolation Forest.ipynb    # Isolation Forest V6 / V7
│       └── LSTM.ipynb                # LSTM V8 forecaster
├── analysis/                         # Scripts and outputs behind the final report's evaluation
├── notebooks/                        # Exploratory telemetry analysis
├── Fault Injections/                 # Fault-injection report, figures and Slurm scripts
├── dashboard/
│   ├── backend/                      # FastAPI app, alert engine, model clients, tests
│   ├── frontend/                     # React + Vite dashboard
│   ├── grafana/                      # Grafana dashboard JSON and scrape config
│   └── docs/                         # Deployment guide, requirements, screenshots
└── reports/
    ├── Research_Report.md            # Final research report
    ├── research-report-embedded-images/
    ├── HPC_Benchmark_and_Workload_Characterisation.md
    ├── images/
    └── Findings/                     # Real-cluster and synthetic findings reports
```

---

## 10. Reproducing the work

### 10.1 Synthetic-dataset models

```bash
cd "models/V5 model"
python -m pip install -r requirements.txt
# copy metrics.csv, labels.csv, events.csv, nodes.csv from data/scc_synthetic_data/ into this folder
jupyter notebook
```

Run the notebooks in order:

| # | Notebook | Output |
|---|---|---|
| 01 | `01_data_audit_and_preparation.ipynb` | Validated, prepared dataset |
| 02 | `02_train_and_compare_models.ipynb` | Isolation Forest and IQR baseline |
| 03 | `03_threshold_and_test_evaluation.ipynb` | Thresholds frozen on August, September evaluation |
| 04 | `04_episode_and_lead_time_evaluation.ipynb` | Alert episodes and lead times |
| 05 | `05_lstm_and_model_comparison.ipynb` | LSTM forecaster, six-detector comparison, alerts per day, early-warning tables |

### 10.2 Real-cluster models

1. Run `models/V7 model 1/Feature engineering/HPC_Feature_Engineering_DuckDB_v6.ipynb`. It builds the features in `feature_engineering_duckdb_v6/`.
2. Run `Isolation Forest.ipynb` for V6/V7 and `LSTM.ipynb` for the LSTM.

Raw cluster exports are excluded from Git; the engineered parquet files are included.

### 10.3 Dashboard (local development)

```bash
# backend
cd dashboard/backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # fill in values locally; never commit secrets
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# frontend (second terminal)
cd dashboard/frontend
npm install
npm run dev                 # http://localhost:5173
```

---

## 11. Reports and documentation

| Document | Description |
|---|---|
| **[Final Research Report](reports/Research_Report.md)** | **The complete study: aim, methodology, dataset provenance, model history (V5–V8), three-model comparison, false-alarm analysis, early warning, operational evaluation, threats to validity** |
| [Real-Cluster Findings Report (v2)](reports/Findings/HPC_Real_Cluster_Findings_Report_v2_embedded.md) | Full research study on our own cluster: Isolation Forest, LSTM, ARIMA, algorithm benchmark |
| [Synthetic Dataset Findings Report](reports/Findings/Synthetic_Dataset_Findings_Report_embedded.md) | Six-detector comparison, early warning, alerts per day, model contributions |
| [Fault-Injection Report](Fault%20Injections/README.md) | Nine fault types: aims, method, expected signatures, interpretation |
| [Benchmark & Workload Characterisation](reports/HPC_Benchmark_and_Workload_Characterisation.md) | How scientific workloads and benchmarks appear in the telemetry |
| [ML Model Research](models/HPC_Machine_Learning_Model_Research_v2_embedded.md) | Literature and rationale for the model choices |
| [Data-Collection Methodology](data/HPC_Data_Collection_Methodology_v1.md) | Prometheus configuration, metric families, extraction procedure |
| [Dashboard README](dashboard/dashboard_README.md) | Dashboard architecture, security model, configuration |

---

## 12. Scope and next steps

**Scope**
- **Two separate datasets.** Real-cluster results and synthetic-dataset results come from different data and are reported separately.
- **Multi-hour warnings are a synthetic-data result.** In the synthetic data, failures build up over 2–9 hours; on the real cluster the evidence so far covers anomaly detection and forecasting skill.
- **No hardware sensors.** The cluster's virtual machines do not expose temperature, fan or power sensors (`hwmon`), so models use only operating-system telemetry. On the synthetic data, removing temperature reduced Isolation Forest F1 only slightly, from 0.842 to 0.824.

**Next steps**
- Evaluate early warning on fresh, labelled fault-injection runs on the real cluster.
- Report the first warning, failure time and administrator response time for each run.
- Connect the dashboard's Model Evaluation page to those labelled experiments, so detection and false-alarm rates update automatically.
- Retrain periodically as workloads change, with model versioning.

---

## 13. Acknowledgements

- The **CSIR** and the **Student Cluster Competition (SCC)** programme, for the synthetic dataset, project guidance and feedback.
- **Sol Plaatje University**, for the computing environment.

Questions and suggestions are welcome through GitHub Issues and Discussions. Please do not post credentials, private addresses or confidential monitoring data.

---

<div align="center">

**HPC Predictive Monitoring Using Machine Learning** · Sol Plaatje A · 2026

*Monitor · Detect · Predict · Respond*

</div>
