# Data Repository Documentation

This directory documents the datasets used throughout the Predictive HPC Cluster Monitoring Using Machine Learning project. It provides an overview of each dataset's origin, structure, repository location, intended use, and availability. It also describes the data-processing procedures, event-labelling conventions, data exclusions, and steps required to reproduce the derived datasets.

**An important distinction is maintained throughout the project: real-cluster telemetry and the SCC synthetic dataset are treated as separate data sources.** Results obtained from these datasets are never combined or presented as though they originate from the same experimental environment. All tables, figures, and reported evaluation results identify the dataset to which they relate.

## 1. Dataset Overview

The project uses two primary data sources: operational telemetry collected from the research cluster and a synthetic dataset supplied through the CHPC Student Cluster Competition (SCC) programme.

The following table summarises the datasets and their respective roles.

| Dataset | Repository location | Version-controlled | Size | Intended use |
|---|---|---|---|---|
| SCC synthetic dataset | `data/scc_synthetic_data/` | Yes | Approximately 83 MB | Controlled benchmarking and model development (V5 and V5-05) |
| Real-cluster raw telemetry | `data/real_cluster_data/` (local storage only) | No | Approximately 8 GB in memory; 49.6 million rows | Input to the real-cluster feature-engineering pipeline |
| Real-cluster feature tables (V6) | `models/V7 model 1/feature_engineering_duckdb_v6/` | Yes | Approximately 110 MB | Real-cluster model development and evaluation (V6, V7 and V8) |
| October event register | `models/V7 model 1/feature_engineering_duckdb_v6/events.csv` | Yes | 7 recorded events | Event-level evaluation and labelling |
| November fault-injection register | `data/events_november_2026.csv` | Yes | 15 recorded experiments | Independent evaluation; telemetry export and scoring pending |

## 2. SCC Synthetic Dataset

**Repository location:** `data/scc_synthetic_data/`

### 2.1 Dataset Origin and Coverage

The SCC synthetic dataset was supplied through the CHPC Student Cluster Competition and CSIR programme. It consists of generated telemetry and labelled events rather than measurements collected directly from the project's HPC cluster.

The dataset covers 12 compute nodes (`compute-01` to `compute-12`) over the period July to September 2026. Telemetry observations are recorded at five-minute intervals.

### 2.2 Dataset Structure

The directory contains the following files:

| File | Number of rows | Description |
|---|---:|---|
| `metrics.csv` | 317,952 | Per-node telemetry observations, including CPU utilisation, CPU iowait, memory, load averages, scratch utilisation, disk activity, network traffic, network errors, CPU temperature and uptime |
| `labels.csv` | 317,952 | Per-observation labels, including dataset split, event identifiers, event class, event phase, anomaly and failure indicators, planned maintenance, node availability, sensor availability, and failure-within-one-hour and failure-within-six-hours indicators |
| `events.csv` | 474 | Event-level records containing event classifications, affected nodes, start times, failure times, availability changes, recovery times and planned-event indicators |
| `nodes.csv` | 12 | Node inventory containing rack, CPU core, memory, scratch storage and network link information |
| `data_dictionary.csv` | 68 | Definitions, units and missing-value conventions for the dataset fields |
| `sample_first_day.csv` | 3,456 | A sample containing the first day's observations from `metrics.csv`, intended for preliminary inspection |

### 2.3 Data Interpretation and Usage

The following conventions apply when working with this dataset:

- Missing values represent unavailable telemetry and must not be interpreted as zero.
- The predefined temporal partitions are July for training, August for validation and September for testing.
- The dataset includes gradually developing failures, with degradation periods ranging from approximately two to nine hours.
- These gradual failure patterns support the evaluation of multi-hour early-warning capabilities.

The early-warning results obtained from this dataset are specific to the synthetic experimental environment. They must not be interpreted as equivalent evidence of early failure prediction on the project's real HPC cluster.

### 2.4 Associated Experiments

The synthetic dataset is primarily used by the notebooks in `models/V5 model/01–05`.

For reproducibility, the four core CSV files (`metrics.csv`, `labels.csv`, `events.csv` and `nodes.csv`) should be made available alongside the relevant notebooks or accessed directly from this directory.

## 3. Real-Cluster Raw Telemetry

**Repository location:** `data/real_cluster_data/`  
**Version-control status:** Excluded from Git.

### 3.1 Data Origin and Collection

The real-cluster dataset was collected from the project's four-node virtualised HPC environment using Prometheus and Node Exporter.

Prometheus, hosted on the head node, collected telemetry from the following nodes:

- `headnode`
- `compute001`
- `compute002`
- `compute003`

The monitoring infrastructure was configured with a nominal scrape interval of 15 seconds. Data was extracted using the Prometheus HTTP API through the `/api/v1/query_range` endpoint and subsequently deduplicated to scrape timestamps.

### 3.2 Dataset Coverage

The raw telemetry covers the period from 18 October to 31 October 2026 (UTC).

| Attribute | Description |
|---|---|
| Collection period | 18–31 October 2026 |
| Number of observations | 49,616,574 |
| Metric families | 27 |
| Label series | 638 |
| Monitored nodes | 4 |
| Storage format | Long-format tabular data |

### 3.3 Data Structure

The raw telemetry is represented in long format, with each row corresponding to an individual metric observation.

| Column | Description |
|---|---|
| `timestamp` | Unix epoch timestamp representing the observation time in UTC |
| `node_id` | Identifier of the monitored node: `headnode`, `compute001`, `compute002` or `compute003` |
| `metric` | Prometheus metric family, such as `node_cpu_seconds_total` |
| `labels` | Pipe-delimited Prometheus labels associated with the metric, including CPU, mode, device and mount point |
| `value` | Recorded metric value, representing a counter, gauge or status indicator depending on the metric |

### 3.4 Exclusion from Version Control

The raw real-cluster telemetry is deliberately excluded from the Git repository for two primary reasons:

1. **Storage requirements:** The raw dataset occupies several gigabytes and is unsuitable for storage in the project's Git repository.
2. **Infrastructure confidentiality:** The telemetry contains infrastructure-specific information, including private IP addresses, mount points and device identifiers.

The dataset should therefore be stored locally in `data/real_cluster_data/`, which is excluded through the repository's `.gitignore` configuration.

The collection process and extraction methodology are documented in:

`System Information/HPC_Data_Collection_Methodology_v1.md`

## 4. Real-Cluster Feature Tables (V6)

**Repository location:** `models/V7 model 1/feature_engineering_duckdb_v6/`

### 4.1 Feature Engineering Pipeline

The derived real-cluster datasets were generated using the DuckDB-based feature-engineering pipeline implemented in:

`models/V7 model 1/Feature engineering/HPC_Feature_Engineering_DuckDB_v6.ipynb`

The pipeline transforms the raw Prometheus telemetry into structured feature tables suitable for exploratory analysis, anomaly detection and model evaluation.

### 4.2 Generated Dataset Artefacts

The following files and directories contain the principal outputs of the feature-engineering process.

| File or directory | Number of rows | Description |
|---|---:|---|
| `hpc_features_15s_v6.parquet` | 322,557 | Engineered telemetry features at 15-second resolution across all four nodes |
| `hpc_features_1min_v6.parquet` | 80,640 | One-minute aggregated features, including mean, minimum, maximum, standard deviation and 95th percentile statistics |
| `model_input_1min_v6.parquet` | 80,640 | Model input containing 28 features per node-minute for V7; the first 17 features correspond to the V6 feature set |
| `labels_1min_v6.parquet` | 80,640 | Per-minute labels identifying operational events, active benchmarks, unlabelled stress bursts and observations excluded from normal training |
| `benchmark_execution_markers_v6.parquet` | 30 | Slurm benchmark execution records covering ASCOT5, DFTB+, HPCC, HemeLB and MPI diagnostics, including effective start and end times per node |
| `events.csv` | 7 | October operational event register |
| `nodes.csv` | 3 | Compute-node inventory used during feature engineering and labelling |
| `final_if_predictions.parquet` | 80,640 | Isolation Forest prediction outputs, including anomaly scores and flags |
| `anomaly_timeline_*.parquet` | 624 | Derived anomaly episode and timeline records |
| `pipeline_run_manifest.json` | — | Pipeline execution metadata, row counts, environment information and validation results |
| `feature_pipeline_v6_run_manifest.json` | — | Feature-engineering execution metadata and validation information |
| `diagnostics_v6/` | — | Per-node threshold, false-positive and event-correlation diagnostics |
| `v6_baseline_report/` | — | Baseline evaluation and diagnostic outputs |

The 80,640-row feature tables represent one-minute observations across all four monitored nodes. The 60,475-observation compute-node modelling dataset represents a subsequent modelling subset. These counts describe different processing stages and should not be treated as interchangeable.

### 4.3 Data Cleaning and Processing Rules

The feature-engineering pipeline applies the following data-quality and transformation rules:

- **Counter resets:** Counter resets are treated as unavailable observations rather than valid counter increments.
- **Scrape gaps:** Rate calculations are suppressed when consecutive observations are separated by gaps exceeding 20 seconds.
- **Missing observations:** Unavailable values are retained as missing and are not replaced with zero.
- **Filesystem separation:** Local root filesystems are processed separately from NFS-mounted filesystems to prevent shared-storage activity from being incorrectly attributed to local storage.
- **Network interface selection:** Network features are calculated using the `enp3s0` interface only.

These rules are intended to reduce measurement artefacts and improve the consistency of the derived features used during model development and evaluation.

### 4.4 Reproducing the Feature Tables

The feature-engineering outputs can be regenerated using the following procedure.

1. **Prepare the raw telemetry database.** Load the raw observations into DuckDB and create `hpc_exploration.duckdb`, containing a table named `main.raw_hpc_all` with the five required columns: `timestamp`, `node_id`, `metric`, `labels` and `value`.

2. **Load benchmark execution records.** Import the Slurm benchmark records into the database using the tables `main.benchmark_events` and `main.benchmark_event_nodes`.

3. **Configure the database path.** Update the `DB_PATH` variable in the feature-engineering notebook to reference the location of the DuckDB database. The pipeline writes its outputs to `DB_PATH.parent / "feature_engineering_duckdb_v6"`.

4. **Provide the event and node registers.** Ensure that `events.csv` and `nodes.csv` are available in the feature-output directory. The notebook uses these files when constructing event labels and node metadata.

5. **Execute the notebook.** Set `SAVE_OUTPUTS = True` and execute all notebook cells sequentially. The pipeline verifies the presence of the required database tables and performs validation checks before saving the derived outputs.

6. **Verify the generated outputs.** Review the resulting `pipeline_run_manifest.json` and compare the recorded row counts and validation results with the expected dataset characteristics documented in this section.

## 5. Event Registers and Labelling Conventions

Event registers provide the reference information required to identify operational events, benchmark execution periods and controlled experiments. They support the construction of labelled observations used during model training, validation and evaluation.

### 5.1 October Event Register

The October event register, `events.csv`, contains seven recorded events associated with the real-cluster monitoring period.

These events comprise:

- Three planned stress-test events conducted on 21 October, affecting one compute node each.
- One journald watchdog failure on `compute001`, recorded on 26 October.
- Three Node Exporter start-up or monitoring-related incidents recorded on 31 October.

The registered events are not independently verified hardware failures. Their verification status is retained in the `verification_status` column and must be considered when interpreting model performance.

### 5.2 One-Minute Labelling Rules

The `labels_1min_v6` dataset applies the following labelling conventions:

1. **Operational event minutes:** A minute is labelled as an event minute when its time interval overlaps with a registered operational event window.

2. **Benchmark minutes:** A minute is labelled as a benchmark minute when it overlaps with a recorded Slurm benchmark execution period on the corresponding node. These periods represent legitimate computational workloads and are not automatically classified as anomalies.

3. **Unlabelled stress bursts:** Sustained high-resource activity that cannot be attributed to a registered event or benchmark execution is classified as an unlabelled stress burst. Such observations are treated as potentially unrecorded workload activity rather than confirmed faults.

4. **Normal-training exclusions:** Event, benchmark and unlabelled stress-burst observations are excluded from the strict normal training baseline.

5. **Workload-aware training baseline:** The workload-aware baseline retains benchmark and unlabelled stress-burst observations as normal workload examples, while excluding registered operational event periods.

These distinctions help prevent legitimate computational activity from being incorrectly interpreted as system failure during model development and evaluation.

### 5.3 November Fault-Injection Register

**Repository location:** `data/events_november_2026.csv`

The November event register contains 15 controlled experiments conducted between 2 and 11 November 2026.

Each record includes the available experimental information, including:

- Affected node or nodes.
- Experiment start and end times in UTC.
- Observed system impact.
- Recovery information.
- Supporting evidence and verification status.

The November experiments were deliberately excluded from model feature selection, threshold selection and hyperparameter tuning. They are therefore reserved for an independent evaluation of the developed models.

Their telemetry is not included in the existing 18–31 October real-cluster export. Consequently, no model-detection performance claims are currently made for these experiments.

To evaluate the November experiments, the following procedure is required:

1. Export the real-cluster telemetry covering 1–11 November using the same Prometheus extraction procedure.
2. Apply the established feature-engineering pipeline to generate the corresponding derived feature tables.
3. Use the frozen model configurations and thresholds to score the resulting observations.
4. Compare the model outputs against the November event register.
5. Report detection performance, alert timing, false positives and recovery behaviour separately for each experiment type.

The evaluation should use the existing frozen models without retraining or adjusting their thresholds against the November data.

## 6. Data Privacy and Repository Management

The project repository follows basic data-management and confidentiality practices to prevent the accidental exposure of credentials and infrastructure-specific information.

The following requirements apply:

- **Credentials and secrets:** No credentials, API keys or authentication secrets should be committed to the repository. Sensitive configuration values must be stored in `dashboard/backend/.env`, which is excluded through `.gitignore`.
- **Environment configuration:** The `dashboard/backend/.env.example` file provides the required environment-variable names without exposing their actual values.
- **Raw telemetry:** Raw Prometheus exports and other large operational datasets must remain outside version control.
- **Database files:** SQLite databases generated by the dashboard must not be committed.
- **Personal information:** Exports containing user names, email addresses or other identifiable information must be excluded from the repository.
- **Infrastructure configuration:** Private IP addresses included in documentation examples refer to the project's private network (`10.100.0.0/24`) and should not be interpreted as publicly accessible addresses.

These practices help maintain repository integrity, protect sensitive operational information and ensure that the datasets required for reproducibility are managed appropriately.
