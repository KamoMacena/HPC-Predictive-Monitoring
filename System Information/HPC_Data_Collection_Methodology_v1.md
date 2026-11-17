# HPC Monitoring Data Collection and Dataset Acquisition

**Project:** Predictive HPC Cluster Monitoring using Machine Learning
**Document type:** Research methodology – data collection
**Version:** 1.0 – Initial data-collection specification
**Prepared:** 17 November 2026
**Primary collection snapshot:** 18–31 October 2026
**Time standard:** UTC

---

## 1. Introduction

This document describes the collection of infrastructure monitoring telemetry for the Predictive HPC Cluster Monitoring using Machine Learning project. It records the monitoring architecture, monitored nodes, metric domains, Prometheus configuration, historical extraction procedure and the structure of the collected dataset.

The study uses measurements obtained from the operational Mini-HPC environment. Prometheus collects time-series measurements exposed by Node Exporter on the headnode and compute nodes. Historical measurements are retrieved through the Prometheus HTTP API and stored in a long-format dataset for subsequent processing.

This document is restricted to **data collection and acquisition**. Data cleaning, counter-rate derivation, temporal aggregation, feature engineering, label construction and model-input preparation are documented separately in the data-preprocessing and modelling methodology. The fact that a field is collected does not mean that it is selected as a final model feature.

## 2. Data Collection Objectives

The data collection process is intended to:

1. Capture time-stamped infrastructure measurements from the headnode and compute nodes.
2. Observe multiple resource domains, including processor activity, memory, storage, network, filesystem capacity and node/collector availability.
3. Preserve the node identity, metric name, Prometheus labels, timestamp and measured value for each observation.
4. Retrieve historical measurements over defined UTC intervals.
5. retain raw observations in a form that supports later reconstruction, validation and analysis.
6. Provide operational context for workload characterisation, anomaly detection and investigation of potential failure indicators.

The collection process is designed to preserve observations rather than make an early judgement about whether an observation is normal, anomalous or failure-related.

## 3. Experimental Monitoring Environment

### 3.1 Cluster topology

The monitored environment consists of one headnode and three compute nodes.

| Node role | Node identifier | Node Exporter endpoint |
|---|---|---|
| Headnode | `headnode` | `127.0.0.1:9100` |
| Compute node | `compute001` | `10.100.0.198:9100` |
| Compute node | `compute002` | `10.100.0.167:9100` |
| Compute node | `compute003` | `10.100.0.66:9100` |

The headnode hosts the central Prometheus monitoring service. Node Exporter exposes operating-system and hardware-related measurements through HTTP endpoints. Prometheus uses a pull-based collection model to scrape these endpoints and store the returned samples as time-series data.

Slurm is used to schedule and manage HPC workloads. Slurm job records and application execution evidence provide workload context, but they are separate from the Prometheus metric collection process.

### 3.2 Monitoring software

| Component | Role in data collection |
|---|---|
| Prometheus | Scrapes, stores and exposes time-series measurements |
| Node Exporter | Exposes node-level operating-system and hardware metrics |
| Prometheus HTTP API | Provides historical range queries for extraction |
| PromQL | Selects metric series and derives query results |
| Python extraction scripts | Retrieve historical samples and write consolidated CSV records |
| Grafana | Supports visual inspection of collected metrics during experiments |

Grafana is used for monitoring and visual inspection. The historical dataset described here is retrieved from Prometheus through its HTTP API rather than exported from dashboard screenshots.

## 4. Prometheus Monitoring Configuration

### 4.1 Scrape interval and targets

The deployed Prometheus configuration on the headnode specifies a global scrape interval of 15 seconds and four Node Exporter targets.

```yaml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'node-exporter'
    static_configs:
      - targets:
          - '127.0.0.1:9100'
          - '10.100.0.198:9100'
          - '10.100.0.167:9100'
          - '10.100.0.66:9100'
```

**Configuration source:** `/opt/monitoring_stack/prometheus.yml` on the HPC headnode.

The 15-second setting is the Prometheus scrape interval. It describes how frequently Prometheus is configured to collect samples from the targets. It should not be confused with the evaluation step used by a historical API query.

### 4.2 Historical query step

The historical extraction script uses the Prometheus range-query API:

```text
http://localhost:9090/api/v1/query_range
```

The documented extraction script evaluates the query with a five-second query step. The corrected extraction procedure also retrieves the timestamp of the underlying sample using PromQL `timestamp(...)`, then associates the returned value with its actual sample timestamp.

Consequently, the five-second query evaluation step must not be described as a five-second independent scrape interval. The underlying monitoring configuration specifies a 15-second scrape interval, and the extracted records preserve the original observation timestamps.

The distinction is important when calculating expected sample counts, assessing gaps or describing the temporal resolution of the dataset.

## 5. Collected Metric Domains

The historical extraction snapshot retrieved 27 metric families from the four Node Exporter endpoints. The metric families cover the following operational domains.

### 5.1 CPU activity and process scheduling

Collected measurements include:

- Per-mode CPU time, including user, system, idle, I/O wait, IRQ, softIRQ and steal.
- Load averages over 1, 5 and 15 minutes.
- Running process count.
- Blocked process count.

These measurements provide information about processor activity, scheduling pressure and processes waiting for resources.

### 5.2 Memory and swap

Collected measurements include:

- Total memory.
- Available memory.
- Free memory.
- Total swap.
- Free swap.

These measurements provide information about memory capacity and current memory availability. Derived memory utilisation measures may be calculated during preprocessing, but the raw collection retains the original measurements.

### 5.3 Disk I/O

Collected measurements include:

- Disk bytes read.
- Disk bytes written.
- Disk I/O time.
- Current outstanding disk I/O operations.

These measurements provide information about storage activity and potential I/O pressure.

### 5.4 Network and TCP

Collected measurements include:

- Network bytes received.
- Network bytes transmitted.
- Receive errors.
- Transmit errors.
- Received packet drops.
- Transmitted packet drops.
- TCP retransmitted segments.

These measurements provide information about network traffic and selected indicators of network quality.

### 5.5 Filesystem capacity

Collected measurements include:

- Available filesystem bytes.
- Total filesystem size.
- Filesystem device and mount-point labels where exposed by the exporter.

Filesystem labels are retained because local filesystems and shared NFS mounts have different operational roles. Their observations should not be treated as interchangeable.

### 5.6 Node and monitoring availability

Collected measurements include:

- `up`, indicating scrape-target availability.
- `scrape_duration_seconds`.
- `node_scrape_collector_success`.

These measurements support monitoring-pipeline and exporter-health assessment. They should be retained as collection-quality and diagnostic information; their presence does not automatically make them appropriate model input features.

### 5.7 Exact metric-family list

The corrected extraction script identifies the following 27 metric families:

```text
node_cpu_seconds_total
node_load1
node_load5
node_load15
node_procs_running
node_procs_blocked
node_memory_MemTotal_bytes
node_memory_MemAvailable_bytes
node_memory_MemFree_bytes
node_memory_SwapTotal_bytes
node_memory_SwapFree_bytes
node_disk_read_bytes_total
node_disk_written_bytes_total
node_disk_io_time_seconds_total
node_disk_io_now
node_network_receive_bytes_total
node_network_transmit_bytes_total
node_network_receive_errs_total
node_network_transmit_errs_total
node_network_receive_drop_total
node_network_transmit_drop_total
node_netstat_Tcp_RetransSegs
node_filesystem_avail_bytes
node_filesystem_size_bytes
up
scrape_duration_seconds
node_scrape_collector_success
```

The exact series count for each metric family can vary because one metric family may expose multiple time series distinguished by labels, such as CPU core, disk device, network interface or filesystem mount point.

## 6. Historical Data Extraction

### 6.1 Collection period

The documented historical extraction snapshot covers:

| Attribute | Value |
|---|---|
| Start date | 18 October 2026, 00:00 UTC |
| End date | 31 October 2026 (inclusive) |
| Duration | 14 calendar days (two weeks) |
| Exact extraction interval | 18 October 2026 00:00:00 UTC to 1 November 2026 00:00:00 UTC (exclusive end) |
| Time standard | UTC |
| Monitored endpoints | 4 |
| Metric families | 27 |
| Prometheus scrape interval | 15 seconds |
| Reported raw telemetry records | 49,616,574 |

The extraction period is represented as 18 October through 31 October inclusive. The exact API query boundary used by the extraction script is 18 October 00:00:00 UTC up to, but excluding, 1 November 00:00:00 UTC.

This October extraction snapshot does not include later fault-injection activities conducted on 4–6 November. Those later activities require a subsequent historical Prometheus export before the October record count can be described as covering them.

### 6.2 Extraction mechanism

A Python-based extraction script communicates with the Prometheus HTTP API and retrieves historical metric series using range queries.

The extraction process:

1. Defines the monitored node endpoints and maps each endpoint to a stable node identifier.
2. Defines the metric families to retrieve.
3. Divides the historical period into smaller query windows.
4. Sends range queries to the Prometheus HTTP API.
5. Retrieves the metric values and their underlying sample timestamps.
6. Preserves the Prometheus labels associated with each time series.
7. Writes the observations into individual extraction chunks.
8. Combines the chunks into a consolidated long-format CSV dataset.

Smaller query windows reduce the size of individual API responses and make large historical extractions more manageable.

### 6.3 Corrected timestamp handling

The corrected extraction implementation uses the Prometheus `timestamp()` function to obtain the timestamp of the underlying sample associated with each returned value.

The script associates the query evaluation time with the returned sample timestamp, then writes the actual observation timestamp into the CSV. It also assigns samples to non-overlapping export windows so that a sample belongs to one extraction window.

The corrected script checks for unknown node endpoints, missing timestamp series, timestamp mismatches and conflicting repeated values. These checks are intended to prevent silent association of a measurement with the wrong node or observation time.

The extraction script and its output should be retained as evidence of how the dataset was obtained. The presence of a script alone does not prove that a particular output file was successfully generated; the output file's metadata, row count and checksum should be recorded independently.

### 6.4 Extraction script and candidate output paths

The investigation records the following candidate extraction artifacts:

```text
/home/ubuntu/telemetry_exports/export_corrected.py

/home/ubuntu/telemetry_exports/analysis_raw_long_20261018_20261031_corrected.csv

/home/ubuntu/telemetry_exports/corrected_chunks_20261018_20261031/
```

The corrected script is the strongest identified candidate for the timestamp-corrected extraction. The actual generated output should be verified on the headnode using file metadata, row counts and a checksum before it is designated as the immutable source dataset.

A separate earlier extraction script, `prometheus_history.py`, used a five-minute query interval and covered 18–23 October. It is a distinct extraction and must not be confused with the 15-second scrape configuration or the 18–31 October corrected extraction snapshot.

## 7. Collected Dataset Description

### 7.1 Dataset size and coverage

The documented extraction snapshot contains 49,616,574 raw telemetry records collected from four monitored nodes over 18–31 October 2026.

The raw dataset is described as long-format data. Each row represents a metric observation associated with a timestamp, node, metric family, label set and value.

### 7.2 Raw CSV schema

The five fields are:

| Field | Description |
|---|---|
| `timestamp` | Original observation timestamp, represented as a Unix timestamp with fractional seconds |
| `node_id` | Stable node identifier, such as `headnode` or `compute001` |
| `metric` | Prometheus metric-family name |
| `labels` | Prometheus labels associated with the time series |
| `value` | Recorded metric value |

The extraction script writes the following header:

```csv
timestamp,node_id,metric,labels,value
```

The long-format structure preserves metric identity and label metadata. Individual metric series can be reconstructed during later processing using the node identifier, metric name, labels and timestamp.

### 7.3 Raw-data preservation

The raw extraction should be retained unchanged as the source record for subsequent analysis.

Any cleaning, counter-rate calculation, pivoting, aggregation, imputation, feature extraction or label construction should be performed in separate derived datasets or processing stages.

The raw dataset should not be overwritten by preprocessing operations.

## 8. Data Collection Quality and Limitations

### 8.1 Collection coverage

The reported record count and node count provide an overall description of the extraction snapshot. They do not by themselves prove that every metric family was continuously available on every node for the entire period.

Coverage should be verified using:
- Minimum and maximum observation timestamps by node and metric.
- Number of distinct time series per metric family.
- Expected versus observed scrape timestamps.
- Missing intervals and extended scrape gaps.
- `up` and scrape-success measurements.
- Export chunk completion records.

### 8.2 Metric availability

The exact measurements exposed by Node Exporter depend on the operating system, kernel interfaces, hardware support, exporter version and enabled collectors.

Some monitoring domains discussed in the broader research methodology—such as ECC memory errors, detailed hardware health, CPU frequency, power measurements and MPI-level application progress—may require additional exporters or application-level instrumentation. They must not be described as collected by this 27-family extraction unless their presence is verified in the actual data.

NFS-related measurements may also be collected separately or through additional instrumentation. Their presence should be documented independently from the 27 metric families listed above.

### 8.3 Counter and gauge semantics

The raw dataset contains both cumulative counters and instantaneous gauge measurements.

Examples of cumulative counters include CPU time, disk bytes, network bytes, network errors and TCP retransmissions. Load averages, memory capacity and current outstanding I/O operations are gauge-like measurements.

These metric types have different semantics. The raw collection stage preserves their reported values. Counter differencing, reset handling and rate calculations belong to the subsequent preprocessing stage.

### 8.4 Missing observations

A missing observation is not equivalent to a measured value of zero. Missingness may result from scrape failure, exporter unavailability, node downtime, metric-specific collector failure or extraction problems.

The collection process retains availability and scrape-health measurements to support later investigation. Decisions about exclusion, imputation or treatment of missing intervals belong to data-quality management and preprocessing.

### 8.5 Temporal resolution

The Prometheus configuration specifies a 15-second scrape interval. The extraction query step is a separate API evaluation parameter. The actual timestamps retained in the dataset are the underlying sample timestamps.

The dataset should therefore be described using its actual observation timestamps and verified inter-sample intervals, not by assuming that the query step creates additional independent observations.

### 8.6 Snapshot boundary

The 18–31 October 2026 extraction is a defined historical snapshot. It must not be presented as containing the later November fault-injection experiments unless a subsequent export demonstrates that those dates are included.

Likewise, other telemetry datasets collected over different periods or from different node populations must retain their own provenance and coverage descriptions until their compatibility has been verified.

## 9. Relationship to Workload and Experiment Records

Prometheus telemetry records infrastructure measurements. They do not independently identify which application caused a resource change.

Workload context is obtained separately from Slurm job records, application execution logs, benchmark output and the canonical experiment register.

For later analysis, these sources can be associated using:
- Node identifier.
- UTC timestamp.
- Slurm JobID.
- Actual job start and end times.
- Allocated node list.
- Experiment identifier.
- Application configuration and execution logs.

Job submission time must not be treated as actual execution start time. A job may remain queued before resources are allocated.

A monitoring observation may also overlap multiple jobs. Such observations should not be attributed to a single application without additional evidence.

This document records the collection of infrastructure telemetry. Detailed workload characterisation and workload-to-telemetry analysis are documented separately.

## 10. Data Collection Reproducibility and Evidence Retention

For reproducibility, the following artifacts should be retained:

| Artifact | Purpose |
|---|---|
| Prometheus configuration (`prometheus.yml`) | Records scrape interval and monitored targets |
| Node Exporter version and configuration | Records metric exposure environment |
| Extraction script | Records API queries and extraction logic |
| Extraction chunk files | Supports inspection of individual query windows |
| Consolidated raw CSV | Preserves the extracted observations |
| Extraction logs | Records completion, errors and row counts |
| File size and checksum | Supports integrity verification |
| Dataset schema and data dictionary | Defines fields, metric names and units |
| UTC collection boundaries | Establishes the precise historical coverage |

Before the raw dataset is treated as a verified immutable source, record:
- Exact file path.
- File size in bytes.
- Row count excluding the header.
- Minimum and maximum timestamps.
- Distinct node identifiers.
- Distinct metric-family names.
- SHA-256 checksum.
- Extraction script version and checksum.

If any of these values have not been verified, they should be marked as pending rather than inferred from the reported summary.

## 11. Summary

The data collection process uses Prometheus and Node Exporter to retrieve system-level telemetry from one headnode and three compute nodes. Prometheus is configured with a 15-second scrape interval and exposes historical data through its HTTP API.

The documented October 2026 extraction snapshot covers 18–31 October, includes 27 metric families from four monitored endpoints and is reported to contain 49,616,574 raw telemetry records. The raw records are represented in long format using five fields: timestamp, node identifier, metric name, Prometheus labels and value.

The historical extraction uses range queries and smaller time windows. The corrected extraction implementation preserves underlying sample timestamps rather than treating the five-second query evaluation step as a five-second scrape interval.

The collected data provides the infrastructure telemetry foundation for subsequent workload characterisation, data preprocessing, feature engineering and machine-learning development. Those later analytical operations remain separate from the collection stage documented here.

**Collection principle:** Preserve the original observation, timestamp, node identity, metric name and labels. Do not transform or classify raw measurements during acquisition.

**Evidence principle:** Reported dataset summaries describe the documented extraction snapshot. Final claims about a particular file's completeness and integrity require verification of that file, its metadata, row count, timestamp coverage and checksum.

---

## Appendix A. Collection Configuration Reference

```yaml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'node-exporter'
    static_configs:
      - targets:
          - '127.0.0.1:9100'
          - '10.100.0.198:9100'
          - '10.100.0.167:9100'
          - '10.100.0.66:9100'
```

## Appendix B. Extraction Interface

```text
Prometheus API:
http://localhost:9090/api/v1/query_range

Query parameters:
query
start
end
step
```

The historical extraction uses the API range-query endpoint. The corrected extraction also queries the underlying sample timestamp to preserve the original observation time.

## Appendix C. Dataset Record Example

The following is a structural example only; it is not a copied measurement from the historical dataset.

```csv
timestamp,node_id,metric,labels,value
<unix_timestamp>,compute001,node_load1,"instance=10.100.0.198:9100",<measured_value>
```

The actual CSV contains numeric timestamps and measured values. The example placeholders are explanatory and must not be interpreted as literal dataset values.
