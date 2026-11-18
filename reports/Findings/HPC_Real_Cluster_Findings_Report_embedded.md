# Unsupervised Anomaly Detection on a Real HPC Cluster: Results and Findings

**Predictive HPC Cluster Monitoring Using Machine Learning: Research Findings Report (real-cluster study, model generation V7)**

**Version:** 1.0, 18 November 2026
**Evidence base:** the `V7 model` package:
- the feature-engineering notebook (DuckDB, V6 features);
- the *Isolation Forest* notebook (V7);
- the *LSTM* notebook (labelled V8 in its outputs);
- 37 derived data, diagnostic and report files.

---

## Abstract

**Context.** Unsupervised anomaly detection is widely proposed for monitoring high-performance computing (HPC) systems because labelled failures are rare. However, published results are often obtained on curated or simulated data.

**Aim.** This study evaluates the approach on a real four-node HPC cluster: one head node and three 8-vCPU compute nodes on KVM virtual machines running Slurm. The cluster was instrumented with Prometheus `node_exporter` and observed for 14 days (18–31 October 2026).

**Data and features.**
- 49.6 million raw samples were converted into 80,640 node-minute observations.
- Each observation carries 28 quality-controlled features covering CPU, memory, network, disk, process, scrape-health, peer-difference and short-window z-score signals.

**Models.** Three unsupervised approaches were evaluated on a chronological 70/15/15 split:
1. a global Isolation Forest with a single global threshold (V6);
2. the same global model with per-node thresholds (V7);
3. per-node multi-horizon LSTM forecasters whose residuals act as a second detector.

**Results.**
- **Ranking against registered events was weak.** The registered events are three monitoring-service incidents covering 53 test minutes, 0.44 % of rows. Against them, the Isolation Forest's average precision was 0.013–0.023, close to chance.
- **Per-node thresholds raised recall but not precision.** Recall rose from 0.17 to 0.58 and precision stayed below 2 %. Alerts rose from 1,136 to 1,902 flagged test minutes.
- **Most unlabelled alerts followed a real but unlabelled change.** Of the 1,739 V7 alerts with no label, 76.5 % occurred after the 31 October node-exporter restart incident. After the restart, compute002 and compute003 entered a persistent degraded monitoring state:
  - collector coverage fell to 94 %;
  - runnable processes rose from about 1 to about 7;
  - scrape duration tripled.

  The event labels cover this state for only 15 minutes.
- **Pre-incident performance on the broad label was moderate.** On the compute nodes before the restart, broad-anomaly precision was 0.31, recall 0.65 and F1 0.42.
- **Every benchmark run was flagged.** All 29 labelled benchmark executions were flagged for at least one minute.
- **The LSTM forecaster did not beat a naive baseline at one minute.** At the 60-minute horizon it outperformed persistence for CPU, load and network on the compute nodes, but was much worse for disk-write and iowait. As a detector, its residuals tracked workload changes better than the Isolation Forest (benchmark precision 0.29–0.36 versus 0.06–0.15, at higher recall). They did not detect the registered monitoring incidents.

**Conclusions.** The models reliably detect *departures from the learned idle baseline*, whether caused by workloads or by monitoring-stack changes. The current event register, however, is too sparse and too narrowly windowed to measure operational fault-detection accuracy. No component yet supports a claim of failure *prediction*.

**Keywords:** high-performance computing; anomaly detection; Isolation Forest; LSTM; Prometheus; telemetry; label validity; alert burden.

---

## 1. Introduction

### 1.1 Background

**The monitoring problem.** HPC clusters generate continuous, high-dimensional telemetry, but genuine faults are rare and seldom labelled. In production systems, timestamps associated with faulty events make up only a very small fraction of the data (Molan et al., 2023). For this reason, most recent work trains models on normal operation only and flags deviations as anomalies. Examples are autoencoders (Borghesi et al., 2019), recurrent autoencoders (RUAD; Molan et al., 2023) and variational autoencoders (Prodigy; Aksar et al., 2023).

**Evaluation concerns.** Two critiques of time-series anomaly detection are central to how the results below are reported:
- **Benchmark flaws.** Many popular benchmarks suffer from triviality, unrealistic anomaly density and mislabelled ground truth (Wu & Keogh, 2021).
- **Inflated metrics.** The common *point-adjustment* evaluation protocol can make even a random anomaly score look state-of-the-art (Kim et al., 2022).

These critiques motivate the reporting choices in this study:
- the metrics are not point-adjusted;
- they are compared against chance and naive baselines;
- the label definitions are scrutinised as part of the results.

### 1.2 Research objective and questions

**Objective.** To determine how well unsupervised models trained on real cluster telemetry detect operationally relevant anomalies, and what limits their performance.

| ID | Research question |
|---|---|
| RQ1 | How accurately does an Isolation Forest trained on clean idle-period telemetry detect registered operational events and workload anomalies on unseen data? |
| RQ2 | Does calibrating a separate alert threshold per node (V7) improve detection and alert burden relative to a single global threshold (V6)? |
| RQ3 | What explains the alerts that do not coincide with any label? |
| RQ4 | Can an LSTM forecaster model the telemetry's temporal dynamics well enough to (a) forecast 1–60 minutes ahead and (b) serve as a residual-based detector? |
| RQ5 | How do the head node and the compute nodes differ in model behaviour? |

### 1.3 Contributions

1. A documented, quality-gated feature pipeline for real Prometheus telemetry. Interval-aware counter handling, collector-coverage logic and benchmark-overlap labelling are all auditable.
2. A controlled comparison of global versus per-node thresholding on a single global Isolation Forest, evaluated with row-level, event-level and alert-burden measures.
3. An error analysis showing that most "false positives" in the test period coincide with an identifiable, persistent monitoring-stack state change that the event labels do not cover.
4. An evaluation of a multi-horizon LSTM forecaster against the persistence baseline, the standard lower bound for forecasting models (Braei & Wagner, 2020).

### 1.4 Structure of the report

| Section | Content |
|---|---|
| 2 | How comparable studies report findings, and the reporting standard adopted here |
| 3 | Materials and methods |
| 4 | The dataset |
| 5 | Results |
| 6 | Interpretation of results |
| 7 | Threats to validity, using the four-category scheme of Wohlin et al. (2012) |
| 8 | Conclusions and future work |

---

## 2. Reporting Practice in Related Work

### 2.1 Reporting practice in related studies

Studies of anomaly detection on HPC telemetry typically report three kinds of result:
- **A headline metric on a held-out period:**
  - AUC for RUAD on ten months of Marconi100 data (Molan et al., 2023);
  - F1 for Prodigy on two production systems (Aksar et al., 2023).
- **A comparison against baselines and earlier methods.**
- **A deployment or operational analysis:** the Prodigy authors, for example, describe a real-system implementation alongside their offline results.

Fault-injection studies such as Netti et al. (2020) describe the injected-fault dataset in detail, because the conclusions depend on what the ground truth contains.

### 2.2 Methodological cautions from the literature

Methodological papers add cautions that shape this report:

| Caution | Source |
|---|---|
| Range-based anomalies need range-aware precision and recall, not only point metrics | Tatbul et al. (2018) |
| Point adjustment overestimates performance | Kim et al. (2022) |
| Simple baselines should be reported, because complex deep models often add little over them | Sarfraz et al. (2024) |
| Forecasting-based detectors should be checked against a naive persistence forecast | Braei & Wagner (2020) |
| Unsupervised HPC methods are vulnerable to anomalies hidden in the "normal" training data | Sencan et al. (2025) |

### 2.3 Reporting standard adopted here

Following these practices, this report:
1. describes the data and labels before the results;
2. reports threshold-free (average precision) and thresholded (precision/recall/F1) metrics, always alongside class prevalence;
3. adds event-level and alert-burden measures;
4. compares each model against a simpler alternative (global versus per-node thresholds; LSTM versus persistence);
5. analyses the errors rather than only counting them;
6. closes with a structured threats-to-validity section.

---

## 3. Materials and Methods

### 3.1 Experimental platform

**Table 3.1 – Cluster under study**

| Node | Role | vCPUs | Memory | Platform |
|---|---|---|---|---|
| headnode | Slurm controller, NFS server, monitoring | 4 | not recorded in `nodes.csv` | KVM VM, Ubuntu 22.04.5 LTS |
| compute001–003 | Slurm compute | 8 (AMD EPYC-Rome) each | 15.64 GiB each | KVM VM, Ubuntu 22.04.5 LTS, 150 GB root disk, interface `enp3s0` |

The compute nodes mount the head node's `/home/ubuntu` and `/shared` exports over NFSv4. Telemetry was scraped every 15 s by Prometheus `node_exporter` and stored in DuckDB (`raw_hpc_all`).

### 3.2 Data collection

**Table 3.2 – Raw telemetry**

| Property | Value |
|---|---|
| Raw samples | 49,616,574 |
| Metrics | 27 |
| Nodes | 4 |
| Period (UTC) | 18 Oct 2026 00:00:04 – 31 Oct 2026 23:59:58 |
| Scrape timestamps per node | 80,639–80,640 |
| Largest metric families | `node_cpu_seconds_total` (18.1 M samples); `node_scrape_collector_success` (15.8 M) |

### 3.3 Feature engineering (V6 pipeline)

The feature notebook builds features in DuckDB with explicit quality gates.

**Counter handling.**
- Counters (CPU seconds, network bytes, disk bytes, TCP retransmissions) are differenced within each full Prometheus label set and divided by the actual elapsed time.
- Resets, misaligned intervals and gaps longer than 20 s set the derived rate to `NULL` rather than to an apparently normal value.
- CPU percentages outside [0, 100] beyond floating-point tolerance block the save gate.

**Collector health.** A collector enters a node's baseline only if it is present on at least 95 % of node-up scrapes. Health fields are reported only when at least 95 % of that baseline is observed in the scrape. The NFS collector is kept separate and interpreted against the actual NFS mounts.

**Aggregation.** 15-second rows are aggregated to one-minute rows: 80,640 node-minutes, with 182 columns in the full table.

**Model inputs: 28 features.**
- Means of CPU utilisation, iowait, memory used, network RX/TX, TCP retransmissions, disk read/write, disk I/O time and in-flight I/O, and running processes.
- Four "non-zero activity" indicators.
- 1-hour deltas of memory and root-filesystem use.
- Node-down and scrape-shortfall flags.
- Collector shortfall and failed-collector counts.
- Maximum scrape duration.
- Four peer-difference features (absolute difference from the median of the other nodes).
- Two 15-minute rolling z-scores.

Seven heavy-tailed features are `log1p`-transformed.

### 3.4 Ground-truth labels

Labels are minute-level and are never used as model inputs. A leakage guard in the notebook stops execution if any label column enters the feature list.

**Table 3.3 – Label definitions (`labels_1min_v6`)**

| Label | Construction | Positive rows (all data) |
|---|---|---|
| `operational_event_window` | Minutes from 5 min before to 10 min after each of the 7 events in `events.csv` | 183 |
| `is_benchmark_active` | Minutes overlapping a label-eligible benchmark execution (29 node-level runs) | 205 |
| `is_unlabelled_stress_burst` | **Training period only:** CPU maximum ≥ 10 % or load ≥ 0.25 per core | 1,110 (training) |
| `is_any_anomaly` | Union of the three labels above | 1,444 |

**Table 3.4 – Registered events (`events.csv`)**

| Event | Node | Class | Start (UTC) | Duration | Planned |
|---|---|---|---|---|---|
| EVT001 | compute001 | service failure (systemd-journald watchdog timeout and restart) | 26 Oct 13:18:55 | 14.1 min | no |
| EVT002 | compute001 | service failure (node_exporter start-up failure, port 9100 in use) | 31 Oct 10:03:32 | point event | no |
| EVT003 | compute002 | service failure (as EVT002) | 31 Oct 10:03:47 | point event | no |
| EVT004 | compute003 | monitoring failure (`up = 0` for 15 s) | 31 Oct 10:04:04 | 0.6 min | no |
| EVT_STRESS ×3 | compute001–003 | stress test (peak CPU 100 %) | 21 Oct 19:24–19:35 | 11.8–22.5 min | yes |

**What the register lacks.**
- No event has `is_failure = 1`.
- The register contains service and monitoring incidents and planned stress tests, not node failures.

**Benchmark labels.** The benchmark audit lists 44 node-level benchmark records:
- HPL, HPCC, HemeLB, DFTB+, ASCOT5 and MPI diagnostics.
- 15 were excluded from labelling because a start or end time was missing or not inferable, the duration was zero, or the timing was disputed (HemeLB, 31 Oct).

### 3.5 Partitioning

The data were split chronologically by unique timestamp, so all four nodes share the same boundaries.

**Table 3.5 – Chronological partitions**

| Split | Rows | Period (UTC) | Registered-event minutes | Benchmark minutes | Broad-anomaly minutes |
|---|---|---|---|---|---|
| Training | 56,448 | 18 Oct 00:00 – 27 Oct 19:11 | 130 | 0 | 1,186 |
| Validation | 12,096 | 27 Oct 19:12 – 29 Oct 21:35 | **0** | 7 | 7 |
| Test | 12,096 | 29 Oct 21:36 – 31 Oct 23:59 | 53 | 198 | 251 |

The validation split contains no registered-event positives. Validation-based threshold tuning was therefore impossible. Every threshold below falls back to a quantile of clean-training scores, as specified in advance in the notebook.

### 3.6 Models

**M1 – Isolation Forest, global threshold (V6 baseline)**
- Configuration: `IsolationForest` (Liu et al., 2008) with 300 trees, `max_samples = auto` (256), all features and `random_state = 42`.
- Training data: 55,262 clean training rows. These exclude all four label types, planned maintenance and unavailable nodes.
- Score: `−score_samples`, so higher means more anomalous.
- Threshold: the 99th percentile of clean-training scores (0.6006).

**M2 – Isolation Forest, per-node thresholds (V7)**
- The same configuration is refitted.
- A separate threshold is set for each node at the 99th percentile of that node's clean-training scores.
- A validation-F1 option existed but required at least 10 positive rows from at least 2 distinct events, which the validation split did not contain.

**M3 – Per-node Isolation Forests (diagnostic):** one model per node, evaluated at four percentiles.

**M4 – Alternative unsupervised detectors (V6 benchmark):** One-Class SVM, Local Outlier Factor (novelty mode), PCA reconstruction, Gaussian mixture and a PyTorch autoencoder, all trained on the same features.

**M5 – LSTM forecaster (labelled V8 in the notebook)**
- **Architecture:** one model per node. A single-layer LSTM with 64 hidden units feeds an MLP head that predicts *changes* from the last observation (a residual or persistence skip connection).
- **Inputs and targets:** 60 minutes of history; 8 metrics predicted at horizons of 1, 15, 30 and 60 minutes.
- **Training:**
  - Huber loss, AdamW, plateau learning-rate schedule, early stopping (patience 8).
  - Activity-weighted sampling to stop the model from learning only idle flat lines.
  - Inputs clamped to ±15 standard deviations.
- **Detection rule:** a minute is flagged when the maximum absolute z-score of the 1-minute residual, across features and relative to training residuals, is at least 3.

### 3.7 Evaluation protocol

**Metrics.**
- **Threshold-free:** average precision (AP), always compared with prevalence, the chance level of AP (Saito & Rehmsmeier, 2015).
- **Thresholded:** precision, recall and F1 at the frozen thresholds.
- **Event level:** an event is "hit" if any flagged minute on that node falls inside its −5/+10-minute window.
- **Alert burden:** flagged minutes and alert episodes (consecutive flagged minutes) per node-hour.
- **Persistence rules:** an alert only after k consecutive flagged minutes.
- **Forecasting:** mean absolute error (MAE) against the persistence forecast.

**Protocol choices.**
- No point adjustment is applied.
- The notebooks state that the test period had already been inspected during V6 development. All test results are therefore *development diagnostics*, not a pristine hold-out (see Section 7).

### 3.8 Reproducibility

The V7 Isolation Forest was re-run for this report from the packaged Parquet files (scikit-learn 1.9.1). It reproduced the notebook exactly:
- identical per-node thresholds (0.54181, 0.53497, 0.52203, 0.66156);
- identical global threshold (0.60253);
- identical test flag counts (1,902) and metrics.

The supporting analyses in Sections 5.4–5.8 use this reproduction. The LSTM figures are taken from the notebook's saved outputs.

![Figure 4.1 Study design](../images/findings-v1-figure-01.png)

---

## 4. Dataset Characteristics

**Data quality.** The 1-minute dataset is complete in time: 20,160 minutes per node and no duplicate keys. The telemetry and label keys align one-to-one (80,640 matched rows).

**Activity profile.**
- The cluster was idle for most of the observation period.
- Clean training rows have a median CPU utilisation of 0.015–0.019 % on the compute nodes and 0.28 % on the head node.
- Activity is concentrated in short bursts:
  - the 21 October stress tests;
  - service incidents on 26–27 October;
  - benchmark campaigns on 28–31 October.

**Placement of activity relative to the split (Figure 4.2).**
- Training contains the stress tests and the first service incident.
- Validation contains almost no labelled activity.
- Test contains the main benchmark campaign (HemeLB, HPCC, MPI diagnostics, ASCOT5, DFTB+) and the 31 October exporter incidents.

**Class imbalance.** Positives are rare:
- registered-event minutes are 0.44 % of test rows;
- the broad anomaly label is 2.08 %;
- benchmark minutes are 1.64 %.

**Asymmetric labelling.** The training-only activity heuristic flags 1,110 training minutes as non-normal. These include a sustained high-load episode on compute001 on 27 October: 765 flagged minutes between 02:31 and 17:38 UTC, continuous until 14:17. They also include a burst on all three compute nodes at about 15:00–17:00 the same day. Neither appears in the event register. The heuristic is not applied to validation or test.

![Figure 4.2 Dataset timeline](../images/findings-v1-figure-02.png)

**Unused collectors.** A collector-profile audit found that some collectors are persistently zero or absent on these virtual machines. These collectors were excluded from health counts, not treated as failures. In clean training, `collector_shortfall_pct_mean` is constant and `failed_active_collectors_max` is near-constant, so neither feature can contribute to the fitted model.

---

## 5. Results

### 5.1 Node heterogeneity of anomaly scores

**Finding 1 – The head node has a different "normal".** Clean-training score distributions differ systematically between node roles (Figure 5.1):
- the head node's median score (0.460) and 99th percentile (0.662) are well above those of the compute nodes (medians 0.357–0.383; 99th percentiles 0.522–0.542);
- a single global threshold (0.603) therefore sits above every compute node's own 99th percentile and below the head node's.

This explains the V6 behaviour: on the test period, the head node accounted for 579 of 1,136 global-threshold alerts (19.1 % of its minutes).

![Figure 5.1 Score distributions](../images/findings-v1-figure-03.png)

### 5.2 Global versus per-node thresholds

**Table 5.1 – Held-out test performance (12,096 rows; development diagnostic)**

| Target (prevalence) | Model | Flagged | AP | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Registered-event window (0.44 %) | V6 global threshold | 1,136 | 0.023 | 0.008 | 0.170 | 0.015 |
| | V7 model, global threshold | 1,030 | 0.013 | 0.009 | 0.170 | 0.017 |
| | **V7 per-node thresholds** | 1,902 | 0.013 | 0.016 | **0.585** | 0.032 |
| Broad anomaly (2.08 %) | V6 global threshold | 1,136 | 0.062 | 0.063 | 0.283 | 0.102 |
| | V7 model, global threshold | 1,030 | 0.059 | 0.068 | 0.279 | 0.109 |
| | **V7 per-node thresholds** | 1,902 | 0.059 | **0.086** | **0.649** | **0.151** |
| Benchmark active (1.64 %) | V7 model, global threshold | 1,030 | 0.051 | 0.059 | 0.308 | 0.099 |
| | **V7 per-node thresholds** | 1,902 | 0.051 | 0.069 | **0.667** | 0.126 |

Per-node AP is not repeated in the table because the scores are shared: thresholds do not change ranking.

**Finding 2 – Per-node thresholds raise recall and redistribute alerts, but do not make the detector precise.**
- **Recall.** Per-node calibration roughly tripled recall on every target, and broad-anomaly F1 rose from 0.10 to 0.15.
- **Alert volume.** It also raised flagged test minutes from 1,030 to 1,902 (15.7 %).
- **Distribution across nodes.** Head-node alerts fell (249), while compute-node alerts increased.
- **Ranking quality.** Against registered events, AP stayed between 0.013 and 0.023 for all variants, i.e. 3–5 times the 0.0044 prevalence.

**Diagnostic sweep (Figure 5.2).** The V6 diagnostic sweep across percentiles shows the same trade-off:
- per-node thresholds give more recall at every percentile, at the cost of more alerts;
- precision never exceeds 4.5 % for any strategy;
- separately trained per-node models (M3) did not help: at the 99th percentile, mean per-node AP was 0.050, precision 0.012 and recall 0.547.

![Figure 5.2 Threshold sensitivity](../images/findings-v1-figure-04.png)

### 5.3 Event-level detection

**Table 5.2 – Event-level results, V7 per-node thresholds (window −5 to +10 min around each event)**

| Event | Split | Node | Window minutes | Flagged (per-node) | Flagged (global) | First flag relative to start | Peak score / threshold |
|---|---|---|---|---|---|---|---|
| EVT_STRESS (compute002) | train | compute002 | 40 | 20 | 18 | −1 min | 0.775 / 0.535 |
| EVT_STRESS (compute001) | train | compute001 | 29 | 11 | 9 | 0 min | 0.761 / 0.542 |
| EVT_STRESS (compute003) | train | compute003 | 29 | 12 | 8 | 0 min | 0.771 / 0.522 |
| EVT001 journald watchdog | train | compute001 | 32 | 17 | 17 | −1 min | 0.674 / 0.542 |
| EVT002 exporter restart | test | compute001 | 18 | 5 | 2 | 0 min | 0.767 / 0.542 |
| EVT003 exporter restart | test | compute002 | 18 | 13 | 4 | 0 min | 0.753 / 0.535 |
| EVT004 exporter restart / `up = 0` | test | compute003 | 17 | 13 | 3 | −1 min | 0.786 / 0.522 |

**Finding 3 – Every registered event was flagged within its window, in the same minute the event began.**
- All seven registered events were flagged; the first flag fell within ±1 minute of the event start.
- The events seen during training (stress tests, EVT001) are in-sample: they were excluded from fitting, but they shaped the clean-row selection.
- On the test period, all three incidents were hit under every persistence rule tested (k = 1–5; Figure 5.7). With k = 5, however, the hits come from the sustained post-restart state described in Section 5.5, not from the incident minute itself.
- These are *detections at onset*, not predictions. No alert preceded any event by more than one minute.

### 5.4 Per-node results and alert burden

**Table 5.3 – V7 per-node test results (50.4 h per node)**

| Node | Threshold | Flag rate (val → test) | Registered-event P / R | Broad-anomaly P / R / AP | Episodes per hour | Flagged minutes per hour |
|---|---|---|---|---|---|---|
| compute001 | 0.5418 | 1.2 % → 9.3 % | 0.018 / 0.28 | 0.167 / 0.56 / 0.153 | 2.42 | 5.58 |
| compute002 | 0.5350 | 2.1 % → 19.6 % | 0.022 / 0.72 | 0.094 / 0.67 / 0.114 | 3.33 | 11.77 |
| compute003 | 0.5220 | 1.5 % → 25.8 % | 0.017 / 0.76 | 0.077 / 0.72 / 0.103 | 2.74 | 15.46 |
| headnode | 0.6616 | 3.7 % → 8.2 % | no positives | no positives | 2.22 | 4.94 |

**Finding 4 – Test alert rates are 8–26 times the 1 % design rate, while validation rates stayed at 1.2–3.7 %.**
- The test period produced 540 alert episodes. Half of them (273) were single isolated minutes.
- Requiring persistence reduced the burden substantially (Figure 5.7):
  - k = 3 cut episodes from 2.68 to 0.94 per node-hour;
  - k = 5 cut them to 0.48 per node-hour.
- The cost of persistence was minute-level recall:
  - registered-event recall fell from 0.58 to 0.36 at k = 5;
  - benchmark recall fell from 0.67 to 0.19 at k = 5.

![Figure 5.7 Persistence](../images/findings-v1-figure-05.png)

### 5.5 What the unlabelled alerts are

**Context of the alerts.** Of the 1,902 V7 test alerts:
- 163 fall inside a registered-event or benchmark window;
- the other **1,739 are unlabelled**.

Figure 5.4 breaks these down by context, and Figures 5.3 and 5.5 show the mechanism.

**Finding 5 – A persistent state change after the exporter-restart incident accounts for 76.5 % of unlabelled alerts.**

**What changed.** At 10:03–10:04 UTC on 31 October, node_exporter restarts were recorded on all three compute nodes (EVT002–EVT004). From that minute, compute002 and compute003 entered a state that persisted until the end of the data:

| Measure | Before restart | After restart |
|---|---|---|
| Collectors observed | 34 of 34 (100 %) | 32 of 34 (94.1 %) |
| Mean runnable processes, compute002 | 1.09 | 7.47 |
| Mean runnable processes, compute003 | 1.07 | 7.21 |
| Mean scrape duration | 0.014 s | 0.047–0.049 s |

compute001 and the head node did not change in this way. Their mean runnable processes moved only slightly (compute001: 1.06 → 1.36).

**Effect on the alerts.**
- The model scores this state as anomalous throughout (Figure 5.3).
- 1,331 of the 1,739 unlabelled alerts (76.5 %) fall after 10:00 on 31 October.
- On compute002 and compute003, 54 % and 75 % of post-restart unlabelled minutes are flagged, against 4.3–5.0 % before the restart.
- Per-alert feature attribution (Figure 5.6) confirms that `node_procs_running` is the dominant deviating feature in 65–68 % of these nodes' unlabelled alerts.

**Effect on the labels.** The registered-event label covers only 15 minutes of this state. The rest is therefore counted as "false positive" by construction.

**Other unlabelled alerts.**
- **Busy minutes.** 286 of the unlabelled alerts (16 %) occur in minutes with clear activity (CPU ≥ 10 % or load ≥ 0.25 per core). These minutes would have been excluded as non-normal under the training-period heuristic, which was not applied to the test labels. Plausible sources are benchmark runs excluded from labelling because their timing was missing (for example HPL job 27 and the additional HPL runs of 30 October); the timing data do not allow this to be confirmed.
- **Head node.** Its unlabelled alerts are driven almost entirely (98 %) by `root_fs_used_delta_1h`: hourly growth of the root filesystem, which is larger and more variable in the test period than in training (95th percentile 0.57 versus 0.06 percentage points per hour).

![Figure 5.3 Test timeline](../images/findings-v1-figure-06.png)

![Figure 5.4 Alert composition](../images/findings-v1-figure-07.png)

![Figure 5.5 Regime change](../images/findings-v1-figure-08.png)

![Figure 5.6 Feature attribution](../images/findings-v1-figure-09.png)

**Sensitivity analysis.** The labels do not cover the post-restart state, so Table 5.4 reports the V7 compute-node results under two alternative readings. These are sensitivity checks, not replacement results.

**Table 5.4 – Label-sensitivity analysis (V7, compute nodes)**

| Evaluation | Rows | Positives | Precision | Recall | F1 | AP |
|---|---|---|---|---|---|---|
| Whole test period, broad label (as reported) | 9,072 | 251 | 0.099 | 0.649 | 0.171 | 0.115 |
| Test period **before** 31 Oct 10:00, broad label | 6,552 | 202 | 0.310 | 0.649 | 0.420 | 0.264 |
| Whole test period, post-restart state on compute002/003 counted as anomalous | 9,072 | 1,899 | 0.740 | 0.644 | 0.689 | 0.659 |

**Finding 6 – Measured precision depends heavily on how the post-incident state is labelled.**
- Before the incident, the detector's precision for activity anomalies is about 0.31 at a recall of 0.65.
- If the persistent degraded monitoring state is accepted as anomalous, precision rises to 0.74.
- Which reading is correct is an operational judgement that the current register does not record.

### 5.6 Workload-dependent behaviour

**Table 5.5 – V7 detection of labelled benchmark executions**

| Application | Split | Node-level runs | Benchmark minutes | Flagged minutes | Highest score |
|---|---|---|---|---|---|
| HemeLB (jobs 17, 23–26) | test | 15 | 159 | 94 (59 %) | 0.720 |
| HPCC (job 28, N = 47,040) | test | 3 | 21 | 21 (100 %) | 0.753 |
| MPI diagnostics (job 21) | test | 3 | 12 | 12 (100 %) | 0.701 |
| ASCOT5 (jobs 29, 31) | test | 2 | 2 | 2 (100 %) | 0.713 |
| DFTB+ (job 30) | test | 2 | 4 | 3 (75 %) | 0.725 |
| DFTB+, HPCC, ASCOT5 (jobs 9, 10, 13, 15) | validation | 4 | 7 | 7 (100 %) | 0.724 |

**Finding 7 – Every one of the 29 labelled benchmark executions was flagged for at least one minute.**
- Short, intense jobs were flagged in every minute: HPCC, MPI diagnostics and ASCOT5.
- The long HemeLB runs (15–30 minutes) were flagged in 59 % of their minutes.
- The model was trained on idle periods, so it treats legitimate scientific workloads as anomalous. This behaviour is useful for workload detection, but it means a workload alert is not a fault alert.

### 5.7 Comparison of unsupervised algorithms

The V6 benchmark trained six detectors on the same features, each with its own training 99th-percentile threshold.

**Table 5.6 – Alert-rate stability of six unsupervised detectors**

| Algorithm | Train time (s) | Validation flag rate | Test flag rate |
|---|---|---|---|
| Isolation Forest | 2.46 | 0.90 % | **6.74 %** |
| One-Class SVM | 6.38 | 1.95 % | 25.98 % |
| LOF (novelty) | 7.27 | 1.71 % | 24.99 % |
| PCA reconstruction | 0.06 | 1.98 % | 25.61 % |
| Gaussian mixture | 4.05 | 1.94 % | 25.39 % |
| Autoencoder | 30.28 | 1.75 % | 25.87 % |

**Finding 8 – All six detectors held their design rate on validation but over-alerted on test; the Isolation Forest degraded least.**
- On validation, all six stayed near the 1 % design rate (0.9–2.0 %).
- On test, the five alternatives flagged about 25 % of minutes, against 6.7 % for the Isolation Forest.
- The benchmark recorded flag rates and mean scores only. It cannot rank the methods by detection accuracy, but it shows the Isolation Forest is the least sensitive to the test-period distribution shift.

![Figure 5.8 Algorithm benchmark](../images/findings-v1-figure-10.png)

### 5.8 LSTM forecasting and residual detection

**Training.** The per-node LSTMs trained on 13,993 windows each and stopped early after 16–20 epochs. Best validation Huber losses were:
- compute001: 0.0073;
- compute002: 0.0102;
- compute003: 0.0027;
- headnode: 0.0306.

**Finding 9 – At 1 minute ahead the LSTM is worse than the persistence forecast. At 60 minutes it adds skill for CPU, load and network on compute nodes.**

*1-minute horizon:*
- Test MAE for CPU utilisation was 1.9–3.9 percentage points, against 0.95–1.0 for persistence (103–293 % worse).
- Disk write and iowait errors were worse by one to two orders of magnitude.

*60-minute horizon:*
- The LSTM beat persistence on the compute nodes for network receive (32–44 % lower MAE), load per core (7–27 %) and CPU (2–33 %).
- It remained far worse for disk write and iowait.
- On the head node it was much worse for memory (−442 %) but better for disk read, disk write and iowait (22–34 %).

*Distribution shift:* validation MAE was much lower than test MAE (CPU 0.03–0.29 versus 1.9–3.9 at 1 minute), indicating that the benchmark-heavy test period lies outside the training distribution.

![Figure 5.9 LSTM skill](../images/findings-v1-figure-11.png)

**Table 5.7 – LSTM residual detector (3σ), test period**

| Node | Flags | Benchmark P / R / AP | Broad-anomaly P / R / AP | Registered-event P / R |
|---|---|---|---|---|
| compute001 | 192 | 0.318 / 0.924 / 0.234 | 0.318 / 0.726 / 0.212 | 0.000 / 0.000 |
| compute002 | 180 | 0.356 / 0.970 / 0.266 | 0.372 / 0.798 / 0.258 | 0.017 / 0.167 |
| compute003 | 218 | 0.289 / 0.955 / 0.234 | 0.303 / 0.795 / 0.220 | 0.014 / 0.176 |
| headnode | 46 | no positives | no positives | no positives |

**Finding 10 – As a detector, the LSTM residual outperforms the Isolation Forest on workload anomalies with far fewer alerts, but it does not detect the registered incidents (Figure 5.10).**
- **Alert volume.** It raised 590 compute-node flags, against 1,653 for V7.
- **Workload anomalies.** It achieved benchmark precision of 0.29–0.36 at recall 0.92–0.97, against 0.06–0.15 precision at recall 0.64–0.71 for V7.
- **Registered incidents.** Its registered-event recall was 0–0.18. Its forecasts adapt to the new state within the 60-minute input window, so the post-restart shift does not produce persistent residuals.
- **Unused early-warning score.** The notebook also calibrates a 60-minute early-warning score but never evaluates it on the test split.

![Figure 5.10 IF vs LSTM](../images/findings-v1-figure-12.png)

### 5.9 Head-node findings

**Finding 11 – The head node needs role-specific labels. Against security labels, the Isolation Forest is sensitive and the LSTM is more precise.**

The head node has no registered operational events in the test period. Both notebooks therefore evaluated it against a separate head-node label file (`headnode_event_labels_v9`). That file is **not included** in the package, so these figures are taken from the notebook outputs and could not be re-verified here.

| Head-node label | Isolation Forest (249 alerts): P / R / AP | LSTM residual (46 alerts): P / R / AP |
|---|---|---|
| SSH brute force (24 min) | 0.096 / 1.000 / 0.297 | 0.283 / 0.650 / 0.256 |
| Admin session active (145) | 0.112 / 0.193 / 0.105 | 0.391 / 0.128 / 0.117 |
| apt-daily (6) | 0.008 / 0.333 / 0.013 | 0.043 / 0.333 / 0.035 |
| Routine maintenance (7) | 0.008 / 0.286 / 0.012 | 0.043 / 0.286 / 0.030 |
| Novelty event (153) | 0.120 / 0.196 / 0.111 | 0.435 / 0.134 / 0.132 |

The Isolation Forest flagged every SSH brute-force minute. The LSTM detected 65 % of them with three times the precision.

![Figure 5.11 Headnode labels](../images/findings-v1-figure-13.png)

### 5.10 Summary of findings

**Table 5.8 – Findings, evidence and implications**

| # | Finding | Key evidence | Implication |
|---|---|---|---|
| F1 | Head and compute nodes have different score baselines | Head-node q99 0.662 vs 0.522–0.542 | Use role-specific calibration |
| F2 | Per-node thresholds raise recall, not precision | Event recall 0.17 → 0.58; precision < 0.02 | Thresholding alone cannot fix weak ranking |
| F3 | All registered events flagged at onset | 7/7 events; first flag at −1 to 0 min | Detection, not prediction |
| F4 | Test alert rates far above design rate | 9–26 % vs 1 %; 540 episodes in 50 h | Distribution shift; persistence rules needed |
| F5 | Most unlabelled alerts follow a real state change | 76.5 % after 31 Oct 10:00; collectors 34 → 32, processes ~1 → ~7 | Labels too narrow; alerts partly genuine |
| F6 | Precision is label-dependent | 0.10 (as labelled) / 0.31 (pre-incident) / 0.74 (state labelled) | Fix labels before comparing models |
| F7 | Workloads are reliably flagged | 29/29 runs flagged | Need scheduler context to separate jobs from faults |
| F8 | Isolation Forest is the most shift-robust of six detectors | Test flag rate 6.7 % vs about 25 % | Keep the Isolation Forest as the baseline |
| F9 | LSTM is worse than persistence at 1 minute; useful at 60 minutes for some metrics | CPU 1-min MAE −103 to −293 %; network 60-min +32–44 % | Forecasting is not yet ready for prediction |
| F10 | LSTM residuals detect workloads more precisely | Precision 0.29–0.36 vs 0.06–0.15 | Candidate for a fused detector |
| F11 | Head node needs its own labels | SSH brute force: IF recall 1.0; LSTM precision 0.28 | Separate head-node security and operations stream |

---

## 6. Interpretation of Results

### 6.1 What the models actually detect

**What the scores track.** Taken together, the results show that the models detect *departure from the idle baseline learned during 18–27 October*:
- **Benchmarks:** every benchmark was flagged.
- **Stress tests:** every stress test was flagged.
- **Monitoring-stack change:** a change of state after the monitoring incident was flagged for hours.
- **Rare head-node activity:** novel head-node activity, such as an SSH brute-force episode, was flagged.

These are genuine anomalies in the statistical sense. Most of them are not faults.

**Why precision is low.** Low precision against the registered-event label is therefore not primarily a modelling failure. It reflects a mismatch between what the label measures (15-minute windows around three service incidents) and what the detector measures (any persistent departure from idle behaviour). This is a construct-validity problem of the kind highlighted by Wu and Keogh (2021) for mislabelled benchmarks, and it is why Section 5.5 analyses the errors in detail rather than reporting F1 alone.

### 6.2 Per-node calibration

**What it fixes.** The V7 hypothesis was that uneven V6 alert rates were caused by node-specific score distributions. That hypothesis is confirmed for the head node: its normal scores are systematically higher, and a global threshold over-alerts on it.

**What it does not fix.** Per-node thresholds do not create separation that the score does not have. Average precision is unchanged by construction, and lowering compute-node thresholds increased alert volume.

**Per-node models.** The diagnostic per-node models (M3) gave no better ranking.

**Answer to RQ2.** The answer is therefore mixed:
- per-node calibration is necessary for fair alerting across node roles;
- it is not sufficient for accurate detection.

### 6.3 Distribution shift and alert burden

**Size of the shift.** Validation flag rates stayed close to the design rate, but test rates were an order of magnitude higher. Two separate shifts explain this:
- the test period contains most of the cluster's benchmark activity;
- it also contains the post-incident monitoring state.

**Algorithm comparison.** All six unsupervised algorithms degraded similarly, and the Isolation Forest degraded least. This is consistent with the finding of Sarfraz et al. (2024) that more complex models often add little over simple baselines.

**Operational cost.** Single-minute alerts make up half of all episodes, so a persistence rule of k = 3 is a minimum requirement for operational use.

### 6.4 Forecasting versus detection

**Forecasting.** The LSTM's failure to beat persistence at 1 minute is expected for telemetry dominated by flat idle periods and abrupt job starts. The persistence forecast is a strong baseline at short horizons and should always be reported (Braei & Wagner, 2020). Its 60-minute skill for CPU, load and network on the compute nodes is the first evidence in this project of predictable temporal structure.

**Detection.** The residual detector behaves differently from the Isolation Forest:
- **Tracks onsets.** It responds to *changes in dynamics*, such as the start of a job, rather than to unusual levels. This gives it higher precision for workload onsets.
- **Misses sustained states.** It cannot see sustained state changes once its 60-minute input window has adapted to them.

This complementarity supports an alert-fusion design rather than a choice between the two models, as the LSTM notebook itself anticipates and as Hundman et al. (2018) propose for spacecraft telemetry.

### 6.5 Comparison with published results

**Headline numbers.** Published unsupervised HPC detectors report:
- AUC around 0.77 (RUAD on Marconi100; Molan et al., 2023);
- F1 up to 0.95 (Prodigy; Aksar et al., 2023).

**Why the numbers are not comparable.** Those studies use months of data from hundreds of nodes, and anomalies labelled either through injection campaigns or through operator-recorded node states. This study has 14 days, four nodes and three test incidents. The numbers are therefore not directly comparable, and the low precision here should not be read as evidence that the methods fail.

**What agrees.** The pattern does agree with the literature:
- Clean-training assumptions matter. Sencan et al. (2025) show that contamination of "normal" data degrades unsupervised HPC detectors. Here, the 27 October high-load episode survived into the training set only because a heuristic, not the register, excluded it.
- Rigorous, non-adjusted evaluation reveals much weaker performance than point-adjusted reporting would suggest (Kim et al., 2022).

### 6.6 Implications

**For monitoring practice.**
1. Treat Isolation Forest alerts as *deviation-from-baseline* signals and route them by context:
   - scheduler allocation (job running or not);
   - monitoring health (collector coverage, scrape duration);
   - head-node security events.
2. Monitor the monitoring stack explicitly. The most persistent anomaly in the data was the monitoring system itself changing state after a restart. That change is operationally important: two collectors were silently lost on two nodes.

**For research.**
1. Extend event labels to cover the full duration of an incident's consequences, not a fixed −5/+10-minute window.
2. Apply the activity heuristic consistently across all splits.
3. Recover the timing of excluded benchmark runs.

---

## 7. Threats to Validity

Threats are grouped using the four categories of Wohlin et al. (2012).

**Construct validity: do the measures capture the intended concept?**
- **Not failures.** The registered events are service and monitoring incidents, not node failures (`is_failure = 0` for all). "Failure prediction" cannot be measured with this register.
- **Fixed window.** The −5/+10-minute window does not match the actual duration of the incidents' effects (Section 5.5).
- **Inconsistent broad label.** The broad label is constructed differently in training (with the activity heuristic) and in test (without it), so "false positives" in test include activity that would count as non-normal in training.
- **Excluded benchmarks.** Fifteen benchmark records were excluded for missing timing, leaving some real workload unlabelled.

**Internal validity: are the observed effects caused by what is claimed?**
- **Inspected test period.** The test period had already been inspected during V6 development, as the notebooks state, so V7 design choices may be informed by it.
- **Empty validation split.** The validation split contained no registered-event positives, so no threshold could be tuned on validation labels.
- **Confounded split.** The split boundary places most benchmarks and the exporter incident in the test period. Model behaviour on test is therefore confounded with a change of regime.

**External validity: do the results generalise?**
- **Scale.** Four virtual nodes and 14 days is very small relative to production studies.
- **Platform.** Hardware sensors are not exposed to the guest virtual machines, so thermal and hardware faults cannot be observed.
- **Scope.** The results may not transfer to bare-metal or larger clusters.

**Conclusion validity: are the statistical conclusions sound?**
- **Small samples.** Three test incidents and 53 positive minutes give very wide uncertainty. Event-level results (for example 3/3 hits) carry little statistical weight.
- **Single runs.** Each model was trained once with a fixed seed. No variance across seeds or time periods was estimated.
- **Unverified head-node results.** These rely on a label file that is not in the package and could not be independently verified.

**Mitigations already in place.**
- quality-gated feature construction;
- a leakage guard on the feature list;
- chronological, timestamp-aligned splits;
- thresholds taken only from clean-training scores;
- exact reproduction of the V7 results for this report.

---

## 8. Conclusions and Future Work

### 8.1 Answers to the research questions

**RQ1 – Detection accuracy.**
- **Registered events.** Against registered operational events, the Isolation Forest's ranking is weak (AP 0.013–0.023 at 0.44 % prevalence; precision below 2 %). It nevertheless flagged all seven events within ±1 minute of onset.
- **Workload anomalies.** All 29 labelled benchmark runs were flagged. Before the 31 October incident, compute-node precision and recall for the broad label were 0.31 and 0.65.

**RQ2 – Per-node thresholds.** They correct the head-node bias and roughly triple recall (0.17 → 0.58 for registered events), but do not improve precision or ranking. Alert volume also rises.

**RQ3 – Unlabelled alerts.**
- **Post-incident state.** 76.5 % follow a persistent, real change in the monitoring stack on compute002 and compute003 after the 31 October exporter restarts: two collectors lost, more runnable processes and slower scrapes. The labels do not cover this state.
- **Busy minutes.** 16 % fall in unlabelled busy minutes.
- **Head node.** Head-node alerts are dominated by root-filesystem growth.

**RQ4 – LSTM.**
- **Forecasting.** At 1 minute the LSTM forecast is worse than persistence. At 60 minutes it shows modest skill for CPU, load and network on the compute nodes.
- **Detection.** As a residual detector it identifies workload changes with higher precision than the Isolation Forest (0.29–0.36 versus 0.06–0.15). It does not detect the registered incidents or sustained state changes.

**RQ5 – Head node versus compute nodes.**
- **Score baseline.** The head node has a higher and more variable normal score and requires its own threshold and its own labels.
- **Security events.** Against SSH brute-force activity, the Isolation Forest is sensitive (recall 1.0) and the LSTM is more precise (0.28 versus 0.10).

### 8.2 Overall conclusion

**Achieved.** The study delivers a reproducible, quality-controlled pipeline. It shows that unsupervised models trained on real cluster telemetry reliably detect departures from normal behaviour: workloads, stress, monitoring-stack changes and head-node security activity.

**Not yet achieved.** The study does not demonstrate fault detection with operationally acceptable precision, or any failure prediction.

**The main constraint.** The binding constraint is the ground truth: a sparse, narrowly windowed event register in which no event is a failure. Improving the labels is a precondition for any further model comparison.

### 8.3 Recommendations and future work

1. **Label repair.**
   - Extend the event register to record each incident's full impact period (for example the post-restart state of compute002 and compute003).
   - Apply the activity heuristic to all splits.
   - Recover the timing of the 15 excluded benchmark runs from Slurm accounting.
2. **Context-aware alerting.**
   - Join Slurm allocation data to every alert.
   - Treat collector-coverage and scrape-duration changes as a separate monitoring-health detector.
3. **Fusion.**
   - Combine the Isolation Forest (level anomalies) with LSTM residuals (dynamic anomalies).
   - Evaluate the fused detector under a persistence rule of k ≥ 3.
4. **Prospective evaluation.**
   - Freeze V7 and evaluate it on a new, uninspected period.
   - Include planned fault injections of at least 10–15 minutes, labelled with explicit start and end times.
5. **Statistical robustness.** Repeat training across seeds and rolling time windows, and report confidence intervals for AP and event recall.
6. **Prediction study.** Evaluate the LSTM's 60-minute early-warning score on held-out data, which the current notebook does not do, before making any failure-prediction claim.

---

## References

1. Aksar, B., Sencan, E., Schwaller, B., Aaziz, O., Leung, V. J., Brandt, J., Kulis, B., Egele, M., & Coskun, A. K. (2023). Prodigy: Towards unsupervised anomaly detection in production HPC systems. In *Proceedings of SC '23: International Conference for High Performance Computing, Networking, Storage and Analysis*. ACM.
2. Borghesi, A., Bartolini, A., Lombardi, M., Milano, M., & Benini, L. (2019). Anomaly detection using autoencoders in high performance computing systems. *Proceedings of the AAAI Conference on Artificial Intelligence*, 33(01), 9428–9433. https://doi.org/10.1609/aaai.v33i01.33019428
3. Braei, M., & Wagner, S. (2020). Anomaly detection in univariate time-series: A survey on the state-of-the-art. *arXiv:2004.00433*. https://arxiv.org/abs/2004.00433
4. Hundman, K., Constantinou, V., Laporte, C., Colwell, I., & Soderstrom, T. (2018). Detecting spacecraft anomalies using LSTMs and nonparametric dynamic thresholding. In *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 387–395). https://doi.org/10.1145/3219819.3219845
5. Kim, S., Choi, K., Choi, H.-S., Lee, B., & Yoon, S. (2022). Towards a rigorous evaluation of time-series anomaly detection. *Proceedings of the AAAI Conference on Artificial Intelligence*, 36(7). https://doi.org/10.1609/aaai.v36i7.20680
6. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. In *Proceedings of the Eighth IEEE International Conference on Data Mining* (pp. 413–422). https://doi.org/10.1109/ICDM.2008.17
7. Molan, M., Borghesi, A., Cesarini, D., Benini, L., & Bartolini, A. (2023). RUAD: Unsupervised anomaly detection in HPC systems. *Future Generation Computer Systems*, 141. https://doi.org/10.48550/arXiv.2208.13169
8. Netti, A., Kiziltan, Z., Babaoglu, O., Sîrbu, A., Bartolini, A., & Borghesi, A. (2020). A machine learning approach to online fault classification in HPC systems. *Future Generation Computer Systems*, 110, 1009–1022. https://doi.org/10.1016/j.future.2019.11.029
9. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
10. Sarfraz, M. S., Chen, M.-Y., Layer, L., Peng, K., & Koulakis, M. (2024). Position: Quo vadis, unsupervised time series anomaly detection? In *Proceedings of the 41st International Conference on Machine Learning (ICML)*. https://arxiv.org/abs/2405.02678
11. Sencan, E., et al. (2025). Refine: A robust approach to unsupervised anomaly detection for production HPC systems. In *ISC High Performance 2025*.
12. Tatbul, N., Lee, T. J., Zdonik, S., Alam, M., & Gottschlich, J. (2018). Precision and recall for time series. In *Advances in Neural Information Processing Systems 31* (pp. 1920–1930).
13. Wohlin, C., Runeson, P., Höst, M., Ohlsson, M. C., Regnell, B., & Wesslén, A. (2012). *Experimentation in software engineering*. Springer. https://doi.org/10.1007/978-3-642-29044-2
14. Wu, R., & Keogh, E. J. (2021). Current time series anomaly detection benchmarks are flawed and are creating the illusion of progress. *IEEE Transactions on Knowledge and Data Engineering*. https://doi.org/10.1109/TKDE.2021.3112126

---

## Appendix A: Reproducibility and provenance

| Item | Detail |
|---|---|
| Feature pipeline | `Feature engineering/HPC_Feature_Engineering_DuckDB_v6.ipynb`. Cells 1–23 were executed; the save-manifest cell later raised `NameError: ENVIRONMENT_SNAPSHOT` after the Parquet outputs had been written |
| Model inputs | `model_input_1min_v6.parquet` (80,640 × 30), `labels_1min_v6.parquet` (80,640 × 11) |
| V6 baseline | `pipeline_run_manifest.json`, `isolation_forest_metrics_v6.csv`, `v6_baseline_report/` |
| V6 diagnostics | `diagnostics_v6/` (threshold sensitivity, per-node models, persistence, false-positive context) |
| V7 | `Isolation Forest.ipynb`. Reproduced exactly from the packaged Parquet files (scikit-learn 1.9.1) |
| LSTM | `LTSM.ipynb`. Results taken from the saved notebook outputs (PyTorch, CPU) |
| Not included in package | `headnode_event_labels_v9.parquet`, `v7_per_node_threshold_report/`, model bundles |
| Supporting analyses | `analysis/repro_v7.py`, `analysis/analyse.py`, `analysis/figs.py` (event windows, alert episodes, context decomposition, feature attribution, sensitivity analysis) |
