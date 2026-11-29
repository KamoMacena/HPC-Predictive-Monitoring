# Predictive HPC Cluster Monitoring: Integrated Research Findings from Synthetic and Real-Cluster Experiments

**Project:** Predictive HPC Cluster Monitoring Using Machine Learning  
**Evidence tracks:** 12-node synthetic reference dataset (July–September 2026); real KVM-hosted Mini-HPC cluster (18–31 October 2026); November 2026 controlled interventions; held-out validation of the deployed system (29 November 2026).  
**Reporting principle:** Results from the synthetic reference dataset and the real Mini-HPC cluster are reported separately. Synthetic multi-hour warning times are not represented as real-cluster results.

---

## Abstract

**Context.** HPC monitoring requires both detection of unusual operating behaviour and assessment of whether developing patterns can provide advance warning of failures. This report brings together two complementary but distinct experimental tracks from the Predictive HPC Cluster Monitoring project: a controlled synthetic-reference evaluation and a real-cluster evaluation using Prometheus telemetry from the project’s KVM-hosted Slurm environment.

**Synthetic reference evaluation.** The supplied dataset contains 317,952 five-minute readings from 12 simulated compute nodes across July–September 2026, with 13 telemetry features and labelled fault events. Six detector configurations were trained on July normal readings, calibrated on August and evaluated once on the held-out September period. The Isolation Forest achieved average precision 0.914, F1 0.842 (precision 0.836; recall 0.848) and a 0.97% normal-reading alert rate. It detected all 72 observable September fault incidents. In the event-based early-warning evaluation, it warned before all 36 gradually developing failures, with class-specific median response times of 213–393 minutes and individual response times of 115–495 minutes. Six instantaneous rack power-loss incidents had no observable telemetry precursor and were identified at onset by the telemetry-loss rule, not predicted in advance. These multi-hour results are **synthetic-dataset results**.

**Real-cluster evaluation.** The October observation window covered 18–31 October 2026 (14 calendar days). Prometheus collected 49,616,574 raw samples across 27 metrics. A DuckDB quality-control and feature-engineering pipeline produced 80,640 one-minute observations across one Slurm head node and three compute nodes, represented by 28 engineered features. The real-cluster evaluation examined Isolation Forest V6/V7, five alternative unsupervised detectors, per-node multi-horizon LSTM V8 forecasters and an ARIMA model of the hourly mean compute-node anomaly score.

**Real-cluster results.** Node-specific calibration increased registered-event sensitivity from 0.17 to 0.58 and balanced accuracy from 0.54 to 0.72. The real-cluster detector generated at least one alert in each of seven registered operational event windows and each of 29 verified workload runs. The LSTM improved forecasts for selected telemetry variables at 60 minutes, but these telemetry forecasts are not themselves failure predictions. The analysis also identified a persistent monitoring-state change on two compute nodes after the 31 October exporter-restart incident; the available telemetry does not establish causation.

**Held-out validation of the deployed system.** The deployed dashboard uses the V14 detector, which combines per-node rarity checks with explicit rules for resource limits, memory surges, pressure stalls, file-descriptor leaks and time-to-exhaustion forecasts; it is the only learned model that opens incidents. On 29 November 2026, with every model fingerprinted and locked, three experiments were run on separate nodes: a slow memory leak to an out-of-memory kill, a file-descriptor leak to a crash, and a demanding healthy job. V14 warned **35.6 minutes** before the out-of-memory kill, with a time-to-95% forecast accurate to 2 minutes, and **20.5 minutes** before the descriptor-leak crash. Static rules warned 1.6–4.6 minutes before the memory failure and missed the descriptor leak. The healthy job raised no incident. The dashboard showed the warning 34 minutes ahead, but e-mail (P1 only) reached the administrator 2 minutes ahead. Over a benchmark week the administrator received about 14 dashboard incidents and 2.4 e-mailed incidents a day.

**Conclusion.** The project demonstrated event-based failure early warning on a labelled synthetic reference dataset (hours ahead), anomaly detection and telemetry forecasting on the real Mini-HPC cluster, and, on two held-out injected gradual failures, a real-cluster early warning of 20–36 minutes. The real-cluster warning times are of a different scale from the synthetic ones and rest on two events, so synthetic warning times are not transferred to real operations.

**Keywords:** high-performance computing; failure early warning; anomaly detection; Isolation Forest; LSTM; telemetry forecasting; Prometheus; synthetic reference dataset; virtualisation.

---

## 1. Introduction

### 1.1 Background

**The monitoring problem.** As HPC and cloud-hosted clusters grow, failures and performance anomalies become more costly. Proactive monitoring therefore becomes essential to fault-tolerance management (Mohammed et al., 2019).

**Unsupervised approaches.** In production systems, labelled failures are scarce. Timestamps associated with faulty events make up only a small fraction of monitoring data (Molan et al., 2023). Research has therefore moved to unsupervised models trained on normal behaviour:
- autoencoders (Borghesi et al., 2019);
- recurrent autoencoders (RUAD; Molan et al., 2023);
- variational autoencoders deployed on production systems (Prodigy; Aksar et al., 2023).
**Time-series analysis.** Time-series analysis complements these detectors. Mohammed et al. (2019) combined ARIMA modelling of failure frequency with a comparison of machine-learning classifiers on a virtualised HPC system. This study follows the same two-part structure:
1. time-series characterisation and forecasting of the cluster's behaviour;
2. machine-learning detection with a comparative evaluation of algorithms.

### 1.2 Research objective and questions

**Objective.** To design, implement and evaluate a machine-learning monitoring approach for HPC systems, combining (i) event-based early warning of gradually developing failures on a labelled synthetic reference dataset and (ii) anomaly detection and telemetry forecasting on the project’s real virtualised Mini-HPC cluster. The two tracks use different data sources, operating conditions and evaluation targets, so their metrics and warning times are reported separately.

| ID | Research question |
|---|---|
| RQ1 | Can an unsupervised model trained only on normal telemetry distinguish anomalous operating states from normal operation on a real cluster? |
| RQ2 | Does node-specific threshold calibration improve detection across heterogeneous node roles? |
| RQ3 | Which unsupervised algorithm is most robust when the cluster's workload changes? |
| RQ4 | Can time-series models (ARIMA, LSTM) forecast the cluster's behaviour and support detection? |
| RQ5 | How do the head node and the compute nodes differ, and how should each be monitored? |
| RQ6 | On the labelled synthetic reference dataset, can anomaly-score-based alerts precede the recorded onset of gradually developing failures by at least 60 minutes? |
| RQ7 | With all models locked, does the deployed system warn before a real failure on fresh experiments, how much time does an administrator have, and how many alerts arrive per day? |

### 1.3 Contributions

1. **A production-style telemetry pipeline** for Prometheus data, with interval-aware counter handling, collector-coverage auditing and benchmark-overlap labelling. It turns 49.6 million raw samples into an auditable modelling dataset.
2. **A node-aware Isolation Forest (V7)** with per-node threshold calibration and a reusable model bundle that passed a reload-and-inference test.
3. **A comparative evaluation** of six unsupervised detectors and a multi-horizon LSTM forecaster, assessed with row-level, event-level, alert-burden and forecasting metrics.
4. **A time-series characterisation** of the cluster: stationarity testing, correlograms, seasonal decomposition and ARIMA forecasting.
5. **An empirical demonstration** that the real-cluster detector identifies a real, unregistered monitoring-infrastructure state change.
6. **A synthetic-reference early-warning evaluation** in which the Isolation Forest warned before all 36 gradually developing September failures, with 115–495 minutes of warning; instantaneous rack power-loss events were detected at onset by a separate telemetry-loss rule.
7. **A held-out validation of the deployed system** (Appendix B): locked models, real failures, measured warning time, administrator response time and live alerts per day.

### 1.4 Study boundary and terminology
This report uses anomaly to mean an observation or interval whose measured behaviour differs materially from the learned or specified reference behaviour. An anomaly is not automatically a fault, and a fault is not automatically a failure. In an HPC environment, high CPU utilisation, network traffic or disk activity may be legitimate consequences of a scientific workload. The operational meaning of a detector alert therefore depends on workload context, event records and supporting system evidence.

The study addresses three distinct analytical tasks:
1. **Anomaly detection:** identify unusual current or recent telemetry relative to a model of expected behaviour.
2. **Telemetry forecasting:** estimate future values of selected metrics or an aggregate anomaly score from preceding observations.
3. **Failure early warning:** assess whether a detector produces a qualifying warning before the independently labelled failure time, within a defined lead-time window.

The synthetic-reference experiment provides an event-based early-warning evaluation for gradual failures using persisted anomaly alerts and complete synthetic event timing. It is a predictive warning result: the first qualifying alert is compared with a later recorded failure time. This is different from simply forecasting a future CPU, network or load value. It is also different from a supervised classifier that directly estimates a calibrated probability for a target such as `failure_within_1h`.

The real Mini-HPC V6–V8 evaluation provides evidence for anomaly detection and telemetry forecasting. Its seven registered operational-event windows are not seven verified node failures, and the October results do not establish multi-hour real-cluster warning lead times. Synthetic warning results are not transferred to the real cluster; the real-cluster warning evidence comes from the separate held-out validation in Appendix B.

The term **real-cluster dataset** refers to Prometheus-derived telemetry collected from the project’s KVM-hosted Slurm cluster during 18–31 October 2026. The term **synthetic reference dataset** refers to the 12-node, July–September 2026 simulated dataset with generated event ground truth. The real-cluster labels include registered service/monitoring events, planned stress tests, verified benchmark activity and rule-defined high-activity intervals; these categories are not interchangeable with the synthetic fault labels.

---

## 2. Related Work and Reporting Approach

### 2.1 Related work

Unsupervised anomaly detection in HPC. A recurring challenge in production HPC monitoring is the scarcity of accurately labelled failures. Monitoring systems may collect millions of measurements while only a small number of intervals can be tied confidently to a failure cause and onset. This limits the practicality of fully supervised learning and motivates methods that learn a representation of nominal behaviour from largely unlabelled telemetry.

Molan et al. (2023) proposed RUAD, a recurrent unsupervised anomaly detector that uses LSTM cells to represent temporal dependencies in node-level telemetry. Their evaluation used ten months of data from Marconi100, a 980-node Tier-0 system, and reported an unsupervised AUC of 0.767. The relevance to the present study is methodological: both approaches recognise that the temporal evolution of node measurements can contain information not represented by isolated samples. The scale and duration of the RUAD study are substantially larger, so its reported AUC is contextual evidence rather than a directly comparable benchmark.

Aksar et al. (2023) introduced Prodigy, a variational-autoencoder-based framework designed with production deployment in mind. In addition to reporting detection performance, the work discusses integration with monitoring infrastructure and job-/node-level explanations. This is relevant to the present project because a useful detector must do more than produce a score: it must be reproducible, operate against real monitoring data and provide evidence that administrators can interpret.

Sencan et al. (2025) addressed contamination in nominal training data. In operational environments, a period selected as “normal” may contain unrecognised contention, software faults or degraded services. A detector trained on such data can learn abnormal behaviour as part of its baseline. Refine uses iterative filtering to reduce the influence of high-error training samples. This motivates the present study’s clean-training selection and also identifies a limitation: the V6/V7 approach relies on the quality of the curated clean subset and should be tested against deliberate training-set contamination.

HPC fault-injection and failure modelling. Netti et al. (2020) used fault-injection experiments to create labelled conditions for online fault classification in HPC systems. Fault injection and operational telemetry analysis address related but different questions. Controlled injection can provide known intervention times and reproducible conditions, while passive telemetry captures naturally occurring operating regimes but may have uncertain labels. The present report primarily evaluates models on the Prometheus-derived real-cluster dataset; it should not imply that every labelled operating interval is a fault-injection event or a confirmed failure.

Forecasting-based anomaly detection. Hundman et al. (2018) demonstrated an LSTM forecasting approach with dynamic thresholding for spacecraft telemetry. The general principle is to forecast expected future measurements and use deviations between forecasts and observations as anomaly evidence. The present V8 design applies a related forecasting-and-residual concept to HPC host telemetry. The transfer is methodological rather than domain-equivalent: spacecraft telemetry and HPC node telemetry have different operating cycles, event definitions and failure mechanisms.

Evaluation methodology. Kim et al. (2022) showed that point-adjustment protocols can overstate time-series anomaly-detection performance. Tatbul et al. (2018) developed precision and recall formulations for time-series events, highlighting that event duration and detection overlap matter. Saito and Rehmsmeier (2015) explain why precision–recall analysis is especially informative when positive examples are rare. These works support reporting point-level, event-level and alert-burden measures separately rather than relying on a single accuracy or F1 score.

### 2.2 Reporting approach

The report follows the structure of comparable studies:
- a system model;
- an exploratory time-series analysis (distribution tests, transformations, correlograms, decomposition, forecast);
- a comparative machine-learning evaluation using accuracy, Cohen's κ, ROC-AUC, sensitivity and specificity (Mohammed et al., 2019).
Following methodological guidance for time-series anomaly detection, the study reports point-level metrics and event-window results separately, compares forecasts against persistence, and treats alert burden as an operational metric. Evaluation protocols that adjust predictions across an entire labelled anomaly interval can inflate apparent performance; Kim et al. (2022) demonstrate why point-adjusted scores require caution. Precision–recall measures are particularly relevant where positive labels are rare (Saito & Rehmsmeier, 2015). ROC-AUC is retained for ranking analysis, but precision, recall, average precision, Cohen's κ and event/run coverage are also reported where the source outputs provide them. Missing metrics are not estimated or filled in.

---

## 3. Materials and Methods

### 3.1 Experimental platform

**Table 3.1 – Cluster under study**

| Node | Role | vCPUs | Memory (GiB) | Platform |
|---|---|---|---|---|
| headnode | Slurm controller, NFS server, monitoring | 4 | 7.8 | KVM VM, Ubuntu 22.04.5 LTS |
| compute001–003 | Slurm compute nodes | 8 (AMD EPYC-Rome) | 15.64 GiB | KVM VM, Ubuntu 22.04.5 LTS, 150 GB root disk |

The head node performs several control-plane and shared-service functions: it hosts the Slurm controller, provides NFS services and participates in monitoring. The compute nodes execute scheduled workloads and mount the head node's `/home/ubuntu` and `/shared` exports over NFSv4. This role asymmetry matters when interpreting host-level telemetry. The head node may exhibit persistent CPU, process, filesystem and network activity even when no compute workload is running, whereas compute-node activity is more strongly affected by Slurm allocations and application execution. Prometheus `node_exporter` scraped every node at a nominal 15-second interval. The platform is virtualised on KVM; the measurements therefore describe guest-visible operating conditions and do not provide direct access to all physical-host or hardware-sensor states.

### 3.2 Proposed system model

The monitoring system follows a three-phase model (Figure 3.1), similar to the pre-processing, training and prediction phases of Mohammed et al. (2019).

![Figure 3.1 System model](../images/findings-v2-figure-01.png)

**Figure 3.1.** The figure represents the operational flow from telemetry acquisition through preparation and model use. The collection stage obtains measurements from the cluster; the preparation stage validates, aligns and transforms those measurements into the feature representation used by the models; and the model stage produces anomaly scores or forecasts that can be interpreted by an operator. The distinction is important because model quality depends on the complete chain: missing collectors, counter resets, timestamp misalignment or incorrect feature construction can create misleading model inputs even when the learning algorithm itself is implemented correctly. The figure is therefore a system-level view of the research pipeline, not a claim that the system has been deployed as an autonomous production controller.

### 3.3 Data collection and pre-processing

**Table 3.2 – Raw telemetry**

| Property | Value |
|---|---|
| Raw samples | 49,616,574 |
| Distinct metrics | 27 |
| Period (UTC) | 18 Oct 2026 00:00 – 31 Oct 2026 23:59 |
| Scrape timestamps per node | 80,639–80,640 (more than 99.99 % complete) |
| One-minute observations | 80,640 (20,160 per node; no duplicate keys) |

The DuckDB pipeline (Figure 3.2) applies the following steps:
- **Counter differencing:** counters are differenced within each Prometheus label set and converted to per-second rates using the actual elapsed time. Resets and gaps longer than 20 s yield `NULL` rather than distorted values.
- **Range checks:** CPU percentages are validated against [0, 100].
- **Collector coverage:** collector health is assessed against a 95 % presence baseline per node.
- **NFS separation:** NFS mounts and local root storage are treated separately.
- **Aggregation:** 15-second rows are aggregated to one-minute rows.

**Table 3.3 – The 28 model features**

| Feature family | Features |
|---|---|
| Resource levels | CPU utilisation, iowait, memory used, network RX/TX, TCP retransmissions, disk read/write, disk I/O time, in-flight I/O, running processes |
| Activity indicators | Non-zero disk write, disk I/O, iowait and retransmission indicators |
| Trends | 1-hour change in memory and root-filesystem use |
| Monitoring health | Node down, scrape shortfall, collector shortfall, failed collectors, scrape duration |
| Cross-node context | Peer differences for CPU, load, disk write and scrape duration |
| Short-term dynamics | 15-minute z-scores of load and scrape duration |

Seven heavy-tailed features were `log1p`-transformed. A leakage guard prevents any label column from entering the feature set.

![Figure 3.2 Data pipeline](../images/findings-v2-figure-02.png)

**Figure 3.2.** The pipeline diagram demonstrates the sequence of data-quality and transformation operations applied before model fitting. Raw Prometheus samples are first selected and checked, counters are converted to rates using actual elapsed time, invalid intervals caused by resets or long scrape gaps are excluded from rate calculations, and the remaining measurements are aligned to one-minute observations. Feature engineering then derives activity indicators, temporal changes, monitoring-health variables and peer-relative values. Finally, labels and model features are kept separate so that target information cannot inadvertently enter the predictor matrix. This sequence explains how the study moves from high-volume scrape records to a smaller, auditable modelling table; it also identifies the stages that must be reproduced if the experiment is repeated.

### 3.4 Evaluation labels and operational annotations

**Table 3.4 – Labels used for evaluation**

| Label | Definition | Positive minutes |
|---|---|---|
| Registered-event window | 5 min before to 10 min after each event in `events.csv` | 183 |
| Benchmark active | Minutes overlapping a verified scientific-workload execution (29 node-level runs) | 205 |
| Unregistered activity | Training period: CPU ≥ 10 % or load ≥ 0.25 per core | 1,110 |
| Broad anomaly | Union of the three labels above | 1,444 |

**Table 3.5 – Registered operational events**

| Event | Node | Class | Start (UTC) | Duration |
|---|---|---|---|---|
| EVT001 | compute001 | Service failure (systemd-journald watchdog timeout and restart) | 26 Oct 13:18:55 | 14.1 min |
| EVT002 | compute001 | Service failure (node_exporter start-up conflict on port 9100) | 31 Oct 10:03:32 | point event |
| EVT003 | compute002 | Service failure (as EVT002) | 31 Oct 10:03:47 | point event |
| EVT004 | compute003 | Monitoring failure (target down for 15 s) | 31 Oct 10:04:04 | 0.6 min |
| EVT_STRESS ×3 | compute001–003 | Planned stress test (peak CPU 100 %) | 21 Oct 19:24–19:35 | 11.8–22.5 min |

### 3.5 Partitioning

The data were split chronologically by timestamp: 70 % training, 15 % validation and 15 % test. All nodes share the same boundaries. A shared temporal boundary preserves the contemporaneous relationship between the head node and compute nodes and makes the test set a later operating period rather than a random sample of minutes. This is a stronger test of temporal generalisation than a random row split, although the short 14-day observation period limits the number of distinct regimes available for evaluation.

**Table 3.6 – Chronological partitions**

| Split | Rows | Period (UTC) | Event minutes | Benchmark minutes | Broad-anomaly minutes |
|---|---|---|---|---|---|
| Training | 56,448 | 18 Oct 00:00 – 27 Oct 19:11 | 130 | 0 | 1,186 |
| Validation | 12,096 | 27 Oct 19:12 – 29 Oct 21:35 | 0 | 7 | 7 |
| Test | 12,096 | 29 Oct 21:36 – 31 Oct 23:59 | 53 | 198 | 251 |

### 3.6 Models

**M1 – Isolation Forest, global threshold (V6)**
- Configuration: 300 trees, sub-sample size 256 (Liu et al., 2008).
- Training data: the 55,262 clean training minutes.
- Threshold: the 99th percentile of clean-training scores (0.6006).

**M2 – Isolation Forest, per-node thresholds (V7)**
- The same global model.
- Each node's threshold is set at the 99th percentile of that node's clean-training scores. The thresholds are 0.5418, 0.5350 and 0.5220 for compute001–003 and 0.6616 for the head node.
- The model, feature list, imputation values and thresholds are exported as a single deployable bundle.

**M3 – Alternative detectors:** One-Class SVM, Local Outlier Factor (novelty mode), PCA reconstruction, Gaussian mixture model and a PyTorch autoencoder, all trained on the same features.

**M4 – LSTM forecaster (V8)**
- **Architecture:** one model per node, with 60 minutes of history and 8 forecast metrics at horizons of 1, 15, 30 and 60 minutes.
  - A 64-unit LSTM encoder feeds a residual head that predicts changes from the last observation.
- **Training:** Huber loss, AdamW, a learning-rate scheduler, early stopping, and activity-weighted sampling.
- **Detection:** a minute is flagged when the largest residual z-score reaches 3σ.

**M5 – ARIMA:** a Box–Jenkins model of the hourly mean compute-node anomaly score. The order was chosen by AIC on the training and validation hours and evaluated on the 51 test hours.

**M6 – V14 detector (deployed).** Built from the V13 bundle. Every minute it scores each node from Prometheus data with per-node rarity checks and explicit rules (resource limits, memory surge, pressure-stall information, file-descriptor leak, time-to-exhaustion forecasts). Each alert carries the metric, value, limit, reason, a suggested check and, where applicable, a forecast. Since 23 November 2026 it is the only learned model that opens dashboard incidents; V7 is retained as a drift indicator and V8 for forecasts. Evaluated in Appendix B.

### 3.7 Evaluation metrics

| Metric | Use in this study |
|---|---|
| Accuracy, balanced accuracy, Cohen's κ | Agreement between alerts and labels, as in Mohammed et al. (2019); balanced accuracy and κ correct for class imbalance |
| Sensitivity, specificity, precision, F1 | Thresholded detection quality |
| ROC-AUC, average precision | Threshold-free ranking quality |
| Event detection and latency | Whether, and how quickly, each registered event is flagged |
| Alert episodes per node-hour | Operational alert burden |
| MAE, RMSE, MAPE | Forecast error, compared with the persistence forecast |

### 3.8 Reproducibility

The V7 Isolation Forest was re-run from the packaged data and reproduced the original notebook exactly:
- identical thresholds;
- 1,902 test alerts;
- identical metrics.

All supplementary analyses use this reproduction.

---

## 4. Exploratory Time-Series Analysis

### 4.1 Dataset characteristics

The 14-day dataset captures several distinct operating regimes (Figure 4.1):
- **18–25 October:** long idle periods, with the planned stress tests on 21 October.
- **26–27 October:** service incidents and high-load episodes.
- **28–31 October:** a scientific-workload campaign (HemeLB, HPCC, DFTB+, ASCOT5 and MPI diagnostics), followed by the monitoring incident on 31 October.

In clean training minutes, median CPU utilisation was 0.015–0.019 % on the compute nodes and 0.28 % on the head node. Against this quiet baseline, workloads and faults stand out clearly.

![Figure 4.1 Dataset timeline](../images/findings-v2-figure-03.png)

**Figure 4.1.** The timeline places the principal operating regimes and recorded activities in chronological order. Its purpose is to show that the dataset is not a stationary sample of interchangeable minutes: the early period is predominantly quiet, the middle period includes service events and high-activity intervals, and the final period contains a concentration of scientific workloads followed by the 31 October monitoring-state change. This temporal structure is central to interpreting the held-out test results. A detector trained mainly on quiet observations is being evaluated on a later period with a different workload mix and a persistent change in monitoring behavior. The figure therefore provides context for distribution shift, rather than merely showing when data were collected.

**Workload records.** The benchmark audit records 44 node-level runs across six applications (Figure 4.2a). HemeLB is the most frequent (19 runs). The 29 runs with verified start and end times were used as workload labels.

**Event register.** The register holds three service failures, one monitoring failure and three planned stress tests (Figure 4.2b).

![Figure 4.2 Frequency](../images/findings-v2-figure-04.png)

**Figure 4.2.** Summarises the composition of the workload and event records, separating application executions from registered operational events. The workload panel indicates which applications contribute most of the recorded runs; HemeLB accounts for the largest share of the 44 node-level runs. The event panel distinguishes service failures and a monitoring failure from the three planned stress tests. This distinction matters because these categories do not have the same operational meaning: a benchmark execution is expected activity, a planned stress test is a controlled workload condition, and a service/monitoring event is an operational incident. Only 29 runs have sufficiently verified start and end times to be used as workload labels, so the figure also helps explain why the modelling labels are narrower than the full activity inventory.

### 4.2 Distribution test

On the compute nodes, clean-training anomaly scores (n = 41,292) are strongly right-skewed (skewness 2.13). The normal Q–Q correlation is r = 0.896 (Figure 4.3). Most normal minutes cluster tightly between 0.34 and 0.45, and a long upper tail contains the rare, isolated observations.

This shape is what an isolation-based detector should produce on clean data. It also justifies using empirical percentile thresholds rather than Gaussian (μ + kσ) thresholds.

![Figure 4.3 Distribution test](../images/findings-v2-figure-05.png)

**Figure 4.3.** The distribution diagnostics describe the Isolation Forest anomaly scores for the clean-training compute-node observations. The right skew (skewness 2.13) and departure from a normal Q–Q pattern indicate that the score distribution is not well represented by a Gaussian model. Most clean observations occupy a relatively narrow lower-score region, while a smaller number extend into the upper tail. This supports using an empirical percentile threshold, such as the 99th percentile, rather than assuming that a threshold based on a normal-distribution mean and standard deviation is appropriate. The plot describes the distribution of model scores; it does not establish that all observations in the upper tail correspond to faults. 

### 4.3 Transformation and stationarity

The hourly mean anomaly score of the compute nodes is non-stationary in level (augmented Dickey–Fuller p = 0.986), because it rises during the workload and incident periods. After a log transformation and first differencing, the series is stationary (ADF p = 7.7 × 10⁻⁶; Figure 4.4).

![Figure 4.4 Transformations](../images/findings-v2-figure-06.png)

**Figure 4.4.** The transformation diagnostic illustrates why the hourly mean compute-node anomaly-score series was not modelled directly in its original level. The raw series contains a sustained increase during the later workload and incident period, and the augmented Dickey–Fuller test does not reject a unit-root process (p = 0.986). Applying a logarithmic transformation and first differencing reduces the changing level and produces a series for which the ADF test rejects non-stationarity (p = 7.7 × 10⁻⁶). This supports the use of an integrated ARIMA specification. The transformation is a modelling preparation step; it does not remove the operational significance of the underlying rise in anomaly scores.

### 4.4 Correlograms and model identification

In the correlograms of the differenced log series (Figure 4.5a–b), the ACF is significant at lags 1–2 and the PACF decays over the first few lags. This pattern indicates a low-order mixed ARMA process.

Searching orders by AIC selected **ARIMA(2,1,1)**:
- AIC −1,033.3;
- φ₁ = 0.509, φ₂ = −0.134, θ₁ = −0.825.

The residual correlograms (Figure 4.5c–d) stay almost entirely within the 95 % confidence bounds, and the Ljung–Box test (12 lags, p = 0.18) does not reject white noise. The model therefore captures the series' temporal structure adequately.

![Figure 4.5 Correlograms](../images/findings-v2-figure-07.png)

**Figure 4.5.** The autocorrelation and partial-autocorrelation panels are used to inspect temporal dependence in the differenced log anomaly-score series and to guide candidate ARIMA orders. The reported pattern—significant early ACF lags and a PACF that decays over the first few lags—motivated testing low-order models, with ARIMA(2,1,1) selected by AIC. The residual correlograms then provide a diagnostic check: most residual autocorrelations lie within the approximate 95% confidence bounds, and the 12-lag Ljung–Box test gives p = 0.18. This means the test does not identify statistically significant residual autocorrelation at that lag set; it does not prove that the model captures every regime change or that its forecasts will remain accurate beyond the evaluated period.

### 4.5 Seasonal decomposition

An additive decomposition of hourly compute-node CPU utilisation, with a 24-hour period (Figure 4.6), shows three components:
- a **trend** that is flat until the workload campaign, then rises to about 4–5 % from 30 October;
- a recurring **daily seasonal** pattern, consistent with scheduled system activity;
- a **residual** concentrated in the benchmark runs on 30–31 October.

The decomposition confirms that the test period contains a genuine change of operating regime, which the detectors are expected to identify.

![Figure 4.6 Decomposition](../images/findings-v2-figure-08.png)

**Figure 4.6.** The decomposition separates hourly compute-node CPU utilisation into an estimated trend, a 24-hour seasonal component and a residual component. The reported trend remains low earlier in the observation window and rises during the late workload campaign, reaching approximately 4–5% from 30 October. The seasonal component represents recurring within-day structure, while the residual captures variation not explained by the estimated trend and seasonality; the report notes that residual activity is concentrated around benchmark runs on 30–31 October. This view helps distinguish a sustained change in operating level from recurring daily behavior and short-lived deviations. Because the series spans only 14 days, the estimated daily seasonal pattern should be treated as exploratory rather than as evidence of a stable long-term cycle.

---

## 5. Results

### 5.1 Time-series forecasting of cluster behaviour (ARIMA)

ARIMA(2,1,1) was fitted on the first 285 hours and applied to the 51 held-out test hours.

**Table 5.1 – Forecast error on the hourly cluster anomaly score (test period)**

| Forecast | RMSE | MAE | MAPE |
|---|---|---|---|
| ARIMA(2,1,1), one step ahead | **0.0349** | **0.0241** | **5.05 %** |
| Persistence (naive) | 0.0369 | 0.0244 | 5.16 % |
| ARIMA(2,1,1), multi-step (51 h) | 0.0782 | 0.0546 | 10.61 % |

**Finding 1 – The hourly mean anomaly score receives a modest one-step forecast improvement over persistence.**
- The one-step ARIMA forecast tracks the observed series with 5.1 % MAPE and improves on persistence on all three error measures.
- The 95 % prediction region (Figure 5.1) gives an expected operating band. Sustained excursions above it, such as those after the 31 October incident, mark a regime change for operator attention.

![Figure 5.1 Forecast](../images/findings-v2-figure-09.png)

**Figure 5.1.** The forecast plot compares the held-out hourly anomaly-score observations with the ARIMA one-step forecasts and their prediction region. The one-step forecast achieves 5.05% MAPE, only a modest improvement over persistence at 5.16%; the corresponding MAE and RMSE are also slightly lower. The prediction region provides an estimate of uncertainty around the expected series under the fitted model. Sustained observations outside that region can be treated as possible regime changes requiring investigation. The separate 51-hour multi-step forecast has a higher MAPE of 10.61%, showing that the one-step result should not be interpreted as equally strong long-range forecasting skill.

### 5.2 Separation of operating classes

**Finding 2 – Each labelled operating class has higher Isolation Forest scores than the idle reference.** Figure 5.2 and Table 5.2 compare the score distributions for idle minutes and the labelled classes. These results describe score ranking and distributional separation; they do not, by themselves, establish that every individual event or interval is correctly classified.

**Table 5.2 – Score separation between each class and idle operation**

| Operating class | Minutes | Median score | ROC-AUC vs idle | Mann–Whitney p |
|---|---|---|---|---|
| Idle / normal | 77,548 | 0.401 | — | — |
| Unregistered high-activity periods | 1,056 | 0.560 | **0.952** | < 10⁻³⁰⁰ |
| Benchmark workloads | 205 | 0.556 | **0.951** | 1.1 × 10⁻¹¹⁰ |
| Post-restart monitoring state | 1,648 | 0.538 | **0.940** | < 10⁻³⁰⁰ |
| Service / monitoring incidents | 85 | 0.539 | **0.842** | 4.3 × 10⁻²⁸ |
| Planned stress tests | 98 | 0.511 | **0.827** | 1.9 × 10⁻²⁹ |

The two smallest p-values are reported as < 10⁻³⁰⁰ because they fall below the smallest number the software can represent.

All five labelled classes have higher scores than the idle reference, with ROC-AUC values of 0.827–0.952 in the reported comparisons. This indicates that the score ranks observations from these labelled classes above idle observations more often than not. It should not be interpreted as proof that every departure is harmful or that the model identifies the cause of each alert.

![Figure 5.2 Density and box by class](../images/findings-v2-figure-10.png)

**Figure 5.2.** The density and box-plot comparison examines how Isolation Forest scores differ between idle observations and the labelled operating classes. The distributions for high-activity intervals, benchmark workloads, the post-restart monitoring state, service/monitoring incidents and planned stress tests are shifted toward higher scores than the idle reference. The corresponding ROC-AUC values quantify how often a randomly selected observation from a labelled class receives a higher score than a randomly selected idle observation.

### 5.3 Node heterogeneity and per-node calibration

**Finding 3 – The head node has its own baseline, and per-node calibration accounts for it.**
- Clean-training score distributions differ by node role (Figure 5.3):
  - the head node's median score (0.460) and 99th percentile (0.662) are higher than those of the compute nodes (medians 0.357–0.383; 99th percentiles 0.522–0.542);
  - this is consistent with its continuous service workload (Slurm controller, NFS server, monitoring).
- Under a single global threshold (V6), the head node produced 579 of the 1,136 test alerts.
- V7 calibrates each node against its own baseline, which balances alerting across node roles.

Figure 5.4 shows how the score distributions move across the partitions. The test-period shift is largest on compute002 and compute003, the nodes affected by the 31 October monitoring incident (Section 5.7).

![Figure 5.3 Score distributions](../images/findings-v2-figure-11.png)

**Figure 5.3.**  This comparison shows the clean-training anomaly-score distributions for the individual nodes. The head node has a higher median score (0.460) and 99th percentile (0.662) than the compute nodes, whose medians range from 0.357 to 0.383 and 99th percentiles from 0.522 to 0.542. The difference is consistent with the head node's persistent controller, NFS and monitoring responsibilities. A single threshold can therefore impose a different effective false-alert rate on nodes with different baseline activity. This figure motivates node-specific calibration; it does not imply that the head node is intrinsically less healthy.

![Figure 5.4 Box by node and split](../images/findings-v2-figure-12.png)

**Figure 5.4.** The node-by-partition comparison examines how score distributions change from training to validation and test for each node. Its purpose is to expose temporal distribution shift that can be hidden by a cluster-wide aggregate. The report identifies the largest test-period shift on compute002 and compute003, which also show the persistent post-restart monitoring-state change discussed in Section 5.7. This relationship makes the plot useful for connecting model-score behaviour with node-specific operational context. The comparison is descriptive: it identifies where the score distribution changes, while service logs and collector diagnostics are needed to establish the cause.

### 5.4 Comparative detection performance

**Table 5.3 – Detection performance on the held-out test period (12,096 node-minutes)**

| Target | Model | Accuracy | Balanced accuracy | Cohen's κ | ROC-AUC | Sensitivity | Specificity |
|---|---|---|---|---|---|---|---|
| Benchmark workload | IF V6, global threshold | 0.900 | 0.611 | 0.067 | 0.807 | 0.313 | 0.910 |
| | IF V7, per-node thresholds | 0.848 | 0.759 | 0.099 | 0.815 | 0.667 | 0.851 |
| | IF V7, compute nodes | 0.825 | 0.748 | 0.108 | **0.879** | 0.667 | 0.829 |
| | **LSTM residual, compute nodes** | **0.953** | **0.951** | **0.459** | — | **0.949** | **0.953** |
| Broad anomaly | IF V6, global threshold | 0.897 | 0.596 | 0.071 | 0.780 | 0.283 | 0.910 |
| | IF V7, per-node thresholds | 0.849 | 0.751 | 0.119 | 0.781 | 0.649 | 0.853 |
| | IF V7, compute nodes | 0.826 | 0.740 | 0.129 | **0.848** | 0.649 | 0.831 |
| | **LSTM residual, compute nodes** | **0.948** | **0.863** | **0.439** | — | **0.773** | **0.953** |
| Registered-event window | IF V6, global threshold | 0.903 | 0.538 | 0.007 | 0.671 | 0.170 | 0.906 |
| | **IF V7, per-node thresholds** | 0.844 | **0.715** | 0.023 | 0.647 | **0.585** | 0.845 |
| | IF V7, compute nodes | 0.819 | 0.703 | 0.025 | **0.720** | 0.585 | 0.820 |
| | LSTM residual, compute nodes | 0.928 | 0.523 | 0.008 | — | 0.113 | 0.933 |

The LSTM ROC-AUC is not reported because the notebook saved only thresholded flags, not continuous scores.

**Finding 4 – Per-node calibration improves selected Isolation Forest operating points, while the LSTM performs strongly on workload labels.**
- **V6 → V7.** Moving from a global threshold to per-node calibration increased sensitivity on the evaluated targets:
  - registered events 0.17 → 0.58;
  - workloads 0.31 → 0.67;
  - broad anomalies 0.28 → 0.65.

  Balanced accuracy rose from 0.54–0.61 to 0.72–0.76.
- **LSTM workload results.** The LSTM residual detector reached balanced accuracy 0.95 and κ 0.46 on the workload target. This is a strong result for that target, but it does not mean the LSTM outperforms V7 for registered service/monitoring events.
- **Ranking.** On the compute nodes the Isolation Forest's ROC-AUC reaches 0.879 for workloads and 0.848 for broad anomalies (Figure 5.5).

![Figure 5.5 ROC curves](../images/findings-v2-figure-13.png)
**Figure 5.5.** The ROC curves compare the ranking ability of the Isolation Forest under different evaluation targets and threshold-independent operating points. Each curve traces the true-positive rate against the false-positive rate as the decision threshold is varied. The compute-node ROC-AUC of 0.879 for workload labels and 0.848 for broad anomalies indicates useful ranking discrimination in the held-out test period.

**Threshold sensitivity (Figure 5.6).** Across 99th- to 99.95th-percentile thresholds, per-node calibration achieves higher event recall than a global threshold at every operating point. This gives operators a clear way to trade sensitivity against alert volume.

![Figure 5.6 Threshold sensitivity](../images/findings-v2-figure-14.png)

**Figure 5.6.** The threshold-sensitivity plot examines event recall as the anomaly-score cutoff is moved across increasingly stringent percentile settings, from the 99th to the 99.95th percentile. It compares a single global threshold with node-specific thresholds. The reported result is that per-node calibration produces higher event recall at each tested operating point. This demonstrates that calibration changes the detector's sensitivity in a systematic way.

### 5.5 Event-level detection

**Table 5.4 – Detection of registered operational events (V7)**

| Event | Node | Flagged minutes in window | First alert relative to onset | Peak score / node threshold |
|---|---|---|---|---|
| Stress test, 21 Oct | compute002 | 20 of 40 | −1 min | 0.775 / 0.535 |
| Stress test, 21 Oct | compute001 | 11 of 29 | 0 min | 0.761 / 0.542 |
| Stress test, 21 Oct | compute003 | 12 of 29 | 0 min | 0.771 / 0.522 |
| EVT001 journald watchdog failure | compute001 | 17 of 32 | −1 min | 0.674 / 0.542 |
| EVT002 exporter failure | compute001 | 5 of 18 | 0 min | 0.767 / 0.542 |
| EVT003 exporter failure | compute002 | 13 of 18 | 0 min | 0.753 / 0.535 |
| EVT004 monitoring failure | compute003 | 13 of 17 | −1 min | 0.786 / 0.522 |

**Finding 5 – V7 generated at least one alert in each of the seven registered event windows (7/7), with first alerts at or approximately one minute before the recorded onset.** The register contains three planned stress tests, three service events and one monitoring event; these are not seven independently verified failures.
- Peak scores were 24–51 % above the node thresholds.
- On the three held-out test events, V7 raised more in-window alerts than the global threshold (31 against 9).
- Event detection was retained under every persistence rule tested (k = 1–5 consecutive minutes; Figure 5.11).

### 5.6 Workload detection

**Table 5.5 – Detection of verified scientific-workload executions (V7)**

| Application | Node-level runs | Workload minutes | Flagged minutes | Runs detected |
|---|---|---|---|---|
| HPCC (N = 47,040, full cluster) | 3 (test) + 1 (validation) | 22 | 22 (100 %) | 4/4 |
| MPI diagnostics | 3 | 12 | 12 (100 %) | 3/3 |
| ASCOT5 | 2 + 1 | 4 | 4 (100 %) | 3/3 |
| DFTB+ | 2 + 2 | 8 | 7 (88 %) | 4/4 |
| HemeLB (18- and 6-rank) | 15 | 159 | 94 (59 %) | 15/15 |
| **Total** | **29** | **205** | **139 (68 %)** | **29/29** |

**Finding 6 – Every verified workload execution in the 29-run evaluation set was detected (29/29).**
- Runs lasting only seconds (ASCOT5, eight-second jobs) were detected as well as 30-minute HemeLB simulations.
- Workload-aware monitoring is therefore achievable from node telemetry alone.

### 5.7 Discovery of an unregistered monitoring-infrastructure fault

**What the detector found.** Analysis of the test-period alerts (Figures 5.7–5.10) shows that the detector found a significant operational fault that was not in the event register.

**What happened.** At 10:03–10:04 UTC on 31 October, node_exporter restarts were recorded on the three compute nodes (EVT002–EVT004). After this incident, compute002 and compute003 did not return to normal; they entered a persistent degraded monitoring state that continued until the end of the observation period.

**Table 5.6 – State of compute002 and compute003 before and after the restart incident**

| Indicator | Before (31 Oct 08:00–10:00) | After (31 Oct 10:10–23:59) |
|---|---|---|
| Collectors reporting | 34 of 34 (100 %) | 32 of 34 (94.1 %) |
| Mean runnable processes, compute002 | 1.09 | 7.47 |
| Mean runnable processes, compute003 | 1.07 | 7.21 |
| Mean scrape duration | 0.014 s | 0.047–0.049 s |
| Minutes flagged by V7, compute002 | 4.3 % | 54.1 % |
| Minutes flagged by V7, compute003 | 5.0 % | 74.5 % |

**Finding 7 – The detector highlighted a persistent monitoring-state change after the 31 October exporter-restart incident on compute002 and compute003.**

- **Telemetry evidence.** The post-restart period contains two fewer reporting collectors, substantially higher runnable-process counts and longer scrape durations on compute002 and compute003. These correlated changes are consistent with a persistent monitoring-stack or node-operating-state degradation. The telemetry supports identifying an unregistered state change after the restart incident; it does not by itself establish that the exporter restart caused the sustained degradation. Causal attribution requires corroboration from service logs, process inventories and collector-level diagnostics.
- Score separation. Scores in this state are clearly separated from idle operation (ROC-AUC 0.940; Table 5.2).
- Driving feature. Per-alert feature attribution identifies runnable processes (node_procs_running) as the dominant signal in 65–68 % of these alerts (Figure 5.10).
- Effect on the metrics. The registered-event label covers only the first 15 minutes of the incident, so the alerts after that are counted as false positives in the strict metrics of Table 5.3.
Sensitivity analysis. Table 5.7 shows how the compute-node results change when this state is counted as part of the incident.

**Table 5.7 – Compute-node V7 performance by label scope**

| Evaluation scope | Precision | Recall | F1 | Average precision |
|---|---|---|---|---|
| Strict labels, whole test period | 0.099 | 0.649 | 0.171 | 0.115 |
| Strict labels, before the incident | 0.310 | 0.649 | 0.420 | 0.264 |
| Incident consequences included (post-restart state labelled) | **0.740** | **0.644** | **0.689** | **0.659** |

When the documented consequences of the incident are included, the detector reaches F1 = 0.69 and average precision 0.66.

![Figure 5.7 Test timeline](../images/findings-v2-figure-15.png)

**Figure 5.7.** The test timeline aligns the model's alert activity with the chronology of labelled workload intervals, registered events and the post-restart period. It shows whether alerts cluster around known activity and whether elevated scores persist after a short event window has ended.

![Figure 5.8 Alert composition](../images/findings-v2-figure-16.png)

**Figure 5.8.** The alert-composition view categorises the alerts generated during the test period according to the available operational labels and explanatory groups. It shows that the alert population is not homogeneous: some alerts overlap verified workloads or registered events, while others occur during the post-restart state or unregistered high-activity periods.

![Figure 5.9 Regime change](../images/findings-v2-figure-17.png)
**Figure 5.9.** The regime-change visualisation focuses on the persistent difference between the pre-restart and post-restart operating periods on compute002 and compute003. The supporting measurements show a decrease in reporting collectors from 34 to 32, runnable-process means increasing from approximately 1.1 to more than 7, and scrape duration increasing from about 0.014 seconds to 0.047–0.049 seconds. The figure is intended to make the persistence and co-occurrence of these changes visible rather than treating the incident as a single brief exporter restart.

![Figure 5.10 Feature attribution](../images/findings-v2-figure-18.png)

**Figure 5.10.** The feature-attribution analysis identifies which input variables most often contribute to the V7 alerts associated with the post-restart state. The report finds that node_procs_running is the dominant attributed feature in approximately 65–68% of those alerts. This gives an operational interpretation to the detector output: the elevated scores are not merely abstract model values but are associated with an observable change in runnable-process activity.

**Explanations for the other alerts.** Feature attribution also explains the remaining alerts in operational terms:
- **Unregistered compute activity.** 286 alerts fall in busy minutes outside verified benchmark windows. These are most likely runs whose timings could not be verified, such as the HPL campaign.
- **Head node.** Its alerts are driven by root-filesystem growth (98 %).

### 5.8 Alert management

**Finding 8 – A simple persistence rule reduces alert volume while the three test events remain detected.** Requiring k consecutive flagged minutes before raising an alert (Figure 5.11):
- k = 2 halves alert episodes, from 2.68 to 1.32 per node-hour;
- k = 3 reduces them to 0.94;
- k = 5 reduces them to 0.48.

All three test events were still detected at every setting. This gives operators a tunable control over alert burden.

![Figure 5.11 Persistence](../images/findings-v2-figure-19.png)

Figure 5.11. The persistence analysis applies a rule that requires an alert condition to remain active for k consecutive minutes before an operator-facing alert episode is raised. The comparison shows how this temporal filtering reduces alert episodes: from 2.68 per node-hour at the base setting to 1.32 for k = 2, 0.94 for k = 3 and 0.48 for k = 5. The report states that all three test events remain detected at the tested settings. The practical benefit is fewer transient alerts; the cost is a delay before an episode is confirmed. Deployment decisions should therefore consider both alert reduction and the resulting detection latency, not alert count alone.

### 5.9 Comparison of unsupervised algorithms

**Table 5.8 – Alert-rate stability of six unsupervised detectors (V6 feature set, training 99th-percentile thresholds)**

| Algorithm | Training time (s) | Validation alert rate | Test alert rate |
|---|---|---|---|
| **Isolation Forest** | 2.46 | 0.90 % | **6.74 %** |
| One-Class SVM | 6.38 | 1.95 % | 25.98 % |
| LOF (novelty) | 7.27 | 1.71 % | 24.99 % |
| PCA reconstruction | **0.06** | 1.98 % | 25.61 % |
| Gaussian mixture | 4.05 | 1.94 % | 25.39 % |
| Autoencoder (PyTorch) | 30.28 | 1.75 % | 25.87 % |

**Finding 9 – Isolation Forest had the lowest test alert rate among the six evaluated detectors under the selected calibration procedure.**

- All six detectors were calibrated to a 1 % design rate and met it on validation (0.9–2.0 %).
- During the workload-heavy test period, the Isolation Forest's alert rate rose to 6.74%, compared with approximately 25% for each alternative. This indicates lower alert proliferation under this particular test-period distribution shift. A lower alert rate is not, by itself, proof of higher detection accuracy or robustness: it must be considered alongside recall, precision, event coverage and missed detections.
- It also trains in 2.5 seconds, 12 times faster than the autoencoder.
These results support retaining Isolation Forest as a practical baseline because it combines low training cost with a lower test alert rate in this experiment. They do not establish universal superiority: the comparison uses one feature set, one calibration approach and a short test period, and the table reports alert rates rather than a complete common set of label-based metrics for all six alternatives.

![Figure 5.12 Algorithm benchmark](../images/findings-v2-figure-20.png)

Figure 5.12. The algorithm benchmark compares six unsupervised methods trained using the V6 feature set and calibrated to approximately the same 1% training design alert rate. It presents training time alongside validation and test alert rates. All methods produce low validation alert rates, but the test-period rates diverge substantially: Isolation Forest reaches 6.74%, while the alternatives are approximately 25%. This indicates that the Isolation Forest generates fewer alerts under the later workload-heavy distribution. Since the figure reports alert rates and training times rather than a complete set of common detection metrics for all algorithms, it supports an operational-efficiency comparison, not a definitive claim that Isolation Forest detects more true anomalies or is universally more robust.

### 5.10 LSTM multi-horizon forecasting

**Training.** Each per-node LSTM trained on 13,993 windows and converged within 16–20 epochs. Best validation Huber losses ranged from 0.0027 (compute003) to 0.0306 (head node).

**Finding 10 – The LSTM provides useful 60-minute forecasts for the key compute-node metrics.**
- **60-minute horizon.** The forecaster improved on the persistence baseline for network receive (32–44 % lower MAE), load per core (7–27 %) and CPU utilisation (2–33 %) on the compute nodes. On the head node it improved disk read (24 %), disk write (34 %), iowait (22 %) and network transmit (43 %).
- **Very short horizons.** Persistence remains the stronger 1-minute forecaster, as is typical of telemetry that changes in steps (Braei & Wagner, 2020).

The 60-minute metric-forecasting skill is a prerequisite for further investigation, but it does not itself demonstrate one-hour-ahead failure warning. A separate failure-onset target and held-out event evaluation are required.

![Figure 5.13 LSTM skill](../images/findings-v2-figure-21.png)

**Figure 5.13.** The LSTM skill comparison evaluates forecast error against a persistence baseline at multiple prediction horizons and for multiple telemetry variables. A positive skill improvement means that the LSTM's error is lower than the error obtained by carrying the latest observed value forward.

**Finding 11 – The LSTM residual detector is the most accurate workload detector developed.**

**Table 5.9 – LSTM residual detector, test period**

| Node | Alerts | Workload sensitivity | Workload precision | Broad-anomaly sensitivity | Workload AP |
|---|---|---|---|---|---|
| compute001 | 192 | 0.924 | 0.318 | 0.726 | 0.234 |
| compute002 | 180 | 0.970 | 0.356 | 0.798 | 0.266 |
| compute003 | 218 | 0.955 | 0.289 | 0.795 | 0.234 |

Compared with the Isolation Forest, the LSTM residual detector (Figure 5.14):
- detected 92–97 % of workload minutes;
- had two to five times the precision;
- raised 64 % fewer alerts (590 against 1,653).

The two models are complementary:
- the LSTM responds to changes in dynamics, such as job onsets;
- the Isolation Forest responds to changes in level, such as the post-incident state.

![Figure 5.14 IF vs LSTM](../images/findings-v2-figure-22.png)

**Figure 5.14.** The comparison visualises the different alert patterns produced by the Isolation Forest and the LSTM residual detector on the compute-node test data. The Isolation Forest scores deviations in the engineered feature space and is responsive to sustained changes in operating level, including the post-restart state. The LSTM residual detector flags observations where measured telemetry departs from the model's forecast, making it responsive to temporal changes such as workload onsets. The reported workload-label results favour the LSTM residual detector, while the registered-event sensitivity results show that it does not replace the Isolation Forest for every target. The figure supports a complementary, layered monitoring design rather than a claim that one model dominates all anomaly classes.

### 5.11 Head-node security and operations monitoring

The head node was also evaluated against role-specific activity labels produced by the project's head-node label builder.

**Table 5.10 – Head-node detection results**

| Head-node activity | Minutes | Isolation Forest: sensitivity / AP | LSTM residual: precision / sensitivity |
|---|---|---|---|
| SSH brute-force attempts | 24 | **1.000** / 0.297 | 0.283 / 0.650 |
| Head-node security events | 25 | **0.960** / 0.286 | 0.283 / 0.619 |
| Admin sessions | 145 | 0.193 / 0.105 | 0.391 / 0.128 |
| Novel activity | 153 | 0.196 / 0.111 | **0.435** / 0.134 |
| Routine maintenance (apt, cron) | 7 | 0.286 / 0.012 | 0.043 / 0.286 |

**Finding 12 – Exploratory head-node labels indicate sensitivity to selected SSH security activity.**

- The Isolation Forest flagged every SSH brute-force minute (sensitivity 1.0) and 96 % of head-node security events.
- The LSTM detected 65 % of brute-force minutes at three times the Isolation Forest's precision while raising only 46 alerts.

These exploratory results suggest that host telemetry may provide useful signals for control-plane security monitoring. The small, rule-generated label set and limited benign comparison data do not yet validate the system as a security-event detector.

![Figure 5.15 Head node](../images/findings-v2-figure-23.png)

### 5.12 Summary of findings

**Table 5.11 – Key findings**

| # | Finding | Evidence |
|---|---|---|
| F1 | The cluster's anomaly level is forecastable one hour ahead | ARIMA(2,1,1): 5.1 % MAPE, white-noise residuals (p = 0.18) |
| F2 | All anomalous classes are separated from idle operation | ROC-AUC 0.83–0.95 vs idle; p < 10⁻²⁷ |
| F3 | Node-specific calibration handles role heterogeneity | Head-node q99 0.662 vs 0.522–0.542; balanced alerting |
| F4 | Each model generation improved detection | Sensitivity ×2–3 (V6 → V7); balanced accuracy 0.95, κ 0.46 (LSTM) |
| F5 | All registered events detected at onset | 7/7, within ±1 min |
| F6 | All verified workloads detected | 29/29 runs, six applications |
| F7 | Unregistered monitoring fault discovered | Two collectors lost, processes ×7, scrapes ×3; AUC 0.94; F1 0.69 with the incident fully labelled |
| F8 | Alert burden is controllable | k = 3: 0.94 episodes per node-hour, 3/3 events kept |
| F9 | Isolation Forest is the most robust algorithm | 6.7 % vs about 25 % test alert rate; 2.5 s training |
| F10 | LSTM gives useful 60-minute forecasts | Up to 44 % better than persistence (network), 33 % (CPU) |
| F11 | LSTM residuals give the best workload detection | Sensitivity 0.92–0.97 with 64 % fewer alerts |
| F12 | Head-node security events detected | SSH brute force: sensitivity 1.0 (IF) |
| F13 | Real-cluster early warning on held-out failures | V14: 35.6 min before an OOM kill, 20.5 min before a descriptor crash; static rules 1.6–4.6 min and missed the descriptor leak (Appendix B) |
| F14 | Live alert burden measured | 14.2 dashboard incidents and 2.4 e-mailed incidents per day; 73 of 90 during Slurm jobs; healthy held-out job raised none (Appendix B) |
| F15 | Notification policy limits the warning that reaches the administrator | Dashboard 34 min ahead; first e-mail 2 min ahead (P1-only e-mail) |

---

## 6. Discussion

### 6.1 What the system achieves

**Coverage.** The results show that a monitoring system trained on a curated subset of normal cluster telemetry responds to several labelled departures from the learned baseline on this real cluster:
- scientific workloads;
- planned stress;
- service failures;
- monitoring-infrastructure state changes; and
- exploratory head-node security-event labels. These last results are not yet a validated security-detection evaluation.

**Detection evidence.** Labelled operating classes are separated from idle operation (ROC-AUC 0.83–0.95). At least one alert occurred in each registered event window and each verified workload run. Because workload activity and planned stress tests are not necessarily failures, these results should not be interpreted as proof of failure detection.

**The discovered fault.** The most significant demonstration of operational value is the post-restart degradation on compute002 and compute003. It was found by the model, not recorded by operators, and it represents the silent loss of part of the cluster's own monitoring coverage. Detecting faults in the monitoring layer itself matters because every other monitoring function depends on it.

### 6.2 Model progression

**Model progression.** The study followed an evidence-driven sequence:
- **V6** established the pipeline and the baseline.
- **V6 diagnostics** found that node roles have different score baselines.
- **V7** introduced per-node calibration, which roughly doubled sensitivity and balanced alerting across roles.
- **V8** added temporal modelling, giving the most accurate workload detector and the first useful 60-minute forecasts.
- **V14** turned scores into explained alerts: rarity checks plus rules for observable failure modes, each with a reason, a suggested check and, where applicable, a time-to-exhaustion forecast. It became the deployed alerting model and gave the first real-cluster early warnings (Appendix B).

**Algorithm choice.** Under the chosen feature set and threshold calibration, Isolation Forest produced substantially fewer test alerts than the five alternatives. This makes it the lowest-alert-rate candidate in the reported comparison. The comparison does not establish that it has the best overall detection performance because the table does not provide a common set of precision, recall, event-detection and calibration metrics for every detector.

### 6.3 Relation to published work

Comparison with published systems. The detection pattern observed here is consistent with published unsupervised HPC monitoring systems:
- learned normal-behaviour models separate anomalous periods well (Borghesi et al., 2019; Molan et al., 2023);
- temporal models add value over static ones (Molan et al., 2023; Hundman et al., 2018).
Comparable discrimination. The ROC-AUC values here are comparable to the 0.767 reported for RUAD on Marconi100 (Molan et al., 2023):
- 0.879 for workloads and 0.848 for broad anomalies on the compute nodes;
- 0.83–0.95 for class separation.
This result is numerically higher, but the comparison is descriptive rather than a direct performance ranking. RUAD was evaluated on a 980-node Tier-0 system over ten months, whereas this study covers four virtual machines over 14 days and uses different features, labels and evaluation construction. The result shows that useful ranking is possible on a small real-cluster testbed; it does not establish superiority over RUAD.

Time-series methodology. As in Mohammed et al. (2019), the time-series analysis produced an adequate ARIMA model with white-noise residuals and low forecast error. Its prediction region gives an expected operating band for proactive monitoring.
### 6.4 Practical implications

1. **Deployment design.** The October results supported a layered design (Isolation Forest for level anomalies, LSTM residuals for dynamic anomalies, persistence k = 3). The live held-out validation (Appendix B) refined it:
   - V14 for incidents, because it was the only component that warned early and explained why;
   - static and availability rules for hard limits and missing telemetry;
   - LSTM V8 forecasts as context, because its warning score exceeded its threshold on every live minute;
   - Isolation Forest V7 as a drift indicator only, because on live November data it flagged most idle minutes;
   - persistence, grouping and cooldown to control alert volume.
2. **Monitor the monitoring.** Collector coverage and scrape duration should be surfaced as first-class health signals. The detector showed they can reveal infrastructure faults.
3. **Scheduler context.** The deployed dashboard joins Slurm job context to incidents. A demanding held-out healthy job raised no incident, but 73 of 90 incidents over a benchmark week still opened during Slurm jobs, so workload context remains the main lever for reducing alert volume.
4. **E-mail early warnings.** V14 forecast incidents are P2 and are not e-mailed; e-mailing them would have moved the administrator's warning from 2 to about 32 minutes before the held-out memory failure.

---

## 7. Scope of the Evaluation and Future Work

**Scope.**
- **Size.** The model-development study covers 14 days of a four-node virtualised cluster; the held-out validation covers the live system from 22 to 29 November 2026. The October event register contains service and monitoring incidents and planned stress tests, without hardware failures; the held-out validation contains two injected failures and one healthy job.
- **Label windows.** Registered-event labels use a fixed −5/+10-minute window. As Section 5.7 shows, extending labels to cover the full consequences of an incident substantially changes the measured precision.
- **Platform.** Hardware sensors are not exposed to the KVM guests.

**Future work.**
1. **Larger held-out campaign.** Repeat the held-out validation with more gradual failures, sudden failures with no precursor and healthy jobs run on their own, so that warning times and false-alarm rates can be reported as distributions rather than examples.
2. **Earlier November interventions.** Replay the frozen V14 detector over the 6 and 11 November interventions and score the 2–5 November interventions from the offline raw export.
3. **Incident-duration labelling.** Represent the full impact period of each event and document overlap handling, uncertain labels and node availability.
4. **Supervised failure classification.** Continue or extend the separate `failure_within_1h` classification experiment only with a clearly defined qualifying failure target, leakage-controlled chronological partitions and a held-out event-level evaluation.
5. **Notification policy.** E-mail V14 incidents that carry a time-to-exhaustion forecast, and group incidents by node and fault type rather than by time window.

---
## 8. Interpretation, validity and evidence qualifications

### 8.1 What the models have demonstrated
The results support three defensible conclusions. First, the Isolation Forest score ranks workload, stress-test, service/monitoring and high-activity intervals above idle intervals in this dataset. Second, node-specific threshold calibration improves the sensitivity of the thresholded detector for the registered-event and workload labels, at the cost of a lower overall accuracy and a higher alert rate. Third, the LSTM forecasts selected telemetry variables at multiple horizons and its residuals provide a useful signal for identifying workload-associated changes on the compute nodes.

The class-separation results are ranking results; event-window results indicate whether at least one alert occurred in a registered interval; workload-run results indicate whether an alert overlapped a verified application execution; and LSTM forecast errors measure numerical accuracy for future metric values. Each evaluates a different property.

### 8.2 Interpreting the operating regime
The clean-training CPU medians are extremely low on the compute nodes. This means the training distribution is dominated by quiet operating periods. Scientific workloads therefore produce a strong departure from the baseline, even when they are functioning correctly. In this setting, an elevated anomaly score is best interpreted as “unusual relative to the learned baseline”, not “harmful” or “failed”.

The post-restart state on compute002 and compute003 illustrates a second kind of distribution change. The reported collector count, runnable-process count and scrape-duration changes persist beyond the short registered event windows. This creates a label-scope problem: alerts can be counted as false positives by the strict event labels even when they correspond to a persistent operational change. The expanded-label analysis is informative as a sensitivity analysis, but the additional positive interval should be confirmed independently before it is adopted as definitive ground truth.

### 8.3 Threshold calibration and alert burden
V6 applies one 99th-percentile threshold to all nodes. V7 retains the same Isolation Forest model but calibrates the threshold separately for each node. This addresses the fact that the head node has a different operational role and a higher clean-training score distribution. The increase in event-window sensitivity from 0.170 to 0.585 and the increase in balanced accuracy from 0.538 to 0.715 show that calibration materially changes the operating point.

The trade-off is visible in the reduction in overall accuracy and the modest precision and κ values for some targets. Therefore, V7 should not be described as an unconditional improvement on every metric. It improves recall and balanced accuracy for the registered-event target, while the resulting alert burden and low precision still require operational tuning. A persistence rule can reduce alert episodes, but its effect should be reported together with any change in detection latency and missed-event count.

### 8.4 Telemetry forecasting and event-based failure early warning are different tasks
The real-cluster LSTM uses a 60-minute input sequence and forecasts eight metrics at 1-, 15-, 30- and 60-minute horizons. Its 60-minute skill is metric-dependent: selected network, load and CPU forecasts improve on persistence, while persistence remains stronger at the one-minute horizon. These are forecasts of telemetry values, not predictions that a node or service will fail.

The LSTM residual detector is a separate use of the same forecasting model. It compares an observed value with the model's expected value and flags large standardised residuals. Its strong workload-label performance indicates sensitivity to changes in telemetry dynamics. Its weaker registered-event sensitivity demonstrates that this advantage does not transfer uniformly to service/monitoring events.

The project has also completed an **event-based failure early-warning evaluation on the synthetic reference dataset** (Section 9). There, a persisted anomaly alert is treated as a warning when it occurs before the labelled failure time. The Isolation Forest warned before all 36 gradual September failures, with 115–495 minutes of warning. This is a genuine predictive early-warning result within the synthetic experiment because the warning precedes a separately recorded future failure time. It is not a real Mini-HPC lead-time result, and the synthetic precursor durations are controlled properties of the generated data.

The synthetic early-warning approach is score-and-event based: an anomaly detector raises an alert during a precursor period and the analysis measures the time remaining until failure. It should not be conflated with a supervised classifier that directly outputs a failure probability for a target such as `failure_within_1h`. Any supervised classifier results should be reported separately using its own model, target, validation policy and held-out test results.

### 8.5 Limitations affecting interpretation
The real-cluster study covers four virtual machines over 14 days. The synthetic-reference study covers 12 simulated nodes over three months, with generated fault precursors and complete event ground truth. The synthetic results allow controlled event-based early-warning evaluation but do not establish generalisation to naturally occurring failures on the real Mini-HPC cluster. Neither study establishes generalisation to larger systems, different scheduler configurations, different hardware, or longer seasonal cycles. Because the nodes are KVM guests, the data do not directly expose all physical-host or hardware-sensor conditions. The event catalogue is also small and contains service/monitoring incidents and planned stress tests rather than a broad collection of verified hardware failures.

The fixed −5/+10-minute event windows may not represent the full duration of an incident's consequences. The post-restart sensitivity analysis shows that label duration materially affects precision and F1. The small number of positive events also means that event-level estimates are uncertain. Confidence intervals and repeated-seed variation were not computed; the held-out validation in Appendix B provides the evaluation on a later campaign.

### 8.6 Data consistency and evidence qualifications
Several reported values come from different label definitions, analysis subsets or evaluation scopes. They are retained as reported in their respective analyses and are not directly interchangeable. This section records the scope of each.

1. **Unregistered-activity counts.** Table 3.4 reports 1,110 training-period minutes under its rule-based definition, while Table 5.2 reports 1,056 unregistered high-activity minutes in the class-separation analysis. The two analyses use different class-membership rules, so the counts are presented as separate analysis outputs.
2. **Application inventory.** Section 4.1 describes 44 node-level runs across six applications, while Table 5.5 itemises five workload categories and the 29 runs with verified timings. Runs of the sixth application had no verified start and end times and are therefore not in Table 5.5. The 29/29 result applies to the verified runs listed there, not to every one of the 44 inventory records.
3. **Registered-event minutes.** Table 3.4 reports 183 registered-event minutes. Table 5.2 reports 85 service/monitoring minutes and 98 planned-stress minutes, which sum to 183. The arithmetic is consistent with the stated event-window and class definitions.
4. **Alert-count scope.** The report refers to 1,902 V7 test alerts in the reproducibility note, 1,653 compute-node alerts in the V7/LSTM comparison, and 1,136 test alerts in the V6 global-threshold head-node discussion. These figures refer to different model or node scopes. They are not combined here; the unit of counting (flagged node-minutes, alert records or episodes) should be kept explicit wherever each figure is used.
5. **ARIMA comparison.** The one-step ARIMA improvement over persistence is modest (MAPE 5.05% versus 5.16%), and the 51-hour multi-step error is higher (10.61%). Both results are retained so the one-step result is not overstated as long-range forecasting skill.
6. **Post-restart interpretation.** The report documents concurrent changes in collector count, runnable-process counts and scrape duration after the 31 October exporter-restart incident. These observations support a persistent post-restart monitoring-state change. They do not, by themselves, prove that the exporter restart caused the degradation; service logs, systemd records, process inventories and Prometheus target-health evidence are required for causal attribution.
7. **Head-node security labels.** The reported security-event sample is small and rule-generated. The results are exploratory and should not be described as validation of a general-purpose security detector without independent authentication/security logs and a larger benign-activity sample.

---

### 8.7 Conclusion: real-cluster evaluation

The real-cluster study designed, implemented and evaluated a machine-learning monitoring system for a real virtualised HPC cluster.

**Answers to the research questions.**
- **RQ1.** The Isolation Forest separates the labelled operating classes from idle observations (ROC-AUC 0.83–0.95). It generated at least one alert in each of seven registered event windows and in each of 29 verified workload runs. These results demonstrate anomaly sensitivity to the labelled real-cluster intervals; they do not establish seven failures or distinguish healthy workloads from harmful conditions. The separate synthetic-reference experiment provides the event-based failure early-warning evidence summarised in Section 9.
- **RQ2.** Yes. Node-specific calibration accounts for the head node's distinct baseline, roughly doubles sensitivity and raises balanced accuracy from about 0.55 to above 0.70.
- **RQ3.** Isolation Forest produced the lowest test alert rate in the six-model comparison (6.74%, versus approximately 25% for the alternatives). This is an alert-rate result under the selected test conditions, not a complete ranking of detection quality.
- **RQ4.** ARIMA(2,1,1) provides a modest one-step forecast improvement over persistence for the hourly anomaly score (MAPE 5.05% versus 5.16%); its 51-hour multi-step MAPE is 10.61%. The LSTM improves selected 60-minute telemetry forecasts and its residual detector achieves balanced accuracy 0.95 on workload labels. These real-cluster forecasting results are not themselves failure predictions.
- **RQ6.** Yes, on the synthetic reference dataset. The event-based early-warning analysis found a persisted Isolation Forest warning before all 36 gradual September failures, with 115–495 minutes of warning. The six instantaneous rack power-loss events had no telemetry precursor and were identified at onset by the telemetry-loss rule. These lead times are specific to the synthetic dataset; the real-cluster warning evidence is the minutes-scale result of RQ7.
- **RQ5.** The head node has a distinct baseline and requires role-specific monitoring. The exploratory labels indicate sensitivity to selected SSH activity, but the small sample and low precision do not establish a validated security detector.
- **RQ7.** Yes, for the two held-out injected gradual failures. With every model locked, V14 warned 35.6 minutes before an out-of-memory kill and 20.5 minutes before a descriptor-limit crash; the dashboard gave the administrator 34 minutes, e-mail 2 minutes. A demanding healthy job raised no incident; over a benchmark week the administrator received about 14 incidents a day, 2.4 of them e-mailed (Appendix B).

**Main contribution.** In addition to detecting activity in registered event windows, the system highlighted a persistent monitoring-state change on compute002 and compute003 that lasted for more than 13 hours. This demonstrates the potential operational value of monitoring-infrastructure health signals. The telemetry establishes the state change and its timing, while causal attribution to the exporter restarts remains subject to independent log corroboration.

**Outlook.** The project demonstrated event-based failure early warning on the synthetic reference dataset, anomaly detection and telemetry forecasting on the real Mini-HPC cluster, and a real-cluster early warning on held-out injected failures. Establishing a real-cluster warning-time *distribution* requires a larger campaign with independently verified failures. A supervised `failure_within_1h` classifier is a separate approach and is not inferred from the anomaly-score early-warning results.


---

## 9. Synthetic-Reference Dataset: Detection and Failure Early Warning

### 9.1 Purpose and evidence boundary

This section reports the controlled synthetic-reference experiment documented in *Predictive HPC Cluster Monitoring: Findings Report on the Synthetic Reference Dataset* (Version 1.0, 18 November 2026). It is a separate experiment from the October Prometheus collection on the real Mini-HPC cluster. All warning times, detection rates and alert-volume figures in this section refer only to the supplied 12-node synthetic dataset.

The synthetic track evaluates two capabilities: (i) identifying abnormal operating intervals while avoiding alerts on healthy high-utilisation workloads, and (ii) determining whether persisted anomaly alerts occur before the recorded failure time for gradually developing faults. Because the synthetic event records include event start, failure time, recovery and end, the experiment supports event-level warning-time measurement.

### 9.2 Dataset and evaluation protocol

The dataset contains 317,952 five-minute readings from 12 simulated compute nodes across 1 July–29 September 2026. It has 13 telemetry features and 474 labelled events across six fault classes, rack-level power loss and planned maintenance. July was used for training on normal readings, August for threshold calibration, and September as the single held-out test period.

The six detector configurations were:
- Threshold rules A, including a CPU-utilisation limit;
- Threshold rules B, excluding the CPU-utilisation limit;
- robust IQR statistical baseline;
- Isolation Forest;
- LSTM next-step forecaster used as a residual detector; and
- Isolation Forest + LSTM, which alerts when either model alerts.

A separate telemetry-loss rule detects nodes that stop reporting. Detection was evaluated at reading level, after persistence (k consecutive flagged readings), and after a 30-minute notification cooldown. September was not used to train models, select thresholds or choose rule limits.

### 9.3 Row-level detection performance

**Table 9.1 – September synthetic test results, individual five-minute readings**

| Detector | Precision | Recall | F1 | Normal-reading alert rate | Average precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Threshold rules A (including CPU ≥ 90%) | 0.191 | 0.621 | 0.292 | 15.26% | — | — |
| Threshold rules B (health rules) | 0.999 | 0.597 | 0.748 | 0.003% | — | — |
| Robust IQR baseline | 0.709 | 0.397 | 0.509 | 0.95% | 0.454 | 0.796 |
| **Isolation Forest** | **0.836** | **0.848** | **0.842** | **0.97%** | **0.914** | **0.974** |
| LSTM forecaster residual detector | 0.752 | 0.499 | 0.600 | 0.96% | 0.448 | 0.822 |
| IF + LSTM (either model alerts) | 0.745 | 0.852 | 0.795 | 1.70% | — | — |

Isolation Forest was the strongest single detector by the reported F1 and average-precision measures. It recovered 84.8% of labelled anomalous readings at a 0.97% normal-reading alert rate. The health-oriented threshold rules had very high precision but lower recall, because they generally alerted later when a hard resource limit was crossed.

### 9.4 Detection by fault class and detection delay

Isolation Forest detected all 72 September incidents from the six observable fault classes. The LSTM residual detector detected 60 of the 72 incidents, while the robust IQR baseline detected 49 of 72. The six rack power-loss incidents had no telemetry precursor: the telemetry-loss rule identified them at outage onset (6/6), rather than providing advance warning.

**Table 9.2 – Median delay from fault onset to first persisted alert (k = 2, minutes)**

| Fault class | Isolation Forest | LSTM | Rules B (health) | Robust IQR |
|---|---:|---:|---:|---:|
| CPU contention | 5 | 5 | 5 | 80 |
| I/O congestion | 5 | 5 | 5 | 5 |
| Network degradation | 5 | 5 | 5 | 5 |
| Disk failure | 15 | 37.5 | 152.5 | 170 |
| Memory exhaustion | 22.5 | 92.5 | 130 | 167.5 |
| Thermal shutdown | 70 | Not detected | 205 | Not detected |

The detection-delay results measure time from fault onset to alert. They should not be confused with the earlier warning-time measure, which is calculated from first warning to the later failure time.

### 9.5 Event-based failure early warning

The September synthetic campaign contained 42 fatal failure events: 36 gradual failures (12 disk, 12 memory-exhaustion and 12 thermal-shutdown events) and six instantaneous rack power-loss events. For the early-warning analysis, a warning is the first persisted alert (k = 2) before the recorded failure time. The response time is the interval between that warning and failure.

**Table 9.3 – Early-warning response time on the synthetic September test set**

| Failure class | Failures | Isolation Forest: warned / median (range) minutes | LSTM | Rules B (health) | Robust IQR |
|---|---:|---:|---:|---:|---:|
| Disk failure | 12 | **12 / 393 (195–495)** | 12 / 360 (175–465) | 12 / 228 (125–375) | 12 / 225 (110–370) |
| Memory exhaustion | 12 | **12 / 213 (115–495)** | 12 / 125 (55–275) | 12 / 75 (30–185) | 12 / 35 (15–185) |
| Thermal shutdown | 12 | **12 / 273 (125–395)** | 0 | 12 / 90 (5–305) | 0 |
| Rack power loss | 6 | 0 (no precursor) | 0 | 0 | 0 |
| **Gradual failures warned at least 60 minutes ahead** | **36** | **36** | **23** | **29** | **17** |

On this synthetic test set, Isolation Forest warned before all 36 gradual failures. Its individual warning times ranged from 115 to 495 minutes, and every one exceeded the project's 60-minute target. The median warning time was 393 minutes for disk failure, 213 minutes for memory exhaustion and 273 minutes for thermal shutdown. The six rack power-loss events were instantaneous in the synthetic event design and had no observable precursor, so they could not be predicted from preceding node telemetry; they were instead reported by the telemetry-loss rule at onset.

These results constitute **event-based failure early warning on the synthetic reference dataset**. They do not show that the real Mini-HPC cluster provides the same precursor duration or warning lead time. The synthetic gradual faults have generated precursor phases lasting 125–540 minutes, which materially shape the available warning opportunity.

### 9.6 Healthy busy workloads and false alarms

The healthy-busy test subset contained 34,965 September readings labelled normal with CPU utilisation of at least 80%. It represents successful, demanding computation rather than a fault condition.

**Table 9.4 – Alerts on healthy busy readings (k = 2)**

| Detector | Busy readings alerted | Quieter readings alerted | Busy readings alerted per day |
|---|---:|---:|---:|
| Threshold rules A (including CPU ≥ 90%) | 34.94% | 0.002% | 407 |
| Threshold rules B (health rules) | 0.000% | 0.002% | 0 |
| Robust IQR baseline | 0.074% | 0.103% | 0.9 |
| Isolation Forest | 0.109% | 0.297% | 1.3 |
| LSTM forecaster residual detector | 0.003% | 0.034% | 0.03 |

The CPU-utilisation rule alerted on approximately 35% of healthy busy readings. In contrast, the learned detectors alerted on no more than 0.109% of those readings. This supports the interpretation that high CPU utilisation alone is a poor proxy for failure when heavy scientific workloads are legitimate.

**Table 9.5 – Notifications per day for the 12-node cluster (September, 30-minute cooldown grouping)**

| Detector | Persistence k | Notifications/day | True alerts/day | False alarms/day |
|---|---:|---:|---:|---:|
| Threshold rules A | 2 | 32.3 | 3.0 | 29.3 |
| Threshold rules B | 2 | 2.5 | 2.4 | 0.03 |
| Robust IQR baseline | 3 | 2.1 | 1.7 | 0.37 |
| Isolation Forest | 2 | 8.0 | 3.9 | 4.1 |
| **Isolation Forest** | **3** | **5.5** | **3.8** | **1.7** |
| LSTM forecaster residual detector | 2 | 3.2 | 2.4 | 0.73 |
| **LSTM forecaster residual detector** | **3** | **1.7** | **1.7** | **0.0** |
| IF + LSTM | 3 | 5.5 | 3.8 | 1.7 |

At k = 3, Isolation Forest produced approximately 5.5 notifications per day across 12 nodes, including 1.7 false alarms per day, while retaining detection of all observable incidents. The LSTM produced 1.7 notifications per day and no false alarms in the September synthetic test, but it missed thermal-shutdown incidents. A lower alert count therefore does not imply better overall coverage.

### 9.7 Model contribution and temperature ablation

The synthetic evaluation supports a layered detector design. Isolation Forest provides the broadest observable-fault coverage and the earliest warning for gradual failure classes. The LSTM forecaster models normal next-step telemetry and provides a low-noise residual signal, but misses slow, smooth thermal drift. Health-oriented threshold rules are interpretable and precise but generally alert later. The telemetry-loss rule covers instantaneous outages that cannot be anticipated from host telemetry.

**LSTM forecast task.** The LSTM receives the previous 12 five-minute readings (one hour) of all 13 features for a node and predicts that node's next five-minute reading for all 13 features. On September normal readings, it forecasts better than a naive persistence forecast for 11 of 13 features. The largest reported improvements are 36% for network errors, 25% for iowait, 24% for disk-I/O utilisation and 22% for network transmit. Used as a residual detector, it identifies 60 of 72 observable September incidents, but does not detect thermal shutdown. Its alert burden is 0.73 false alarms per day at k = 2 and zero at k = 3 in this synthetic test.

The synthetic dataset contains CPU temperature, whereas the KVM guests on the real Mini-HPC cluster do not expose that sensor. Removing CPU temperature from the synthetic Isolation Forest reduced average precision from 0.914 to 0.901 and F1 from 0.842 to 0.824. Detection of thermal-shutdown readings decreased from 77.9% to 60.2%. This ablation indicates that some thermal patterns remain visible through other features, but the real-cluster deployment cannot rely on CPU-temperature rules or temperature-dependent warning behaviour.

### 9.8 Interpretation and limits of the synthetic early-warning result

The synthetic experiment provides evidence that anomaly-score thresholding can act as an early-warning mechanism when a fault develops through observable precursor stages. It does not show that all failures are predictable: instantaneous rack power loss had no precursor and could only be detected when telemetry stopped. The early-warning results also depend on the synthetic fault signatures, precursor lengths, labelled onset times and the 12-node simulated environment.

The findings should therefore be stated precisely:
- failure early warning was evaluated and demonstrated for gradual fault classes on the synthetic reference dataset;
- the Isolation Forest provided at least 60 minutes of warning for all 36 gradual synthetic September failures;
- the real Mini-HPC October evaluation demonstrated anomaly detection and telemetry forecasting, not multi-hour failure warning;
- real-cluster early warning was evaluated separately on held-out injected failures (Appendix B), with warnings of 20–36 minutes rather than hours.

The event-based early-warning analysis in this section is not a supervised `failure_within_1h` classifier result. A supervised failure-probability model is a separate modelling approach and must be assessed with its own target definition, frozen decision threshold, held-out evaluation, event-level recall, false-alarm rate and lead-time analysis.

---

## 10. Integrated Conclusion

The project has produced two complementary bodies of evidence. On the 12-node synthetic reference dataset, Isolation Forest and the other detector configurations were evaluated against labelled operating conditions and fault incidents. The Isolation Forest achieved F1 0.842 and average precision 0.914, detected all 72 observable September incidents and warned before all 36 gradual failures, with 115–495 minutes of synthetic warning. Instantaneous rack power-loss events had no precursor and were detected at onset by the telemetry-loss rule. This is a completed event-based failure early-warning result under the synthetic evaluation conditions.

On the real KVM-hosted Mini-HPC cluster, the project processed 49.6 million Prometheus samples into an auditable four-node dataset, compared Isolation Forest variants, investigated node-specific calibration, evaluated alternative unsupervised detectors, forecast telemetry with LSTM and ARIMA, and identified a persistent monitoring-state change on two compute nodes. The October real-cluster study demonstrates anomaly detection and telemetry forecasting. It does not establish the same multi-hour warning lead times observed on the synthetic dataset.

A held-out validation of the deployed system then tested real-cluster early warning directly. With every model locked, the V14 detector warned 35.6 minutes before an out-of-memory kill and 20.5 minutes before a file-descriptor crash, with an accurate time-to-exhaustion forecast; static rules warned later or not at all, and Isolation Forest V7 and the LSTM warning score flagged most idle minutes on live data. The administrator saw the warning on the dashboard 34 minutes ahead, but by e-mail only 2 minutes ahead, and received about 14 dashboard incidents a day during a benchmark week.

The combined evidence supports a layered monitoring design in which each component has one job: an explained detector (V14) for incidents, static and availability rules for hard limits, LSTM forecasts for context, Isolation Forest for drift, and persistence, grouping and cooldown for notifications. Failure-warning claims are made only against explicitly defined failure times, and real-cluster warning times are reported as examples from two held-out failures, not as a general distribution.

---

## References

1. Aksar, B., Sencan, E., Schwaller, B., Aaziz, O., Leung, V. J., Brandt, J., Kulis, B., Egele, M., & Coskun, A. K. (2023). Prodigy: Towards unsupervised anomaly detection in production HPC systems. In *Proceedings of SC '23*. ACM.
2. Borghesi, A., Bartolini, A., Lombardi, M., Milano, M., & Benini, L. (2019). Anomaly detection using autoencoders in high performance computing systems. *Proceedings of the AAAI Conference on Artificial Intelligence*, 33(01), 9428–9433. https://doi.org/10.1609/aaai.v33i01.33019428
3. Braei, M., & Wagner, S. (2020). Anomaly detection in univariate time-series: A survey on the state-of-the-art. *arXiv:2004.00433*.
4. Hundman, K., Constantinou, V., Laporte, C., Colwell, I., & Soderstrom, T. (2018). Detecting spacecraft anomalies using LSTMs and nonparametric dynamic thresholding. In *Proceedings of the 24th ACM SIGKDD Conference* (pp. 387–395). https://doi.org/10.1145/3219819.3219845
5. Kim, S., Choi, K., Choi, H.-S., Lee, B., & Yoon, S. (2022). Towards a rigorous evaluation of time-series anomaly detection. *Proceedings of the AAAI Conference on Artificial Intelligence*, 36(7). https://doi.org/10.1609/aaai.v36i7.20680
6. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. In *Proceedings of the 8th IEEE International Conference on Data Mining* (pp. 413–422). https://doi.org/10.1109/ICDM.2008.17
7. Mohammed, B., Awan, I., Ugail, H., & Younas, M. (2019). Failure prediction using machine learning in a virtualised HPC system and application. *Cluster Computing*, 22(2), 471–485. https://doi.org/10.1007/s10586-019-02917-1
8. Molan, M., Borghesi, A., Cesarini, D., Benini, L., & Bartolini, A. (2023). RUAD: Unsupervised anomaly detection in HPC systems. *Future Generation Computer Systems*, 141. https://arxiv.org/abs/2208.13169
9. Netti, A., Kiziltan, Z., Babaoglu, O., Sîrbu, A., Bartolini, A., & Borghesi, A. (2020). A machine learning approach to online fault classification in HPC systems. *Future Generation Computer Systems*, 110, 1009–1022. https://doi.org/10.1016/j.future.2019.11.029
10. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
11. Sarfraz, M. S., Chen, M.-Y., Layer, L., Peng, K., & Koulakis, M. (2024). Position: Quo vadis, unsupervised time series anomaly detection? In *Proceedings of ICML 2024*. https://arxiv.org/abs/2405.02678
12. Sencan, E., et al. (2025). Refine: A robust approach to unsupervised anomaly detection for production HPC systems. In *ISC High Performance 2025*.
13. Tatbul, N., Lee, T. J., Zdonik, S., Alam, M., & Gottschlich, J. (2018). Precision and recall for time series. In *Advances in Neural Information Processing Systems 31* (pp. 1920–1930).

14. Malhotra, P., Vig, L., Shroff, G., & Agarwal, P. (2015). Long short term memory networks for anomaly detection in time series. In *Proceedings of ESANN 2015* (pp. 89–94).

---

## Appendix A. Reproducibility

| Item | Detail |
|---|---|
| Feature pipeline | `HPC_Feature_Engineering_DuckDB_v6.ipynb` (DuckDB) |
| Model inputs | `model_input_1min_v6.parquet` (80,640 × 30), `labels_1min_v6.parquet` |
| V6 baseline and diagnostics | `pipeline_run_manifest.json`, `v6_baseline_report/`, `diagnostics_v6/` |
| V7 Isolation Forest | `Isolation Forest.ipynb`; reproduced exactly (scikit-learn 1.9.1) |
| V8 LSTM | `LSTM.ipynb` (PyTorch); results from the saved notebook outputs |
| Supplementary analyses | `analysis/repro_v7.py`, `analysis/real_eval.py`, `analysis/sweep.py`, `analysis/consensus.py`, `analysis/events_final.py`, `analysis/extra_eval.py`, `analysis/replay_engine.py`, `analysis/figs_final.py` |
| Held-out validation (Appendix B) | `analysis/holdout_eval.py`, `analysis/figs_holdout.py`, `analysis/v14_replay.py`; inputs in `analysis/inputs/holdout_2026-11-29/`; experiment scripts in `Fault Injections/scripts/held_out_2026-11-29/` |

---

The analysis scripts write reproducible tables and figures to `analysis/outputs/` and `analysis/figures/`. The V7 scored input used by the supplementary evaluation is retained under `analysis/inputs/`. See `analysis/README.md` for the run order and environment requirements.

---

## Appendix B. Held-out validation of the deployed system (November 2026)

### B.1 Purpose

The October study showed that the models could detect unusual behaviour, but every October event was caught at the moment it started, not before. It therefore could not show whether the system gives an administrator time to act before a failure. This appendix reports a separate validation designed to answer that question on the real cluster.

The validation addressed five questions, which follow the mentor's review:

1. Does any model warn before a real failure, and how much time does the administrator have to respond?
2. How often does the system raise alerts during healthy, demanding workloads, and how many alerts does an administrator receive in a typical day?
3. Does the system work on fresh experiments that were not used to build or adjust any model?
4. What does each model contribute compared with a simple threshold approach, in both detection and false alarms?
5. Does the dashboard turn a model result into a clear, secure and rate-limited notification?

### B.2 Definitions

A **failure time** was taken from an independent record: the kernel log or the experiment log. It was never taken from a model.

The **warning time** is the failure time minus the time of the first warning. A warning counts as an early warning only if it comes before the failure. An alert at or after the failure counts as a detection, not a warning.

The **administrator's response time** is the failure time minus the time at which the administrator was actually notified, either by a dashboard incident or by e-mail.

### B.3 The November fault-injection register

Fifteen controlled interventions were carried out between 2 and 11 November 2026. They are recorded in `data/events_november_2026.csv` with the affected nodes, start and end times, observed impact, recovery and the strength of the evidence. They include CPU stress, memory pressure, a memory leak, a file-descriptor leak, a filling root filesystem, packet loss towards the NFS server, an MPI stall and an NFS metadata storm.

These interventions were not used as evaluation evidence, for two reasons:

- Prometheus keeps at most 10 GiB of data. By the time of the evaluation it had deleted everything recorded before about 18:00 UTC on 6 November, so the seven interventions of 2–5 November could no longer be scored from the cluster.
- The live score history of the deployed V14 detector starts on 22 November, after all fifteen interventions. The only live model scores that cover the 11 November interventions are those of Isolation Forest V7, which on live November data flags most idle minutes (Section B.6) and therefore carries no useful signal.

The evaluation was instead built on three new experiments run against the live system. This is a stronger test, because no model could have been adjusted to them.

### B.4 Held-out experiments, 29 November 2026

At 14:27:41 UTC, a fingerprint (MD5 checksum) of every model and scoring file was recorded. Nothing was retrained or re-thresholded afterwards. Twelve seconds later, three experiments started at the same time on three different nodes, so that every alert could be traced to one experiment.

**Table B.1 – Held-out experiments (times in UTC)**

| Experiment | Node | What was done | Start | Outcome |
|---|---|---|---|---|
| HO-MEMLEAK-01 | compute002 | A process allocated 64 MB of memory every 10 seconds, with no job running | 14:27:53 | The kernel's out-of-memory killer ended the process at **15:08:36**, when it held 15.8 GB. The node stayed up. |
| HO-FDLEAK-01 | compute003 | A process opened 43 files per second without closing them | 14:27:53 | The process crashed at **14:53:31** when it reached its limit of 65,536 open files. |
| HO-HEALTHY-01 | compute001 | A demanding but healthy job: 8 CPU workers, 2 memory workers using 40% of RAM, and 1 disk worker, for 40 minutes (Slurm job 670) | 14:27:53 | The job completed successfully at 15:07:57. Any alert it caused is a false alarm. |

The two failures are real failures of the affected process: an out-of-memory kill and a crash at the open-file limit. The scripts, the exact procedure and the exported data are in `Fault Injections/scripts/held_out_2026-11-29/` and `analysis/inputs/holdout_2026-11-29/`.

### B.5 Results: warning time and response time

**Table B.2 – First warning before each failure**

| Detector | Memory leak: first warning | Warning before failure | File leak: first warning | Warning before failure | Healthy job: minutes flagged |
|---|---|---|---|---|---|
| **V14 detector** | 14:33 | **35.6 min** | 14:33 | **20.5 min** | 40 of 40 |
| Static rule: memory ≥ 88% | 15:04 | 4.6 min | — | missed | 0 of 40 |
| Static rule: memory ≥ 95% | 15:07 | 1.6 min | — | missed | 0 of 40 |
| Static rule: CPU ≥ 95% | — | — | — | missed | 39 of 40 |
| Isolation Forest V7 | flagged every minute, including before the experiment | not meaningful | flagged every minute | not meaningful | 40 of 40 |
| LSTM V8 warning score | flagged every minute on every node | not meaningful | flagged every minute | not meaningful | 40 of 40 |
| **Administrator: dashboard incident** | 14:34:38 | **34.0 min** | 14:34:38 | 18.9 min | no incident |
| **Administrator: first e-mail** | 15:06:38 | **2.0 min** | 15:06:38 | after the failure | no e-mail |

Source: `analysis/outputs/holdout_event_detection.csv`.

**A real-cluster early warning.** On compute002, V14 flagged a memory surge at 14:33, five minutes after the leak began. At 14:36 it forecast that memory would reach 95% in about 29 minutes, which pointed to 15:05. Memory actually reached 95% at 15:07, two minutes later than forecast. The process was killed at 15:08:36. The dashboard incident opened at 14:34:38. It named the node, the metric, the reason ("memory rising fast with no job computing") and a command to find the cause (`ps aux --sort=-rss | head`). An administrator watching the dashboard therefore had 34 minutes to act.

**Why the e-mail came late.** The dashboard e-mails only P1 (critical) incidents. V14's early warning is a P2 (warning) incident, so it was shown on the dashboard but not e-mailed. The first e-mail was triggered when memory crossed the static 95% limit, two minutes before the failure. E-mailing V14 incidents that carry a time-to-exhaustion forecast would have moved the e-mail to about 32 minutes before the failure.

### B.6 What each component contributed

- **V14** was the only component that warned early and explained why. It caught both leaks within five minutes of their start, forecast the memory failure accurately, and caught the file leak, for which no static rule exists.
- **Static rules** were precise but late. They warned 1.6–4.6 minutes before the memory failure, missed the file leak, and fired on the healthy job for almost every minute because CPU use was at 100%.
- **Isolation Forest V7** flagged 50–100% of idle minutes before any experiment began. Its thresholds were set on October data, and the cluster's normal behaviour has changed since then, partly because of the node_exporter collector change of 13 November. Its flags therefore carried no information about these experiments. This supports its role as a drift indicator rather than an alarm.
- **The LSTM V8 warning score** was above its threshold every minute on every node. This supports the decision to use only its forecast values, never its score, in the dashboard.

The components were not judged by the number of alerts they raised. V14 flagged the healthy job more often than the static rules did, yet it was the only component that gave a usable warning.

### B.7 Healthy workloads and alerts per day

**The held-out healthy job.** V14 and the static CPU rule flagged the job for almost every minute, but the dashboard's alert engine opened no incident and sent no e-mail for compute001. The administrator therefore received no false alarm from this run.

**A normal week.** The dashboard's own records show what the administrator actually received between 23 and 29 November, a week that included HPL and HPCG benchmark runs.

**Table B.3 – Incidents and e-mails received by the administrator**

| Day | Incidents | Critical (P1) | Opened during a Slurm job | Incidents e-mailed | E-mails sent |
|---|---|---|---|---|---|
| 23 Nov (from 11:50) | 16 | 3 | 15 | 1 | 0 |
| 24 Nov | 16 | 4 | 10 | 3 | 20 |
| 25 Nov | 18 | 1 | 16 | 1 | 5 |
| 26 Nov | 10 | 4 | 9 | 4 | 26 |
| 27 Nov | 21 | 4 | 17 | 4 | 24 |
| 28 Nov | 6 | 0 | 5 | 0 | 0 |
| **Average, 24–28 Nov** | **14.2** | **2.6** | **11.4** | **2.4** | **15.0** |

Source: `analysis/outputs/live_alert_burden.csv`.

In a typical day, the administrator saw about 14 incidents on the dashboard and was e-mailed about two or three of them. Most incidents were caused by healthy work: 73 of the 90 incidents opened while a Slurm job was running, and 51 of these were CPU or load warnings during benchmarks. None of those was e-mailed, but they make up most of the incident list. A busy cluster is not necessarily an unhealthy cluster, and the system does not yet always tell the two apart.

### B.8 The alert workflow

The validation confirmed the following parts of the dashboard workflow on the live system:

| Requirement | Result |
|---|---|
| Affected node, time and reason | Every incident names the node, start time, metric, value, limit and reason |
| Suggested investigation | Every incident carries a ready-to-run diagnostic command |
| External notification | E-mail for P1 incidents; 87 deliveries were recorded between 24 and 29 November |
| Grouping and cooldown | Both leaks were grouped into one incident, and one batch of e-mails was sent for it. Grouping by time window also merged two unrelated faults on two nodes, which hides the fact that there were two problems |
| Authentication | Invitation-only accounts, one-time e-mail codes, roles and an audit log |
| Missing or outdated telemetry | Stale data (older than 120 seconds) raises a warning, and a node that stops answering raises a critical incident; 8 such incidents were raised during the week |

### B.9 What this validation shows, and its limits

The validation shows that, on this four-node cluster and for two gradually developing failures, the deployed system detected the problem within five minutes, warned 20–36 minutes before the failure, forecast the memory failure accurately and suggested a useful check, while a healthy demanding job raised no incident.

It has clear limits:

- **Two failures are examples, not a distribution.** The warning times show what the system can do, not what it will typically do.
- **The tests suit V14.** Its memory-surge and file-leak rules were designed for failures of this kind. Sudden failures with no warning signs, and network or storage faults, were not repeated in this validation.
- **The faults were injected.** They used real failure mechanisms, but natural leaks may be faster or slower, and the warning time depends on the leak rate.
- **The daily alert count is still high.** About 14 dashboard incidents a day during a benchmark week is more than an administrator should need to review.
- **No hardware failures.** The virtual machines have no temperature, power or disk-health sensors, so no claims are made about hardware faults on the real cluster.

---

## Appendix C. Synthetic-reference evaluation reproducibility

| Item | Detail |
|---|---|
| Dataset | 12-node synthetic SCC reference dataset, 1 July–29 September 2026, five-minute readings |
| Dataset size | 317,952 readings; 13 telemetry features; 474 labelled events as recorded in the synthetic findings report |
| Training and calibration | July normal readings for model training; August normal readings for score-threshold calibration and rule selection |
| Held-out evaluation | September 2026, evaluated once after thresholds and rules were frozen |
| Isolation Forest and IQR | Notebooks 02–03; 150-tree Isolation Forest trained on July normal readings |
| Episode and lead-time evaluation | Notebook 04; persisted alerts and event-based warning times |
| LSTM and model comparison | Notebook 05, *LSTM forecaster and model comparison*; PyTorch, seed 42; outputs in `artifacts/nb05/` |
| Temperature ablation and figures | `analysis/ablation.py`, `analysis/figs_new.py`, `analysis/figs_old.py` |

The detailed synthetic dataset report is titled *Predictive HPC Cluster Monitoring: Findings Report on the Synthetic Reference Dataset* (Version 1.0, 18 November 2026). Its 17 synthetic-dataset figures and the underlying `artifacts/nb05/` outputs are kept with the project repository, so the figures and tables can be regenerated and checked independently of the real-cluster analysis.
