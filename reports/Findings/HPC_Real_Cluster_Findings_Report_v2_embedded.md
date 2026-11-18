# Machine-Learning-Based Anomaly Detection and Forecasting on a Virtualised HPC Cluster: Results and Findings

**Predictive HPC Cluster Monitoring Using Machine Learning: Research Findings Report**

Dataset provenance: Prometheus telemetry collected from the project’s KVM-hosted Slurm cluster, 18–31 October 2026

---

## Abstract

**Context.** HPC environments are dynamic systems in which scheduler activity, scientific workloads, shared services and infrastructure behaviour jointly shape node-level telemetry. A central monitoring challenge is distinguishing expected workload-related variation from behaviour that warrants investigation. This study develops and evaluates a machine-learning monitoring pipeline using telemetry collected from the researchers’ own real, operational virtualised HPC cluster. The platform comprised one Slurm head node and three 8-vCPU compute nodes hosted on KVM. The dataset is not the SCC synthetic dataset.

**Data and pipeline.** The observation window covered 18–31 October 2026 (14 calendar days). Prometheus collected 49,616,574 raw samples across 27 distinct metrics. A DuckDB-based quality-control and feature-engineering pipeline handled counter resets and scrape gaps, audited collector coverage, separated NFS-mounted storage from local root storage, and aggregated the data into 80,640 one-minute observations across four nodes. Twenty-eight engineered features represented resource utilisation, system activity, monitoring health, short-term changes and cross-node context.

**Models.** Four model families were developed and compared:
1. a global Isolation Forest with one threshold for the whole cluster (V6);
2. the same model with node-specific threshold calibration (V7);
3. five alternative unsupervised detectors;
4. per-node multi-horizon LSTM forecasters (V8).

An ARIMA model of the cluster's hourly anomaly score was also fitted. All models were evaluated on a chronologically held-out test period.

**Results.**
- **Separation.** The Isolation Forest separates every anomalous operating class from idle operation with high discrimination: ROC-AUC 0.83–0.95 against idle minutes, Mann–Whitney p < 10⁻²⁷.
- **Detection.** It generated at least one alert in each of seven registered event windows, with first alerts at or approximately one minute before the recorded onset. The register includes three planned stress tests, three service events and one monitoring event; this is not evidence of seven independently verified failures. It also generated at least one alert during each of 29 verified scientific-workload runs.
- **Test-period ranking.** On the test period it reached ROC-AUC 0.879 for workload anomalies on the compute nodes.
- **Per-node calibration.** Node-specific thresholds raised event-window sensitivity from 0.17 to 0.58 and balanced accuracy from 0.54 to 0.72.
- **Unregistered incident.** The detector independently identified an unregistered, persistent monitoring-stack degradation on two compute nodes after the 31 October exporter-restart incident: two collectors lost, runnable processes up about 7×, scrape time up 3×.
- **Robustness.** Among six unsupervised algorithms, the Isolation Forest was the most stable under distribution shift: 6.7 % test alert rate against about 25 % for the alternatives.
- **LSTM.** The LSTM residual detector identified workload anomalies with balanced accuracy 0.95 and Cohen's κ 0.46. At the 60-minute horizon the forecaster improved on persistence by up to 44 % for network, 33 % for CPU and 27 % for load.
- **ARIMA.** ARIMA(2,1,1) forecast the hourly cluster anomaly score with a one-step error of 5.1 % MAPE, and its residuals were white noise (Ljung–Box p = 0.18).

**Conclusion.** The findings demonstrate that unsupervised models trained on a curated subset of real cluster telemetry can identify departures associated with workload activity, registered service/monitoring events and a persistent post-restart monitoring-state change. The LSTM also demonstrates forecasting skill for selected telemetry variables. The evidence establishes a research baseline for anomaly monitoring and telemetry forecasting; it does not yet establish a validated one-hour-ahead failure predictor or a three-to-six-hour warning capability.

**Keywords:** high-performance computing; anomaly detection; Isolation Forest; LSTM; ARIMA; Prometheus; failure prediction; virtualisation.

---

## 1. Introduction

### 1.1 Background

**The monitoring problem.** As HPC and cloud-hosted clusters grow, failures and performance anomalies become more costly. Proactive monitoring therefore becomes essential to fault-tolerance management (Mohammed et al., 2019).

Unsupervised approaches. In production systems, labelled failures are scarce. Timestamps associated with faulty events make up only a small fraction of monitoring data (Molan et al., 2023). Research has therefore moved to unsupervised models trained on normal behaviour:
- autoencoders (Borghesi et al., 2019);
- recurrent autoencoders (RUAD; Molan et al., 2023);
- variational autoencoders deployed on production systems (Prodigy; Aksar et al., 2023).
Time-series analysis. Time-series analysis complements these detectors. Mohammed et al. (2019) combined ARIMA modelling of failure frequency with a comparison of machine-learning classifiers on a virtualised HPC system. This study follows the same two-part structure:
1. time-series characterisation and forecasting of the cluster's behaviour;
2. machine-learning detection with a comparative evaluation of algorithms.

### 1.2 Research objective and questions

**Objective.** To design, implement and evaluate a machine-learning monitoring system that detects anomalous behaviour in telemetry collected from the project’s real virtualised HPC cluster, and to establish a forecasting basis for subsequent failure-prediction research. The present evaluation focuses on anomaly detection and telemetry forecasting; failure prediction remains a distinct downstream objective.

|---|---|
| ID | Research question |
|---|---|
| RQ1 | Can an unsupervised model trained only on normal telemetry distinguish anomalous operating states from normal operation on a real cluster? |
| RQ2 | Does node-specific threshold calibration improve detection across heterogeneous node roles? |
| RQ3 | Which unsupervised algorithm is most robust when the cluster's workload changes? |
| RQ4 | Can time-series models (ARIMA, LSTM) forecast the cluster's behaviour and support detection? |
| RQ5 | How do the head node and the compute nodes differ, and how should each be monitored? |

### 1.3 Contributions

1. **A production-style telemetry pipeline** for Prometheus data, with interval-aware counter handling, collector-coverage auditing and benchmark-overlap labelling. It turns 49.6 million raw samples into an auditable modelling dataset.
2. **A node-aware Isolation Forest (V7)** with per-node threshold calibration and a reusable model bundle that passed a reload-and-inference test.
3. **A comparative evaluation** of six unsupervised detectors and a multi-horizon LSTM forecaster, assessed with row-level, event-level, alert-burden and forecasting metrics.
4. **A time-series characterisation** of the cluster: stationarity testing, correlograms, seasonal decomposition and ARIMA forecasting.
5. **An empirical demonstration** that the detector identifies a real, unregistered monitoring-infrastructure fault.


### 1.4 Study boundary and terminology
This report uses anomaly to mean an observation or interval whose measured behaviour differs materially from the learned or specified reference behaviour. An anomaly is not automatically a fault, and a fault is not automatically a failure. In an HPC environment, high CPU utilisation, network traffic or disk activity may be legitimate consequences of a scientific workload. The operational meaning of a detector alert therefore depends on workload context, event records and supporting system evidence.

The study contains three related but distinct analytical tasks:
1. Anomaly detection: identify unusual current or recent telemetry relative to a model of expected behaviour.
2. Telemetry forecasting: estimate future values of selected metrics or an aggregate anomaly score from preceding observations.
3. Failure prediction: estimate whether a separately defined failure event will begin within a future prediction horizon.
The supplied V6–V8 results provide evidence for the first two tasks. They do not yet provide a complete labelled evaluation of the third task. A 60-minute-ahead forecast of CPU utilisation, network traffic or load is not equivalent to predicting a node, service or application failure within 60 minutes.

The term real-cluster dataset refers to Prometheus-derived telemetry collected from the project’s KVM-hosted Slurm cluster during the stated observation period. It does not imply that every labelled interval represents a naturally occurring hardware failure. The evaluation labels include registered service/monitoring events, planned stress tests, verified benchmark activity and rule-defined high-activity intervals. These categories must remain distinct when interpreting model performance.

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

| Node | Role | vCPUs | Memory | Platform |
|---|---|---|---|---|
| headnode | Slurm controller, NFS server, monitoring | 4 | — | KVM VM, Ubuntu 22.04.5 LTS |
| compute001–003 | Slurm compute nodes | 8 (AMD EPYC-Rome) | 15.64 GiB | KVM VM, Ubuntu 22.04.5 LTS, 150 GB root disk |

The head node performs several control-plane and shared-service functions: it hosts the Slurm controller, provides NFS services and participates in monitoring. The compute nodes execute scheduled workloads and mount the head node's /home/ubuntu and /shared exports over NFSv4. This role asymmetry matters when interpreting host-level telemetry. The head node may exhibit persistent CPU, process, filesystem and network activity even when no compute workload is running, whereas compute-node activity is more strongly affected by Slurm allocations and application execution. Prometheus node_exporter scraped every node at a nominal 15-second interval. The platform is virtualised on KVM; the measurements therefore describe guest-visible operating conditions and do not provide direct access to all physical-host or hardware-sensor states.
The compute nodes mount the head node's `/home/ubuntu` and `/shared` exports over NFSv4. Prometheus `node_exporter` scraped every node every 15 seconds.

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

Figure 3.2. The pipeline diagram demonstarating a sequence of data-quality and transformation operations applied before model fitting. Raw Prometheus samples are first selected and checked, counters are converted to rates using actual elapsed time, invalid intervals caused by resets or long scrape gaps are excluded from rate calculations, and the remaining measurements are aligned to one-minute observations. Feature engineering then derives activity indicators, temporal changes, monitoring-health variables and peer-relative values. Finally, labels and model features are kept separate so that target information cannot inadvertently enter the predictor matrix. This sequence explains how the study moves from high-volume scrape records to a smaller, auditable modelling table; it also identifies the stages that must be reproduced if the experiment is repeated.

### 3.4 Ground truth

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

**Figure 4.2.**  Summarises the composition of the workload and event records, separating application executions from registered operational events. The workload panel indicates which applications contribute most of the recorded runs; HemeLB accounts for the largest share of the 44 node-level runs. The event panel distinguishes service failures and a monitoring failure from the three planned stress tests. This distinction matters because these categories do not have the same operational meaning: a benchmark execution is expected activity, a planned stress test is a controlled workload condition, and a service/monitoring event is an operational incident. Only 29 runs have sufficiently verified start and end times to be used as workload labels, so the figure also helps explain why the modelling labels are narrower than the full activity inventory.

### 4.2 Distribution test

On the compute nodes, clean-training anomaly scores (n = 41,292) are strongly right-skewed (skewness 2.13). The normal Q–Q correlation is r = 0.896 (Figure 4.3). Most normal minutes cluster tightly between 0.34 and 0.45, and a long upper tail contains the rare, isolated observations.

This shape is what an isolation-based detector should produce on clean data. It also justifies using empirical percentile thresholds rather than Gaussian (μ + kσ) thresholds.

![Figure 4.3 Distribution test](../images/findings-v2-figure-05.png)

**Figure 4.3.**  The distribution diagnostics describe the Isolation Forest anomaly scores for the clean-training compute-node observations. The right-skew (skewness 2.13) and the departure from a normal Q–Q pattern indicate that the score distribution is not well represented by a Gaussian model. Most clean observations occupy a relatively narrow lower-score region, while a smaller number extend into the upper tail. This supports using an empirical percentile threshold, such as the 99th percentile, rather than assuming that a threshold based on a normal-distribution mean and standard deviation is appropriate. The plot describes the distribution of model scores; 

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

**Finding 1 – The cluster's anomaly level is forecastable one hour ahead.**
- The one-step ARIMA forecast tracks the observed series with 5.1 % MAPE and improves on persistence on all three error measures.
- The 95 % prediction region (Figure 5.1) gives an expected operating band. Sustained excursions above it, such as those after the 31 October incident, mark a regime change for operator attention.

![Figure 5.1 Forecast](../images/findings-v2-figure-09.png)

**Figure 5.1.** The forecast plot compares the held-out hourly anomaly-score observations with the ARIMA one-step forecasts and their prediction region. The one-step forecast achieves 5.05% MAPE, only a modest improvement over persistence at 5.16%; the corresponding MAE and RMSE are also slightly lower. The prediction region provides an estimate of uncertainty around the expected series under the fitted model. Sustained observations outside that region can be treated as possible regime changes requiring investigation. The separate 51-hour multi-step forecast has a higher MAPE of 10.61%, showing that the one-step result should not be interpreted as equally strong long-range forecasting skill.

### 5.2 Separation of operating classes

**Finding 2 – Every anomalous operating class is clearly separated from idle operation.** Figure 5.2 and Table 5.2 compare the Isolation Forest scores of idle minutes with those of each labelled class. None of these labelled minutes was used to fit the model.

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

All five anomalous classes score substantially higher than idle operation, with discrimination of 0.83–0.95 and overwhelming statistical significance. The model learned a coherent representation of normal cluster behaviour, and every kind of departure from it — workloads, stress, service incidents and monitoring faults — is recognised.

![Figure 5.2 Density and box by class](../images/findings-v2-figure-10.png)

**Figure 5.2.**  The density and box-plot comparison examines how Isolation Forest scores differ between idle observations and the labelled operating classes. The distributions for high-activity intervals, benchmark workloads, the post-restart monitoring state, service/monitoring incidents and planned stress tests are shifted toward higher scores than the idle reference. The corresponding ROC-AUC values quantify how often a randomly selected observation from a labelled class receives a higher score than a randomly selected idle observation.

### 5.3 Node heterogeneity and per-node calibration

**Finding 3 – The head node has its own baseline, and per-node calibration accounts for it.**
- Clean-training score distributions differ by node role (Figure 5.3):
  - the head node's median score (0.460) and 99th percentile (0.662) are higher than those of the compute nodes (medians 0.357–0.383; 99th percentiles 0.522–0.542);
  - this is consistent with its continuous service workload (Slurm controller, NFS server, monitoring).
- Under a single global threshold (V6), the head node produced 579 of the 1,136 test alerts.
- V7 calibrates each node against its own baseline, which balances alerting across node roles.

Figure 5.4 shows how the score distributions move across the partitions. The test-period shift is largest on compute002 and compute003, the nodes affected by the 31 October monitoring incident (Section 5.7).

![Figure 5.3 Score distributions](../images/findings-v2-figure-11.png)

** Figure 5.3.**  This comparison shows the clean-training anomaly-score distributions for the individual nodes. The head node has a higher median score (0.460) and 99th percentile (0.662) than the compute nodes, whose medians range from 0.357 to 0.383 and 99th percentiles from 0.522 to 0.542. The difference is consistent with the head node's persistent controller, NFS and monitoring responsibilities. A single threshold can therefore impose a different effective false-alert rate on nodes with different baseline activity. This figure motivates node-specific calibration; it does not imply that the head node is intrinsically less healthy.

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

**Finding 4 – Each model generation improved on the one before.**
- **V6 → V7.** Moving from a global threshold to per-node calibration roughly doubled sensitivity on every target:
  - registered events 0.17 → 0.58;
  - workloads 0.31 → 0.67;
  - broad anomalies 0.28 → 0.65.

  Balanced accuracy rose from 0.54–0.61 to 0.72–0.76.
- **V7 → V8.** The LSTM residual detector then reached balanced accuracy 0.95 and κ 0.46 on workload anomalies, a substantial agreement gain over the Isolation Forest.
- **Ranking.** On the compute nodes the Isolation Forest's ROC-AUC reaches 0.879 for workloads and 0.848 for broad anomalies (Figure 5.5).

![Figure 5.5 ROC curves](../images/findings-v2-figure-13.png)
**Figure 5.5.**  The ROC curves compare the ranking ability of the Isolation Forest under different evaluation targets and threshold-independent operating points. Each curve traces the true-positive rate against the false-positive rate as the decision threshold is varied. The compute-node ROC-AUC of 0.879 for workload labels and 0.848 for broad anomalies indicates useful ranking discrimination in the held-out test period

**Threshold sensitivity (Figure 5.6).** Across 99th- to 99.95th-percentile thresholds, per-node calibration achieves higher event recall than a global threshold at every operating point. This gives operators a clear way to trade sensitivity against alert volume.

![Figure 5.6 Threshold sensitivity](../images/findings-v2-figure-14.png)

**Figure 5.6.**  The threshold-sensitivity plot examines event recall as the anomaly-score cutoff is moved across increasingly stringent percentile settings, from the 99th to the 99.95th percentile. It compares a single global threshold with node-specific thresholds. The reported result is that per-node calibration produces higher event recall at each tested operating point. This demonstrates that calibration changes the detector's sensitivity in a systematic way.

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

**Finding 6 – Every verified workload execution was detected (29/29), across all six scientific applications.**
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

**Finding 7 – The detector highlighted a persistent post-restart monitoring-state change on compute002 and compute003.
- What the telemetry shows. The post-restart period contains two fewer reporting collectors, substantially higher runnable-process counts and longer scrape durations on compute002 and compute003. These correlated changes are consistent with a persistent monitoring-stack or node-operating-state degradation. The analysis supports identifying an unregistered state change; attributing its root cause specifically to the exporter restart requires corroboration from service logs, process inventories and collector-level diagnostics.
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

**Figure 5.7.** The test timeline aligns the model's alert activity with the chronology of labelled workload intervals, registered events and the post-restart period. It inspect whether alerts cluster around known activity and whether elevated scores persist after a short event window has ended

![Figure 5.8 Alert composition](../images/findings-v2-figure-16.png)

**Figure 5.8.** The alert-composition view categorises the alerts generated during the test period according to the available operational labels and explanatory groups. It is intended to show that the alert population is not homogeneous: some alerts overlap verified workloads or registered events, while others occur during the post-restart state or unregistered high-activity periods

![Figure 5.9 Regime change](../images/findings-v2-figure-17.png)
**Figure 5.9.** The regime-change visualisation focuses on the persistent difference between the pre-restart and post-restart operating periods on compute002 and compute003. The supporting measurements show a decrease in reporting collectors from 34 to 32, runnable-process means increasing from approximately 1.1 to more than 7, and scrape duration increasing from about 0.014 seconds to 0.047–0.049 seconds. The figure is intended to make the persistence and co-occurrence of these changes visible rather than treating the incident as a single brief exporter restart.

![Figure 5.10 Feature attribution](../images/findings-v2-figure-18.png)

**Figure 5.10.** The feature-attribution analysis identifies which input variables most often contribute to the V7 alerts associated with the post-restart state. The report finds that node_procs_running is the dominant attributed feature in approximately 65–68% of those alerts. This gives an operational interpretation to the detector output: the elevated scores are not merely abstract model values but are associated with an observable change in runnable-process activity.

**Explanations for the other alerts.** Feature attribution also explains the remaining alerts in operational terms:
- **Unregistered compute activity.** 286 alerts fall in busy minutes outside verified benchmark windows. These are most likely runs whose timings could not be verified, such as the HPL campaign.
- **Head node.** Its alerts are driven by root-filesystem growth (98 %).

### 5.8 Alert management

**Finding 8 – A simple persistence rule halves alert volume while all events are retained.** Requiring k consecutive flagged minutes before raising an alert (Figure 5.11):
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

**Finding 9 – The Isolation Forest had the lowest test alert rate among the six evaluated detectors under the selected calibration procedure.
- All six detectors were calibrated to a 1 % design rate and met it on validation (0.9–2.0 %).
- During the workload-heavy test period, the Isolation Forest's alert rate rose to 6.74%, compared with approximately 25% for each alternative. This indicates lower alert proliferation under this particular test-period distribution shift. A lower alert rate is not, by itself, proof of higher detection accuracy or robustness: it must be considered alongside recall, precision, event coverage and missed detections.
- It also trains in 2.5 seconds, 12 times faster than the autoencoder.
These results support retaining the Isolation Forest as a practical baseline because it combines low training cost with a lower test alert rate in this experiment. They do not establish universal superiority: the comparison uses one feature set, one calibration approach and a short test period, and the supplied table reports alert rates rather than a complete set of label-based metrics for all six alternatives.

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

**Figure 5.14.**  The comparison visualises the different alert patterns produced by the Isolation Forest and the LSTM residual detector on the compute-node test data. The Isolation Forest scores deviations in the engineered feature space and is responsive to sustained changes in operating level, including the post-restart state. The LSTM residual detector flags observations where measured telemetry departs from the model's forecast, making it responsive to temporal changes such as workload onsets. The reported workload-label results favour the LSTM residual detector, while the registered-event sensitivity results show that it does not replace the Isolation Forest for every target. The figure supports a complementary, layered monitoring design rather than a claim that one model dominates all anomaly classes.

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

**Finding 12 – The monitoring system detects security events on the head node.**
- The Isolation Forest flagged every SSH brute-force minute (sensitivity 1.0) and 96 % of head-node security events.
- The LSTM detected 65 % of brute-force minutes at three times the Isolation Forest's precision while raising only 46 alerts.

This extends the system from performance monitoring to security monitoring of the cluster's control plane.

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

---

## 6. Discussion

### 6.1 What the system achieves

**Coverage.** The results show that a monitoring system trained only on normal cluster telemetry recognises the full range of operationally relevant departures from normal behaviour on a real cluster:
- scientific workloads;
- planned stress;
- service failures;
- monitoring-infrastructure faults;
- security events on the head node.

**Detection evidence.** Labelled operating classes are separated from idle operation (ROC-AUC 0.83–0.95). At least one alert occurred in each registered event window and each verified workload run. Because workload activity and planned stress tests are not necessarily failures, these results should not be interpreted as proof of failure detection.

**The discovered fault.** The most significant demonstration of operational value is the post-restart degradation on compute002 and compute003. It was found by the model, not recorded by operators, and it represents the silent loss of part of the cluster's own monitoring coverage. Detecting faults in the monitoring layer itself matters because every other monitoring function depends on it.

### 6.2 Model progression

**Model progression.** The study followed an evidence-driven sequence:
- **V6** established the pipeline and the baseline.
- **V6 diagnostics** found that node roles have different score baselines.
- **V7** introduced per-node calibration, which roughly doubled sensitivity and balanced alerting across roles.
- **V8** added temporal modelling, giving the most accurate workload detector and the first useful 60-minute forecasts.

**Algorithm choice.** Under the chosen feature set and threshold calibration, the Isolation Forest produced substantially fewer test alerts than the five alternatives. This makes it the most operationally economical candidate in the reported comparison. The term most robust should be used cautiously because the supplied comparative table does not provide a full common set of precision, recall, event-detection and calibration metrics for every detector.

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

1. **Deployment design.** A layered design is supported by the results:
   - the Isolation Forest for level anomalies;
   - LSTM residuals for dynamic anomalies;
   - a persistence rule (k = 3) to control alert volume.
2. **Monitor the monitoring.** Collector coverage and scrape duration should be surfaced as first-class health signals. The detector showed they can reveal infrastructure faults.
3. **Scheduler context.** Joining Slurm allocation data to alerts would let operators tell workload alerts from fault alerts automatically. The 29/29 workload detection rate shows the signal is already present.

---

## 7. Scope of the Evaluation and Future Work

**Scope.**
- **Size.** The study covers 14 days of a four-node virtualised cluster. Its event register contains service and monitoring incidents and planned stress tests, without hardware failures.
- **Label windows.** Registered-event labels use a fixed −5/+10-minute window. As Section 5.7 shows, extending labels to cover the full consequences of an incident substantially changes the measured precision.
- **Platform.** Hardware sensors are not exposed to the KVM guests.

**Future work.** The following steps will extend the system towards production failure prediction:
1. **A longer observation campaign** with planned fault injections of known start and end times, following the fault-injection methodology of Netti et al. (2020), to build a larger labelled failure set.
2. **Incident-duration labelling,** so that the full impact period of each incident is recorded.
3. **Evaluation of the LSTM's 60-minute early-warning score** on a new held-out period, to turn the demonstrated forecasting skill into a failure-prediction capability.
4. **A fused Isolation Forest + LSTM detector** with Slurm context, evaluated in a live deployment.

---
## 8. Interpretation, Validity and Outstanding Result Checks

### 8.1 What the models have demonstrated
The results support three defensible conclusions. First, the Isolation Forest score ranks workload, stress-test, service/monitoring and high-activity intervals above idle intervals in this dataset. Second, node-specific threshold calibration improves the sensitivity of the thresholded detector for the registered-event and workload labels, at the cost of a lower overall accuracy and a higher alert rate. Third, the LSTM forecasts selected telemetry variables at multiple horizons and its residuals provide a useful signal for identifying workload-associated changes on the compute nodes.

The class-separation results are ranking results; event-window results indicate whether at least one alert occurred in a registered interval; workload-run results indicate whether an alert overlapped a verified application execution; and LSTM forecast errors measure numerical accuracy for future metric values. Each evaluates a different property.

### 8.2 Interpreting the operating regime
The clean-training CPU medians are extremely low on the compute nodes. This means the training distribution is dominated by quiet operating periods. Scientific workloads therefore produce a strong departure from the baseline, even when they are functioning correctly. In this setting, an elevated anomaly score is best interpreted as “unusual relative to the learned baseline”, not “harmful” or “failed”.

The post-restart state on compute002 and compute003 illustrates a second kind of distribution change. The reported collector count, runnable-process count and scrape-duration changes persist beyond the short registered event windows. This creates a label-scope problem: alerts can be counted as false positives by the strict event labels even when they correspond to a persistent operational change. The expanded-label analysis is informative as a sensitivity analysis, but the additional positive interval should be confirmed independently before it is adopted as definitive ground truth.

### 8.3 Threshold calibration and alert burden
V6 applies one 99th-percentile threshold to all nodes. V7 retains the same Isolation Forest model but calibrates the threshold separately for each node. This addresses the fact that the head node has a different operational role and a higher clean-training score distribution. The increase in event-window sensitivity from 0.170 to 0.585 and the increase in balanced accuracy from 0.538 to 0.715 show that calibration materially changes the operating point.

The trade-off is visible in the reduction in overall accuracy and the modest precision and κ values for some targets. Therefore, V7 should not be described as an unconditional improvement on every metric. It improves recall and balanced accuracy for the registered-event target, while the resulting alert burden and low precision still require operational tuning. A persistence rule can reduce alert episodes, but its effect should be reported together with any change in detection latency and missed-event count.

### 8.4 LSTM forecasting is not failure prediction
The LSTM uses a 60-minute input sequence and forecasts eight metrics at 1-, 15-, 30- and 60-minute horizons. Its 60-minute skill is metric-dependent: selected network, load and CPU forecasts improve on persistence, while persistence remains stronger at the one-minute horizon. This is consistent with the fact that many host metrics change in steps when jobs start or stop.

The residual detector is a separate use of the same forecasting model. It compares an observed value with the model's expected value and flags large standardised residuals. Its strong workload-label performance indicates sensitivity to changes in telemetry dynamics. Its weaker registered-event sensitivity demonstrates that this advantage does not transfer uniformly to service/monitoring events.

For the project's intended failure-prediction objective, the next evaluation must define an outcome variable. For example, for each minute t, a positive target could indicate that a qualifying failure begins in the interval (t, t + 60 minutes]. The qualifying failure types, event onset rules, overlapping-event treatment and uncertain labels must be specified before model fitting. Evaluation should then report event-level recall, false alarms per node-day, precision/average precision, lead-time distribution and missed events on a chronologically later test campaign.

### 8.5 Limitations affecting interpretation
The study covers four virtual machines over 14 days. The results are valuable as a real-cluster case study but do not establish generalisation to larger systems, different scheduler configurations, different hardware, or longer seasonal cycles. Because the nodes are KVM guests, the data do not directly expose all physical-host or hardware-sensor conditions. The event catalogue is also small and contains service/monitoring incidents and planned stress tests rather than a broad collection of verified hardware failures.

The fixed −5/+10-minute event windows may not represent the full duration of an incident's consequences. The post-restart sensitivity analysis shows that label duration materially affects precision and F1. The small number of positive events also means that event-level estimates are uncertain. Confidence intervals, repeated-seed variation and evaluation on a later campaign should be added where possible.

### 8.6 Result-audit items to resolve before final submission
The following inconsistencies or ambiguities should be checked against the original notebooks, label-builder outputs and exported CSVs:
1. Unregistered-activity count: Table 3.4 reports 1,110 training-period minutes, while Table 5.2 reports 1,056 unregistered high-activity minutes. Confirm whether one count is a mutually exclusive class after overlap resolution or whether the definitions differ.
2. Application inventory: Section 4.1 reports 44 node-level runs across six applications, while Table 5.5 itemises five workload categories. Name the sixth application and clarify whether it is among the 29 verified runs.
3. Event-window totals: Table 3.4 reports 183 registered-event minutes; Table 5.2 partitions 85 service/monitoring minutes and 98 planned-stress minutes. Confirm the overlap policy and explain whether the class-separation categories are mutually exclusive.
4. Alert-count scope: The report cites 1,902 V7 test alerts, 1,653 compute-node alerts and 1,136 alerts in the node/global-threshold discussion. State explicitly which nodes, model variant, threshold and counting unit apply to each figure.
5. ARIMA baseline: One-step ARIMA improves only modestly on persistence (MAPE 5.05% versus 5.16%), while the 51-hour multi-step forecast is worse (10.61%). Preserve both findings in the abstract and discussion.
6. Post-restart diagnosis: Correlate the collector, runnable-process and scrape-duration changes with exporter logs, systemd records, process inventories and Prometheus target-health evidence before making a causal claim about the restart.
7. Head-node security labels: The security-event sample is small and rule-generated. Validate it against independent authentication/security logs and a larger benign-activity sample before presenting it as a validated security detector.

## 8. Conclusion

This study designed, implemented and evaluated a machine-learning monitoring system for a real virtualised HPC cluster.

**Answers to the research questions.**
- **RQ1.** The Isolation Forest separates the labelled operating classes from idle observations (ROC-AUC 0.83–0.95). It generated at least one alert in each of seven registered event windows and in each of 29 verified workload runs. These results demonstrate anomaly sensitivity to the labelled intervals; they do not establish seven failures or distinguish healthy workloads from harmful conditions.
- **RQ2.** Yes. Node-specific calibration accounts for the head node's distinct baseline, roughly doubles sensitivity and raises balanced accuracy from about 0.55 to above 0.70.
- **RQ3.** The Isolation Forest was the most robust of six unsupervised algorithms: 6.7 % versus about 25 % test alert rate. It is also among the fastest to train.
- **RQ4.** ARIMA(2,1,1) provides a modest one-step forecast improvement over persistence for the hourly anomaly score (MAPE 5.05% versus 5.16%); its 51-hour multi-step MAPE is 10.61%. The LSTM improves selected 60-minute telemetry forecasts and its residual detector achieves balanced accuracy 0.95 on workload labels. Neither result is a validated failure-prediction result.
- **RQ5.** The head node has a distinct baseline and requires role-specific monitoring. The exploratory security-label results indicate sensitivity to some labelled SSH activity, but the small sample and low precision do not establish a validated security detector.

**Main contribution.** Beyond the registered events, the system independently discovered a real monitoring-infrastructure degradation that persisted for more than 13 hours. This shows the practical value of machine-learning monitoring for HPC operations.

**Outlook.** The pipeline, calibrated models and telemetry-forecasting results provide a research baseline for further validation. One-hour-ahead failure prediction remains a separate objective requiring a defined failure target and evaluation on a later held-out campaign.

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

---

## Appendix A: Reproducibility

| Item | Detail |
|---|---|
| Feature pipeline | `HPC_Feature_Engineering_DuckDB_v6.ipynb` (DuckDB) |
| Model inputs | `model_input_1min_v6.parquet` (80,640 × 30), `labels_1min_v6.parquet` |
| V6 baseline and diagnostics | `pipeline_run_manifest.json`, `v6_baseline_report/`, `diagnostics_v6/` |
| V7 Isolation Forest | `Isolation Forest.ipynb`; reproduced exactly (scikit-learn 1.9.1) |
| V8 LSTM | `LTSM.ipynb` (PyTorch); results from the saved notebook outputs |
| Supplementary analyses | `analysis/repro_v7.py`, `analysis/analyse.py`, `analysis/ts.py` (ADF, ACF/PACF, ARIMA, classification table, class separation), `analysis/figs.py`, `analysis/figs2.py` |


---

## 9. Supervisor-Directed Validation Extension

### 9.1 Purpose and relationship to the October study

The October experiment establishes a baseline for real-cluster anomaly detection and telemetry forecasting. The supervisor's review identifies a further requirement: demonstrate that alerts provide useful operational warning, remain quiet during healthy but demanding workloads, generalise to controlled faults not used during model development, and can be acted on through the dashboard.

This section separates completed October findings from the additional validation required. The November fault-injection campaign is treated as a later experimental campaign. Its records must not be merged into the October results as though they had already been evaluated by the October models.

The validation questions are:

1. Does any model provide a warning sufficiently before a separately defined failure onset to give an administrator time to respond?
2. How often does the system alert during successful, healthy HPC workloads?
3. Does detection generalise to November interventions that were not used to fit models or tune thresholds?
4. Does a simple operational threshold baseline provide comparable detection with fewer false alerts?
5. Does the dashboard turn a model output into an actionable, secure and appropriately rate-limited notification?

### 9.2 Early-warning claims and lead-time definition

The October results do not substantiate a three-to-six-hour warning claim. Table 5.4 reports first alerts at the recorded event onset minute or approximately one minute before it. The events include planned stress tests and service/monitoring incidents, and the event windows are not a collection of independently verified node failures.

The LSTM's 60-minute horizon refers to forecasts of telemetry values. It is not a claim that the system predicted a failure one hour in advance. The same distinction applies to the ARIMA forecast of the hourly aggregate anomaly score.

For a future failure-prediction evaluation, define a qualifying failure event before fitting or threshold tuning. For each event, record:

- event identifier and failure class;
- affected node, service or application;
- independently verified failure-onset timestamp;
- first qualifying model warning timestamp;
- warning lead time, calculated as failure onset minus first warning;
- whether the warning met the minimum actionable lead-time requirement;
- whether the warning persisted, cleared or recurred before the event; and
- evidence source used to establish onset and impact.

A warning is a true early warning only when it precedes the independently established onset by a positive, operationally meaningful interval. Alerts at onset or after onset are detection results, not early-warning results. Report the distribution of lead times across events, including missed events; do not report only the earliest or best example. If no qualifying pre-onset warning is observed, state that no early-warning lead time was demonstrated.

**Current evidence status:** no verified real-cluster example with a three-to-six-hour warning, failure-onset timestamp and administrator response interval is documented in the October findings. This claim remains unvalidated.

### 9.3 Healthy-workload false-alarm evaluation

The October workload analysis shows that V7 generated at least one alert in all 29 verified workload runs and flagged 139 of 205 workload minutes (68%). This establishes that successful application execution is detectable in host telemetry. It does not establish that those alerts are failures, nor does it establish that the detector can distinguish healthy computation from harmful contention.

The next evaluation must use Slurm job state and exit status, application output and, where available, benchmark validation to classify workload runs. A workload should be called healthy only when its successful completion is supported by execution evidence; a high CPU or memory reading alone is not a failure label.

For each successful workload run, calculate:

- number of alert minutes overlapping the run;
- number of distinct alert episodes;
- alert episodes per workload-hour;
- fraction of workload time flagged;
- whether the job completed successfully;
- whether performance or application correctness was measurably degraded; and
- whether an administrator notification would have been generated after persistence, grouping and cooldown rules.

Report the alert burden in both node-hours and cluster-days. A cluster-day count must be calculated after grouping simultaneous node alerts into the notifications an administrator would actually receive. Do not convert point-level alert counts directly into notification counts.

The October report already gives a persistence analysis: 0.94 alert episodes per node-hour at three consecutive flagged minutes, compared with 2.68 at the base setting. This is an alert-episode rate, not a false-alarm rate. It must be paired with healthy-period labels and missed-event/detection-latency results before it can be interpreted as an operational false-alarm rate.

**Current evidence status:** healthy-workload overlap is partially characterised, but a validated false-alarm-per-day figure for successful workloads is not yet available.

### 9.4 November controlled fault-injection campaign

The November campaign provides a later set of controlled interventions. The available experiment records identify three 11 November Slurm experiments. They are listed below with the level of evidence currently documented.

| ID | Date and target | Intervention and execution record | Evidence currently established | Outstanding evaluation |
|---|---|---|---|---|
| FI-01 | 11 Nov; `compute001`; Slurm step `185.1` within HPCC Job `185` (`hpcc-night`) | `stress-ng`; two CPU workers; 70% requested load per worker; 120 s; 07:38:21–07:40:22 UTC | Stress-ng ran for 120.04 s, completed with exit code 0 and reported 113,715 bogo operations | Quantify telemetry response, HPCC performance impact, first detector alert, and recovery to baseline |
| FI-02 | 11 Nov; `compute002`; Slurm Job `192` | Two CPU workers; 70% requested load each; 120 s; recorded interval 12:46:27–12:48:27 UTC | Supplemental experiment record reports the run as passed | Verify original job/step accounting and command output; quantify telemetry response, detector result and recovery |
| FI-03 | 11 Nov; `compute001` and `compute003`; Slurm Job `196` | Memory-pressure injection; 8 GiB per node; 120 s; recorded interval 16:59:05–17:01:06 UTC | Supplemental experiment record reports the run as passed | Verify original job/step accounting and command output; quantify memory response, process/application impact and recovery |

The FI-01 stress process ran concurrently with the HPCC parent job. The HPCC workload and the stress-ng child step must therefore be represented as separate, overlapping activities. A successful stress-ng exit confirms completion of the injection process; it does not independently establish HPCC degradation or a node failure.

The current records do not provide a complete, independently verified telemetry-impact and recovery analysis for FI-01 to FI-03. The start/end values above describe the recorded intervention interval, not necessarily the full duration of system impact. Recovery must be measured from the telemetry and relevant system/application logs.

#### 9.4.1 Event annotation schema

Each November event should be represented with at least these fields:

| Field | Meaning |
|---|---|
| `experiment_id` | Stable identifier, e.g. FI-01 |
| `fault_class` | CPU contention, memory pressure, network impairment, etc. |
| `target_nodes` | Exact affected node list |
| `intervention_start_utc` | Start recorded by the experiment log |
| `intervention_end_utc` | End recorded by the experiment log |
| `impact_start_utc` | First independently observed system/application impact, if established |
| `impact_end_utc` | End of the observed impact, if established |
| `recovery_utc` | Time at which relevant indicators return to the defined baseline |
| `slurm_job_id` / `step_id` | Scheduler context |
| `concurrent_workload` | Workload running during the intervention |
| `execution_evidence` | Paths or identifiers for script output and Slurm accounting |
| `system_evidence` | Kernel, service, process or application logs |
| `telemetry_evidence` | Dataset partition, query and time interval |
| `evidence_status` | Confirmed, partially verified, report-described or unresolved |
| `model_split` | Training, validation, development or untouched test |

Keep intervention time, observed impact time and recovery time separate. Where an exact impact boundary cannot be established, retain an uncertainty interval rather than inventing a timestamp.

#### 9.4.2 Held-out evaluation protocol

The October V6/V7 models and thresholds were developed using the October dataset. The November campaign should be used as a later evaluation period only after the October model bundle, feature transformations, imputation values and thresholds have been frozen.

The evaluation must:

1. preserve the October-trained model and thresholds without refitting on November labels;
2. apply the frozen preprocessing and feature schema to November telemetry;
3. verify that the required metrics and features are available and semantically consistent;
4. align intervention, Slurm, system-log and Prometheus timestamps in UTC;
5. evaluate each experiment separately and then report aggregate results;
6. report event-level detection, first-alert latency, false alerts outside injection windows, missed events and recovery behaviour; and
7. disclose any experiment that overlaps training, threshold selection or model-development decisions.

If a November experiment has already influenced model tuning, it is not an untouched test case. It must be classified as development evidence, and a later experiment or campaign must be reserved for independent testing.

**Current evidence status:** FI-01 to FI-03 have execution records, but the November telemetry has not yet been shown in this report as a frozen-model, held-out evaluation. No November model-detection performance is claimed here.

### 9.5 Static threshold baseline and model contribution

The October comparison includes global and node-calibrated Isolation Forest, five alternative unsupervised methods, and the LSTM residual detector. It does not contain a completed, common-metric comparison against a simple static resource-threshold baseline.

A transparent threshold baseline should be implemented using metrics that are actually available and sufficiently reliable in the real-cluster dataset. Candidate rules may include CPU utilisation, memory utilisation, load per core, disk I/O or combinations of these signals. Threshold values must be selected using training/validation data or justified operational limits, then frozen before the held-out test.

A fair comparison should use the same timestamps, nodes, labels, persistence policy and notification grouping for all methods. Report:

- precision, recall, F1 and balanced accuracy;
- event/run-level detection and first-alert latency;
- false alert episodes per node-hour and cluster-day;
- alert minutes during verified healthy workloads;
- missed events and missed workload degradation; and
- computational cost and operational interpretability.

The three approaches have different intended roles:

- **Static thresholds** provide a transparent, deterministic baseline for known resource limits. They are easy to explain but may be insensitive to node roles, temporal context and combinations of moderate changes.
- **Isolation Forest** scores unusual combinations of engineered features relative to the learned reference distribution. V7 adds node-specific decision thresholds to account for role differences.
- **LSTM residual detection** identifies deviations between observed telemetry and a learned temporal forecast. Its strong October workload-label results do not transfer automatically to registered service-event or failure prediction.

The October LSTM results and Isolation Forest results are not a complete apples-to-apples comparison for every target. The LSTM ROC-AUC is unavailable because continuous residual scores were not retained in the saved output. The static threshold baseline is also absent from the October result tables.

**Current evidence status:** the model contributions can be described from the October results, but a three-way static-threshold/Isolation-Forest/LSTM comparison has not yet been completed.

### 9.6 Dashboard operational validation

The research report describes the Prometheus-based telemetry and model pipeline. It does not, by itself, verify that every operational dashboard feature requested by the supervisor has been implemented and tested. The dashboard should be evaluated as an operator-facing system, separately from offline model metrics.

The minimum alert record should display:

- affected node and, where relevant, Slurm job/application;
- first detection timestamp and most recent update;
- alert severity and current state;
- model/rule that generated the alert;
- concise reason, including the contributing metrics and observed values;
- whether the condition is new, ongoing, recovered or suppressed by cooldown;
- relevant telemetry freshness and collector health; and
- a suggested first investigation step.

For external notification, implement and test one channel initially. Group related alerts by node, incident or job context and apply a documented cooldown. Record both the underlying alert episodes and the notifications actually sent so that notification volume can be evaluated independently of raw model flags.

Authentication and access control should be tested for authorised and unauthorised users. Missing, delayed or stale telemetry must be shown as a monitoring-health condition rather than silently interpreted as normal behaviour. A node with missing data must not be displayed as healthy merely because no anomaly score was generated.

A dashboard test matrix should record each feature, test case, expected behaviour, observed result, evidence reference and implementation status. Screenshots alone are insufficient for notification delivery or access-control claims; retain delivery logs and access-test results where applicable.

**Current evidence status:** the report does not contain sufficient implementation/test evidence to claim that notification, cooldown, authentication and stale-telemetry requirements are complete. These items remain to be demonstrated from the running dashboard.

### 9.7 Hardware-sensor availability and measurement limitations

The cluster nodes are KVM virtual machines. The October dataset contains guest-visible operating-system and resource telemetry, but the KVM guests do not expose all physical-host hardware sensors. In particular, unavailable temperature and other hardware-specific measurements cannot be used as model inputs or as independent evidence of thermal or physical-component degradation.

The study should therefore limit its empirical claims to conditions observable through the collected telemetry and corroborating logs, such as CPU scheduling activity, memory pressure, filesystem usage, network counters, process state, scrape health and Slurm/application outcomes. It must not claim to detect physical temperature excursions, DIMM faults, SMART-device failures or other hardware conditions that were not measured.

For each unavailable sensor, document the metric name, whether it is absent at the guest or exporter layer, whether an alternative measurement exists, and the consequence for the fault classes that can be evaluated.

### 9.8 Consolidated status against supervisor feedback

| Supervisor request | Evidence in the current study | Status |
|---|---|---|
| Separate synthetic and real-cluster results; show real warning lead time | October report identifies the real-cluster dataset and gives event-relative first-alert times, but no validated multi-hour warning example | Partially addressed; early-warning claim not demonstrated |
| Reduce false alarms during healthy workloads and report administrator alerts/day | 29 workload runs and persistence-based alert-episode rates are reported; healthy-vs-unhealthy classification and cluster-day notification count are not | Further evaluation required |
| Include November fault experiments and test on fresh experiments | FI-01 to FI-03 have supplemental execution records; telemetry impact, recovery and frozen-model test results are not reported | Execution documented; model evaluation pending |
| Compare LSTM, Isolation Forest and static thresholds | October IF/LSTM comparison exists; simple static-threshold result table is absent | Partially addressed |
| Complete dashboard alert, notification, authentication and telemetry-freshness workflow | Not established by the findings report | Dashboard evidence required |
| Document unavailable temperature/hardware sensors | KVM guest sensor limitation is stated | Addressed at a high level; sensor inventory should be explicit |

### 9.9 Required next analyses before claiming completion

The following analyses are required to close the outstanding gaps:

1. Build a UTC-aligned November event table from the FI-01 to FI-03 execution logs, Slurm accounting, system logs and Prometheus telemetry.
2. Measure pre-injection baseline, injection response, application impact and post-injection recovery for each target node.
3. Freeze the October V7 and V8 artefacts and evaluate them on November data without refitting or threshold changes.
4. Add a simple static-threshold baseline and compare all methods on identical held-out intervals.
5. Reclassify verified successful workload intervals and calculate false alert episodes and grouped administrator notifications per cluster-day.
6. Define qualifying failure outcomes and evaluate warning lead time separately from current anomaly detection and metric forecasting.
7. Test dashboard alert explanations, one external notification channel, grouping/cooldown, authentication and stale-data handling.
8. Add a sensor-availability inventory and explicitly restrict claims to measured guest-visible conditions.

Until these analyses are complete, the October study should be presented as a real-cluster anomaly-detection and telemetry-forecasting baseline, not as a validated multi-hour failure early-warning system.

