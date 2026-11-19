# Predictive HPC Cluster Monitoring: Findings Report on the Synthetic Reference Dataset

**Isolation Forest, LSTM forecaster and threshold-rule detectors evaluated on the 12-node SCC synthetic telemetry**

**Version:** 1.0, 18 November 2026
**Project:** SCC Predictive HPC Cluster Monitoring (CSIR)
**Evidence base:**
- `hpc_anomaly_detection_project`: the synthetic dataset and Notebooks 01–04;
- the new Notebook 05, *LSTM forecaster and model comparison*, added for this report.

> **Scope statement.** Every result in this report was obtained on the **supplied synthetic dataset**: 12 simulated compute nodes, July–September 2026, 5-minute readings. None of these figures are results from the Mini-HPC cluster. Real-cluster results are reported separately in the *Real-Cluster Findings Report*. In particular, the **multi-hour warning times reported here are synthetic-dataset results**.

---

## Abstract

**Purpose.** This report documents the models the team trained and evaluated on the supplied 12-node synthetic HPC dataset. It is organised around the five validation priorities raised in the project feedback of November 2026.

**Data.** The dataset contains 317,952 five-minute readings of 13 node features. It covers 474 labelled events across six fault classes, a rack-level power loss and planned maintenance.

**Models compared.** Six detectors were trained on July, calibrated on August and evaluated once on the held-out September month:
- two simple threshold-rule sets;
- a robust IQR statistical baseline;
- an Isolation Forest;
- an LSTM forecaster;
- an Isolation Forest + LSTM combination.

**Main results.**
- **Best overall detector.** The **Isolation Forest** achieved:
  - average precision 0.914 (chance 0.055);
  - F1 0.842 (precision 0.836, recall 0.848) at a normal-reading alert rate of 0.97 %;
  - detection of all 72 observable September fault incidents.
- **Early warning (synthetic data only).** It warned of **all 36 gradually developing failures**, with administrator response times of 115–495 minutes; the median per class was 213–393 minutes.
- **Alert volume.** With a three-reading persistence rule, the 12-node cluster would generate **5.5 notifications per day, of which 1.7 are false alarms**.
- **LSTM forecaster.** It predicts each node's next 5-minute reading of all 13 features:
  - it improves forecast accuracy over a naive persistence forecast by 22–36 % for iowait, disk utilisation, network transmit and network errors;
  - used as a detector, it is the quietest model (0.73 false alarms per day at k = 2; none at k = 3);
  - it detects five of the six fault classes.
- **Busy versus unhealthy.** A naive CPU-utilisation rule alerts on **35 % of healthy busy readings** and produces **29 false alarms per day**. The machine-learning detectors alert on at most 0.11 % of the same readings.

**Conclusion.** On the synthetic data, learned models detect and anticipate faults earlier than rule-based monitoring, without penalising healthy heavy workloads. Each model contributes a distinct capability, which supports a layered alerting design.

---

## 1. Introduction

### 1.1 Purpose of this report

**Two capabilities.** The project develops two complementary capabilities:
- **Capability A:** real-time anomaly detection on HPC compute nodes;
- **Capability B:** early warning of node failures, targeting at least 60 minutes of notice.

**Why the synthetic dataset.** The supplied synthetic dataset has complete ground truth: every fault has a recorded start, failure time, recovery and end. This allows both capabilities to be measured precisely before they are validated on the real cluster.

### 1.2 How this report addresses the project feedback

**Table 1.1 – Mapping of the feedback priorities to this report**

| Feedback priority | Where it is addressed | What is reported |
|---|---|---|
| 1. Clarify the early-warning results | Scope statement; Section 6 | Every warning time is labelled *synthetic*. For each September failure: first warning, failure time and response time, plus three worked timelines |
| 2. Reduce false alarms during healthy workloads | Sections 5.4–5.5 | Alert rates during healthy busy periods; notifications per day for the whole cluster, with persistence and cooldown grouping |
| 3. Complete the evaluation of fault experiments | Sections 3.3, 7 | Each fault incident recorded with node, start, impact (failure) and recovery. Evaluated on the September month, which was never used to adjust any model |
| 4. Explain what each model contributes | Sections 4.2, 5, 8 | What the LSTM predicts, compared with the Isolation Forest and two threshold-rule approaches on detection *and* false alarms |
| 5. Essential alert workflow | Section 9 | Alert records with node, time, reason and suggested investigation; 30-minute cooldown grouping; telemetry-loss alerts |
| Hardware-sensor limitation | Section 10 | Effect of removing CPU temperature, which is unavailable on the real cluster |

---

## 2. Dataset

### 2.1 Composition

**Table 2.1 – Synthetic dataset (Notebook 01 audit)**

| Property | Value |
|---|---|
| Nodes | 12 compute nodes. rack-1: compute-01–06, 32 cores, 128 GiB. rack-2: compute-07–12, 64 cores, 256 GiB |
| Sampling | 5 minutes, 1 July – 29 September 2026 |
| Readings | 317,952 (315,724 with the node reporting) |
| Features | 13: CPU utilisation, iowait, memory used, load1 and load5 per core, scratch used, disk-I/O utilisation, disk read/write, network receive/transmit, network errors, CPU temperature |
| Data quality | No duplicate keys. No out-of-range values. 466 missing CPU-temperature readings (simulated sensor dropout) |
| Partitions | July (training) · August (validation, threshold selection) · September (single held-out test) |

**Table 2.2 – Labelled fault events**

| Fault class | Per month | Causes failure | Typical signature |
|---|---|---|---|
| Disk failure | 12 (one per node) | Yes | Rising disk utilisation and iowait |
| Memory exhaustion | 12 | Yes | Rising memory use, paging to disk |
| Thermal shutdown | 12 | Yes | Slowly rising CPU temperature |
| CPU contention | 12 | No | Load per core above 1 |
| I/O congestion | 12 | No | iowait and disk-utilisation spike |
| Network degradation | 12 | No | Network errors and throughput change |
| Rack power loss | 6 nodes, September | Yes, instantaneous | Node stops reporting |
| Planned maintenance | 12, August | No (labelled normal) | Scheduled downtime |

![Event timeline](synthetic-dataset-figures/synthetic-dataset-figure-01.png)

*Figure 2.1 – Labelled events per node across the three months.*

![Class signatures](synthetic-dataset-figures/synthetic-dataset-figure-02.png)

*Figure 2.2 – Median telemetry signature of each fault class, relative to July normal behaviour.*

### 2.2 Event phases

Each fault progresses through labelled phases:
1. **Precursor:** gradual degradation;
2. **Anomaly**;
3. **Failure:** for fatal classes;
4. **Recovery.**

For the three fatal gradual classes, the precursor lasts 125–540 minutes. These long, observable precursors are a property of the synthetic data, and they are what makes multi-hour warning possible here (Section 6.4).

---

## 3. Method

### 3.1 Detectors

**Table 3.1 – Detectors compared**

| Detector | Notebook | How it works | Threshold |
|---|---|---|---|
| **Threshold rules A** | 05 | Alert if any limit is exceeded: CPU ≥ 90 %, memory ≥ 90 %, load1/core ≥ 1.25, iowait ≥ 15 %, disk utilisation ≥ 80 %, scratch ≥ 85 %, CPU temperature ≥ 80 °C, network errors ≥ 0.05/s | Fixed operational limits |
| **Threshold rules B** | 05 | The same limits **without** the CPU-utilisation rule ("busy is not unhealthy") | Fixed operational limits |
| **Robust IQR baseline** | 02–03 | Largest IQR-scaled deviation of any feature from July normal | 99th percentile of August normal scores |
| **Isolation Forest** | 02–03 | 150 trees trained on July normal readings; isolates unusual *combinations* of features | 99th percentile of August normal scores |
| **LSTM forecaster** | 05 | Predicts the next reading; anomaly score = standardised forecast error | 99th percentile of August normal scores |
| **IF + LSTM** | 05 | Alert if either model alerts | Both frozen thresholds |
| **Telemetry-loss rule** | 05 | Alert when a node stops reporting (`up = 0`) | — |

### 3.2 Evaluation protocol

**Data separation.**
- **Training.** Models were trained only on July readings labelled normal.
- **Thresholds.** All score thresholds were fixed on August data.
- **Test.** September was evaluated **once**.
- **Rule limits.** These are round operational values, checked for false-alarm rates on July and August only.

**Alerting.** Alerts were evaluated at three levels:
- **Readings:** each 5-minute observation is scored and flagged separately.
- **Persistence:** an alert fires only after **k consecutive flagged readings** (k = 1, 2 or 3).
- **Notifications:** an alert continuing on the same node within a **30-minute cooldown** is grouped into a single notification.

**Classifying notifications.** A notification is a **true alert** if it overlaps a labelled fault event on that node, and a **false alarm** otherwise.

**Incidents and warnings.**
- An incident counts as **detected** if a persisted alert falls between event start and event end.
- **Early warning** is the time from the first persisted alert to the recorded failure time.

### 3.3 The September fault campaign as a fresh evaluation

September contains 78 node-level fault incidents, each recorded with:
- node;
- event start (onset of degradation);
- failure time (fatal classes);
- recovery start;
- end.

No September data was used to train a model, select a threshold or choose a rule limit. September is therefore equivalent to a fresh, pre-registered fault campaign.

---

## 4. Models

### 4.1 Isolation Forest

**Training.** The Isolation Forest (Liu, Ting & Zhou, 2008) was trained on 100,712 normal July readings. It scores each reading by how easily it can be separated from normal behaviour.

**Why it suits this problem.**
- It needs no fault labels for training.
- It detects faults that change several features moderately at the same time, such as CPU contention and thermal stress. Single-feature rules miss these.

### 4.2 LSTM forecaster: what it predicts

**Prediction task.** For each node, the LSTM receives the previous **12 readings (one hour)** of all 13 features and predicts the **next 5-minute reading of all 13 features**.

**Training.**
- **Data:** 98,614 July windows that are entirely normal.
- **Optimisation:** Huber loss, AdamW and early stopping on 20,000 normal August windows. Training converged in 10 epochs, in 22 seconds on a CPU.

**How forecasts become alerts.**
- The model learns how healthy nodes evolve from one reading to the next.
- When a node behaves in a way the model cannot predict, the standardised forecast error rises. The root mean square of that error is the **LSTM anomaly score**.
- The alert threshold is the 99th percentile of August normal scores (2.389).

**Forecast accuracy.** On September normal readings, the LSTM forecasts the next reading better than the naive persistence forecast ("the next reading equals the current one") for 11 of 13 features. The largest gains are:
- network errors: +36 %;
- iowait: +25 %;
- disk utilisation: +24 %;
- network transmit: +22 %.

![LSTM forecaster](synthetic-dataset-figures/synthetic-dataset-figure-03.png)

*Figure 4.1 – (a) LSTM training and validation loss. (b) Improvement in 5-minute forecast error over persistence, per feature.*

---

## 5. Results: Detection Performance and False Alarms

### 5.1 Row-level detection

**Table 5.1 – September test month, individual 5-minute readings**

| Detector | Precision | Recall | F1 | Normal-reading alert rate | Average precision | ROC-AUC |
|---|---|---|---|---|---|---|
| Threshold rules A (incl. CPU ≥ 90 %) | 0.191 | 0.621 | 0.292 | 15.26 % | — | — |
| Threshold rules B (health rules) | **0.999** | 0.597 | 0.748 | **0.003 %** | — | — |
| Robust IQR baseline | 0.709 | 0.397 | 0.509 | 0.95 % | 0.454 | 0.796 |
| **Isolation Forest** | 0.836 | **0.848** | **0.842** | 0.97 % | **0.914** | **0.974** |
| LSTM forecaster | 0.752 | 0.499 | 0.600 | 0.96 % | 0.448 | 0.822 |
| IF + LSTM (either) | 0.745 | 0.852 | 0.795 | 1.70 % | — | — |

**Finding 1 – The Isolation Forest is the most accurate single detector.**
- It recovers 85 % of anomalous readings at a 1 % normal alert rate, and its average precision (0.914) is about 17 times chance.
- The 1 % false-alarm budget chosen on August held on September (0.97 %).

**Finding 2 – Health-oriented threshold rules are highly precise but less sensitive.**
- Rules B almost never alert on normal readings, but they recover only 60 % of anomalous readings.
- They recognise a fault only once a hard limit is crossed, which is later in its development (Section 6).

![Model comparison](synthetic-dataset-figures/synthetic-dataset-figure-04.png)

*Figure 5.1 – (a) Precision, recall and F1. (b) False alarms per day for the 12-node cluster (k = 2).*

![PR and threshold](synthetic-dataset-figures/synthetic-dataset-figure-05.png)

*Figure 5.2 – Precision–recall curves on September and threshold sensitivity on August (Notebooks 02–03).*

### 5.2 Detection by fault class

![Detection matrix](synthetic-dataset-figures/synthetic-dataset-figure-06.png)

*Figure 5.3 – September incidents detected by each detector (k = 2).*

**Finding 3 – The Isolation Forest detects every observable fault incident.**
- It detected all 72 incidents of the six observable classes, on all 12 nodes.
- The LSTM detected 60 of 72: everything except thermal shutdown.
- The IQR baseline detected 49 of 72: it missed CPU contention and thermal shutdown.

**Power loss.** Rack power loss produces no precursor in node telemetry, so no telemetry model detects it. It is caught at onset by the **telemetry-loss rule** (6 of 6), which raises an immediate outage alert rather than an early warning.

### 5.3 Detection delay and persistence

**Table 5.2 – Median delay from fault onset to first persisted alert (k = 2, minutes)**

| Fault class | Isolation Forest | LSTM | Rules B | Robust IQR |
|---|---|---|---|---|
| CPU contention | **5** | **5** | **5** | 80 |
| I/O congestion | **5** | **5** | **5** | **5** |
| Network degradation | **5** | **5** | **5** | **5** |
| Disk failure | **15** | 37.5 | 152.5 | 170 |
| Memory exhaustion | **22.5** | 92.5 | 130 | 167.5 |
| Thermal shutdown | **70** | not detected | 205 | not detected |

**Finding 4 – The Isolation Forest detects degrading faults hours before rule-based detectors.**
- For disk failure, memory exhaustion and thermal shutdown, it alerts 1.8–2.3 hours earlier than the health rules.
- It recognises the early *combination* of small changes, whereas the rules wait for a single limit to be crossed.

![Persistence trade-off](synthetic-dataset-figures/synthetic-dataset-figure-07.png)

*Figure 5.4 – Effect of the persistence rule on false episodes and delay (Isolation Forest, Notebook 04).*

### 5.4 False alarms during healthy busy workloads

The healthy busy test set consists of **34,965 September readings that are labelled normal but have CPU utilisation of 80 % or more**: successful, demanding work.

**Table 5.3 – Alerts on healthy busy readings (k = 2)**

| Detector | Busy readings alerted | Quieter readings alerted | Busy readings alerted per day |
|---|---|---|---|
| Threshold rules A (incl. CPU ≥ 90 %) | **34.94 %** | 0.002 % | **407** |
| Threshold rules B (health rules) | 0.000 % | 0.002 % | 0 |
| Robust IQR baseline | 0.074 % | 0.103 % | 0.9 |
| Isolation Forest | 0.109 % | 0.297 % | 1.3 |
| LSTM forecaster | 0.003 % | 0.034 % | 0.03 |

**Finding 5 – A busy cluster is not treated as an unhealthy cluster.**
- **Naive CPU rule.** Rule set A alerts on a third of all healthy busy readings.
- **Learned detectors.** The machine-learning detectors alert on at most 0.11 % of them, *less* often than on quieter readings. They were trained on a normal baseline that already contains heavy, successful workloads; normal July CPU utilisation reaches 99.8 %.

**Load bands.** Across CPU-utilisation bands (Figure 5.5), the Isolation Forest's false-alarm rate is lowest under the heaviest load: 0.56 % above 80 % CPU.

![Healthy busy](synthetic-dataset-figures/synthetic-dataset-figure-08.png)

*Figure 5.5a – Alert rates on healthy busy versus quieter normal readings.*

![Workload bands](synthetic-dataset-figures/synthetic-dataset-figure-09.png)

*Figure 5.5b – False-alarm rate and recall by CPU-utilisation and load-per-core band.*

### 5.5 Notifications an administrator would receive per day

**Table 5.4 – Notifications per day, whole 12-node cluster (September, 30-minute cooldown grouping)**

| Detector | k | Notifications per day | True alerts per day | False alarms per day |
|---|---|---|---|---|
| Threshold rules A | 2 | 32.3 | 3.0 | **29.3** |
| Threshold rules B | 2 | 2.5 | 2.4 | 0.03 |
| Robust IQR baseline | 3 | 2.1 | 1.7 | 0.37 |
| Isolation Forest | 2 | 8.0 | 3.9 | 4.1 |
| **Isolation Forest** | **3** | **5.5** | **3.8** | **1.7** |
| LSTM forecaster | 2 | 3.2 | 2.4 | 0.73 |
| **LSTM forecaster** | **3** | **1.7** | **1.7** | **0.0** |
| IF + LSTM | 3 | 5.5 | 3.8 | 1.7 |

**Finding 6 – With persistence and grouping, the Isolation Forest produces a manageable alert stream.**
- **Isolation Forest (k = 3).** About **5–6 notifications per day** for 12 nodes, two-thirds of them true alerts, while every observable incident is still detected. Per node, that is fewer than one notification every two days.
- **LSTM (k = 3).** No false alarms at all in September.

![Alerts per day](synthetic-dataset-figures/synthetic-dataset-figure-10.png)

*Figure 5.6 – Notifications per day by detector and persistence rule; hatched = false alarms.*

### 5.6 Consistency across nodes and hardware

| Rack | Hardware | Isolation Forest AP | Recall | Normal alert rate |
|---|---|---|---|---|
| rack-1 | 32 cores, 128 GiB | 0.909 | 84.6 % | 0.96 % |
| rack-2 | 64 cores, 256 GiB | 0.920 | 85.1 % | 0.97 % |

Per-node average precision ranged from 0.881 to 0.943. Hardware-normalised features (load per core; memory and scratch as percentages) allow one model to serve both node types.

![Per node](synthetic-dataset-figures/synthetic-dataset-figure-11.png)

*Figure 5.7 – Isolation Forest recall, precision and false-positive rate per node.*

---

## 6. Results: Early Warning Before Failures (synthetic dataset)

### 6.1 Response time for every September failure

September contains 42 failures:
- 36 gradual failures: 12 disk, 12 memory and 12 thermal;
- 6 instantaneous rack power-loss failures.

For every failure, the analysis recorded:
- the **first warning:** first persisted alert, k = 2;
- the **failure time;**
- the **response time** available to an administrator.

**Table 6.1 – Early-warning summary (synthetic dataset, September)**

| Failure class | Failures | Isolation Forest: warned / median (min–max) response | LSTM | Rules B (health) | Robust IQR |
|---|---|---|---|---|---|
| Disk failure | 12 | **12 / 393 min (195–495)** | 12 / 360 (175–465) | 12 / 228 (125–375) | 12 / 225 (110–370) |
| Memory exhaustion | 12 | **12 / 213 min (115–495)** | 12 / 125 (55–275) | 12 / 75 (30–185) | 12 / 35 (15–185) |
| Thermal shutdown | 12 | **12 / 273 min (125–395)** | 0 | 12 / 90 (5–305) | 0 |
| Rack power loss | 6 | 0 (no precursor) | 0 | 0 | 0 |
| **Warnings ≥ 60 min** | 42 | **36** | 23 | 29 | 17 |

**Finding 7 – On the synthetic dataset, the Isolation Forest gives at least 115 minutes of warning for every gradual failure.** It exceeds the 60-minute target for all 36. The median response time is 3.5–6.5 hours, depending on fault class.

![Response times](synthetic-dataset-figures/synthetic-dataset-figure-12.png)

*Figure 6.1 – Response time before each September failure, by detector. Each dot is one failure.*

### 6.2 Worked examples

The three timelines below show, for one failure of each class, the telemetry, both model scores, each detector's first warning and the failure time.

**Table 6.2 – Worked examples (synthetic dataset)**

| | Disk failure, compute-01 | Memory exhaustion, compute-01 | Thermal shutdown, compute-08 |
|---|---|---|---|
| Degradation starts | 11 Sep 08:25 | 3 Sep 03:05 | 11 Sep 04:10 |
| **Isolation Forest first warning** | **08:30** | **03:15** | **05:25** |
| LSTM first warning | 09:15 | 04:05 | — |
| Rules B first warning | 11:20 | 05:00 | 07:35 |
| **Failure** | **15:10** | **07:15** | **10:00** |
| **Administrator response time (Isolation Forest)** | **400 min** | **240 min** | **275 min** |

![Disk example](synthetic-dataset-figures/synthetic-dataset-figure-13.png)

*Figure 6.2 – Disk failure on compute-01: disk utilisation and iowait rise from 08:25. The Isolation Forest warns at 08:30, the LSTM at 09:15 and the health rules at 11:20. The node fails at 15:10.*

![Memory example](synthetic-dataset-figures/synthetic-dataset-figure-14.png)

*Figure 6.3 – Memory exhaustion on compute-01.*

![Thermal example](synthetic-dataset-figures/synthetic-dataset-figure-15.png)

*Figure 6.4 – Thermal shutdown on compute-08: CPU temperature rises gradually from 04:10. The Isolation Forest warns at 05:25, 4.6 hours before shutdown. The LSTM does not warn, because a slow, smooth temperature rise is predictable from one reading to the next.*

### 6.3 Alignment with the 1-hour and 6-hour failure labels

**Coverage.** The dataset labels readings that fall within one or six hours before a failure. At its frozen threshold, the Isolation Forest flags **86 % of readings in the final hour before a failure**, with ROC-AUC 0.89.

**Specificity.** Because the same detector also flags non-fatal faults, its alerts mean "this node needs attention" rather than "this node will fail within the hour". Distinguishing the two is the role of a dedicated supervised failure classifier, listed as next work (Section 11).

![Failure horizon](synthetic-dataset-figures/synthetic-dataset-figure-16.png)

*Figure 6.5 – Isolation Forest score against the failure-within-1-hour and failure-within-6-hour labels.*

### 6.4 Interpreting the warning times

**What drives the warning time.** The multi-hour warnings arise because the synthetic failures develop over long, observable precursors (125–540 minutes). The first Isolation Forest alert falls a median of 25 minutes after the precursor begins.

**What this demonstrates.** The model recognises degradation early. Warning times on the real cluster will depend on how long real faults take to develop. They must be measured on real-cluster data and are reported separately; they are not inferred from these figures.

---

## 7. Fault-Experiment Record and Evaluation

**Record fields.** Each September fault incident is recorded in `artifacts/nb05/september_incident_detection.csv` with:
- node, fault class and event start;
- failure start (impact);
- recovery start and end;
- for each detector, whether it detected the incident and the delay.

**Table 7.1 – Example records (synthetic dataset)**

| Event | Node | Class | Start | Failure (impact) | Recovery | IF detected (delay) | LSTM | Rules B |
|---|---|---|---|---|---|---|---|---|
| E0015 | compute-01 | disk failure | 11 Sep 08:25 | 11 Sep 15:10 | 11 Sep 16:55 | yes (5 min) | yes (50 min) | yes (175 min) |
| E0013 | compute-01 | memory exhaustion | 3 Sep 03:05 | 3 Sep 07:15 | 3 Sep 09:05 | yes (10 min) | yes (60 min) | yes (115 min) |
| E0294 | compute-08 | thermal shutdown | 11 Sep 04:10 | 11 Sep 10:00 | 11 Sep 11:00 | yes (75 min) | no | yes (205 min) |
| P01 (6 nodes) | compute-01–06 | rack power loss | 18 Sep 10:50 | 18 Sep 10:50 | 18 Sep 11:35 | no (telemetry-loss rule: at onset) | no | no |

**Evaluation on unseen faults.**
- The September campaign of 78 incidents was used **only** for the final evaluation.
- All models, thresholds and rule limits were fixed on July and August data before September was scored.

![Event matrix](synthetic-dataset-figures/synthetic-dataset-figure-17.png)

*Figure 7.1 – September incidents by node and class (Isolation Forest, k = 1), with detection delay.*

---

## 8. What Each Model Contributes

**Table 8.1 – Contribution of each detector (synthetic dataset)**

| Detector | Strength | Limitation | Recommended role |
|---|---|---|---|
| **Isolation Forest** | Highest accuracy (F1 0.84, AP 0.91). Detects all six observable classes. Earliest warnings: at least 115 min for every gradual failure | 1.7 false alarms per day at k = 3 | **Primary early-warning detector** |
| **LSTM forecaster** | Learns temporal behaviour. Lowest false-alarm rate (0 per day at k = 3). Strong on abrupt changes (I/O, network, CPU contention) and on disk and memory degradation | Misses slow, smooth drifts (thermal) because they are predictable step to step | **Low-noise second opinion:** raises confidence in an alert when both models agree |
| **Threshold rules B (health)** | Near-perfect precision. Easy to explain | Fires only once a limit is crossed (median 75–228 min before failure; as little as 5 min). Thermal rule requires a temperature sensor | **Confirmation and severity escalation** |
| **Threshold rules A (with CPU rule)** | Simple | 29 false alarms per day; alerts on 35 % of healthy busy readings | **Not recommended** |
| **Robust IQR baseline** | Simple statistical reference | Misses multivariate faults (CPU contention, thermal) | Benchmark only |
| **Telemetry-loss rule** | Detects outages (power loss) immediately | No advance warning | **Outage alerting:** makes missing telemetry visible |

**Finding 8 – The detectors are complementary.** A layered design uses each model where it is strongest:
1. the Isolation Forest provides early warning;
2. the LSTM and health rules raise confidence and severity;
3. the telemetry-loss rule covers outages.

Choosing the model that raises the fewest alerts (the LSTM) would lose all thermal warnings. Choosing by detection alone would ignore alert burden. The comparison here considers both.

---

## 9. Alert Records for the Monitoring Workflow

**Alert record structure.** Each Isolation Forest notification is produced as a record with:
- **node** and **time;**
- **reason:** the feature that deviates most from normal;
- **suggested investigation.**

**Table 9.1 – Example notifications (synthetic dataset, September, k = 2)**

| Node | First alert (UTC) | Reason | Suggested investigation | Outcome |
|---|---|---|---|---|
| compute-01 | 3 Sep 03:15 | load5 per core | Check sustained CPU contention (uptime, top) | true alert |
| compute-01 | 3 Sep 09:10 | memory used | Check memory-heavy processes and OOM messages (free, dmesg) | true alert |
| compute-01 | 7 Sep 14:10 | load1 per core | Check CPU oversubscription and scheduler placement (squeue, top) | true alert |
| compute-01 | 11 Sep 08:30 | disk-I/O utilisation | Check disk queue and failing-disk indicators (iostat, SMART) | true alert |
| compute-01 | 19 Sep 07:45 | iowait | Check storage latency and blocked processes (iostat, D-state tasks) | true alert |
| compute-01 | 6 Sep 16:35 | disk writes | Check I/O-heavy jobs and disk health (iotop, SMART) | false alarm |

**Alert hygiene.** The workflow includes:
- 30-minute cooldown grouping, so repeated flags become a single notification;
- the persistence rule;
- a separate telemetry-loss alert, so missing or stale telemetry is visible rather than silent.

The full list is in `artifacts/nb05/iso_k2_notifications.csv`.

---

## 10. Hardware-Sensor Limitation

**The constraint.** The synthetic dataset includes CPU temperature. The real cluster's virtual machines do not expose temperature or other hardware sensors.

**Ablation.** To quantify what can be claimed without temperature, the Isolation Forest was retrained without the temperature feature.

**Table 10.1 – Isolation Forest with and without CPU temperature (September)**

| Feature set | AP | Precision | Recall | F1 | Thermal-shutdown readings detected |
|---|---|---|---|---|---|
| All 13 features | 0.914 | 0.836 | 0.848 | 0.842 | 77.9 % |
| Without CPU temperature | 0.901 | 0.836 | 0.813 | 0.824 | 60.2 % |

**Interpretation.**
- **Overall impact.** Removing temperature reduces F1 by only 0.018, and detection of the other fault classes is essentially unchanged.
- **Thermal faults.** Thermal faults remain partly detectable through their effects on other features, but at a lower rate.
- **Real-cluster claims.** On the real cluster, claims are therefore restricted to the conditions observable there: CPU, memory, I/O, network, process and telemetry health.
- **Temperature-dependent detectors.** The temperature-based rule in Rules B cannot be used on the real cluster.

---

## 11. Conclusions and Next Steps

**Answers to the feedback priorities (synthetic dataset).**
1. **Early warning.** Every warning time in this report is a synthetic-dataset result. For every September failure, the first warning, failure time and response time are tabulated. The Isolation Forest warned of all 36 gradual failures 115–495 minutes ahead; power loss cannot be warned of and is detected at onset by the telemetry-loss rule.
2. **Healthy workloads.** The learned detectors alert on at most 0.11 % of healthy busy readings, against 35 % for a CPU-utilisation rule. An administrator would receive about 5.5 notifications per day for 12 nodes (1.7 false) from the Isolation Forest at k = 3.
3. **Fault evaluation.** All 78 September incidents are recorded with node, start, impact and recovery, and were evaluated after every model and threshold had been frozen.
4. **Model contributions.**
   - **LSTM:** predicts the next reading of all features; its forecast error detects abrupt and degrading faults with almost no false alarms.
   - **Isolation Forest:** detects every observable fault class and gives the earliest warnings.
   - **Health threshold rules:** precise but late.
5. **Alert workflow.** Alerts carry node, time, reason and suggested investigation, with persistence, cooldown grouping and telemetry-loss visibility.

**Next steps.**
- **Transfer to the real cluster.** Apply the same evaluation protocol to the Mini-HPC cluster, with the November fault experiments added to the labelled dataset and a fresh, pre-registered experiment set for testing.
- **Supervised failure classifier.** Add a classifier on the `failure_within_1h` label to separate "will fail" from "needs attention".
- **Alert notifications.** Connect the layered alert design to the dashboard's notification channel.

---

## References

1. Hundman, K., Constantinou, V., Laporte, C., Colwell, I., & Soderstrom, T. (2018). Detecting spacecraft anomalies using LSTMs and nonparametric dynamic thresholding. In *Proceedings of the 24th ACM SIGKDD Conference* (pp. 387–395). https://doi.org/10.1145/3219819.3219845
2. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. In *Proceedings of the 8th IEEE International Conference on Data Mining* (pp. 413–422). https://doi.org/10.1109/ICDM.2008.17
3. Malhotra, P., Vig, L., Shroff, G., & Agarwal, P. (2015). Long short term memory networks for anomaly detection in time series. In *Proceedings of ESANN 2015* (pp. 89–94).
4. Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
5. Tatbul, N., Lee, T. J., Zdonik, S., Alam, M., & Gottschlich, J. (2018). Precision and recall for time series. In *Advances in Neural Information Processing Systems 31* (pp. 1920–1930).

---

## Appendix A: Reproducibility

| Step | File | Notes |
|---|---|---|
| Data audit and preparation | `01_data_audit_and_preparation.ipynb` | One line added to map the split names `train`/`validation`/`test` to July/August/September, as defined in the data dictionary |
| Isolation Forest and IQR training | `02_train_and_compare_models.ipynb` | Unchanged |
| Thresholds and test | `03_threshold_and_test_evaluation.ipynb` | Unchanged |
| Episodes and lead time | `04_episode_and_lead_time_evaluation.ipynb` | Lead times in this report are restricted to September failures |
| **LSTM and model comparison** | **`05_lstm_and_model_comparison.ipynb`** (new) | PyTorch; seed 42; outputs in `artifacts/nb05/` |
| Temperature ablation and figures | `analysis/ablation.py`, `analysis/figs_new.py`, `analysis/figs_old.py` | |

**Environment:** pandas 3.0, scikit-learn 1.7.2, PyTorch 2.x (CPU).
