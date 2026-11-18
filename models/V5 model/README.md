# HPC Anomaly Detection — Experiment and Notebook Package

This project package organises the anomaly-detection experiment described in the conversation into four Jupyter notebooks. It is designed for the provided synthetic HPC dataset containing telemetry, node metadata, labels and event metadata.

> **Data note:** The CSV files were not included when this package was created. The notebooks are prepared for the schema described in the project notes, but they have not been executed against the mentor's dataset in this environment. Run them in order and investigate any schema or validation error instead of bypassing it.

## 1. Project objective

The primary research task is **HPC node anomaly detection**. Given telemetry observed at a node and time, the detector assigns an anomaly score indicating how unusual that telemetry is relative to normal operating behaviour learned from the training period.

This is distinct from a failure-horizon predictor:

- Anomaly detection asks: **Does this node's current telemetry look unusual?**
- Failure prediction asks: **Will this node experience a failure within the next 1 or 6 hours?**

The current notebooks implement the first task. They evaluate against `is_anomaly`. They do not train a classifier for `failure_within_1h` or `failure_within_6h`.

## 2. How Isolation Forest works

Isolation Forest is an ensemble anomaly-detection algorithm based on the idea that unusual observations are easier to isolate than typical observations.

1. It samples observations and builds many random binary trees.
2. At each split, it selects a feature and a split value at random.
3. Typical observations tend to lie in denser regions and generally require more splits to isolate.
4. Unusual observations are often separated after fewer splits.
5. The algorithm aggregates this isolation behaviour across trees to produce an anomaly score.

The model uses the telemetry features together. For example, high CPU alone may be expected during a legitimate MPI job. A combination such as unusual core-normalised load, elevated memory, abnormal I/O wait, network errors and unexpected temperature may be less typical of the normal data.

The algorithm does not know what a job is doing and does not understand physical causation. It detects patterns in the supplied feature space. It also does not automatically learn time trends from independent rows. In this version, rolling means, slopes and window variability have not been added.

### Score interpretation

Scikit-learn's `IsolationForest.score_samples` returns lower values for more abnormal observations. The notebooks negate that output:

```python
anomaly_score = -model.score_samples(X)
```

Therefore, **higher values mean more anomalous**. These values are not probabilities. A value such as `0.5323` is model- and dataset-specific; it has meaning only relative to the fitted model and the validation calibration.

## 3. The statistical comparison baseline

The baseline calculates each feature's deviation from the July normal median, in units of the interquartile range:

\[
D_{ij} = \left|\frac{x_{ij} - \operatorname{median}(X_j)}{Q_{3,j}-Q_{1,j}}\right|
\]

The row-level baseline score is:

\[
S_i = \max_j D_{ij}
\]

A high score means that at least one feature is far from its normal July range. This is an interpretable benchmark, but it does not explicitly model multivariate relationships. A feature with an IQR of zero is protected with a small epsilon to avoid division by zero.

The earlier notebook called this a “Robust Z-Score”. Strictly speaking, a robust Z-score is commonly scaled using the median absolute deviation (MAD). The notebooks therefore use the more precise label **Robust IQR maximum-deviation baseline**.

## 4. Training and evaluation design

### Chronological splits

| Dataset period | Role | How it is used |
|---|---|---|
| July | Training | Fit the imputer and model using active, normal observations for the primary model. |
| August | Validation | Measure ranking performance and select alert thresholds using normal rows. |
| September | Held-out test | Apply the frozen thresholds once and report final performance. |

### Normal-only training

The primary Isolation Forest is fitted using July rows that satisfy:

- `up == 1`; and
- `is_anomaly == 0`.

The `is_anomaly` label is used to curate which rows enter training, but is not an input feature or a supervised class target. This is best described as an unsupervised Isolation Forest trained on a curated normal-only population (or a one-class / semi-supervised anomaly-detection setup), rather than a completely label-free experiment.

A separate mixed-training experiment fits another Isolation Forest on all active July rows without filtering by `is_anomaly`. This tests whether contaminated training data changes generalisation.

### Features

The initial feature list consists of the following fields when present in the CSV:

- CPU utilisation and CPU I/O wait;
- memory-used percentage;
- load average divided by logical CPU cores (`load1_per_core`, `load5_per_core`);
- scratch-used percentage and disk I/O utilisation;
- disk read/write rates;
- network receive/transmit rates and network errors;
- CPU temperature.

The node inventory is used to normalise load by CPU core count. The feature manifest is generated in Notebook 01. Labels, split indicators, node availability and incident metadata must not be model inputs.

### Missing values and outages

- Blank values are missing telemetry, not zero readings.
- Rows with `up != 1` are excluded from the model-scoring population.
- Invalid physical readings are changed to `NaN`, not clipped.
- The median imputer is fitted on July normal data and reused unchanged on validation/test data.
- The notebooks do not forward-fill values across the full timeline. This avoids carrying stale values across outages or scrape gaps.

## 5. Threshold selection

Anomaly scores are continuous. The monitoring system needs a threshold to decide when a score becomes an alert.

The notebooks calculate thresholds from **August normal rows**. For example, the 99th percentile of normal August scores gives a threshold above which approximately 1% of normal validation readings fall. The exact rate can differ slightly due to tied scores and quantile interpolation.

The 99th-percentile threshold is frozen and applied to September. Do not retune it on September.

This method controls a row-level normal false-positive rate on validation. It does not, by itself, control false notification episodes per day. That is why persistence and episode evaluation are performed separately.

## 6. Persistence and alert episodes

A persistence rule requires a node to produce multiple consecutive anomalous readings before a notification is raised. At a 5-minute sampling interval:

- 1 consecutive reading reacts immediately but can be noisy;
- 2 consecutive readings require sustained evidence across two samples;
- 3 consecutive readings require sustained evidence across three samples.

The notebook resets the streak when a node has a missing timestamp interval, an inactive row, or a negative prediction. This is important: three positive rows separated by a long scrape gap are not three consecutive monitoring readings.

After persistence, positive alerts on the same node that are no more than 30 minutes apart are grouped into one alert episode. False episodes per 100 node-days are calculated using the active-row exposure and the expected sampling interval. This calculation assumes the dataset's nominal 5-minute cadence; validate that assumption if timestamps are irregular.

## 7. Correct interpretation of the supplied prior results

The following are numbers reported in the previous conversation, not results independently reproduced by this package:

| Metric | Robust IQR baseline | Isolation Forest |
|---|---:|---:|
| August Average Precision | 0.4409 | 0.9012 |
| September Average Precision | 0.4542 | 0.9019 |
| September precision at threshold | 0.7086 | 0.8360 |
| September recall at threshold | 0.3973 | 0.8306 |
| September F1 at threshold | 0.5091 | 0.8333 |

The earlier persistence experiment reported 587 false alert episodes for one reading, 130 for two readings and 49 for three readings, while the reported event recall remained 92.31%. Those are promising preliminary results, but incident matching and event timing should be audited using `events.csv` before they are treated as final.

### Corrections and qualifications to earlier interpretations

1. **The Isolation Forest score is not a probability.** It is an anomaly score whose scale depends on the fitted model.
2. **The `contamination` parameter is not the externally selected threshold.** It sets the estimator's internal binary prediction offset. These notebooks use `score_samples` and a separate August-calibrated threshold.
3. **Average Precision is not accuracy.** It summarises ranking performance across precision/recall trade-offs.
4. **A per-class flagged-row rate is not event recall.** Many rows can belong to one incident.
5. **The first labelled anomalous sample is not necessarily the physical failure time.** Use `events.csv.failure_start_utc` for pre-failure lead-time calculations.
6. **A power outage is not necessarily predictable from telemetry.** When a node is without power, there may be no telemetry to score. A post-reboot observation is not advance warning of the outage.
7. **No rolling trend features are currently included.** Avoid claiming that this version explicitly models gradual trends or memory-leak slopes.

## 8. Notebook order

Run the notebooks in this order from the project folder:

1. `01_data_audit_and_preparation.ipynb`
2. `02_train_and_compare_models.ipynb`
3. `03_threshold_and_test_evaluation.ipynb`
4. `04_episode_and_lead_time_evaluation.ipynb`

They create an `artifacts/` directory containing prepared data, model scores, fitted objects, frozen thresholds, row predictions, episode tables and event-level results.

## 9. Folder layout

```text
hpc_anomaly_detection_project/
├── 01_data_audit_and_preparation.ipynb
├── 02_train_and_compare_models.ipynb
├── 03_threshold_and_test_evaluation.ipynb
├── 04_episode_and_lead_time_evaluation.ipynb
├── README.md
├── requirements.txt
├── metrics.csv                 # copy your supplied file here
├── labels.csv                  # copy your supplied file here
├── nodes.csv                   # copy your supplied file here
├── events.csv                  # copy your supplied file here
└── artifacts/                  # generated when notebooks are run
```

## 10. Environment

Install dependencies from the project folder:

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

If the mentor's CSV files use slightly different column names, update the explicitly documented schema checks in Notebook 01. Do not silently rename an unknown field or skip a failed validation: verify the data dictionary first.
