# HPC Failure Prediction Model — Stage 7 and Stage 8 Report

**Date:** 02 December 2026  
**Project:** HPC Failure Prediction and Early-Warning System  
**Report:** Stage 7 — Failure Forecasting and Stage 8 — Live Monitoring  
**Author:** @Black Book

---

# 1. Executive Summary

The new failure-prediction system successfully predicted a live, slowly developing infrastructure failure on **2 December 2026**.

At **09:03 UTC**, the system assigned a **91% chance** that the root disk on `compute002` would fill within six hours. At the time of the prediction, disk utilisation was 78%, with approximately 1.5 hours of estimated time remaining.

This demonstrated that the system could identify a developing resource-exhaustion problem before the disk reached its critical threshold.

The project now includes a live failure-prediction service that runs every minute on `compute003`.

## 1.1 What Was Built

Stage 7 and Stage 8 extend the existing anomaly-detection pipeline into a high-confidence infrastructure failure-prediction system.

The live service combines:

- Isolation Forest anomaly detection.
- Rule-based operational detection.
- Resource exhaustion projections.
- A forecasting model trained on historical failures.
- SLURM job information.
- System logs.
- Groq-generated explanations.

The system is designed to predict failures rather than generate another layer of anomaly alerts.

## 1.2 When the System Generates a Prediction

A failure prediction is displayed only when:

1. The measured chance of failure is at least **85%**.
2. At least one independent evidence layer supports the prediction.

The remaining time, when no high-confidence prediction or additional risk warning exists, the nodes report:

```text
ok
```

Two additional risk warnings cover conditions that cannot reliably be forecast:

- Monitor blind: no readings from any node.
- Low headroom: headnode root disk utilisation reaches 90% or higher.

## 1.3 Main Results

| Evaluation | Result |
|---|---|
| Live compute002 disk-fill prediction | 91% chance |
| Historical 21 November headnode disk failure | Predicted 87 minutes ahead |
| Healthy-day replay (13 November) | No predictions |
| Sudden headnode disk failure (2 December) | Detected and recorded, not predicted |
| Learned Stage 7 model record | 7 of 26 warnings followed by a failure |
| Learned model's current estimated chance | 29%, below the 85% display threshold |

The most important distinction is that the system can forecast slowly developing failures, while sudden failures may only be detected as they happen.

---

# 2. Goal and Design Principles

The objective is to build a failure-prediction model, not another anomaly detector.

The system should warn administrators when a real infrastructure failure is likely to occur and remain silent when the evidence does not support a high-confidence prediction.

The design follows five principles.

## 2.1 High Confidence Only

A prediction is displayed when the estimated chance reaches at least 85%.

The configuration setting controlling this threshold is:

```python
SHOW_CHANCE
```

This prevents the system from continuously reporting low-confidence possibilities.

## 2.2 Independent Evidence Must Agree

A forecasting model alone is not sufficient to generate a warning.

At least one independent detection layer must support the predicted failure.

Supporting evidence can come from:

- Operational rules.
- Resource projections.
- Isolation Forest alerts.
- Relevant system log events.
- SLURM workload information.

## 2.3 Every Percentage Must Be Checkable

Every displayed probability must come from an identifiable source.

For disk and memory forecasts, probabilities are calculated using measured resource trends.

For the learned forecasting model, the estimated chance is based on its historical warning record.

Groq does not calculate probabilities or determine whether a warning should be generated.

## 2.4 Unusual Behaviour Does Not Automatically Mean Failure

The Isolation Forest health score contributes supporting evidence, but it cannot independently trigger a failure prediction.

A node can be busy or unusual without experiencing an infrastructure failure.

## 2.5 The Model Learns From Confirmed Failures

Administrators can record failures that the model successfully predicted as well as failures it missed.

They can also review warnings and mark them as correct or incorrect.

The confirmed information is then used during subsequent model retraining.

---

# 3. Stage 7 and Stage 8 Architecture

## 3.1 Live Monitoring Service

The live monitoring service is named:

```text
hpc-monitor
```

It runs on:

```text
compute003
```

The service is hosted on a compute node rather than the headnode because the headnode itself is an important failure target, particularly for memory exhaustion and disk exhaustion.

The monitor repeats its collection and evaluation process every minute.

## 3.2 Monitoring Pipeline

The service collects information from Prometheus, SLURM and system logs.

It then evaluates the current cluster state using the detection and forecasting components developed in previous stages.

```mermaid
flowchart TD
    A["HPC Cluster"] --> B["Prometheus Telemetry"]
    A --> C["SLURM Information"]
    A --> D["System Logs"]

    B --> E["Live Reading Builder"]
    C --> E
    D --> E

    E --> F["Stage 8: Live Monitoring"]

    F --> G["Stage 1: Isolation Forest"]
    F --> H["Stage 2: Operational Rules"]
    F --> I["Stage 4: Resource Projections"]
    F --> J["Stage 7: Failure Forecasting"]

    G --> K["Evidence Aggregation"]
    H --> K
    I --> K
    J --> K

    K --> L{"Chance >= 85% and supporting evidence?"}

    L -->|Yes| M["High-Confidence Prediction"]
    L -->|No| N["No Failure Prediction"]

    M --> O["Groq Explanation"]
    O --> P["Warnings and Monitoring Outputs"]

    N --> Q["Node Status: OK"]

    F --> R["Monitor Blind Warning"]
    F --> S["Low Headroom Warning"]

    P --> T["Administrator Review"]
    R --> T
    S --> T

    T --> U["Confirmed Failure Records"]
    U --> V["Incident Library and Model Retraining"]
```

## 3.3 Role of Groq

Groq is used to generate a natural-language explanation of a prediction.

It can explain:

- What resource is at risk.
- Which telemetry measurements support the warning.
- Which operational rules agree.
- What the administrator should investigate.
- Which diagnostic commands may be useful.

Groq never:

- Calculates the failure probability.
- Changes the probability threshold.
- Decides whether a prediction should be triggered.
- Confirms an infrastructure failure.

The prediction is determined by the monitoring and forecasting system. Groq only explains the evidence.

## 3.4 Additional Risk Warnings

Two conditions generate warnings without a failure probability.

| Warning | Trigger condition | Purpose |
|---|---|---|
| Monitor blind | No readings from any node for at least 3 minutes | Identifies loss of cluster visibility |
| Low headroom | Headnode root disk reaches 90% or higher | Warns about limited headnode storage capacity |

The low-headroom warning is limited to at most one notification every 12 hours.

These warnings cover operational risks that the three percentage-based forecasting mechanisms do not directly predict.

---

# 4. How the Chance of Failure Is Calculated

The system calculates percentages for three types of infrastructure failure.

Each percentage comes from measurable telemetry or an evaluated historical record.

## 4.1 Failure Forecasting Overview

| Prediction | Forecast horizon | How the chance is calculated | Supporting evidence required |
|---|---|---|---|
| Root disk full | 6 hours | Straight-line trend using the last 60 and 180 minutes of disk utilisation. Estimates the chance that disk usage reaches 100% within six hours while considering variation around the fitted trend. The lower of the two estimates is used. | `disk_filling_fast`, `disk_nearly_full`, disk projection or Isolation Forest flag |
| Memory runs out | 30 minutes | Straight-line trend using the last 15 and 30 minutes of available memory. Estimates the chance of available memory falling to 5%. | `memory_low`, `memory_falling_fast`, `memory_thrashing`, Isolation Forest flag, log sign or SLURM jobs requesting at least 90% of memory |
| Headnode memory failure / shared drive lost | 30 minutes | Based on the Stage 7 model's historical record of warnings followed by failures. | Isolation Forest flag, memory or shared-drive rules, slow response, node not reporting or relevant log evidence |

## 4.2 Root Disk Forecast

The disk forecasting method examines root-disk utilisation over two time windows:

- Last 60 minutes.
- Last 180 minutes.

It fits a straight line through the measurements and estimates whether the disk will reach 100% within six hours.

The method also considers how much the measurements vary around the fitted trend.

The lower of the two window-based estimates is used.

Possible supporting evidence includes:

```text
disk_filling_fast
disk_nearly_full
disk projection
Isolation Forest flag
```

This allows the system to distinguish a steadily filling disk from a temporary increase in disk utilisation.

## 4.3 Memory Forecast

The memory forecasting method uses available memory over two time windows:

- Last 15 minutes.
- Last 30 minutes.

It estimates the chance that available memory will fall to 5% within the next 30 minutes.

Supporting evidence includes:

```text
memory_low
memory_falling_fast
memory_thrashing
Isolation Forest flag
log evidence
SLURM memory requests
```

SLURM jobs requesting at least 90% of available memory are also considered supporting evidence.

## 4.4 Learned Infrastructure Failure Model

The third forecasting mechanism uses the historical warning record of the Stage 7 model.

Its estimated chance is calculated using:

\[
P(\text{failure}\mid\text{warning})
=
\frac{\text{Warnings followed by a failure}+1}
{\text{Total warnings}+2}
\]

This is a smoothed estimate of how frequently historical warnings were followed by confirmed failures.

The current record is:

- 7 warnings followed by a failure.
- 26 total warnings.

Therefore:

\[
P = \frac{7+1}{26+2}
\]

\[
P = \frac{8}{28}
\]

\[
P \approx 28.57\%
\]

The current estimated chance is approximately **29%**.

This is below the 85% display threshold, so the learned model does not currently generate a high-confidence prediction.

It must build a stronger historical record before its probability can reach the required threshold.

---

# 5. Trend Forecasting Safeguards

The disk and memory forecasting methods include several safeguards to reduce misleading predictions.

## 5.1 Probability Cap

All trend-based probabilities are capped at:

```text
99%
```

A measured trend can always change.

For example, a disk can stop filling because an administrator removes files or a job finishes.

The system therefore does not report a 100% probability based only on a projected trend.

## 5.2 Sudden Jumps Are Ignored

A sudden change of at least 10 percentage points within one minute is treated as a step rather than a continuous trend.

Examples include:

- A job suddenly allocating a large amount of memory.
- A large file being copied.
- A sudden change in disk utilisation.

The forecasting method uses readings after the jump rather than treating the sudden change as a gradual resource leak.

## 5.3 Missing Readings Are Skipped

Missing minutes do not automatically invalidate the entire forecasting window.

The trend calculation can continue when:

- At least 60% of the required window is available.
- The latest minute is present.

This allows forecasting to recover from short monitoring gaps without treating missing data as a resource trend.

## 5.4 Why These Safeguards Matter

Without these safeguards, the system could mistake:

- A large file copy for a gradual disk leak.
- A job's memory allocation for a sustained memory failure.
- Missing telemetry for a deteriorating resource.

The forecasting method is therefore designed to identify sustained resource trends rather than reacting blindly to every sudden measurement change.

---

# 6. Stage 7 Historical Evaluation

Stage 7 was evaluated using historical infrastructure incidents.

The evaluation distinguishes between predicting an incident before it happens and detecting an incident when it begins.

## 6.1 Fair Evaluation — Leave-One-Incident-Out

The first evaluation hides one incident at a time, trains the model using the remaining incidents and then tests against the hidden incident.

This checks whether the model can generalise to an incident it has not directly seen during training.

| Evaluation | Result |
|---|---|
| Real incidents evaluated | 7 |
| Incidents warned ahead of time | 0 of 7 |
| Incidents caught at onset | 2 |
| Onset detections | INC-05 and INC-08 |

The model did not produce an early forecast during the leave-one-incident-out evaluation.

It detected two incidents at onset.

## 6.2 Chronological Replay

A second evaluation replays data in time order.

This represents situations where the model has previously encountered a similar kind of incident.

| Evaluation | Result |
|---|---|
| Node-level incident repeats | 8 |
| Repeats warned ahead of time | 1 of 8 |
| Incident | INC-02 on compute002 |
| Early warning | 72 minutes |
| Interpretation | Likely chance |

The chronological replay demonstrated that a previously observed failure pattern could sometimes provide an early warning.

However, the result is based on a limited number of incidents.

## 6.3 False Alarm Performance

The learned Stage 7 model produced the following false-alarm rates:

| Evaluation period | False alarms |
|---|---:|
| Training days | 0.06 per node per day |
| Unseen healthy days | 0.53 per node per day |

These measurements should be treated as preliminary because the historical dataset contains relatively few real infrastructure failures.

## 6.4 Stage 4 Disk Forecast

The Stage 4 disk projection successfully forecast the disk failure associated with INC-05.

| Measurement | Result |
|---|---|
| Incident | INC-05 |
| Forecast target | Headnode disk filling |
| Forecast lead time | 72 minutes |
| False alarms | 0.06 per node per day |

This demonstrates the value of trend-based resource forecasting for gradual disk exhaustion.

## 6.5 Why Headnode Memory Failures Remain Difficult

The headnode memory incidents were difficult to predict because memory sometimes moved from normal conditions to near-zero availability within approximately 2–4 minutes.

There was insufficient gradual deterioration in the available telemetry for the model to learn a reliable warning pattern.

These failures are therefore better suited to rapid detection and prevention than long-lead forecasting.

---

# 7. Stage 8 Historical Live-Monitor Replays

The live monitoring service was also tested by replaying historical data using the same monitoring code that runs on the cluster.

## 7.1 Replay: 21 November — INC-05

The historical replay successfully predicted the headnode disk failure.

| Measurement | Result |
|---|---|
| Incident | INC-05 |
| Prediction time | 20:11 UTC |
| Predicted chance | 99% |
| Failure time | 21:38 UTC |
| Forecast lead time | 87 minutes |

The system predicted that the headnode disk would fill 87 minutes before the failure occurred.

## 7.2 Replay: 13 November — Healthy Day

The system was replayed against a healthy day.

Result:

```text
No predictions all day.
```

This is important because the system is designed to remain silent when there is no sufficiently strong failure evidence.

## 7.3 Replay: 24 November — Headnode Disk at 94%

On 24 November, the headnode disk reached approximately 94% utilisation and continued rising.

The system generated:

- Three headnode disk predictions.
- Warnings based on genuine disk growth.

However, no failure followed because the disk was cleaned up in time.

This demonstrates an important limitation of trend forecasting: a high probability based on the current trend does not guarantee that the trend will continue.

## 7.4 Live Reading Builder Validation

The live reading builder was compared against the dataset-generation process from Notebook 01.

The comparison covered:

- 960 node-minute observations.
- 21 November.
- Every checked column.

The live reading builder matched Notebook 01 exactly on every column checked.

This helps establish consistency between the historical dataset pipeline and the live monitoring pipeline.

---

# 8. Live Results — 2 December 2026

Two important events occurred on the live cluster on 2 December:

1. A sudden real headnode disk failure that the model could not predict.
2. An injected slow disk-fill test on `compute002` that the model successfully predicted.

These two events provide a useful comparison between sudden failures and gradual resource exhaustion.

## 8.1 Event Timeline

All times are UTC.

| Time | Event | System response |
|---|---|---|
| 07:08 | Headnode root disk increased from 91% to 98.8% in under four minutes because of a 23 GB SPECFEM copy | Not predicted. The sudden burst did not provide a gradual trend to forecast. |
| 07:09 | Prometheus could not write, resulting in no readings from any node | Monitor blind for 15 minutes. Recorded as `CONF-001` (`disk_full`, headnode). |
| 07:24 | Headnode readings returned after disk space was freed | Monitoring resumed normally. |
| Approximately 08:00 | Injected slow disk-fill test started on `compute002`, which had been drained from SLURM | System reported `ok` until the 60- and 180-minute trends agreed. |
| 09:03 | `compute002` root disk reached 78% and continued rising steadily | Predicted a 91% chance of the disk filling within six hours, with approximately 1.5 hours left. |

## 8.2 Sudden Real Failure — Headnode

At approximately 07:08 UTC, the headnode root disk increased from 91% to 98.8% in less than four minutes.

The increase was caused by a 23 GB SPECFEM copy:

```text
specfem3d_bind/.../external_mesh.h5
```

The system could not forecast this event because it was a sudden increase rather than a gradual resource trend.

The failure was detected and recorded, but it was not predicted.

The resulting disk pressure also prevented Prometheus from writing data, which caused a monitoring blind period.

The headnode failure was recorded as:

```text
CONF-001
```

With the classification:

```text
disk_full
```

The cause was identified using file timestamps on the headnode.

Prometheus was a victim of the disk-full event rather than its cause. Its own data merge at 07:00 took approximately 0.7 seconds.

## 8.3 Injected Slow Disk-Fill Test — compute002

A controlled slow disk-fill test was started on `compute002` at approximately 08:00 UTC.

The compute node had been drained from SLURM before the test.

The test gradually increased disk utilisation, writing evenly towards 97% over approximately three hours before stopping automatically.

At 09:03 UTC, the system generated:

<badge color="success">91% predicted chance</badge>

| Measurement | Value |
|---|---:|
| Node | `compute002` |
| Root disk utilisation | 78% |
| Predicted chance | 91% |
| Forecast horizon | 6 hours |
| Estimated time remaining | Approximately 1.5 hours |
| Supporting evidence | `disk_filling_fast` and disk projection |

Groq generated an explanation and provided appropriate initial diagnostic commands.

The failure-point timestamp still needs to be added.

Once available, the forecast lead time can be calculated as:

\[
Lead\ Time = Failure\ Point\ Time - 09{:}03\ UTC
\]

Until the failure-point time is recorded, the exact lead time for this injected test remains unconfirmed.

---

# 9. Improvements Made During the Live Run

The first live monitoring day exposed four important weaknesses.

All four were fixed and re-tested on the same day.

## 9.1 Monitor Blindness

**Problem:**

When the headnode disk filled, the monitor lost readings from the entire cluster and only printed:

```text
NO READINGS
```

This did not provide a sufficiently clear operational warning.

**Fix:**

A new warning was introduced:

```text
RISK: monitor blind
```

It is generated when no readings are received from any node for at least three minutes.

## 9.2 Low Headnode Disk Headroom

**Problem:**

The headnode disk remained at 91% utilisation without a warning before the sudden disk burst occurred.

**Fix:**

A new warning was introduced:

```text
RISK: low headroom
```

It triggers when headnode root disk utilisation reaches 90% or higher.

The warning is limited to at most one notification every 12 hours.

## 9.3 Missing Telemetry Minutes

**Problem:**

A 15-minute telemetry gap prevented trend forecasting and could stop the forecasting system from calculating new probabilities for up to three hours.

**Fix:**

The trend calculations were changed to skip missing minutes.

The method can continue when at least 60% of the required window is available and the latest reading is present.

## 9.4 Sudden Resource Changes

**Problem:**

A SLURM job allocating approximately 85% of memory within one minute could look like a rapidly developing memory leak.

**Fix:**

Changes of at least 10 percentage points within one minute are now treated as steps rather than trends.

The forecasting method uses readings after the sudden change.

## 9.5 Additional Fixes

Two further problems were also resolved:

- A time-type mismatch occurred when SLURM history was added to the live monitoring process.
- Groq explanations were being cut short, so the permitted response length was increased.

---

# 10. System Limitations

The current model is more effective at predicting slow failures than sudden infrastructure failures.

The following limitations must be considered when interpreting its results.

## 10.1 Limited Number of Real Incidents

The historical dataset contains seven distinct real infrastructure incidents, some of which appear on multiple nodes.

This means that:

- Forecast lead times are preliminary.
- False-alarm rates are preliminary.
- Model performance can change significantly when another failure is recorded.
- Historical success does not guarantee future success.

## 10.2 Sudden Failures Cannot Reliably Be Predicted

Examples include:

- Headnode memory crashes occurring within 2–4 minutes.
- Sudden disk write bursts, such as the 23 GB SPECFEM copy.

One-minute telemetry does not necessarily provide enough gradual deterioration to forecast these events.

Prevention is therefore important.

Recommended operational safeguards include:

- Apply memory limits to large jobs.
- Protect NFS-Ganesha from being killed during memory exhaustion.
- Keep headnode root disk utilisation below 80%.
- Monitor large file transfers and storage growth.

## 10.3 New Failure Types Require Historical Evidence

The model cannot reliably predict entirely new types of failures until they have been:

1. Observed.
2. Confirmed.
3. Added to the historical incident dataset.
4. Used during model retraining.

## 10.4 Trends Can Change

Trend-based probabilities assume that the current trend continues.

A cleanup operation or a job finishing can stop the trend.

For example, the 24 November headnode disk predictions did not lead to a failure because the disk was cleaned up in time.

This is why trend probabilities are capped at 99%.

## 10.5 Only Three Failure Types Receive Percentages

The system currently generates percentage-based forecasts for:

- Root disk exhaustion.
- Memory exhaustion.
- Headnode memory failure or shared-drive loss.

Other failures, including node crashes, network problems and SLURM daemon failures, are handled through rules, log evidence and the monitor-blind warning.

They are not currently covered by the percentage-based forecasting models.

## 10.6 Retraining Is Manual

The current retraining workflow requires an administrator to:

- Export the relevant data.
- Re-run Notebooks 01–07.
- Copy the updated forecasting model to `compute003`.
- Restart the `hpc-monitor` service.

## 10.7 Known Issue on compute001

Telemetry collected from `compute001` since its 23 November reboot is affected by a duplicate Node Exporter.

These readings remain excluded from model training until the duplicate exporter is fixed.

---

# 11. How the Model Improves

The system improves when administrators confirm failures and review warnings.

A warning alone does not automatically become a verified incident.

## 11.1 Incident Confirmation Workflow

The process consists of four steps.

### Step 1: Identify the Event

An event may originate from:

- A prediction in `warnings.csv`.
- A log sign in `detected_failures.csv`.
- A genuine failure that the model did not predict.

### Step 2: Record the Failure

Run the confirmation command on `compute003`:

```bash
live_monitor.py confirm \
    --node <node> \
    --type <type> \
    --start "<local time>" \
    --note "..."
```

This records the failure and its associated operational information.

### Step 3: Review the Warning

Mark a prediction as correct or incorrect.

For example:

```bash
live_monitor.py review \
    --id W0001 \
    --verdict right
```

This allows the monitoring system to maintain a record of warning outcomes.

### Step 4: Retrain the Model

The retraining workflow is:

1. Export the relevant days of telemetry and incident information.
2. Re-run Notebooks 01–07.
3. Allow Stage 7 to read the updated `confirmed_failures.csv`.
4. Generate the updated `forecast_model.joblib`.
5. Copy the model to `compute003`.
6. Restart `hpc-monitor`.

This ensures that confirmed operational failures can contribute to future forecasting performance.

---

# 12. How the Learned Model's Chance Changes

The learned model's probability is based on the historical record of warnings followed by confirmed failures.

The smoothing formula is:

\[
P = \frac{\text{Correct warnings}+1}{\text{Total warnings}+2}
\]

The following examples show how its estimated chance changes.

| Correct warnings | Total warnings | Estimated chance | Displayed? |
|---:|---:|---:|---|
| 1 | 1 | 67% | No |
| 3 | 3 | 80% | No |
| 5 | 5 | 86% | Yes |
| 5 | 7 | 67% | No |

The system requires a sufficiently strong historical record before the learned model can generate a high-confidence prediction.

Failures that show a gradual build-up beforehand may become predictable as similar incidents are observed and confirmed.

Failures that have no measurable warning signs may only be detected when they occur.

---

# 13. Next Steps

The following tasks are planned to improve Stage 7 forecasting and Stage 8 live monitoring.

| Priority | Task | Purpose |
|---|---|---|
| 1 | Add the injected test's failure-point time and calculate its lead time | Complete the live compute002 forecasting evaluation |
| 2 | Confirm the compute002 test failure and mark W0001 as right | Add a reviewed outcome to the warning record |
| 3 | Reduce Prometheus storage usage and keep headnode disk utilisation below 80% | Prevent another headnode disk-full event |
| 4 | Fix the duplicate Node Exporter on compute001 | Restore reliable telemetry |
| 5 | Run a controlled, capped memory-leak test on a compute node | Evaluate memory failure forecasting |
| 6 | Retrain Stage 7 after additional failures have been confirmed | Improve the historical forecasting record |
| 7 | Connect `minute_log.csv` and `warnings.csv` to the dashboard | Make live monitoring information available to administrators |
| 8 | Automate weekly retraining | Reduce manual model maintenance |

## 13.1 Future Model Improvement

Weekly retraining should not automatically replace the deployed model.

A newly trained model should only be deployed when its performance is at least as good as the currently running model under the agreed evaluation criteria.

This protects the live system against regressions caused by limited or unrepresentative training data.

---

# 14. Final Assessment

Stage 7 and Stage 8 demonstrate the transition from historical anomaly detection to live infrastructure failure forecasting.

The system now combines telemetry, operational rules, resource projections, historical failure evidence and live monitoring.

The 2 December compute002 test demonstrated that the system could identify a gradually developing disk-exhaustion problem and generate a high-confidence prediction before the resource reached its critical threshold.

The historical replay of 21 November also demonstrated an 87-minute early warning for a headnode disk failure, while the healthy-day replay on 13 November produced no predictions.

However, the sudden headnode disk failure on 2 December demonstrated an important limitation: a failure that develops within a few minutes may not provide enough information for trend-based prediction.

The system must therefore combine forecasting with rapid detection and preventative operational safeguards.

## Main Findings

| Area | Finding |
|---|---|
| Gradual disk exhaustion | Successfully forecast during the live compute002 test |
| Historical disk failure | INC-05 predicted 87 minutes ahead during live-monitor replay |
| Healthy operation | No predictions during the 13 November replay |
| Sudden disk exhaustion | Detected and recorded, but not predicted |
| Memory failures | Difficult to forecast when deterioration occurs within 2–4 minutes |
| Learned forecasting model | Requires more confirmed incidents before it can reach high confidence |
| Monitoring reliability | Improved through monitor-blind and low-headroom warnings |
| Operational learning | Confirmed incidents and warning reviews provide future training data |

**The overall objective is to build a high-confidence HPC infrastructure failure-prediction system that warns administrators when measurable evidence indicates a likely failure, remains silent when confidence is low, and improves as new incidents are confirmed.**
