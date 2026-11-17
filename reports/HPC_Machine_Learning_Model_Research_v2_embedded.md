# Machine Learning Models for HPC Anomaly Detection and Failure Prediction

**Project:** Predictive HPC Cluster Monitoring using Machine Learning
**Document type:** Research foundation — machine learning methods
**Version:** 2 — revised with formal definitions and illustrations from the Mini-HPC telemetry
**Prepared:** 17 November 2026

---

## Abstract

This document reviews the machine learning methods considered for monitoring a high-performance computing (HPC) cluster. It distinguishes two related but separate problems:

- **unsupervised anomaly detection**, which asks whether current behaviour is unusual;
- **supervised failure prediction**, which asks whether a confirmed failure will begin within a future horizon.

The methods reviewed are:

- for anomaly detection: Isolation Forest, workload-aware and residual-based detection, dense autoencoders, LSTM networks and LSTM autoencoders;
- for failure prediction: ExtraTrees, gradient boosting and LSTM classifiers.

For each method, the document describes the principle, its application to HPC telemetry, and its strengths and limitations.

Where a concept can be shown with real data, the figures use telemetry from the project's Mini-HPC cluster: three compute nodes sampled every 15 seconds, 18 October–12 November 2026. These illustrations show properties of the methods and the data, such as isolation depth, workload sensitivity, temporal structure and label scarcity. They are not reports of final model performance. The document remains a general research foundation, not a record of a finished implementation.

**Keywords:** anomaly detection, failure prediction, Isolation Forest, autoencoder, LSTM, gradient boosting, ExtraTrees, HPC monitoring, workload awareness.

---

## 1. Introduction

High-performance computing clusters are complex environments. Compute nodes, memory, storage, interconnects, system software, schedulers and scientific applications all operate together. Their behaviour changes with workload type, resource allocation, application phase and system conditions. A resource-utilisation value that is normal during one application may be unusual during another.

Machine learning offers methods for learning patterns from monitoring data and identifying behaviour that differs from an established reference. Research on HPC anomaly detection commonly considers three sources of information: telemetry, system logs and application information. It organises the task into stages of preprocessing, feature extraction, model training, detection and diagnosis [1].

This document introduces the principal machine learning methods considered for an HPC predictive monitoring study. It is a research foundation. It does not record a particular model implementation, nor claim that any model has achieved a given level of performance. Figures drawn from the project's own telemetry are included to make abstract properties concrete. Their interpretation is limited to what each figure shows.

## 2. Two Related but Distinct Machine Learning Problems

### 2.1 Anomaly detection

Anomaly detection identifies observations or sequences that differ substantially from expected system behaviour. It is useful when faults are rare, when labels are incomplete, or when the form of a fault is not known in advance [6].

In an HPC environment, anomaly detection may help identify:

- unusual CPU utilisation, load or process behaviour;
- memory pressure or abnormal swap activity;
- unexpected disk activity, I/O wait or blocked processes;
- network errors, packet drops or retransmission patterns;
- node behaviour that differs from comparable nodes running the same workload;
- unusual changes in system behaviour over time.

An anomaly is not necessarily a failure. It may represent a legitimate workload phase, an unusual but harmless operating condition, a measurement problem or a developing fault. Model outputs therefore require contextual interpretation and validation.

### 2.2 Failure prediction

Failure prediction is a supervised learning problem. It becomes possible when historical observations can be associated with confirmed failure outcomes. Instead of asking whether current behaviour is unusual, the model estimates whether a defined failure event will occur within a future *prediction horizon*. For example, a system may estimate whether a confirmed node failure will begin within the next hour.

Such a model has three requirements:

- trustworthy positive examples of failure onset;
- reviewed negative examples;
- inputs restricted to information available at prediction time. This last requirement excludes, for example, features computed with knowledge of the future.

### 2.3 Why the two must not be conflated

**Table 1.** Anomaly detection and failure prediction compared.

| Aspect | Anomaly detection | Failure prediction |
|---|---|---|
| Question | Is current behaviour unusual? | Will a confirmed failure begin within horizon *H*? |
| Learning paradigm | Usually unsupervised or semi-supervised | Supervised |
| Training data | Representative normal behaviour | Labelled failure onsets and reviewed negatives |
| Output | Anomaly score | Probability of a future event |
| Evaluated by | Detection of reviewed anomalies, false-alert burden | Incident-level recall, precision and lead time before onset |

An unusual state may never lead to failure, and a failure may develop from subtle signals that are never extreme. A strong anomaly detector is therefore not evidence of predictive capability, and the reverse is also true.

## 3. Isolation Forest

### 3.1 Overview

Isolation Forest is an unsupervised anomaly-detection algorithm introduced by Liu, Ting and Zhou [2]. Many methods first build a detailed model of normal data, through distances, densities or reconstructions. Isolation Forest instead identifies anomalies directly, by measuring how easily each observation can be *isolated* through random partitions of the feature space.

Its central intuition is that anomalies are *few and different*. They can therefore be separated from the remaining observations with fewer random splits than typical observations need.

### 3.2 How it works

An isolation tree is built from a random subsample of size ψ. At each node, the algorithm selects a feature at random and a split value uniformly between that feature's minimum and maximum in the node. It then partitions the data, recursing until each observation is isolated or a depth limit is reached. A forest of *t* such trees is built from independent subsamples.

For an observation **x**, let *h*(**x**) be its path length, the number of splits needed to isolate it in one tree. Let E[*h*(**x**)] be the average of *h*(**x**) over the forest. The anomaly score is

$$
s(\mathbf{x}, \psi) = 2^{-\,\mathrm{E}[h(\mathbf{x})]\,/\,c(\psi)}, \qquad c(\psi) = 2H(\psi-1) - \frac{2(\psi-1)}{\psi},
$$

where H(*i*) ≈ ln *i* + 0.5772 is the harmonic number. The normalising constant *c*(ψ) is the average path length of an unsuccessful search in a binary search tree [2]. The score behaves as follows:

- values close to 1 indicate easy isolation, and so likely anomalies;
- values well below 0.5 indicate observations consistent with the bulk of the data.

Some implementations, including scikit-learn [7], report the negative of this score.

Figure 1 applies the procedure to real telemetry. The observation with the highest frozen-model score in a 4,000-row training sample was isolated in 3.0 splits on average over 200 random trees. A typical idle observation needed 12.5 splits.

![Figure 1](images/ml-research-figure-01.png)

**Figure 1.** Random axis-parallel splits isolating two observations in a sample of Mini-HPC training data. Two features are shown: the 5-minute mean load and the 5-minute mean CPU utilisation. (a) A rare observation in a sparse region is isolated in a few splits. (b) A typical idle observation, inside the dense cluster near zero, requires many more. The mean depths are computed over 200 trees, each fitted to a subsample of 256 observations plus the target observation.

### 3.3 Application to HPC monitoring

An HPC monitoring pipeline can represent each node observation as a vector of features, such as CPU utilisation, load, memory use, I/O activity, network traffic and process indicators. Isolation Forest scores these multivariate observations and ranks those that are unusual relative to the data on which it was fitted.

For example, high I/O wait together with blocked processes and low CPU activity may be separated from the common operating patterns in the reference data.

### 3.4 Strengths

- Requires no labelled anomalies in its basic unsupervised form.
- Relies on random partitioning rather than on distance or density estimates, which keeps training and scoring efficient. Training cost grows linearly with the number of trees and with the subsample size.
- Works with multivariate numerical telemetry.
- Produces a continuous score that can rank observations for investigation.

### 3.5 Limitations

- **No temporal awareness.** A basic Isolation Forest treats observations as independent vectors. Temporal context enters only through engineered features such as rolling means.
- **Workload sensitivity.** The model learns "normal" from its training distribution. If heavy workloads are rare in that distribution, it flags them as anomalous. Figure 2 shows this effect on the Mini-HPC data.
- **Contaminated training data.** If anomalous periods are included in training, the model learns them as normal. This is a known assumption of the method [2], illustrated in Section 14.
- **Threshold dependence.** Results depend on the training distribution, feature selection and the chosen score threshold.
- **No causal explanation.** The score indicates *that* an observation is unusual, not *why*.
- **Alert rate is not accuracy.** A low anomaly rate does not demonstrate high detection accuracy.

![Figure 2](images/ml-research-figure-02.png)

**Figure 2.** Anomaly scores of the project's frozen Isolation Forest, a temporal-only model fitted on 18–31 October with a q99.5 threshold of 0.708, grouped by registered context. Workloads that were rare during training are flagged extensively: 97.7% of HPL rows and 97.4% of HPCC rows exceed the threshold. Observations with no registered activity exceed it only 0.6% of the time.

### 3.6 Relevance to the research

Isolation Forest is a lightweight, well-understood baseline for detecting unusual node telemetry when labelled faults are scarce. Its workload sensitivity (Figure 2) is the main consideration in HPC, where high resource consumption is expected during legitimate parallel workloads. This motivates the workload-aware strategies of Section 4.

## 4. Workload-Aware and Residual-Based Anomaly Detection

### 4.1 Concept

Workload-aware anomaly detection is a modelling strategy rather than a single algorithm. It recognises that expected behaviour depends on the application being executed and the resources allocated to it. High CPU utilisation during a compute-intensive benchmark may be normal; the same utilisation combined with unexpected process blocking or I/O wait may indicate a different condition.

A workload-aware detector therefore considers:

- the workload or application category;
- the allocated CPUs and compute nodes;
- the process or MPI task configuration;
- the memory allocation;
- the application configuration and workload phase, where available.

Figure 3 shows why this matters on the Mini-HPC cluster: the workload families occupy clearly different regions of even a two-dimensional feature space.

![Figure 3](images/ml-research-figure-03.png)

**Figure 3.** Mean CPU utilisation and mean network receive rate of each job on each node, computed from the samples in which that job was the only registered activity. The workload families are separated from one another and from the idle baseline (black square). The figure therefore shows that no single reference distribution can describe "normal" for all of them.

### 4.2 Workload-conditioned modelling

One strategy is to learn a separate reference distribution for each workload group, and to evaluate each observation against the reference of its own workload. Where data for a particular workload is insufficient, a broader reference, or a hierarchy of references, may be used.

This approach can reduce false alerts caused by comparing fundamentally different applications as though they had identical resource profiles. It depends on reliable workload identification and on sufficient representative observations for each group.

### 4.3 Residual-based modelling

A second strategy estimates the expected value of each metric under the current workload context and analyses the deviation from it. The *residual* of metric *j* at time *t* is

$$
r_{t,j} = x_{t,j} - \hat{x}_{t,j},
$$

where *x*<sub>t,j</sub> is the observed value and *x̂*<sub>t,j</sub> its expected value under the relevant workload context. Residuals are scaled with robust measures of spread, so that the scaling is not dominated by the anomalies it is meant to reveal. For example:

$$
z_{t,j} = \frac{r_{t,j}}{1.4826 \cdot \mathrm{MAD}_j},
$$

where MAD<sub>j</sub> is the median absolute deviation of the residuals of metric *j* [8]. An anomaly detector, such as an Isolation Forest, then analyses the scaled residual vectors rather than the raw resource values.

### 4.4 Application to HPC

This strategy suits clusters running several applications with different resource profiles. It aims to separate expected workload intensity from deviations that may indicate contention, bottlenecks or faults.

Its main dependency is trustworthy context. Incorrect or missing workload and allocation information leads to incorrect expectations. Workload-aware scoring should not simply suppress alerts whenever a job is active: a fault that occurs during a job must remain detectable.

## 5. Autoencoders

### 5.1 Overview

An autoencoder is a neural network trained to reconstruct its input through a lower-dimensional internal representation [9]. It consists of two parts:

- an **encoder**, which maps the input to a compact *latent code*;
- a **decoder**, which reconstructs the input from that code.

For anomaly detection, the autoencoder is trained on examples of normal behaviour. Observations unlike those examples tend to be reconstructed poorly, and the *reconstruction error* serves as the anomaly score. Borghesi et al. applied this approach to node-level monitoring data from a production supercomputer, training only on normal data [10].

![Figure 4](images/ml-research-figure-04.png)

**Figure 4.** Structure of a dense autoencoder. A feature vector is compressed to a latent code and reconstructed, and the reconstruction error is the anomaly score.

### 5.2 How it works

1. A feature vector **x** of monitoring measurements enters the encoder.
2. The encoder compresses it into a latent representation **z**.
3. The decoder produces a reconstruction **x̂**.
4. A reconstruction loss measures the difference between **x** and **x̂**.
5. A sufficiently large error indicates a potential anomaly.

The mean squared error is a common reconstruction loss:

$$
\mathrm{MSE} = \frac{1}{d}\sum_{j=1}^{d}\left(x_j - \hat{x}_j\right)^2,
$$

where *d* is the number of features.

### 5.3 Application to HPC monitoring

An autoencoder can learn relationships among several system indicators. This matters because abnormal cluster behaviour often appears as an unusual *combination* of metrics rather than as one metric crossing a threshold. For example, the relationship between CPU activity, memory pressure, disk operations and process states may change during a fault even when no single value is extreme.

### 5.4 Strengths

- Learns nonlinear relationships among many telemetry features.
- Does not require every anomaly type to be labelled.
- Learns compact representations of high-dimensional data.
- Provides a continuous anomaly score.

### 5.5 Limitations

- Requires representative training data describing normal behaviour.
- Contaminated training data can teach the network to reconstruct anomalous patterns.
- Reconstruction error does not identify the cause of an anomaly.
- Thresholds are difficult to choose, particularly when normal behaviour changes.
- Training and tuning require more resources and expertise than classical methods.

### 5.6 Relevance to the research

Autoencoders provide a reconstruction-based alternative to tree-based detection. They are relevant for testing whether nonlinear relationships among resource metrics describe normal behaviour better than independent thresholds or simpler feature-space models.

## 6. Long Short-Term Memory Networks

### 6.1 Overview

Long Short-Term Memory (LSTM) networks are recurrent neural networks designed for sequential data [11]. Gating mechanisms regulate what information is retained, updated or discarded as a sequence is processed. This allows the network to learn dependencies across many time steps, avoiding the vanishing-gradient problem of simple recurrent networks.

Unlike a model that analyses each telemetry row independently, an LSTM learns relationships between observations at different times.

### 6.2 How it works

At each time step, an LSTM receives the current input together with a hidden state and a cell state carried forward from earlier steps. Three gates control the flow of information through the cell state:

- the *input* gate controls what new information is written;
- the *forget* gate controls what is discarded;
- the *output* gate controls what is exposed as the hidden state.

The network can therefore retain useful history and attenuate irrelevant information.

### 6.3 Application to HPC monitoring

HPC telemetry is naturally sequential: CPU, memory, I/O and network behaviour evolve as applications start, run, communicate and finish. An LSTM may learn patterns such as:

- gradual increases in memory consumption;
- sustained changes in CPU or process activity;
- recurring resource patterns during execution;
- temporal relationships between I/O activity and process blocking;
- changes that develop across several observations.

Figure 5 shows why this matters, using a controlled memory-leak injection on the Mini-HPC. Memory rises steadily for about two minutes before the process is killed. The trend is obvious *across* samples. Yet the row-level Isolation Forest score stays below 0.50, well under the 0.708 threshold, because no single observation is extreme relative to the training data.

![Figure 5](images/ml-research-figure-05.png)

**Figure 5.** A controlled linear memory leak on `compute003` (6 November 2026). Top: memory use rises until the kernel's out-of-memory killer ends the process. Bottom: the frozen row-level Isolation Forest score never reaches the threshold. The shaded interval is one 5-minute window (20 samples), the kind of ordered sequence a recurrent model would analyse.

### 6.4 Strengths

- Learns temporal dependencies in sequential data.
- Represents evolving behaviour rather than isolated observations.
- Processes multivariate sequences.
- Supports reconstruction, forecasting and classification architectures.

### 6.5 Limitations

- Requires careful sequence construction: window length, stride, and handling of sequence boundaries.
- Is computationally more demanding to train than classical methods.
- Depends on sequence length, architecture and the quality of the training data.
- Requires explicit handling of missing observations and irregular sampling.
- Is difficult to interpret: it is hard to explain why a sequence received a high score.

## 7. LSTM Autoencoder

### 7.1 Overview

An LSTM autoencoder combines the reconstruction principle of Section 5 with the sequential modelling of Section 6. An LSTM encoder reads an ordered window of observations and summarises it in a latent state, and an LSTM decoder reconstructs the window from that state. Malhotra et al. proposed this encoder–decoder approach for multivariate time-series anomaly detection. Their model learns normal temporal behaviour and uses reconstruction error to identify anomalies [3].

![Figure 6](images/ml-research-figure-06.png)

**Figure 6.** Structure of an LSTM autoencoder. The unit of analysis is an ordered window of length *L*, and the anomaly score is the reconstruction error averaged over the window.

### 7.2 How it works

1. An ordered window of observations, **x**<sub>t−L+1</sub>, …, **x**<sub>t</sub>, enters the LSTM encoder.
2. The encoder processes the sequence and summarises it in a latent state.
3. The LSTM decoder reconstructs the window.
4. The sequence reconstruction error is computed:

$$
e_t = \frac{1}{L}\sum_{k=t-L+1}^{t}\left\lVert \mathbf{x}_k - \hat{\mathbf{x}}_k \right\rVert^2 .
$$

5. A large error indicates that the temporal pattern differs from those learned during training.

### 7.3 Application to HPC monitoring

An LSTM autoencoder may identify abnormal changes that are hard to recognise from one observation, such as a gradual change in memory use or an unusual progression of CPU and I/O activity (Figure 5).

### 7.4 Strengths

- Combines multivariate feature learning with temporal modelling.
- Learns patterns across multiple observations.
- Detects unusual sequences without labelled examples of each anomaly type.
- Identifies deviations in the *progression* of system metrics.

### 7.5 Limitations

- Requires reliable, representative normal sequences.
- Requires careful handling of sequence boundaries and missing observations.
- Is more demanding to train and run than simpler detectors.
- Requires calibration of the reconstruction error.
- Detects unusual sequences, not necessarily future failures.

### 7.6 Dense autoencoder versus LSTM autoencoder

A dense autoencoder processes one feature vector. Unless temporal features have been engineered into that vector, it has no knowledge of the order in which observations occurred. An LSTM autoencoder processes an ordered sequence, and therefore learns how behaviour *changes*, not only whether a combination of values is unusual.

## 8. ExtraTrees Classifier

### 8.1 Overview

ExtraTrees (Extremely Randomized Trees) is an ensemble method for supervised classification and regression [4]. Like a random forest, it builds many decision trees and aggregates their predictions. It differs in two ways:

- the split *thresholds* are drawn at random rather than optimised;
- each tree is, by default, grown on the full training sample rather than a bootstrap sample.

The strong randomisation reduces variance and computational cost.

### 8.2 How it works

1. Multiple decision trees are built from the training data.
2. At each node, a random subset of features is considered, and for each a random split threshold is drawn. The best of these random candidate splits is kept.
3. The data are partitioned recursively.
4. Each tree predicts the class of a new observation.
5. Predictions are aggregated by voting or by averaging class probabilities.

### 8.3 Application to HPC failure prediction

If historical telemetry can be associated with confirmed failure outcomes, ExtraTrees can learn the relationship between system measurements and future failure labels. Candidate predictors include:

- recent CPU, memory, disk, network and process features;
- their trends over preceding windows;
- workload and allocation context.

The target indicates whether a confirmed failure begins within the horizon *H*.

### 8.4 Strengths

- Learns nonlinear relationships and feature interactions.
- Gives more stable predictions than a single decision tree.
- Is computationally efficient, because randomisation replaces threshold search.
- Applies directly to tabular telemetry and engineered time-window features.

### 8.5 Limitations

- Requires labelled examples of the outcome.
- Has no inherent notion of temporal order; temporal information must be engineered into the features.
- Tends to favour the majority class when classes are imbalanced.
- May produce probability outputs that need calibration.
- Feature importance is not a causal explanation.

## 9. Gradient Boosting

### 9.1 Overview

Gradient boosting builds a predictive model additively from a sequence of weak learners, usually shallow decision trees [5]. Each new tree is fitted to the negative gradient of the loss function with respect to the current ensemble's predictions. For squared-error loss, this gradient is simply the residual.

### 9.2 How it works

1. Start from an initial prediction *F*<sub>0</sub>, for example the log-odds of the positive class.
2. At iteration *m*, compute the negative gradient of the loss for every training example.
3. Fit a regression tree *h*<sub>m</sub> to these values.
4. Update the ensemble: *F*<sub>m</sub> = *F*<sub>m−1</sub> + ν·*h*<sub>m</sub>, where ν is the learning rate.
5. Repeat until a stopping condition is met, such as a fixed number of trees or early stopping on validation data.

For classification, the final ensemble produces class scores, which a link function converts into probabilities.

### 9.3 Application to HPC failure prediction

Gradient boosting can learn complex relationships between monitoring features and labelled failure outcomes. For example, it may learn that changing memory pressure combined with abnormal I/O and process behaviour precedes a fault. It is a natural comparator for other tabular classifiers when the dataset contains enough reliable positive and negative examples.

### 9.4 Strengths

- Models nonlinear relationships and interactions.
- Often performs strongly on structured, tabular data.
- Supports a range of loss functions.
- Offers fine control of model complexity through tree depth, learning rate and subsampling.

### 9.5 Limitations

- Requires labelled training data.
- Can overfit without regularisation and validation.
- Has many hyperparameters to tune.
- Requires careful treatment of imbalanced failure labels.
- Like other tree ensembles, does not learn temporal order from raw sequences.

## 10. LSTM Classifier for Failure Prediction

An LSTM can also act as a supervised classifier. The model receives a sequence of historical telemetry and outputs the probability that a defined outcome, such as a confirmed failure onset within the horizon *H*, will occur. For HPC monitoring, it would learn whether the recent progression of resource indicators is associated with failure.

The distinction from Section 7 is fundamental:

- **LSTM autoencoder:** learns to reconstruct normal sequences and uses reconstruction error to detect unusual *current* behaviour.
- **LSTM classifier:** learns from labelled examples and estimates the probability of a defined *future* outcome.

An LSTM classifier requires enough *independent* failure incidents and reviewed healthy examples. It should not be chosen merely because the telemetry is sequential; the available labels must support sequence-based supervised learning (Section 12.4).

## 11. Comparative Overview

**Table 2.** Comparison of the methods.

| Model | Learning approach | Primary output | Temporal understanding | Label requirements |
|---|---|---|---|---|
| Isolation Forest | Unsupervised, isolation-based | Anomaly score | Not inherent | No anomaly labels |
| Workload-aware / residual Isolation Forest | Contextual detection on expectations and residuals | Contextual anomaly score | Through engineered features and context | Normal reference and reliable workload context |
| Dense autoencoder | Neural reconstruction | Reconstruction error | Not inherent | Representative normal data |
| LSTM | Recurrent sequence learning | Depends on architecture | Yes | Depends on task |
| LSTM autoencoder | Sequence reconstruction | Sequence reconstruction error | Yes | Representative normal sequences |
| ExtraTrees | Supervised tree ensemble | Class / probability | Through engineered features | Labelled outcomes |
| Gradient boosting | Supervised boosting ensemble | Class / probability | Through engineered features | Labelled outcomes |
| LSTM classifier | Supervised recurrent model | Future-outcome probability | Yes | Labelled sequences and outcomes |

## 12. Considerations When Applying These Models to HPC

### 12.1 Workload variation

HPC workloads differ greatly in their resource requirements (Figure 3). A detector must distinguish legitimate application behaviour from deviations that indicate faults. Workload context and resource allocation are therefore important inputs to anomaly detection, not afterthoughts.

### 12.2 Multivariate telemetry

A failure may not appear as one metric crossing a fixed threshold. The *relationships* among CPU, memory, I/O, network and process indicators give a more complete description of node behaviour.

### 12.3 Temporal behaviour

Some anomalies are transient; others develop gradually (Figure 5). Sequence models capture temporal patterns that static feature-vector methods do not inherently represent. Rolling-window features can partly close this gap for static models.

### 12.4 Label scarcity and class imbalance

Confirmed infrastructure failures are far rarer than normal operation. A large number of telemetry rows does not mean many independent failure examples (Figure 7). Supervised models learn from *incidents*, and consecutive rows from the same incident are strongly dependent. Controlled fault injections are evidence of deliberately induced abnormal conditions. They are not substitutes for confirmed failure onsets.

![Figure 7](images/ml-research-figure-07.png)

**Figure 7.** Observations versus independent events in the Mini-HPC data (logarithmic scale). Almost half a million 15-second observations contain only three confirmed, unplanned failures. That is far too few to train or evaluate a supervised failure predictor credibly.

### 12.5 Evaluation and generalisation

Models must be evaluated on time-ordered partitions (Figure 8). Observations from the same incident or workload must not be divided between training and test sets, because that leaks information. Any data inspected while developing a model, including data used to choose a threshold or a persistence rule, no longer provides an independent test. An unbiased estimate requires data collected *after* the model is frozen.

![Figure 8](images/ml-research-figure-08.png)

**Figure 8.** Chronological partitions used in the Mini-HPC study, with registered controlled fault injections and log-confirmed operational faults. Every partition was inspected during development. Independent evaluation therefore requires a fresh, logged experiment campaign.

Anomaly detection should be evaluated against reviewed anomaly labels. Relevant measures are:

- precision, recall and F1;
- precision–recall curves, which are more informative than ROC curves when anomalies are rare;
- event-level detection and detection latency;
- the operational false-alert burden, for example alerts per node per day.

Failure prediction should additionally be assessed *per incident*: whether a warning occurred before the onset, and how much lead time it gave.

## 13. Research Synthesis

The methods are complementary rather than interchangeable [1], [6].

**Anomaly detection.**

- *Isolation Forest* is a lightweight unsupervised method for identifying unusual multivariate observations.
- *Workload-aware and residual-based strategies* extend detection by modelling expected application behaviour.
- *Dense autoencoders* learn multivariate normal patterns by reconstruction.
- *LSTM autoencoders* extend reconstruction to temporal sequences.

**Supervised prediction.**

- *ExtraTrees* and *gradient boosting* learn from labelled tabular features.
- An *LSTM classifier* offers a sequence-based alternative when labelled incidents are numerous and diverse enough.

Model choice should follow these considerations:

- the research objective;
- the characteristics of the data;
- the availability of trustworthy labels;
- the computational cost;
- interpretability;
- the operational cost of false alerts.

No single model is guaranteed to perform best across all HPC workloads and fault types.

## 14. Implications of the Mini-HPC Data for Model Selection

The figures in this document point to five considerations specific to the Mini-HPC study.

1. **Workload sensitivity dominates row-level anomaly detection.** The frozen Isolation Forest flags almost every HPL and HPCC observation (Figure 2). This happens because these workloads were rare in its training period, not because they are faulty. Workload-conditioned or residual-based detection (Section 4) is the most direct response.
2. **Training data must exclude known faults.** The 27 October NFS outage on `compute001` lasted almost twelve hours and contributed 2,846 observations to the training period. Having learned them as normal, the model scores that outage at a median of 0.35, far below its threshold. Training references should exclude log-confirmed operational faults. Where that is not possible, evaluation on those faults must be reported as in-sample.
3. **Some faults are temporal rather than extreme.** A controlled memory leak produced a clear trend but no individually extreme observation (Figure 5). Sequence models (Sections 6–7), or trend features added to static models, are suited to such faults.
4. **Supervised failure prediction is not yet supported by the labels.** Only three confirmed, unplanned failures exist (Figure 7), so ExtraTrees, gradient boosting and LSTM classifiers cannot yet be trained or evaluated credibly for one-hour-ahead prediction. Controlled injections must not be relabelled as failures to fill this gap.
5. **Independent evaluation requires new data.** All current partitions have been inspected (Figure 8). Each candidate model should be frozen and then evaluated once on a fresh, logged experiment campaign that includes both faults and successful demanding workloads.

---

## References

1. Lu, Y., Zhang, W., Yang, L., Dai, Y., Wu, H., Wu, Z., Tian, H., Li, Y., Chen, J., Liu, C., & Dong, Y. (2026). A survey of anomaly detection in HPC systems using machine learning. *CCF Transactions on High Performance Computing*, 8(3), 352–376. https://doi.org/10.1007/s42514-025-00266-7
2. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. In *Proceedings of the 2008 Eighth IEEE International Conference on Data Mining* (pp. 413–422). https://doi.org/10.1109/ICDM.2008.17
3. Malhotra, P., Ramakrishnan, A., Anand, G., Vig, L., Agarwal, P., & Shroff, G. (2016). LSTM-based encoder-decoder for multi-sensor anomaly detection. *arXiv:1607.00148*. https://arxiv.org/abs/1607.00148
4. Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, 63, 3–42. https://doi.org/10.1007/s10994-006-6226-1
5. Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451
6. Pang, G., Shen, C., Cao, L., & van den Hengel, A. (2021). Deep learning for anomaly detection: A review. *ACM Computing Surveys*, 54(2), Article 38. https://doi.org/10.1145/3439950
7. scikit-learn developers. *IsolationForest* — scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html
8. Leys, C., Ley, C., Klein, O., Bernard, P., & Licata, L. (2013). Detecting outliers: Do not use standard deviation around the mean, use absolute deviation around the median. *Journal of Experimental Social Psychology*, 49(4), 764–766. https://doi.org/10.1016/j.jesp.2013.03.013
9. Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the dimensionality of data with neural networks. *Science*, 313(5786), 504–507. https://doi.org/10.1126/science.1127647
10. Borghesi, A., Bartolini, A., Lombardi, M., Milano, M., & Benini, L. (2019). Anomaly detection using autoencoders in high performance computing systems. *Proceedings of the AAAI Conference on Artificial Intelligence*, 33(01), 9428–9433. https://doi.org/10.1609/aaai.v33i01.33019428
11. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
