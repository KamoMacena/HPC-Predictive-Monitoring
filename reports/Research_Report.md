# Predictive HPC Cluster Monitoring Using Machine Learning

**Final Research Report**

Team Sol Plaatje A, Sol Plaatje University, Northern Cape

 ·Mamela Patrick Abbi
 
·Kamogelo Macena 

·Lethabo Mafoko 

·Lehlogonolo Phomane ·

Team Mentor: Mr Gift Nemakonde · Research Project Supervisor: Mr Shadley Wentzel (CSIR/CHPC)

November 2026

---

## Abstract

**Aim.** This study investigates whether machine learning can improve the monitoring of a High-Performance Computing (HPC) cluster. It separates three capabilities:

- *anomaly detection*: recognising unusual node behaviour as it happens;
- *metric forecasting*: predicting near-future telemetry values;
- *failure prediction*: warning, within a defined horizon, that a failure will occur.

**Method.** Telemetry was collected every 15 seconds from a purpose-built, virtualised Slurm cluster (one head node and three 8-vCPU compute nodes) using Prometheus and Node Exporter. Between 18 and 31 October 2026 this produced 49,616,574 raw observations across 27 metric families. A counter-aware DuckDB pipeline produced 60,475 one-minute compute-node observations, labelled against a register of seven recorded events and the Slurm benchmark runs. The models developed were:

- six unsupervised detectors, with Isolation Forest selected;
- per-node threshold calibration (V7);
- an LSTM forecaster and residual detector (V8);
- an ARIMA trend model;
- the V14 detector deployed in the dashboard, which combines per-node rarity checks with explicit rules for resource limits, memory surges, pressure stalls, file-descriptor leaks and time-to-exhaustion forecasts, and is the only learned model allowed to open incidents.

The supplied SCC synthetic dataset (12 nodes, three months, 474 labelled events) was used as a controlled benchmark because it records exact failure times.

**Findings: anomaly detection on the real cluster.** On identical held-out test minutes:

- the per-node Isolation Forest and the LSTM detected all 7 registered events within about two minutes of onset;
- the 17-feature Isolation Forest detected 6;
- the dashboard's static-threshold policy detected none.

The anomaly scores separate abnormal operating classes from idle operation (ROC-AUC 0.83–0.95), but legitimate heavy workloads are also unusual on a mostly idle cluster. Measured against fault-like events only, minute-level precision was therefore low (0.01–0.07) and PR-AUC was 2.5–8 times the chance level.

**Findings: false alarms and alert workload.**

- Most alerts during healthy workloads fell in the first five minutes of a job.
- The LSTM, which learns that a running job is predictable, flagged 6% of workload minutes after the first five, against 51% for Isolation Forest.
- Persistence, episode grouping and a 30-minute cooldown, replayed through the dashboard's own alert engine, reduced 805 minutes of alert evidence to 72 notifications.
- A Slurm-aware notification gate cut alerts inside workloads by about three-quarters.

**Findings: forecasting and early warning.**

- The LSTM forecaster beat a persistence forecast at a 60-minute horizon by up to 44% (network), 33% (CPU) and 27% (load).
- ARIMA forecast the hourly cluster anomaly score with 5.1% mean absolute percentage error.
- On the synthetic dataset, Isolation Forest warned of all 36 gradual failures 1.9–8.3 hours ahead.
- On the real cluster, all October events were abrupt and were detected at onset. Validated 60-minute-ahead failure prediction on real telemetry is therefore **not** claimed.

**Findings: held-out validation of the deployed system (29 November 2026).** With every model fingerprinted and locked, a slow memory leak, a file-descriptor leak and a demanding healthy job were run on three nodes:

- V14 warned **35.6 minutes** before the memory leak's out-of-memory kill, forecasting the time to 95% memory within 2 minutes, and **20.5 minutes** before the descriptor-leak crash. Static rules warned 1.6–4.6 minutes before the memory failure and missed the descriptor leak.
- The dashboard showed the incident 34 minutes before the failure, but e-mail (sent for P1 incidents only) reached the administrator 2 minutes before it.
- The healthy job raised no incident. Over a benchmark week, however, the administrator received about 14 dashboard incidents and 2.4 e-mailed incidents a day, and 73 of 90 incidents occurred during Slurm jobs.
- Isolation Forest V7 and the LSTM warning score flagged most *idle* minutes on live data, so neither is used as an alarm.

**Contribution.** The study delivers a reproducible telemetry-to-alert pipeline and an operational dashboard. Its evidence supports real-time anomaly detection, selected metric forecasting, and, for two injected gradual failures, a real-cluster early warning of 20–36 minutes. It states plainly what remains to be shown for general failure prediction.

**Keywords:** high-performance computing; anomaly detection; Isolation Forest; LSTM; forecasting; failure prediction; alert fatigue; Prometheus.

# 1. Introduction
## 1.1 Background
High-Performance Computing, known as HPC, is the practice of combining computing resources - such as multiple servers, CPUs, RAM and storage - to solve complex problems that would otherwise be hard to solve when using a standard desktop computer. Over the past few years, HPC has evolved significantly. In the past, it would require custom-built machines that only a few institutions could afford, In today’s era, commercially available computers can be connected to ultra-fast networks.(Almeida 2018) HPC is applied in computationally intensive research. Scientists use it for climate modeling to predict the weather, molecular dynamics which help them discover new medicine and aerospace engineering to simulate airflow over airplanes. While continuous monitoring of resources such as CPU, memory, storage and network metrics is important to ensure stability, traditional monitoring systems only warn engineers after the system has crashed. To address this problem, this project built a predictive monitoring platform that uses Prometheus to gather real-time data, machine-learning models (scikit-learn and PyTorch) to identify anomaly patterns before the system fails, and Grafana and a purpose-built dashboard to show what is happening in the system.(Wentzel 2026) The framework was implemented on a four-node OpenStack environment, which provided a realistic test environment for testing whether the models can identify failures in an HPC environment before the failure occurs. (Fruboes et al.2025)(Research Lifestyle Group 2025)

## 1.2 Problem Statement

The main problem that is faced in High-Performance Computing centers is the difficulty of monitoring and maintaining the health of distributed environments. HPC clusters today link hundreds to thousands of computing nodes together so that they can work simultaneously. This makes it harder for system administrators to find and track abnormal behavior across multiple machines at the same time. Traditional monitoring tools are reactive, only warning engineers after a critical slowdown has already occurred. They miss the early signs of system troubles, where minor issues are unnoticed. This leads to sudden failures that ruin weeks of important scientific simulations and research. Therefore, there is an urgent need to find out whether advance machine learning techniques can be applied to massive cluster datasets to find hidden patterns, detect anomalies, and provide a truly predictive monitoring solution that helps identify failures before they happen.

## 1.3 Research Motivation

The motivation for this research stands from the growing importance of reliable HPC infrastructure in driving modern scientific breakthroughs, making system uptime and stability more critical than ever. As these computational environments continue to scale, improving monitoring systems and deepening operational awareness is vital to prevent costly disruptions to complex simulation workloads, which can ruin months of valuable work. Modern clusters generate massive streams of performance telemetry every second. Machine learning has great potential to read through this mountain of information and identify complex patterns that human engineers could never spot on their own. (Operational Data Analytics Institute 2025).This project provides a unique opportunity to build a practical monitoring pipeline by combining industry-standard open-source tools like Prometheus and Grafana with Scikit-Learn machine learning models. (Wentzel 2026) By deploying this framework inside a virtualised, four-node OpenStack environment, the project created a safe testbed in which faults were intentionally injected, resource bottlenecks were simulated, and the behaviour of the systems right before they failed was analysed. Ultimately, there is immense scientific and practical value in testing and comparing different machine learning approaches against one another. This comparison helps the tech and DevOps industries discover which specific algorithms are best suited for predicting failures, while simultaneously bridging the skills gap between artificial intelligence and high-performance infrastructure operations.

## 1.4 Research Objectives

- **Objective 1:** Create our computing nodes inside our OpenStack environment using the resources that has been allocated us.
- **Objective 2:** Set up and configure our systems with the services that we need to ensure that the nodes can talk to each other safely and have the services needed for them to work as a team.
- **Objective 3:** Install and test all the necessary software services and tools to ensure that they are working within the environment and ready for us to use them.
- **Objective 4:** Set up Prometheus so that we an gather the live metrics from the nodes – such as CPU usage, memory levels and network speeds.
- **Objective 5:** Create and run a series of benchmarks, normal workloads and controlled tests intentionally to create the data that we would need to train our system such memory leaks, overload subscription and application running normally on a cluster, to allow us to record what the data looks like right before a failure occurs.
- **Objective 6:** Create a cleaning system to clean, organize and label the gathered data so that it is neat and ready to be used in the machine learning models
- **Objective 7:** Build and train different machine learning models using Scikit-Learn to teach the system how to differentiate between normal workloads and abnormal patterns.
- **Objective 8:** Compare the different machine models against each other and score which models is most accurate based on a certain criterion.
- **Object 9:** Design a dashboard and connect it to the machine learning software to show live health scores of the system and give warning to administrators before a failure occurs.

## 1.5 Research Aim

The aim of this research project was to design, implement and evaluate a predictive monitoring platform that uses machine learning to identify and catch failures before they occur in the system environment and affect the user. To reach this goal, the team implemented a data pipeline using Prometheus to collect live performance metrics from multiple nodes and store them in a central repository. The core focus of the study was to investigate how different machine-learning algorithms behave when analysing the data, training them to distinguish normal system workloads from abnormal behaviour. The framework was deployed on a four-node OpenStack cluster consisting of one head node and three compute nodes. This provided a safe, realistic testbed in which faults such as memory leaks, file-descriptor leaks, resource starvation and network degradation were intentionally injected to test the accuracy and reliability of the trained models. 

The outcomes of this research are a functional, real-time early-warning system that helps HPC administrators see the health of each node and act before a failure, and a detailed analysis of which machine-learning approaches detect and warn of failures most usefully while minimising the number of false alarms, providing evidence for the broader HPC and DevOps community.

## 1.6 Capabilities Studied

The project title refers to *predictive* monitoring, so this report separates three capabilities that are often merged:

| Capability | Question it answers | Evidence required | Status in this study |
| --- | --- | --- | --- |
| Anomaly detection | Is this node behaving unusually *now*? | Scores and alerts compared with labelled events and healthy workloads | Demonstrated on real telemetry |
| Metric forecasting | What will CPU, load or network be in the next minutes or hour? | Forecast error compared with a naive baseline | Demonstrated for selected metrics |
| Failure prediction | Will a defined failure occur within the next *H* minutes? | First warning before a recorded failure, over many failures | Hours ahead on the synthetic dataset; 20–36 minutes ahead for two held-out injected failures on the real cluster (Section 7.9); not yet validated over many real failures |

Keeping these apart avoids claiming more than the evidence supports. A model that flags a stress test as it starts is a good detector, but it has not predicted a failure.

## 1.7 Research Questions

- **RQ1.** What resource-use regimes characterise a small HPC cluster across idle operation, a confirmed stress activity and recorded benchmark executions, and how skewed is the telemetry towards any one of them?
- **RQ2.** How do six unsupervised anomaly-detection algorithms differ in training cost and anomaly-designation behaviour on chronologically later telemetry?
- **RQ3.** What data-quality safeguards and service design decisions are needed to apply a trained model reliably to a live stream of node observations?
- **RQ4.** How do a static-threshold baseline, Isolation Forest and an LSTM residual detector compare on identical test data, in event detection, alerts during healthy workloads and alert burden?
- **RQ5.** How do persistence, episode grouping and cooldown turn model scores into a manageable stream of operator notifications?
- **RQ6.** How far ahead can the system warn, and how does this differ between the synthetic benchmark and the real cluster?
- **RQ7.** With all models locked, does the deployed system warn before a real failure on fresh experiments, how much time does an administrator have to act, and how many alerts does an administrator receive per day?

## 1.8 Scope and Delimitations

The investigation is confined to a three-compute-node virtualised cluster: fourteen days of October telemetry for model development, and the live system from 6 to 29 November 2026 for the held-out evaluation. Findings therefore describe the behaviour of this environment and should not be generalised to production systems of different scale, hardware or workload mix without further evidence. The head node is excluded from modelling because its monitoring and management workload differs from that of compute nodes. Workload annotations (the stress activity and the benchmark runs) are used as context, never as fault labels. Thermal and other hardware-sensor telemetry is outside the model's feature set, because the virtual machines do not expose it. The supplied SCC synthetic dataset is used as a separate controlled benchmark; its results are never pooled with real-cluster results.

## 1.9 Contributions

1. A reproducible pipeline from Prometheus telemetry to labelled one-minute features, with explicit treatment of counter resets, scrape gaps and filesystem context.
2. A comparison of static thresholds, Isolation Forest and an LSTM residual detector on identical data, judged on detection *and* false alarms.
3. A quantified false-alarm analysis for healthy, demanding workloads, including where in a job the alerts occur.
4. A validated alert workflow (persistence, grouping, cooldown and notification) implemented in an authenticated dashboard.
5. A clear separation of anomaly detection, forecasting and failure prediction, with synthetic and real-cluster evidence reported separately.

# 2. Literature Review
## 2.1 Introduction

This literature review provides an analysis of existing research, methodologies and technologies that are related to predictive monitoring in High-performance Computing environments. As computational tasks continue to grow and evolve, maintaining cluster reliability has become more important than ever. This section explores the foundations of HPC systems, the transition from traditional monitoring to machine learning-driven monitoring and how telemetry data can be collected and preprocessed for anomaly detection. Furthermore, we will examine the use of specific machine learning algorithms, evaluate solutions that are currently being used in the market, identify gaps within current research and outline how our project can address these limitations.

## 2.2 High-Performance Computing
High-Performance Computing (HPC) involves the use of combining computational power to execute heavy computational processes that would otherwise be impossible to run on a standard desktop computer. Modern HPC architectures have evolved from being expensive to purchase supercomputers to being distributed cluster environments built from common hardware connected to ultra-fast, low latency networks. (Fruboes et al. 2025)

An HPC cluster operates as a single cohesive system, but its internal architecture is divided into specific roles (Google Cloud Technology Insights 2026):

* **Distributed Computing** – A design where a single massive task is split into smaller sub-tasks and shared across multiple physical or virtual machines working together (Scribd Academic Repository 2024).
* **Compute Nodes** – The worker units of the cluster where the computational simulations, calculations (Wentzel 2026), and heavy data processing happen, typically featuring high core counts and large amounts of RAM.
* **Head Nodes** – The gateway where users log in, compile code, and submit tasks; it hosts the workload manager or job scheduler and acts as a traffic controller to allocate resources based on user requests and node availability.(Almeida 2018)
* **Parallel Processing** – An architectural setup where software programs run instructions simultaneously across thousands of processor cores, using a Message Passing Interface (MPI) to share data and synchronize states between compute nodes in real time. (Fruboes et al. 2025)

This immense processing capability is vital for modern scientific research enabling simulations that would otherwise take years to finish. Important applications would include the following:

* **Climate Modeling** – Simulating global weather patterns, ocean currents, and long-term climate shifts to predict environmental changes.
* **Molecular Dynamics** – Simulating biological molecules at the atomic level, which serves as a foundational step in discovering life-saving medicines and understanding disease behaviors.
* **Aerospace Engineering** – Running computational fluid dynamics (CFD) simulations to analyze airflow over wings and rocket bodies, eliminating the need for constant, expensive physical wind-tunnel testing. (NVIDIA Technical Glossary 2026)

## 2.3 HPC Monitoring and Performance Management

To keep complex HPC clusters operating efficiently, we need to constantly monitor and manage the performance of our environments. Monitoring platforms can collect massive amounts of time-series telemetry data from various layers of the cluster, such as hardware sensors, operating systems, hypervisors and network interfaces. (Data Science Clinic Analytics 2025)

System administrators must track thousands of variables at the same time to maintain operational awareness. Key metrics include:

* **CPU Utilization** – Tracking the processing loads across all cores to ensure that jobs are balanced and processors are not sitting idle or hitting continuous bottlenecks.
* **Memory Allocation** – Monitoring RAM usage to detect memory leaks, where a poorly written program continuously hogs memory until the node runs out of space and crashes. (Wentzel 2026)
* **Network Throughput** – Observing data transfer rates, packet drops, and latency across the cluster's network fabric to ensure communication between parallel processes remains unhindered.
* **Storage Input/Output (I/O)** – Measuring read and write speeds to shared parallel filesystems, ensuring data storage bottlenecks do not stall compute nodes.

Tracking these metrics effectively allows system administrators to ensure stability with the cluster, identify performance bottlenecks, optimize resource allocation, and ensure that intensive research simulation run to competition with unexpected interruptions.

## 2.4 Predictive Maintenance and Failure Management in HPC

Traditional failure management in HPC centers relies of reactive maintains which introduces serious limitations:


| Maintenance Strategy | Working Principle | Operational Limitations |
| :--- | :--- | :--- |
| **Reactive Maintenance** | Issues are only addressed after a component has already failed or crashed. | • Causes severe unscheduled downtime.<br>• Ruins active research workloads, forcing scientists to restart weeks-long simulations.<br>• Leads to high data recovery and hardware replacement costs. |
| **Conventional Preventative Maintenance** | Hardware is serviced or replaced based on a fixed schedule, regardless of the actual condition. | • Highly inefficient as healthy components are serviced prematurely.<br>• Relies on static, single-variable thresholds.<br>• Causes alert fatigue. |
| **Predictive Maintenance (Proposed Approach)** | Real-time multi-variable telemetry patterns are analyzed continuously by software. | • Identifies early indicators of performance degradation and anomalies.<br>• Catches failures before a crash happens.<br>• Allows for scheduled, targeted interventions without disrupting user jobs. |

Conventional monitoring frameworks rely on human-defined thresholds- such as triggering a critical alarm only when temperatures exceed 80 degrees or memory usage hits 95%. This approach is reactive, informing engineers after a failure has already occurred and disrupted workloads. To overcome this problem, the industry is shifting towards predictive maintenance. This allows for real-time data trends to be analyzed to spot early indicators of failure, allowing administrators to intervene before a full-scale failure happens.

## 2.5 Machine Learning for HPC Monitoring

Machine Learning (ML) shifts from reactive threshold monitoring to checking for proactive anomaly detection by tracking patterns across massive datasets. Unsupervised and semi-supervised ML algorithms are mostly suited for HPC environments because they don’t require pre-labeled failure data. Instead, they learn the cluster’s normal operating baseline and flag derivations.

Three prominent algorithmic approaches evaluated in modern research includes:

* **Isolation Forest** – This algorithm isolates anomalies instead of profiling normal data points by randomly selecting a feature and a split value between its maximum and minimum values. Because anomalies require fewer random splits to be isolated, they appear closer to the root of the decision trees, making this approach highly efficient for processing large streams of cluster telemetry.
* **One-Class Support Vector Machines (SVMs)** – A semi-supervised algorithm trained exclusively on data representing normal cluster operations (ResearchGate Publication Network 2025) that maps data into a high-dimensional space to establish a central boundary around normal points. Any live telemetry data falling outside this boundary is instantly flagged as an anomaly, making it excellent at identifying entirely new, unseen system errors. (Springer Nature 2025)
* **Autoencoders** – An unsupervised artificial neural network designed to compress input telemetry data into a lower-dimensional bottleneck layer and reconstruct the original input from this compression. When trained on normal system behavior, it learns to reconstruct normal data with very low error, while any anomalous system state results in a high reconstruction error that flags a potential failure.

## 2.6 Families of Unsupervised Anomaly Detectors

Unsupervised detectors can be grouped by the notion of normality that they encode, and the six algorithms in this study were chosen to span these notions.

| Family | Algorithm | Notion of normality | Anomaly score | Scale sensitivity |
| --- | --- | --- | --- | --- |
| Isolation | Isolation Forest (Liu, Ting and Zhou, 2008) | Anomalies are few and easy to isolate by random partitioning | Shortness of average path length across the ensemble | Low: splits depend on feature order, not magnitude |
| Boundary | One-Class SVM (Schölkopf et al., 2001) | Normal data lie within a kernel-induced boundary around the training set | Signed distance from the learned boundary | High: kernel distances require standardisation |
| Density | Local Outlier Factor (Breunig et al., 2000) | Normal points have local density comparable to their neighbours | Ratio of neighbour density to local density | High: distance-based |
| Reconstruction | PCA (Jolliffe, 2002) | Normal data lie near a low-dimensional linear subspace | Reconstruction error from the retained components | High: variance-driven |
| Reconstruction | Autoencoder (Goodfellow, Bengio and Courville, 2016) | Normal data lie near a learned non-linear manifold | Reconstruction error of the network | High: gradient-based training |
| Probabilistic | Gaussian Mixture Model (McLachlan and Peel, 2000) | Normal data are generated by a mixture of Gaussians | Negative log-likelihood under the fitted mixture | High: covariance estimation |

## 2.7 HPC Telemetry and Data Processing for Machine Learning

Before raw cluster metrics can be fed into machine learning models, they must pass through a structured telemetry and data processing pipeline. In modern DevOps and cloud architectures, tools like Prometheus serve as the backbone for data collection. Prometheus uses lightweight software agents called "exporters" installed on each compute node. These exporters scrape hardware and operating system metrics at high frequencies (e.g., every 5 seconds) and pull them into a centralized, time-series metrics repository.

However, raw telemetry cannot be directly fed into Scikit-Learn machine learning algorithms because it is full of real-world irregularities. A dedicated data preprocessing pipeline must execute the following sequential stages:

1. **Data Cleaning** – Handles missing data points caused by temporary network drops or collection delays by applying interpolation methods to fill the gaps smoothly.
2. **Feature Alignment** – Synchronizes telemetry data arriving at slightly different timestamps as individual metrics, aligning these asynchronous streams into a unified time-series matrix.
3. **Data Normalization and Scaling** – Standardizes cluster metrics that use wildly different numerical scales (e.g., network throughput in millions of bytes vs. CPU utilization as a percentage) using Min-Max Scaling or Standardization to bring all metrics into a uniform range (such as 0 to 1) for optimal model performance.
4. **Feature Selection** – Drops redundant or uninformative metrics, such as static system configurations, to reduce data dimensionality and ensure machine learning models process the streams with minimal computational overhead.

## 2.8 Existing Research and Predictive HPC Monitoring Solutions

Considerable research has been conducted on predictive maintenance for large-scale enterprise infrastructures and traditional bare-metal supercomputers. Academic studies frequently explore how deep learning models can forecast disk drive failures or identify software deadlocks in specific physical clusters. In commercial settings, proprietary AIOps (Artificial Intelligence for IT Operations) platforms provide automated monitoring solutions.
However, these existing solutions often rely on closed-source, proprietary codebases that are highly expensive to license. Furthermore, these frameworks require massive training data footprints spanning several months or years of historical supercomputer logs. They are also designed exclusively for massive, bare-metal hardware infrastructures, making them incredibly rigid and difficult to customize, scale down, or apply to modern virtualized or containerized infrastructure environments.

## 2.9 Research Gap

Despite advancements in predictive analytics, a clear gap exists in the literature regarding accessible, open-source predictive monitoring frameworks tailored specifically for virtualized, cloud-based HPC environments. Most existing research focuses on large, physical supercomputers, ignoring the unique complexities—such as hypervisor resource contention, virtual network latency, and noisy-neighbor effects—found in virtualized infrastructures like OpenStack.

Furthermore, many proposed frameworks rely on heavy deep learning architectures that require massive computational overhead and dedicated GPUs just to run the monitoring system itself. There is a lack of documented research evaluating how lightweight, standard machine learning libraries (like Scikit-Learn) can be combined with popular, accessible open-source devops tools (like Prometheus and Grafana) to create an accessible, low-overhead early warning system. This leaves smaller research labs and institutions without a practical blueprint for protecting their virtualized clusters.

## 2.10 Anomaly Detection, Forecasting and Failure Prediction in HPC

Research on HPC dependability distinguishes detecting abnormal behaviour from predicting failures:

- **Autoencoder detectors.** Borghesi et al. (2019) trained autoencoders on normal node behaviour of a production supercomputer and flagged reconstruction errors.
- **Recurrent and variational autoencoders.** Molan et al. (2023) extended this with recurrent autoencoders, and Aksar et al. (2023) deployed a variational-autoencoder detector (Prodigy) on production systems.
- **Two-part analysis.** Mohammed et al. (2019) combined ARIMA modelling of failure frequency with a comparison of machine-learning classifiers on a virtualised HPC system.

This study adopts the same distinction. Anomaly detectors are judged against labelled events and healthy workloads; forecasters against a persistence baseline; and failure-prediction claims only against recorded failures with known onset times.

A recurring finding in this literature is that operational usefulness depends as much on the false-alarm rate as on detection. Tuncer et al. (2017) note that detectors flagging normal workload variation are quickly ignored by administrators. This is why alert burden is a primary outcome in this study.

## 2.11 Literature Review Summary

In summary, while High-Performance Computing drives critical modern research, traditional reactive monitoring methods fall short of protecting these complex systems from disruptive and costly failures. Machine learning offers a powerful solution by detecting subtle, multi-variable anomaly signatures within telemetry streams before crashes occur. While previous research has successfully applied these algorithms to massive physical supercomputers, there is a clear lack of open-source, low-overhead frameworks designed for virtualized cloud environments. This research project directly addresses this gap by implementing an accessible predictive pipeline using Prometheus, Scikit-Learn, and Grafana within a four-node OpenStack environment, proving that proactive system safety can be achieved effectively, lightweight, and affordably.

# 3. System Architecture

## 3.1 System Hardware and Software Configuration

The hardware and software characteristics of the HPC cluster were established through system-level profiling of the head node and three compute nodes. The collection covered operating system configuration, processor architecture, allocated memory, network interfaces, storage resources and installed HPC software. This information provides a technical description of the environment in which telemetry was collected and machine-learning experiments were conducted.

**Table 3.1: HPC cluster overview.**

| Node | Role | Private IP address | Allocated logical CPUs | Reported memory | Local system disk |
| --- | --- | --- | --- | --- | --- |
| headnode | Head node | 10.100.0.240 | 4 | 7.8 GiB | 100 GB |
| compute001 | Compute node | 10.100.0.198 | 8 | 15 GiB | 150 GB |
| compute002 | Compute node | 10.100.0.167 | 8 | 15 GiB | 150 GB |
| compute003 | Compute node | 10.100.0.66 | 8 | 15 GiB | 150 GB |

**Table 3.2: Operating system and kernel information.**

| Field | headnode | compute001 | compute002 | compute003 |
| --- | --- | --- | --- | --- |
| Operating system | Ubuntu 22.04.5 LTS | Ubuntu 22.04.5 LTS | Ubuntu 22.04.5 LTS | Ubuntu 22.04.5 LTS |
| Kernel version | 5.15.0-1095-kvm | 5.15.0-1095-kvm | 5.15.0-1095-kvm | 5.15.0-1095-kvm |
| Architecture | x86_64 | x86_64 | x86_64 | x86_64 |
| Virtualisation | KVM | KVM | KVM | KVM |

**Table 3.3: CPU architecture and specifications.**

| Field | Head node | Compute nodes |
| --- | --- | --- |
| CPU vendor | AMD | AMD |
| Reported CPU model | AMD EPYC-Rome Processor | AMD EPYC-Rome Processor |
| Architecture | x86_64 | x86_64 |
| Allocated logical CPUs | 4 | 8 per node |
| Threads per core | 1 | 1 |
| Cores per socket reported by guest | 1 | 1 |
| Sockets reported by guest | 4 | 8 per node |
| NUMA nodes | 1 | 1 |
| L1 data cache | 128 KiB (4 instances) | 256 KiB (8 instances) |
| L1 instruction cache | 128 KiB (4 instances) | 256 KiB (8 instances) |
| L2 cache | 2 MiB (4 instances) | 4 MiB (8 instances) |
| L3 cache | 64 MiB (4 instances) | 128 MiB (8 instances) |

The reported processor topology and cache information are obtained from lscpu inside the virtual machines. They should not be interpreted as a description of the physical host processor topology. CPU frequency information was not exposed by the virtualised environment.

**Table 3.4: Memory configuration.**

| Field | Head node | Each compute node |
| --- | --- | --- |
| Guest-reported total memory | 7.8 GiB | 15 GiB |
| Memory device size reported by SMBIOS | 8 GB | 16 GB |
| Number of memory devices reported | 1 | 1 |
| Swap memory | 0 GiB | 0 GiB |
| Memory speed | Not available | Not available |
| Memory manufacturer reported by SMBIOS | Red Hat | Red Hat |

The memory capacity is consistent across the three compute nodes. The SMBIOS information is presented by the virtual machines, and memory speed and physical module specifications are not available from these reports.

**Table 3.5: Network interfaces and connectivity.**

| Node | Primary Interface | IP Address | State | Network Device |
| --- | --- | --- | --- | --- |
| headnode | enp3s0 | 10.100.0.240 | UP | Red Hat Virtio |
| compute001 | enp3s0 | 10.100.0.198 | UP | Red Hat Virtio |
| compute002 | enp3s0 | 10.100.0.167 | UP | Red Hat Virtio |
| compute003 | enp3s0 | 10.100.0.66 | UP | Red Hat Virtio |

All four nodes communicate through the private 10.100.0.0/24 network. The compute nodes also access shared directories hosted by the head node. The virtual network interfaces were detected successfully; however, the physical network adapter specifications and negotiated link speeds were not exposed by the guest operating systems.

**Table 3.6: Storage configuration.**

| Node | Local disk | Root filesystem | Additional storage |
| --- | --- | --- | --- |
| headnode | 100 GB (vda) | ext4, / | 200 GB disk (vdb) detected but not mounted |
| compute001 | 150 GB (vda) | ext4, / | NFS shared directories |
| compute002 | 150 GB (vda) | ext4, / | NFS shared directories |
| compute003 | 150 GB (vda) | ext4, / | NFS shared directories |

The compute nodes access shared storage provided by the head node through Network File System (NFS) version 4.2. The reported shared mounts are:

**Table 3.7: Shared NFS mounts.**

| NFS export | Mount point | Filesystem |
| --- | --- | --- |
| headnode:/home/ubuntu | /home/ubuntu | NFS 4.2 |
| headnode:/shared | /mnt/shared | NFS 4.2 |

At the time of profiling, the shared filesystem reported approximately 97 GB total capacity, 52 GB used and 46 GB available. These are shared filesystem figures, not additional local storage capacities for each compute node.

**Table 3.8: HPC software environment.**

| Software component | Head node | Compute001 | Compute002 | Compute003 |
| --- | --- | --- | --- | --- |
| Slurm | 21.08.5 | 21.08.5 | 21.08.5 | 21.08.5 |
| OpenMPI | 4.1.4 | 4.1.2 | 4.1.2 | 4.1.2 |
| GCC | 11.4.0 | 11.4.0 | 11.4.0 | 11.4.0 |
| Python | 3.10.12 | 3.10.12 | 3.10.12 | 3.10.12 |
| CMake | 3.22.1 | 3.22.1 | 3.22.1 | 3.22.1 |
| Docker | 29.9.1 | 29.9.1 | 29.9.1 | 29.9.1 |
| OpenBLAS | 0.3.20 | Version not established | Version not established | Version not established |

An important configuration difference is that the head node uses OpenMPI 4.1.4 installed under /home/ubuntu/opt/openmpi, whereas the compute nodes report OpenMPI 4.1.2 installed under /usr/bin. This difference should be considered when describing the MPI execution environment

## 3.2 Cluster Architecture and Computational Infrastructure

The experiments reported in this study are conducted on a purpose-built, small-scale High-Performance Computing cluster comprising one head node and three compute nodes interconnected through a dedicated local-area network. The head node serves as the central management, scheduling and monitoring platform, while the three compute nodes provide the computational resources upon which user workloads, benchmark applications and controlled experimental scenarios are executed. All four nodes operate Ubuntu Linux as their base operating system.

Workload management and resource allocation are governed by the Slurm Workload Manager (Yoo, Jette and Grondona, 2003), which provides job scheduling, queue management and resource accounting across the compute partition. Slurm's role in the experimental environment is significant beyond simple job dispatch: it generates accounting records and node-state transitions that contribute to the operational telemetry available for analysis. The use of a recognised production-grade scheduler ensures that the workload patterns, resource contention dynamics and scheduling artefacts observed in the experimental environment are representative of those encountered in larger production HPC installations.

This small-scale cluster architecture is consistent with the experimental environments employed in comparable anomaly detection studies in the HPC literature. Tuncer et al. (2017) demonstrated that anomaly detection techniques developed on modest test clusters can reveal operationally meaningful patterns, while Ates et al. (2019) validated their HPC Performance Anomaly Suite (HPAS) framework on clusters of similar scale. The cluster used in the present study provides a sufficiently complex environment to observe multi-dimensional resource interactions—CPU saturation affecting memory pressure, I/O contention propagating to network subsystems, and contention between jobs sharing nodes—while remaining tractable for systematic experimental control.

## 3.3 Overall System Architecture

The implemented system combines the HPC compute environment, monitoring infrastructure, telemetry-processing pipeline, machine-learning components and an inference service. The monitoring layer exposes node-level measurements through Node Exporter and collects them centrally through Prometheus. Historical telemetry is extracted and processed into resource-oriented feature datasets. The machine-learning pipeline prepares the final feature matrix, trains and compares candidate anomaly-detection algorithms, and exports the selected Isolation Forest model and detection threshold. A FastAPI inference service loads these artefacts, maintains per-node observation history and returns anomaly assessments when the required temporal context is available.

The architecture is presented in terms of its implemented components and data-processing responsibilities. The service is deployed on the head node and binds to the loopback interface; therefore, direct observation submission from compute nodes or external systems is not established by the current deployment description.

## 3.4 Monitoring Infrastructure

The collection of system-level telemetry is facilitated through the integration of two complementary open-source monitoring components: Prometheus (Prometheus Authors, 2023) and Node Exporter (Prometheus Authors, 2023).

Node Exporter is deployed on each of the four cluster nodes. It operates as a lightweight daemon process that reads hardware and operating-system-level metrics from the Linux kernel's virtual filesystems (/proc, /sys) and exposes them through an HTTP endpoint on port 9100. The metrics exposed include CPU scheduling statistics, memory allocation and availability counters, block-device I/O operations, network interface traffic and error counters, filesystem capacity and utilisation, thermal sensor readings where available, and process scheduling statistics. Node Exporter does not store data; it functions solely as a real-time metrics exporter, presenting the instantaneous state of the host system upon each request.

Prometheus operates on the head node as the central time-series collection and storage engine. It employs a pull-based monitoring architecture, periodically issuing HTTP requests to each Node Exporter endpoint to retrieve the current metric values. The retrieved measurements are stored as time-series data in Prometheus's local time-series database (TSDB), indexed by metric name, label set and observation timestamp. This pull-based model is a deliberate architectural choice within the Prometheus ecosystem: it decouples the instrumentation of monitored targets from the collection schedule, permits centralised control of scrape frequency, and ensures that the monitoring system remains operational even when individual targets become temporarily unreachable (Prometheus Authors, 2023).

Grafana (Grafana Labs, 2023) is integrated into the monitoring environment to provide interactive visualisation of the collected telemetry. Grafana connects to Prometheus as a data source and supports the construction of time-series panels, heatmaps and threshold-based alert rules using Prometheus Query Language (PromQL) expressions. Within the present study, Grafana serves both as an operational monitoring dashboard during data collection and as a visual diagnostic tool during the model development and evaluation phases.

The operational Prometheus scrape configuration used by the monitoring infrastructure is shown below.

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

Source: Operational Prometheus configuration deployed on the HPC head node (/opt/monitoring_stack/prometheus.yml).

## 3.5 Data Collection

The empirical foundation of this study rests upon monitoring telemetry collected directly from the operational HPC cluster through the Prometheus and Node Exporter infrastructure described in Section 3.4. Unlike studies that rely upon externally provided or publicly available benchmark datasets—such as the Marconi-100 dataset (Borghesi et al., 2023) or the Blue Gene/L system logs (Oliner and Stearley, 2007)—the present investigation uses data generated by and collected from the same cluster environment on which the anomaly detection models are ultimately deployed. This design choice ensures that the statistical properties of the training data, including its distributional characteristics, temporal autocorrelation structure and inter-metric dependencies, are fully representative of the operational conditions under which the deployed model must perform.

### 3.5.1 Monitoring Configuration and Scrape Architecture

Prometheus was configured with a global scrape interval of 15 seconds and monitored the head node together with the three compute nodes. The monitoring architecture and deployed target configuration are described in Section 3.4.

The 15-second scrape interval was selected to balance temporal granularity against storage overhead. It provides sufficient resolution to capture transient resource-utilisation events while remaining within the storage and query-performance constraints of the single-node Prometheus deployment. This interval is consistent with monitoring configurations reported in comparable HPC telemetry studies (Borghesi et al., 2019; Netti et al., 2021).

### 3.5.2 Data Extraction Procedure

Historical monitoring measurements were retrieved from the Prometheus time-series database using a purpose-built Python extraction script that communicates with the Prometheus HTTP API. The script queries the /api/v1/query_range endpoint, which supports the retrieval of time-series data over specified temporal intervals at a configurable query resolution.

The extraction process was designed to retrieve 27 distinct metric families encompassing the full breadth of system-level telemetry exposed by Node Exporter. For each retrieved observation, the extraction script preserves five fields: the observation timestamp, the node identifier (derived from the Prometheus instance label), the metric name, any associated Prometheus labels (such as device identifiers, CPU modes or filesystem mount points), and the measured value. The extracted records are written into a long-format CSV dataset, a structure that preserves the original Prometheus metric semantics and permits the reconstruction of individual time-series during subsequent preprocessing.

A methodological detail warrants explicit documentation. The extraction script specifies a five-second query step in its API requests. However, because the underlying Prometheus scrape interval is 15 seconds, the Prometheus TSDB does not contain independent observations at five-second resolution. The query engine returns the most recently ingested value for each five-second evaluation point, resulting in the same underlying observation appearing at multiple query timestamps. This duplication is resolved during the preprocessing stage (Section 4.3.2) by deduplicating observations based on their original scrape timestamps. The five-second query step was employed to minimise the risk of missing observations near scrape boundaries, not to synthesise higher-resolution data. To manage the computational and memory demands of querying large time ranges, the extraction process partitions the overall collection period into smaller temporal windows and retrieves each window independently. The resulting partial datasets are subsequently concatenated into a single consolidated dataset covering the full collection period.

### 3.5.3 Dataset Characteristics and Coverage

The 27 collected metric families span the following operational domains:

**Table 3.9: Collected telemetry domains and representative metrics.**

| Domain | Representative Metrics |
| --- | --- |
| CPU activity | Per-mode CPU time (user, system, idle, iowait, irq, softirq, steal), system load averages (1-, 5-, 15-minute) |
| Memory | Total, available and free memory; buffer and cache allocations; swap utilisation |
| Disk I/O | Read and write operations completed; bytes read and written; I/O time; weighted I/O time; outstanding operations |
| Network | Bytes received and transmitted per interface; packets received and transmitted; receive and transmit errors; dropped packets |
| TCP | Active and passive connection openings; established connections; retransmitted segments |
| Filesystem | Total, available and free bytes per mount point; filesystem device and mount metadata |
| System availability | Node boot time; Node Exporter scrape duration and success indicators |

This breadth of telemetry coverage is intentional. Anomaly detection in HPC environments must contend with the multi-dimensional nature of system behaviour: a failing storage controller may manifest simultaneously as elevated disk I/O latency, increased CPU iowait time and degraded application throughput (Schroeder and Gibson, 2006). Restricting the collected telemetry to a single subsystem would risk excluding the correlated signals upon which effective anomaly detection depends. The raw dataset is stored in a five-field long-format structure (timestamp, node, metric, labels, value). This format is intentionally denormalised: each row represents a single scalar measurement at a single point in time on a single node for a single metric series. While this structure results in a large number of rows, it preserves the complete Prometheus label metadata, permits flexible reconstruction of arbitrary metric combinations during preprocessing, and avoids the schema rigidity of a wide-format representation in which each metric would occupy a separate column.

# 4. Research Methodology

## 4.1 Research Design

This study adopts a design-and-development research methodology (Oates, 2006; Peffers et al., 2007) to construct, deploy and evaluate a machine-learning-based anomaly detection platform for High-Performance Computing (HPC) environments. The design-science paradigm is particularly appropriate for this investigation because the research objective is not merely to observe or describe a phenomenon but to create a purposeful artefact—a predictive monitoring system—and to evaluate its utility against clearly defined operational criteria (Hevner et al., 2004). The artefact encompasses the full operational pipeline: the collection of system-level monitoring telemetry from production compute nodes, the transformation of raw measurements into discriminative machine-learning features, the training and comparative evaluation of candidate anomaly-detection algorithms, and the deployment of the selected model as a service accessible to the cluster's monitoring infrastructure.

A comparative experimental approach is embedded within the broader design-science framework. Six candidate anomaly-detection algorithms, each representing a distinct mathematical formulation of the outlier-identification problem, are trained on the same prepared telemetry dataset and assessed under a consistent experimental protocol. The comparison examines how each algorithm responds to the statistical structure of HPC monitoring data and how frequently each produces anomaly designations in validation and testing periods that were withheld from training. This controlled comparison permits an empirical assessment of algorithmic suitability that extends beyond theoretical analysis alone.

The study further considers the practical implications of deploying machine-learning-based anomaly detection within a production-adjacent HPC environment. Particular attention is directed toward the reliability of anomaly identification, the prevalence of false-positive alerts, and the capacity of the system to deliver actionable warnings without generating excessive or misleading notifications—concerns that have been identified in the HPC operations literature as significant barriers to the adoption of automated monitoring (Tuncer et al., 2017; Borghesi et al., 2019). The investigation therefore addresses both the technical performance of candidate algorithms and the operational viability of the resulting detection system.

The overall research process is structured as a sequential progression through five interconnected phases: (i) monitoring infrastructure deployment and data collection, (ii) data preprocessing and quality management, (iii) feature engineering and dataset construction, (iv) model development, training and comparative evaluation, and (v) deployment of the selected model as an inference service integrated with the cluster's monitoring stack. This phased approach provides a systematic and reproducible basis for developing, evaluating and deploying an anomaly detection solution grounded in measurements obtained from the operational HPC environment.

## 4.2 Dataset Provenance

Every result in this report comes from one of the datasets below. They are never pooled.

| Dataset | Origin | Period and size | Labels | Used for |
| --- | --- | --- | --- | --- |
| Raw cluster telemetry | Prometheus on the head node; Node Exporter on all four nodes; extracted via the HTTP API | 18–31 Oct 2026; 49,616,574 rows; 27 metric families; 15 s | None | All feature engineering |
| V6 feature tables | DuckDB pipeline (`HPC_Feature_Engineering_DuckDB_v6.ipynb`) | 80,640 one-minute rows (four nodes); 60,475 compute-node model rows | — | All real-cluster models |
| Event register | `events.csv`: operator records and telemetry checks | 7 events: 3 stress-test spikes (21 Oct), 1 journald watchdog failure (26 Oct), 3 exporter failures (31 Oct) | Event class, start, recovery, verification status | Event-level evaluation |
| Workload labels | Slurm benchmark markers (ASCOT5, DFTB+, HPCC, HemeLB, MPI diagnostics) and an activity-burst heuristic | 205 benchmark minutes; 968 burst minutes | `labels_1min_v6.parquet` | Healthy-workload analysis |
| SCC synthetic dataset | Supplied by the SCC/CSIR programme | 12 nodes, Jul–Sep, 5-min readings; 317,952 rows; 474 events | Exact start, failure and recovery times | Controlled benchmark of detection and early warning |
| November fault-injection register | Fault-injection report, Slurm records and experiment logs | 2–11 Nov 2026 (15 experiments) and 29 Nov 2026 (3 held-out experiments) | Nodes, start, end, failure time, impact, recovery | Held-out evaluation (Section 7.9) |
| Live system exports | Prometheus (1-minute queries), V14 and V7 live score databases, dashboard incident and e-mail logs | 6 Nov–29 Nov 2026 (V14 scores from 22 Nov, incidents from 23 Nov) | Experiment and kernel logs; Slurm accounting | Held-out evaluation and live alert burden (Section 7.9) |

## 4.3 Data Processing Methodology

The transformation of raw monitoring telemetry into structured machine-learning input is a multi-stage process that constitutes a substantial portion of the analytical effort in this study. Raw Prometheus measurements—cumulative counters, instantaneous gauges and metadata labels—cannot be consumed directly by machine-learning algorithms. They must be cleaned, validated, derived into meaningful resource-activity indicators, aggregated to appropriate temporal resolutions and engineered into features that capture the operational dynamics of the monitored nodes. The preprocessing pipeline described in this section was designed to preserve data integrity, handle the specific characteristics of Prometheus counter metrics, and produce features that are both statistically meaningful and operationally interpretable.

### 4.3.1 Data Organisation and Metric Reconstruction

The extracted telemetry was retained initially in a long-format representation in which each row represented a single metric observation associated with a node, timestamp and Prometheus label set. The data-processing methodology reconstructed individual metric series using the node identifier, metric name and complete label set, then ordered the observations chronologically. This organisation provided the basis for validating successive measurements, deriving rates from cumulative counters and combining measurements from different resource subsystems.

Two related analytical workflows were used in the project. The DuckDB-based V6 feature-engineering workflow provided the one-minute candidate dataset used by the final comparative model-training pipeline. A separate Pandas-based workflow in Google Colab produced the strict 17-feature dataset used for exploratory clustering. These datasets and their different purposes are distinguished in the relevant implementation and results sections; their row counts and partitions are not interchangeable.

### 4.3.2 Data Cleaning and Quality Management

Data cleaning was performed to minimise the influence of measurement artefacts and inconsistencies before telemetry was transformed into machine-learning features. Although the initial raw extraction contained no missing values in its five structural fields, the monitoring data still required further validation. In particular, Prometheus metrics include cumulative counters whose values must be processed carefully, while temporary interruptions in metric collection can produce irregular observation intervals.

The cleaning process addressed five principal areas: duplicate observations, counter resets, temporal gaps, invalid measurements and filesystem context.

Duplicate observation handling

The extraction process used a five-second query step when retrieving historical measurements from Prometheus, while the underlying monitoring infrastructure collected data at 15-second intervals. Consequently, the extraction resolution did not represent an independent five-second sampling frequency. The same underlying scrape observation could be returned at multiple query evaluation points.

To prevent these repeated values from being treated as independent measurements, observations were checked using their original timestamps, node identifiers and metric-series identifiers. The metric-series identifiers included the relevant Prometheus labels, allowing measurements from different CPUs, interfaces, devices or filesystem mount points to remain distinct. Repeated representations of the same underlying observation were removed before subsequent time-series processing.

Counter-reset detection and rate derivation

Several Node Exporter metrics are cumulative counters that increase over time. Examples include CPU time, network bytes transmitted and received, and disk bytes read and written. These counters do not directly represent resource activity over a particular interval. Their changes between successive observations must be calculated to derive rates such as CPU utilisation and network or disk throughput.

For a cumulative counter (C), the change between successive valid observations is calculated as:
\[
\Delta C_t = C_t-C_{t-1}
\]

The corresponding rate is:
\[
R_t=\frac{\Delta C_t}{\Delta t}
\]

where (\Delta t) represents the elapsed time between the two observations.

A complication arises when a counter resets, for example following a node restart or exporter-related interruption. In such cases, the current counter value may be lower than the preceding value. Calculating a rate directly across this boundary would produce a negative result that does not represent valid resource activity.

The processing pipeline therefore checked successive counter differences for negative values. Where a counter reset was identified, the affected rate was treated as unavailable rather than being interpreted as negative activity or replaced with zero. This conservative approach prevented reset-related artefacts from distorting the derived resource measurements.

Temporal gaps and observation intervals

The expected monitoring interval was 15 seconds, based on the configured Prometheus scrape interval. However, interruptions in collection can result in successive observations being separated by longer intervals. Such gaps may arise from temporary network interruptions, monitoring-service disruptions or periods when a monitored node is unavailable.

The processing pipeline evaluated elapsed time between successive observations within each metric series. Where an interval exceeded the 20-second maximum accepted interval, the corresponding rate calculation was suppressed. This prevented the processing stage from treating activity accumulated over an extended, incompletely monitored interval as though it had occurred within a normal 15-second observation period. Importantly, a missing observation interval was not treated as evidence of zero resource utilisation. Suppressing the derived rate preserved the distinction between an absence of measured activity and an absence of valid measurement data.

Invalid measurement handling

Measurements were also assessed for conditions that could make them unsuitable for feature construction. These included zero or negative elapsed time intervals, negative counter differences associated with resets and unavailable measurements resulting from incomplete or invalid source observations. Where a derived measurement could not be validated, it was retained as unavailable during the relevant processing stage rather than being silently replaced with zero or an interpolated value. This distinction was important because zero is a legitimate resource measurement in an HPC environment. For example, a compute node may genuinely record negligible network transmission or disk activity during an idle period. Replacing unavailable measurements with zero would therefore introduce values that could be mistaken for genuine low-activity conditions. Quality indicators were retained in the derived datasets to distinguish observations that passed the applicable validation checks from those that required exclusion or further consideration.

Filesystem context differentiation

Filesystem measurements required additional treatment because the cluster used both local storage and shared Network File System (NFS) mounts. These storage resources serve different operational purposes and exhibit different utilisation characteristics.

Local root-filesystem measurements were distinguished from measurements associated with shared NFS mounts. This distinction was necessary because local filesystem exhaustion represents a condition affecting an individual compute node, whereas shared-filesystem utilisation reflects storage resources accessed by multiple nodes. The distinction was maintained during feature preparation so that local filesystem measurements could be interpreted as part of an individual compute node's operational state. Shared-storage measurements remained available as monitoring context rather than being treated as interchangeable with local filesystem utilisation.

Outcome of the cleaning process

The cleaning procedures established a consistent basis for deriving resource measurements from the raw Prometheus telemetry. Duplicate representations were removed, counter resets and extended observation intervals were prevented from producing misleading rates, invalid measurements were retained as unavailable, and local and shared filesystem observations were distinguished. These procedures were important for preserving the integrity of the subsequent feature-engineering process. In particular, they reduced the risk that monitoring artefacts would be interpreted by the machine-learning models as genuine resource behaviour. The resulting cleaned telemetry was then used to construct the 15-second feature dataset and the aggregated one-minute representation described in the following section.

In the V6 DuckDB implementation, the maximum accepted interval was configured as 20 seconds (`LONG_GAP_SECONDS = 20.0`). CPU interval alignment was additionally checked against a tolerance of 0.25 seconds. Counter-derived CPU, network and disk rates were set to unavailable when the relevant interval was incomplete, misaligned, reset, invalid or longer than the configured gap threshold.

### 4.3.3 Temporal Aggregation

Following data cleaning, the validated telemetry is organised into two temporal resolutions to support different analytical requirements.

The 15-second dataset retains the original scrape-level temporal granularity. At this resolution, each observation represents a single Prometheus scrape, preserving the finest available temporal detail of resource-activity dynamics. This resolution is valuable for investigating short-duration transient events—such as brief CPU saturation episodes during job startup or momentary memory pressure spikes—that may be attenuated or obscured by coarser aggregation.

The one-minute dataset aggregates the 15-second observations into 60-second windows. For each metric, each node and each one-minute interval, the aggregation process computes five summary statistics: the arithmetic mean, minimum, maximum, standard deviation and 95th percentile of the constituent observations. Sample counts and data-quality indicators (such as the number of valid observations within each window) are also retained to provide contextual information about the completeness of each aggregated record.

The one-minute resolution was selected as the primary input for model development for several reasons. First, it reduces the dataset volume by a factor of approximately four, which accelerates model training and hyperparameter exploration without sacrificing the temporal patterns relevant to anomaly detection at the operational timescales of interest (minutes to hours rather than seconds). Second, the within-window statistical summaries—particularly the standard deviation and 95th percentile—capture intra-minute variability that would be lost in a simple downsampling approach. Third, one-minute aggregation is consistent with the temporal resolutions commonly employed in HPC monitoring and anomaly detection studies (Tuncer et al., 2017; Borghesi et al., 2019), facilitating methodological comparability.

## 4.4 Data Integrity, Temporal Coverage and Sampling Audit

Sections 4 through 11 of the notebook verify structural completeness, deduplication keys, and temporal continuity across the cluster.

* **Missingness & Duplication:** Across all 49.62 million rows, there are **0 missing cells (0.000%)**, **0 exact duplicate rows**, and **0 duplicate time-series observations** when evaluated on the composite primary key `(node_id, metric, labels, timestamp)`.
* **Monitoring Horizon:** Converting `timestamp` from Unix epoch seconds establishes an exact UTC observation window from **`2026-10-18 00:00:04.336 UTC`** to **`2026-10-31 23:59:58.588 UTC`**, spanning **335.996 hours (14.00 days)**.
* **Scrape Interval Verification:** Dividing total elapsed seconds (`1,209,585s`) by `(distinct_scrape_timestamps - 1)` confirms a steady **15.0-second scrape interval** on every node.


| Node ID | Total Metric Rows | Distinct Scrape Timestamps | First Seen (UTC) | Last Seen (UTC) | Duration (Hours) | Approx. Interval |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`compute001`** | 13,061,640 | 80,639 | `2026-10-18 00:00:04.336` | `2026-10-31 23:59:49.336` | 335.9958 | 15.0 s |
| **`compute002`** | 12,789,782 | 80,639 | `2026-10-18 00:00:13.588` | `2026-10-31 23:59:58.588` | 335.9958 | 15.0 s |
| **`compute003`** | 12,789,104 | 80,639 | `2026-10-18 00:00:08.353` | `2026-10-31 23:59:53.354` | 335.9958 | 15.0 s |
| **`headnode`** | 10,976,048 | 80,640 | `2026-10-18 00:00:12.438` | `2026-10-31 23:59:57.437` | 335.9958 | 15.0 s |

** **Architectural Differences Across Nodes:** `headnode` contributes ~1.8–2.1 million fewer rows than the compute nodes despite having one additional scrape timestamp (`80,640` vs. `80,639`). This reflects hardware/configuration differences (4 logical CPUs on `headnode` versus 8 logical CPUs on each compute node, plus different mounted filesystems), which reduces the cardinality of `node_cpu_seconds_total` series on `headnode`.

---

## 4.5 Metric Inventory, Statistical Distributions, and Time-Series Behaviour

Because the `value` column mixes heterogeneous physical units (cumulative CPU seconds, bytes, load ratios, process counts, and binary health flags), the notebook explicitly avoids global aggregation or raw correlation across mixed metrics. Instead, Section 18 inventories all **27 metric families** across **638 unique label series** and classifies them heuristically by naming convention into **10 cumulative counters** (`_total`) and **17 gauges/other indicators**.

### 4.5.1 Summary of the 27 Collected Metric Families

| Subsystem | Metric Name | Heuristic Type | Rows | Label Series | Key Statistical Observations (`min` / `median` / `max`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CPU & Load** | `node_cpu_seconds_total` | Counter | 18,062,592 | 224 | `0.0` / `33.26` / `1,300,857.0` s (8 modes × cores across 4 nodes) |
| | `node_load1` / `load5` / `load15` | Gauge | 322,544 each | 4 each | `0.0` / `0.0` / `13.30` (`load1`), `7.34` (`load5`), `5.22` (`load15`) |
| **Memory** | `node_memory_MemTotal_bytes` | Gauge | 322,544 | 4 | `8.35 GB` (`headnode`) vs. `16.79 GB` (compute nodes) |
| | `node_memory_MemAvailable_bytes` | Gauge | 322,544 | 4 | `40.72 MB` min / `16.34 GB` median / `16.36 GB` max |
| | `node_memory_MemFree_bytes` | Gauge | 322,544 | 4 | `47.13 MB` min / `13.20 GB` median / `14.36 GB` max |
| | `node_memory_SwapTotal_bytes` / `SwapFree` | Gauge | 322,544 each | 4 each | Constant `0.0` across all nodes (swap disabled) |
| **Disk I/O** | `node_disk_read_bytes_total` | Counter | 394,912 | 5 | `1.07 MB` / `765.87 MB` / `163.07 GB` |
| | `node_disk_written_bytes_total` | Counter | 394,912 | 5 | `0.0` / `42.56 GB` / `67.60 GB` |
| | `node_disk_io_time_seconds_total` | Counter | 394,912 | 5 | `0.02` / `459.90` / `5,592.58` s |
| | `node_disk_io_now` | Gauge | 394,912 | 5 | `0.0` / `0.0` / `426.0` concurrent I/O operations |
| **Network & TCP** | `node_network_receive_bytes_total` | Counter | 1,041,580 | 13 | `0.0` / `490.10 MB` / `364.84 GB` |
| | `node_network_transmit_bytes_total` | Counter | 1,041,580 | 13 | `306.0 B` / `140.98 MB` / `364.84 GB` |
| | `node_network_receive_drop_total` | Counter | 1,041,580 | 13 | `0.0` / `0.0` / `1.0` packet |
| | `node_network_receive_errs_total` / `tx_errs` / `tx_drop` | Counter | 1,041,580 each | 13 each | Constant `0.0` across the entire 14-day window |
| | `node_netstat_Tcp_RetransSegs` | Counter* | 322,544 | 4 | `3.0` / `347.0` / `69,143.0` cumulative segments (*classified as Gauge by suffix heuristic, but semantically a counter) |
| **Filesystem** | `node_filesystem_avail_bytes` / `size_bytes` | Gauge | 1,876,918 each | 33 each | Covers local disks (`/dev/vda1`, `/dev/vda15`) and NFS mounts |
| **Process & Scrape** | `node_procs_running` / `procs_blocked` | Gauge | 322,544 each | 4 each | Running: `1.0` median / `19.0` max; Blocked: `0.0` median / `9.0` max |
| | `node_scrape_collector_success` | Gauge | 15,777,920 | 198 | Binary (`0.0` or `1.0`); `0.6825` mean (some collectors disabled/unavailable, e.g., `zfs`, `infiniband`) |
| | `scrape_duration_seconds` | Gauge | 322,557 | 4 | `8.62 ms` min / `12.91 ms` median / `17.19 s` max |
| | `up` | Gauge | 322,557 | 4 | `0.99996` mean (13 scrapes with `up == 0.0` across 322,557 node-scrapes) |

### 4.5.2 Key Analytical Findings from Sections 12–17

* **Extreme Right-Skewness & Zero-Inflation:** IQR screening (Section 13) shows that metrics like `node_load1`, `node_load5`, `node_load15`, `node_procs_blocked`, and `node_disk_io_now` have `Q1 = Q3 = 0.0` (`IQR = 0`), reflecting long idle periods punctuated by intense bursts during benchmark executions (`node_load1` reaching `13.30`, `node_memory_MemAvailable_bytes` dropping from `16.34 GB` down to `40.72 MB`).
* **Absence of Ground-Truth Failure Labels:** Section 16 scans all column names for fault/event tokens (`event`, `failure`, `anomaly`, `label`, `fault`, `error`) and confirms that **only `labels` (Prometheus dimension metadata) exists**—meaning the raw telemetry contains no embedded ground-truth failure labels.

---

## 4.6 Telemetry Collection and Data Pipeline Implementation

### 4.6.1 DuckDB-Based Feature-Engineering Environment

The final V6 feature-engineering workflow was implemented in a local Jupyter Notebook environment on Windows using DuckDB, Python, Pandas and NumPy. The notebook processes historical telemetry already stored in the DuckDB database; it does not scrape the live cluster. DuckDB performs large analytical queries over the raw telemetry, while Pandas DataFrames are used for selected validation, joining, aggregation and reporting operations.

The notebook connects to the DuckDB database and verifies the required source objects before processing. These include `main.raw_hpc_all`, `main.benchmark_events` and `main.benchmark_event_nodes`. The raw telemetry and benchmark annotation sources are treated as read-only inputs. Derived feature tables and Parquet files are written only through an explicitly enabled save stage; saving is disabled by default in the notebook.

### 4.6.2 Metric-Series Reconstruction and Feature-Family Processing

The V6 pipeline reconstructs measurements separately for CPU, memory, network, disk, system activity and filesystem. Each feature family is processed using its own metric-specific logic. Cumulative CPU, network and disk counters are differenced within each node and complete Prometheus label set, and rate calculations use the actual elapsed time between observations. Instantaneous measurements, including memory gauges, load values, process counts and outstanding disk I/O, are handled as gauge measurements rather than cumulative counters.

Network throughput features use the explicitly selected compute-node interface `enp3s0`. Loopback, Docker and other virtual interfaces are not substituted silently. Filesystem measurements distinguish the local root filesystem from shared NFS mounts. Collector availability and collector success are audited separately, using the 95% presence criterion documented in the feature-engineering notebook. NFS collector diagnostics are kept separate from filesystem capacity measurements.

### 4.6.3 Feature-Table Integration and Stored Outputs

The individual feature-family outputs are combined using node identifiers and observation timestamps as the common keys. The V6 notebook uses full outer joins so that observations are not discarded solely because a particular feature family is unavailable. It retains quality indicators and applies final validation gates before saving derived datasets.

**Table 4.1: Principal outputs of the V6 DuckDB feature-engineering pipeline.**

| Output dataset | Rows | Resolution / coverage |
| --- | --- | --- |
| `hpc_features_15s_v6` | 322,557 | 15-second features; four nodes |
| `hpc_features_1min_v6` | 80,640 | One-minute features; four nodes |
| `model_input_15s_v6` | 241,902 | 15-second compute-node model candidates |
| `model_input_1min_v6` | 60,475 | One-minute compute-node model candidates |

The notebook also produces subsystem-specific Parquet outputs, collector profiles, NFS collector audits, benchmark-event audits, benchmark-to-telemetry alignments and daily feature-distribution summaries. A run manifest records the execution environment, source row count, feature output shapes, quality-audit results, selected interfaces, exclusions and final validation gates.

### 4.6.4 Separate Pandas-Based Exploratory Workflow

A separate exploratory workflow was implemented using Pandas in Google Colab. It produced the strict 17-feature dataset stored as `model_input_1min_v6_strict_17features.parquet`, containing 60,463 observations from the three compute nodes. This dataset was used for the exploratory K-Means analysis and related comparisons reported in Section 7.1. It is not the same dataset as the 60,475-row DuckDB model-candidate dataset used by the final comparative model-training pipeline.

## 4.7 Feature Engineering Implementation

### 4.7.1 Candidate Resource Features

Feature engineering transforms the processed and temporally aggregated monitoring measurements into a structured set of indicators that describe the operational behaviour of each HPC node at each observation timestamp. The engineering process organises the candidate features into six thematically coherent categories, reflecting the principal subsystems of a compute node:
CPU features. CPU utilisation (the proportion of total CPU time spent in non-idle states), CPU busy time, I/O wait percentage (the proportion of time the CPU spends waiting for I/O operations to complete) and system load averages at 1-minute, 5-minute and 15-minute intervals. Load averages are particularly informative in HPC contexts because they reflect not only CPU demand but also the depth of the run queue, providing an indirect measure of resource contention that is not captured by utilisation alone (Schroeder and Gibson, 2006).

Memory features. Memory utilisation (the proportion of total memory currently in use), absolute available memory and free memory. The distinction between available and free memory is operationally significant: Linux reclaims buffer and cache memory under pressure, meaning that free memory may approach zero during normal operation while available memory remains substantial.

Network features. Network receive and transmit throughput (bytes per second per interface), network error rates (receive and transmit errors per second), dropped-packet rates and TCP retransmission rates. Retransmission activity is included because it serves as an indicator of network congestion or link-layer errors that may precede observable application-level performance degradation.

Disk and I/O features. Disk read and write throughput (bytes per second), disk I/O time (the proportion of time during which I/O operations were in progress) and the count of outstanding I/O operations. These metrics collectively characterise storage subsystem load and responsiveness.

System activity features. System load averages (shared with the CPU category in interpretation but derived from process-scheduling statistics), counts of running processes and counts of processes in uninterruptible sleep (blocked processes). An elevated count of blocked processes is a well-established indicator of I/O subsystem contention or storage-controller dysfunction.

Filesystem features. Local root filesystem utilisation percentage and absolute available storage capacity. Filesystem exhaustion is a common operational failure mode that can produce cascading effects including log truncation, swap-space unavailability and application crashes.

The feature-engineering stage produces an initial candidate set of 20 resource-monitoring features. Additional diagnostic metrics—including Node Exporter collector health indicators and NFS-related measurements—are retained separately for operational monitoring purposes but excluded from the machine-learning feature set, as they reflect monitoring-infrastructure behaviour rather than compute-node operational state.

### 4.7.2 Final Model Input Preparation and Transformations

The final comparative model-training pipeline reads `model_input_1min_v6.parquet`. The source dataset contains 60,475 one-minute observations across the three compute nodes. The training notebook selects 17 source measurements, applies feature-specific transformations, removes six redundant or less suitable source features, and constructs four binary activity indicators and two one-hour temporal-difference features. The resulting model matrix contains 17 features.

The six source features removed from the selected input matrix are the three per-core load averages, blocked-process count, root-filesystem used percentage and memory-free percentage. The retained source columns and the resulting engineered features are reflected in the final feature list below.

**Table 4.2: Final 17-feature representation used by the comparative model-training pipeline.**

| No. | Final feature name | Category | Description / unit | Transformation |
| --- | --- | --- | --- | --- |
| 1 | `cpu_utilisation_pct_mean` | CPU | Mean CPU utilisation (%) | Log1p |
| 2 | `iowait_pct_mean` | CPU | Mean CPU I/O wait (%) | Log1p |
| 3 | `memory_used_pct_mean` | Memory | Mean memory utilisation (%) | None |
| 4 | `network_rx_mib_s_mean` | Network | Mean receive throughput (MiB/s) | Log1p |
| 5 | `network_tx_mib_s_mean` | Network | Mean transmit throughput (MiB/s) | Log1p |
| 6 | `tcp_retrans_per_s_mean` | Network | Mean TCP retransmissions per second | Log1p |
| 7 | `disk_read_mib_s_mean` | Disk / I/O | Mean disk read throughput (MiB/s) | None |
| 8 | `disk_write_mib_s_mean` | Disk / I/O | Mean disk write throughput (MiB/s) | Clip at 50, then Log1p |
| 9 | `disk_io_time_pct_sum_mean` | Disk / I/O | Mean aggregate disk I/O time (%) | Clip at 100, then Log1p |
| 10 | `disk_io_now_mean` | Disk / I/O | Mean outstanding I/O operations (count) | Clip at 50 |
| 11 | `node_procs_running_mean` | System activity | Mean number of running processes | None |
| 12 | `is_nonzero_disk_write_mib_s_mean` | Disk / I/O | Indicator for non-zero disk-write activity | Binary (0/1) |
| 13 | `is_nonzero_disk_io_now_mean` | Disk / I/O | Indicator for non-zero outstanding I/O | Binary (0/1) |
| 14 | `is_nonzero_iowait_pct_mean` | CPU | Indicator for non-zero I/O wait | Binary (0/1) |
| 15 | `is_nonzero_tcp_retrans_per_s_mean` | Network | Indicator for non-zero TCP retransmissions | Binary (0/1) |
| 16 | `memory_used_delta_1h` | Memory | One-hour change in memory utilisation (percentage points) | 60-observation difference |
| 17 | `root_fs_used_delta_1h` | Filesystem | One-hour change in root-filesystem utilisation (percentage points) | 60-observation difference |

Selected right-skewed resource features were transformed using the natural logarithm of one plus the original value, `log1p(x)`. Before logarithmic transformation, disk I/O time was clipped at 100, disk I/O outstanding operations at 50, and disk-write throughput at 50. Four binary indicators were generated before logarithmic transformation to preserve the presence or absence of sparse activity independently of its magnitude.

Two one-hour temporal-change features were computed within each node by comparing the current observation with the observation 60 one-minute records earlier. The memory feature represents the change in mean memory utilisation percentage; the filesystem feature represents the change in root-filesystem used percentage. The temporal differences were computed against the full chronological dataset before the partition-specific matrices were filtered for missing values.

The feature list and column ordering are maintained consistently between the training pipeline and deployed inference service. This consistency is required to ensure that the feature vector supplied during inference has the same meaning and ordering as the vector used to fit the model.

## 4.8 Event-Labelling Rules

Each compute-node minute receives labels from `labels_1min_v6`. The rules were fixed before any model was evaluated:

1. **Registered event window.** A minute is labelled as an event if it overlaps the interval from an event's recorded start to its recovery or end in `events.csv`. Events without a recorded end use the minutes in which the event was observed in telemetry. Event classes are `stress_test`, `service_failure` and `monitoring_failure`. None of the seven events is an independently verified hardware failure.
2. **Benchmark active.** A minute is labelled as a benchmark if it overlaps a Slurm benchmark execution on that node (`benchmark_execution_markers_v6`, effective start to end). Benchmarks are **healthy workloads**, not anomalies.
3. **Activity burst.** Sustained high activity not explained by a registered event or benchmark is labelled as a burst. It is treated as unrecorded *workload*, not as a fault.
4. **Exclusion from normal training.** Any event, benchmark or burst minute is excluded from the *strict* normal baseline (V6/V7). The *workload-aware* baseline keeps benchmarks and bursts as normal and excludes only registered events.
5. **Evaluation contexts.** Test minutes are assigned to exactly one context, in this priority order:
   - registered event;
   - healthy workload;
   - post-restart regime (after 31 Oct 10:03 UTC);
   - normal/idle.

An alert raised during a healthy workload is counted as a *false alarm* only because rule 2 establishes that the activity was healthy. Unrecorded activity in "idle" minutes may be genuine work, so alerts there are reported separately, not assumed to be false.

## 4.9 Dataset Partitioning and Training Protocol

The final comparative model-development experiment used `model_input_1min_v6.parquet`, containing 60,475 one-minute observations from the three compute nodes. The head node was excluded because its resource profile, dominated by monitoring and management processes, differs from the compute-node workload profile targeted by the model.

The dataset was divided chronologically into three non-overlapping partitions using a 70/15/15 strategy. Partition boundaries were calculated from the sorted unique minute timestamps so observations from different compute nodes at the same minute remained in the same subset.

**Table 4.3: Chronological partitioning and retained model observations.**

| Subset | Proportion | Initial observations | Retained after feature preprocessing | Temporal coverage |
| --- | --- | --- | --- | --- |
| Training | 70% | 42,332 | 42,152 | Before 27 October 2026, 19:12 UTC |
| Validation | 15% | 9,072 | 9,072 | 27 October 2026, 19:12 – 29 October 2026, 21:35 UTC |
| Testing | 15% | 9,071 | 9,071 | From 29 October 2026, 21:36 UTC onward |
| Total | 100% | 60,475 | 60,295 | 18–31 October 2026 |

The training matrix contained 42,152 observations after preprocessing, compared with the original training partition of 42,332. The difference of 180 observations resulted from the one-hour temporal-difference features: the first 60 one-minute observations for each of the three compute nodes did not have the preceding 60 observations required to calculate these features. Those rows were removed from the model-training matrix using complete-case filtering. The validation and testing matrices retained their original observation counts because the temporal differences were calculated using the full chronological node histories before partition-specific filtering.

Chronological partitioning was selected to reduce temporal leakage. A random split could place observations from similar operating periods into different subsets, resulting in an overly optimistic assessment. The chronological strategy evaluates how the models respond to observations from later periods than those used for fitting.

The exploratory K-Means analysis used a separate strict 17-feature Pandas dataset with 60,463 observations and a 70/10/20 chronological split. Its training, validation and testing counts were 42,322, 6,048 and 12,093 respectively. These partitions belong to the exploratory clustering analysis and are not the partitions used in the final six-model comparison.

# 5. Model Development

## 5.1 Model History

The models evolved over the project. Each version is named consistently throughout this report:

| Version | Data | Model | Threshold | Status |
| --- | --- | --- | --- | --- |
| V5 | SCC synthetic | Isolation Forest (150 trees, 13 features) and robust IQR baseline; notebooks 01–04 | 99th percentile of August normal scores | Complete; synthetic benchmark |
| V5-05 | SCC synthetic | LSTM forecaster and residual detector; static rule sets; six-detector comparison | 99th percentile of August normal scores | Complete |
| V6 | Real cluster | Isolation Forest, 300 trees, 17 features; six-algorithm benchmark | One global threshold: 99th percentile of training scores (0.6454) | Selected; deployed as FastAPI service (`v6-model-api`) |
| V7 | Real cluster | Isolation Forest, 28 features, including monitoring-health and peer features | Per-node 99th percentile of clean training scores | Integrated in the dashboard (V7 anomaly API) |
| V8 | Real cluster | LSTM multi-horizon forecaster and residual warning score | Per-node warning threshold | Integrated in the dashboard (LSTM V8 API) |
| ARIMA(2,1,1) | Real cluster | Model of the hourly cluster anomaly score | — | Analysis only |
| Evaluation re-implementation | Real cluster | One-step LSTM residual detector on the 17 V6 features, trained on the workload-aware baseline | 99th percentile of fitted residual scores (3.307) | Used for the identical-data comparison |
| V14 | Real cluster | Detector built from the V13 bundle: per-node rarity checks plus explicit rules (resource limits, memory surge, pressure-stall information, file-descriptor leak, time-to-exhaustion forecasts) with a stated reason and suggested check for every alert | Health score ÷ per-check limit; anomalous when ≥ 1 (Section 5.10) | Deployed (`v14-live`, port 8103); since 23 Nov the only learned model that opens incidents |

## 5.2 Static-Threshold Baseline

The static rules are the dashboard's deterministic baseline. Each rule compares one metric with a fixed limit and, if the limit is crossed, produces a piece of *evidence* with a priority.

**Table 5.1: Static-threshold policy (`ALERT_POLICY`) and rationale.**

| Rule (event type) | Condition | Priority | Rationale |
| --- | --- | --- | --- |
| `node_offline` | `up = 0` (exporter unreachable) | P1 | No telemetry means no monitoring; always urgent |
| `slurm_node_down` | Slurm state DOWN / FAIL / NOT_RESPONDING | P1 | Scheduler has lost the node |
| `stale_telemetry` | Newest sample older than 120 s | P2 | Makes missing or outdated data visible instead of silently showing old values |
| `memory_pressure_critical` | Memory used ≥ 95% | P1 | Close to OOM-killer territory on a swapless node (swap is 0 GiB) |
| `memory_pressure_warning` | Memory used ≥ 88% | P2 | Early memory pressure |
| `scratch_pool_critical` | `/scratch` used ≥ 90% | P1 | Shared storage full affects every job |
| `root_fs_high` | Root filesystem used ≥ 90% | P2 | Local disk exhaustion breaks logging and jobs |
| `high_iowait` | I/O wait ≥ 35% | P2 | CPUs stalled on storage |
| `cpu_saturation` | CPU ≥ 95% | P2 | Sustained saturation; ambiguous because heavy jobs are expected to do this |
| `high_load_average` | Load1 ÷ cores ≥ 1.25 | P2 | Run queue longer than the cores can serve (oversubscription) |
| `network_packet_errors` | Interface errors ≥ 1 per second | P2 | Link-level faults |
| `mpi_straggler_detected` | Peer CPU/network asymmetry ≥ 0.45 | P2 | One rank lagging behind its siblings |

Two state rules apply before any alert:

- A node in Slurm `DRAIN`, `DRAINING`, `DRAINED` or `MAINT` state, or in planned maintenance, raises no alerts.
- If Prometheus itself is unreachable, the engine reports "Prometheus offline" instead of raising a false "node offline" alert for every node.

These limits were set from operating knowledge and the observed resource ranges of the stress test and benchmarks (Section 7.1). They were **not** fitted to the test data. Their performance is measured on real data in Section 7.5.

## 5.3 Candidate Anomaly-Detection Algorithms

To investigate the suitability of different computational approaches for identifying anomalous resource behaviour in HPC telemetry, six candidate algorithms were implemented and evaluated. The selection spans four distinct families of unsupervised anomaly detection, providing breadth of comparison across fundamentally different mathematical formulations of the outlier-identification problem.

Isolation Forest (Liu, Ting and Zhou, 2008) is an ensemble-based algorithm that identifies anomalies through a recursive random-partitioning process. The algorithm constructs an ensemble of isolation trees, each built by randomly selecting a feature and a split value at each internal node. Observations that are anomalous—lying in sparse regions of the feature space—require fewer partitioning steps to become isolated in their own leaf node, producing shorter average path lengths across the ensemble. The anomaly score for an observation is derived from its average path length normalised against the expected path length for the dataset size. Isolation Forest is computationally efficient, scales linearly with sample size, and does not require distance or density computations that become expensive in high-dimensional spaces.

One-Class Support Vector Machine (OC-SVM) (Schölkopf et al., 2001) is a boundary-based algorithm that learns a decision boundary enclosing the region of the feature space occupied by the training data. It maps the input features into a higher-dimensional space using a kernel function and identifies the maximum-margin hyperplane that separates the training observations from the origin. Observations falling on the origin side of the boundary—outside the learned region of normality—are classified as potential anomalies. OC-SVM is sensitive to feature scaling, necessitating standardisation of the input features prior to training.

Local Outlier Factor (LOF) (Breunig et al., 2000) is a density-based algorithm that assesses anomalousness by comparing the local density of an observation with the local densities of its k-nearest neighbours. An observation surrounded by neighbours with substantially higher local densities—indicating that it lies in a sparser region than its immediate context—receives a high LOF score. This local-density comparison makes LOF capable of detecting anomalies in datasets with varying density across the feature space, a property relevant to HPC telemetry where different operational regimes (idle, partially loaded, fully saturated) occupy regions of differing density.

Principal Component Analysis (PCA) (Jolliffe, 2002) is employed as an anomaly detector through the reconstruction-error paradigm. PCA identifies the principal components—orthogonal directions of maximum variance—in the training data and projects observations onto the subspace defined by the top *k* components. Observations are then reconstructed by inverse-projecting from this reduced representation. The reconstruction error, measured as the Euclidean distance between the original observation and its reconstruction, serves as the anomaly score. Observations that do not conform to the dominant variance structure learned from the training data produce large reconstruction errors. This approach exploits the assumption that normal observations exhibit regular covariance structure, while anomalous observations introduce variance in directions not captured by the principal subspace.

Gaussian Mixture Model (GMM) (McLachlan and Peel, 2000) is a probabilistic generative model that represents the training data as a mixture of *K*-variate Gaussian distributions. Each component represents a cluster of similar observations in the feature space. The model is fitted by expectation-maximisation, and the anomaly score for a new observation is derived from its log-likelihood under the fitted mixture. Observations assigned low log-likelihood—indicating that they are poorly explained by any of the learned Gaussian components—are considered potential anomalies. GMM provides a principled probabilistic framework for anomaly detection and can capture multi-modal distributions of normal behaviour.

Autoencoder (Goodfellow, Bengio and Courville, 2016, Chapter 14) is a neural network architecture trained to reconstruct its input through a constrained intermediate representation. The network consists of an encoder, which compresses the input features into a lower-dimensional latent representation, and a decoder, which reconstructs the original input from this compressed representation. The model is trained by minimising the reconstruction error on the training data. At inference time, observations that differ from the patterns learned during training produce elevated reconstruction errors, which serve as anomaly scores. The Autoencoder's capacity to learn nonlinear representations of normal behaviour makes it potentially more expressive than PCA for capturing complex inter-metric dependencies, though this expressiveness comes at the cost of longer training times and additional hyperparameter sensitivity.

## 5.4 Isolation Forest Configuration and Anomaly Scoring

The Isolation Forest model was configured with the following hyperparameters:

**Table 5.2: Isolation Forest hyperparameter configuration.**

| Parameter | Value | Rationale |
| --- | --- | --- |
| `n_estimators` | 300 | Ensemble size used in the final model configuration |
| `max_samples` | `auto` | Allows the algorithm to select its subsample size |
| `contamination` | `auto` | Uses the estimator default offset; the study applies a separately calculated percentile threshold to the anomaly scores |
| `max_features` | 1.0 | Each tree considers the complete feature set |
| `bootstrap` | False | Subsampling without replacement |
| `random_state` | 42 | Fixed random seed for reproducibility |
| `n_jobs` | −1 | Uses available CPU cores for parallel tree construction |

The model assigns a continuous score using `score_samples()`. The raw score is negated so that higher values represent greater anomalousness:

\[s_i=-\operatorname{score\_samples}(x_i)\]

A detection threshold is established using the 99th percentile of the training anomaly-score distribution:

\[\tau=P_{99}\left(\{s_i:x_i\in D_{\mathrm{train}}\}\right)\]

The saved threshold for the deployed V6 model is approximately 0.6454224919. Observations with an anomaly score greater than or equal to this threshold are designated as potential anomalies. The threshold is a decision boundary for flagging and is not an accuracy measure.

## 5.5 LSTM Forecaster: What It Predicts

The second model is a Long Short-Term Memory (LSTM) recurrent neural network implemented in PyTorch. Unlike Isolation Forest, which judges each minute on its own, the LSTM is a **forecaster**: it learns how each node's telemetry normally evolves over time.

- **Input.** The previous 30 consecutive one-minute observations of the 17 model features for one node, robust-scaled using statistics from the normal training data.
- **Output.** A forecast of the next minute's value for all 17 features. The network has one 48-unit LSTM layer and a linear output head. The head is added to the last observed value, so the model learns *changes relative to "no change"* and starts training from the persistence forecast.
- **Training.** Huber loss and the AdamW optimiser, for 10 epochs on the workload-aware normal baseline (Section 6.3). Training took 13.5 seconds on CPU.
- **Anomaly score.** The root-mean-square of the standardised forecast errors across the 17 features. A large score means the node has started behaving in a way its own recent history did not predict.
- **Decision rule.** Flag a minute when the score is at or above the 99th percentile of the scores on normal training data (3.307 on the real cluster).

The LSTM therefore answers a different question from Isolation Forest. Isolation Forest asks *"is this minute unusual compared with all normal minutes?"*; the LSTM asks *"did this node do what its recent past predicted?"*. A long, steady benchmark is unusual for Isolation Forest but predictable for the LSTM once it is under way. This is why the two models behave so differently during healthy workloads (Section 7.6).

For the SCC synthetic dataset, the same design forecasts the next 5-minute reading from the previous 12 readings (one hour) of 13 features. On held-out synthetic data its forecasts beat the "no change" baseline by 22–36% for iowait, disk utilisation, network transmit and network errors.

## 5.6 Why These Models Were Selected

The final system uses three detectors with deliberately different roles:

| Detector | Why it was selected | What it contributes | Known weakness |
| --- | --- | --- | --- |
| Static thresholds (dashboard policy) | Interpretable and needs no training. It is the operational baseline every ML model must beat, and it is required for hard limits such as a full filesystem or a node going offline. | High-precision alerts on unambiguous conditions; availability alerts (`up = 0`, stale telemetry). | Cannot tell a busy node from a failing one; misses faults that do not cross a fixed limit (Section 8.4). |
| Isolation Forest | Of the six unsupervised algorithms, the most stable under distribution shift (6.74% of test minutes flagged against 25–26%); fast to train (2.5 s); no feature scaling needed; one score per minute. | Detects unusual *combinations* of metrics at the minute they occur; warns earliest on gradual failures (synthetic data). | Flags many minutes of legitimate but rarely seen heavy workloads. |
| LSTM forecaster | Adds the temporal view that Isolation Forest lacks: it models how metrics evolve, not just their current values. | Detected all 7 registered events on the real cluster with the fewest workload false alarms; tolerates predictable workloads better; the quietest detector on the synthetic dataset (0.73 false alarms/day). | Weaker on slow drifts it can learn to predict (missed synthetic thermal faults); needs 30 minutes of continuous history. |

The models were **not** chosen by "fewest alerts". Each was compared on detection *and* false alarms on identical test data (Sections 7.5–7.8), and the dashboard shows each signal separately rather than merging them into a single consensus score.

**Deployed roles since 23 November 2026.** The comparison above showed that every learned detector, used as an alarm, either missed events or sent 18–26 notifications a day. The deployed system therefore gives each model one job (`reports/Model_Roles_and_Complementarity.md`):

| Component | Question it answers | Raises incidents? |
| --- | --- | --- |
| V14 detector (Section 5.10) | Is something wrong on this node now, or about to run out, and why? | Yes; the only learned model that does |
| LSTM V8 | Where will CPU, memory, network, disk and load be in 1, 15, 30 and 60 minutes? | No; forecasts shown as context |
| Isolation Forest V7 | Has the node's normal behaviour drifted from training? | No; experimental drift indicator |
| Static and availability rules | Has a hard limit been crossed, or has telemetry stopped? | Yes |

The held-out validation (Section 7.9) tests this division of roles on the live system.

## 5.7 Threshold Selection

All learned detectors use the same rule: a score threshold equal to the 99th percentile of scores on normal fitting data. By construction, about 1% of normal minutes are flagged, so the false-alarm budget is explicit and comparable across models. Thresholds were never tuned on test minutes. V7 applies the rule separately for each node, because each node has its own normal range (Section 7.3).

## 5.8 Model API and Inference Service

### 5.8.1 Deployment Rationale

The transition from a trained model artefact to an operational anomaly detection capability requires an inference service that can receive monitoring observations, apply the trained model and return anomaly assessments in near-real time. This deployment stage is architecturally significant: it transforms the model from a static analytical result into an operational component of the HPC monitoring infrastructure, fulfilling the end-to-end pipeline objective established in Section 3.3.

The inference service was developed using FastAPI (Ramírez, 2018), a Python web framework that provides asynchronous HTTP request handling, automatic request validation through type annotations, and interactive API documentation. FastAPI was selected for its combination of development speed, runtime performance and native support for the data-validation patterns required when receiving structured monitoring observations from external systems.

### 5.8.2 Application Architecture

The inference service follows a modular architecture in which the concerns of HTTP request handling, model operations, data preprocessing and configuration management are separated into distinct components:
**Table 5.3: Components of the inference-service architecture.**

| Component | Responsibility |
| --- | --- |
| main.py | Defines the FastAPI application instance, application lifecycle management (model loading at startup) and HTTP endpoint routing |
| model_service.py | Manages model loading, per-node observation history maintenance, feature preparation, anomaly scoring and prediction state tracking |
| preprocessing.py | Implements the identical feature transformations applied during model training (Section 4.7.2), ensuring consistency between training-time and inference-time feature preparation |
| schemas.py | Defines Pydantic request and response schemas that validate the structure and types of incoming monitoring observations |
| config.py | Manages application configuration, model file paths and environment-variable-driven settings |

The trained Isolation Forest model and its associated detection threshold are stored as serialised artefacts (using the joblib format) in a dedicated models/ directory:
```text
v6-model-api/
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── main.py
│   ├── model_service.py
│   ├── preprocessing.py
│   └── schemas.py
├── models/
│   ├── isolation_forest_if_v6.joblib
│   └── threshold_if_v6.joblib
├── tests/
│   ├── test_history.py
│   └── test_preprocessing.py
└── README.md
This separation of concerns ensures that modifications to the preprocessing logic, model artefacts or API endpoint structure can be made independently, reducing the risk of unintended interactions between components—a software engineering principle particularly important in machine-learning systems, where the boundary between data processing and model inference is a frequent source of subtle errors (Sculley et al., 2015).
```

### 5.8.3 Observation History Management and Temporal Feature Support

The feature set employed by the Isolation Forest V6 model includes one-hour temporal-change features: the change in memory utilisation and root filesystem usage over the preceding 60 minutes. Computing these features at inference time requires access not only to the current observation but also to the observation recorded 60 minutes earlier.

To support this requirement, the inference service maintains a per-node observation history using an in-memory queue with a maximum capacity of 61 consecutive one-minute observations. This capacity corresponds to the current observation plus the 60 preceding observations required to compute the one-hour temporal differences.

The history-management component enforces several data-integrity constraints:

- Timestamp normalisation. All incoming observation timestamps are normalised to Coordinated Universal Time (UTC) to prevent timezone-related inconsistencies.
- Duplicate rejection. Observations with timestamps already present in the node's history are silently discarded.
- Temporal ordering enforcement. Observations with timestamps earlier than the most recent entry in the history are rejected, preventing out-of-order submissions from corrupting the temporal sequence.
- Continuity verification. Consecutive one-minute intervals are required between successive observations. If a gap is detected—indicating a period of missing monitoring data—the existing history and any prior prediction state are cleared, and the current observation initiates a new history sequence.
- No interpolation of missing data. The service does not synthesise or interpolate missing observations. This conservative policy ensures that the model is never presented with fabricated temporal context, a design choice that prioritises prediction reliability over prediction availability.
These constraints collectively ensure that the model only generates anomaly assessments when the temporal context required by its feature set is complete and internally consistent.

### 5.8.4 Feature Preparation and Anomaly Scoring

Once a node's observation history reaches the required depth of 61 consecutive observations, the inference service extracts the current (most recent) observation and the observation recorded 60 minutes earlier. These two observations are passed to the build_v6_features() function in the preprocessing component, which applies the identical sequence of transformations described in Section 4.7.2: logarithmic compression, upper-bound clipping, binary indicator construction, one-hour temporal differencing and fixed-order feature arrangement.

The resulting 17-element feature vector is submitted to the trained Isolation Forest model for anomaly scoring:
\[s=-\operatorname{model.score\_samples}(x)\]

The computed score is compared against the stored detection threshold (τ=0.6454224919). An observation is classified as a potential anomaly when s≥τ.

The identity between the training-time and inference-time preprocessing pipelines is maintained by construction: both invoke the same Python function with the same transformation parameters. This architectural decision eliminates the training–serving skew that Sculley et al. (2015) identified as one of the most common and insidious failure modes in deployed machine-learning systems.

### 5.8.5 Prediction Readiness and State Management

The inference service reports a processing status for each submitted observation that reflects the current state of the node's observation history:
**Table 5.4: Observation-processing statuses returned by the inference service.**

| Status | Meaning |
| --- | --- |
| warming_up | The node has not yet accumulated the required 61 consecutive observations; anomaly scoring is not yet available |
| scored | The observation has been processed through the full feature-preparation and scoring pipeline; an anomaly score and classification are returned |
| duplicate | The submitted observation has already been received and processed |
| model_unavailable | The model artefact is not loaded or has failed to initialise |

The warming_up state is an inherent consequence of the temporal-change features: following any service restart, monitoring gap or new node registration, the service requires 61 minutes of continuous one-minute observations before it can begin producing anomaly assessments. This warm-up period represents a deliberate trade-off between feature richness and detection latency that should be considered in the operational deployment context.

> **Important:**
The 61-observation history is maintained in application memory. Consequently, restarting the inference service clears all accumulated histories, and each node must complete the full warm-up period before scoring resumes. In production deployments where service restarts are anticipated, a persistence mechanism—such as writing the most recent history to disk at shutdown and restoring it at startup—would mitigate this limitation.

## 5.9 Service Security, Deployment and API Interface

### 5.9.1 Security and Access Control

The inference service implements API-key authentication to restrict access to observation-processing endpoints. Clients must provide a valid API key through the X-API-Key HTTP request header. The submitted key is validated against the configured server-side key using Python's hmac.compare_digest() function, which performs a constant-time string comparison to mitigate timing-based side-channel attacks that could reveal information about the expected key through response-time analysis.

The authentication behaviour is defined as follows:

- Requests omitting the API key receive an HTTP 401 (Unauthorised) response.
- Requests providing an invalid API key receive an HTTP 401 (Unauthorised) response.
- If no API key has been configured on the server, inference endpoints return HTTP 503 (Service Unavailable), preventing unauthenticated operation by default.
The API key is stored in an environment configuration file (/etc/v6-model-api.env) rather than being embedded in the application source code, following the twelve-factor application configuration methodology (Wiggins, 2017).

### 5.9.2 System Service Deployment

The inference service is deployed on the HPC cluster's head node as a systemd-managed service, providing process supervision, automatic restart on failure and integration with the operating system's service management framework. The service configuration establishes the following operational characteristics:
Execution context. The application runs under a dedicated non-root user account (ubuntu), following the principle of least privilege. The NoNewPrivileges=true directive prevents the process from acquiring elevated privileges through setuid binaries or capability escalation.

Network binding. The Uvicorn ASGI server listens exclusively on the loopback interface (127.0.0.1:8100), restricting direct network access to processes running on the head node itself. This binding prevents compute nodes or external systems from directly submitting observations to the inference service over the network. Any integration with remote monitoring agents requires an intermediary component—such as a reverse proxy, a message queue or a Prometheus-based metrics bridge—to relay observations to the locally bound service.

Process isolation. The PrivateTmp=true directive provides the service with an isolated temporary directory, preventing other processes from accessing or modifying temporary files created by the application. The UMask=0077 setting restricts the default permissions of files created by the service to owner-only access.

Resilience. The service is configured to restart automatically following an application failure, with a five-second delay between restart attempts. This provides basic fault tolerance against transient errors, though the warm-up period described in Section 5.8.5 means that scoring capability is not immediately restored following a restart.

### 5.9.3 API Endpoint Specification

The inference service exposes the following HTTP endpoints:
**Table 5.5: Inference-service API endpoints.**

| Method | Endpoint | Authentication | Purpose |
| --- | --- | --- | --- |
| GET | / | No | Returns basic API identification and version information |
| GET | /health | No | Reports application health status |
| GET | /ready | No | Reports whether the model is loaded and the service is ready to process observations |
| GET | /model/info | Yes | Returns metadata about the loaded model, including algorithm type and detection threshold |
| POST | /observations | Yes | Accepts a single node observation for processing |
| POST | /observations/batch | Yes | Accepts between 1 and 5,000 observations in a single request |
| GET | /nodes/{node_id}/status | Yes | Returns the current observation history depth, prediction state and most recent anomaly assessment for a specified node |
| POST | /model/reload | Yes | Triggers reloading of the model artefacts from disk, permitting model updates without service restart |

The separation of /health and /ready endpoints follows the health-check pattern established in container orchestration platforms (Burns et al., 2016): /health indicates that the application process is running and responsive, while /ready indicates that all dependencies (including the loaded model artefact) are available and the service is prepared to process inference requests. This distinction permits monitoring systems to differentiate between an application that has crashed and one that is operational but temporarily unable to serve predictions—for example, during model loading at startup.

The /model/reload endpoint provides operational flexibility by permitting model artefact updates without requiring a full service restart and the consequent loss of accumulated observation histories. When a retrained model is deployed to the models/ directory, an authenticated POST to this endpoint causes the service to load the updated artefact and threshold, after which subsequent observations are scored using the new model.

The service binds Uvicorn to `127.0.0.1:8100`, so compute nodes cannot reach it directly. This is by design: in the deployed system, feeder processes on the head node read Prometheus and submit observations to each model service locally (V7 runner, `lstm-v8-live-pipeline`, and the V14 runner; Section 5.10), and the dashboard backend polls the services over the loopback interface.



## 5.10 V14 Detector: the Deployed Alerting Model

V14 is the model that opens incidents in the deployed dashboard. It was built after the October evaluation (Sections 7.5–7.7) showed that score-only detectors could not tell an administrator *why* a minute was unusual, and that they alerted on healthy jobs. V14 therefore combines learned per-node rarity checks with explicit rules for failure modes that can be observed on this cluster, and every alert states its reason.

**Lineage.** V14 is built from the V13 bundle (`make_bundle_v14.py` copies the V13 model bundle and adds the list of active collectors). The rarity checks come from the V10/V13 fault-detector line developed on the October telemetry. The deployed bundle is `~/v14-live/hpc_anomaly_detector_v14.joblib`, and its fingerprint is recorded in `analysis/inputs/holdout_2026-11-29/FROZEN_MODELS.txt`.

**Scoring cycle.** A systemd timer runs `v14_runner.py` every minute. Each run:

1. fetches raw 15-second samples from Prometheus, keeping the real scrape timestamps, and caches the last 7 hours;
2. turns them into one-minute features with the same column names as the V6 pipeline (`live_features.v6_minutes`). Only collectors that succeeded in at least 95% of scrapes over 24 hours count as expected, and network traffic is summed over all non-virtual interfaces rather than one hard-coded interface;
3. adds pressure-stall information (CPU, I/O and memory stall rates) and allocated file descriptors (`v14_rules.psi_minutes`). Every node gets a row every minute, so a silent node shows zero scrapes instead of disappearing;
4. scores every node-minute (`v14_model.classify_v14`) after a 60-minute warm-up, and stores new minutes in a SQLite database kept for 30 days.

A separate API (`app.py`, port 8103) reads that database and serves `/scores/latest`, `/alerts` and `/history` to the dashboard.

**Checks and rules.** For each node-minute V14 evaluates, in priority order:

| Check | What it detects | Example alert reason |
| --- | --- | --- |
| Rarity (from V10/V13) | A metric far outside that node's normal range | "stalled_io_10m 0.153" with a suggested check for hung processes |
| Resource limits | Memory, disk or CPU close to capacity | "RESOURCE OVERLOAD: memory_used_pct_mean" |
| Memory surge | Memory rising fast while the node is not computing | "rise of 19.0 points (limit 10): memory rising fast with no job computing" |
| Left job | Activity that continues on a node after its Slurm job has ended | — |
| Time-to-exhaustion | Linear projection of memory or disk to a limit, over horizons of 30 min (3-minute idle trend), 60 min, or 24 h (disk) | "memory_used_pct_mean reaches 95% in ~29 min (+2.41/min)" |
| Pressure stall (PSI) | Processes stalled on CPU, I/O or memory | "CPU CONTENTION: psi_cpu" |
| File-descriptor leak | Allocated descriptors rising steadily | "fd_alloc (file-descriptor leak) 15808" |
| Monitoring health | Missing collectors or scrapes | "failed_collectors 2" |

The first check that fires becomes the alert type; all checks that fired are listed in `rules_fired`. The stored `anomaly_score` is the health score divided by the check's limit, so a minute is anomalous when any score reaches 1.0. Each alert carries a `suggested_check`, for example `ps aux --sort=-rss | head` for a memory surge.

**Known limits** (from the code, confirmed on live data in Section 7.9):

- the file-descriptor *exhaustion* forecast cannot fire, because `node_filefd_maximum` is not fetched; only the leak-slope rule works;
- one pressure-stall limit (0.10) applies to every node, although a per-node fitting function (`fit_psi_limits()`) exists, which produces persistent I/O-stall flags on compute001;
- "not computing" means CPU busy (excluding I/O wait) below 20%, so a light job counts as idle for the memory-surge and forecast rules;
- the expected-collector list must be rebuilt after any node_exporter change, or V14 reports missing collectors (the constant "failed_collectors 2" on the head node).

# 6. Experimental Setup

## 6.1 Experimental Design

This study adopts a staged experimental design to investigate the suitability of machine-learning-based anomaly detection for monitoring resource behaviour in a High-Performance Computing (HPC) environment. The experimental approach combines retrospective analysis of collected cluster telemetry, comparative evaluation of unsupervised anomaly-detection algorithms and operational validation of the deployed monitoring system.

The first component involves a retrospective comparative experiment using the prepared one-minute telemetry dataset collected from the three compute nodes. Six unsupervised anomaly-detection algorithms were trained on a chronological training partition and evaluated against subsequent validation and testing observations, using a consistent feature representation and training protocol. Their training times and the proportions of observations designated as potential anomalies were examined to support an initial comparison of their suitability for the monitoring application.

The second component examined resource behaviour under the workload conditions recorded during the monitoring period. These conditions include extended low-activity periods, a user-confirmed stress-test activity on 21 October 2026, and benchmark executions involving ASCOT5, DFTB+, HPCC and HemelB between 28 and 31 October 2026. This analysis provides workload context for interpreting the anomaly scores generated by the candidate models. These workload annotations are not treated as verified hardware-failure labels.

The third component was the operational validation of the deployed monitoring system during normal workloads and controlled resource-stress scenarios: CPU contention, memory pressure and leaks, file-descriptor exhaustion, disk filling, network degradation and MPI stalls (Sections 6.6, 6.7 and 7.9). Elevated CPU temperature could not be tested, because the virtual machines expose no temperature sensors. The objective was to establish whether the system identifies abnormal behaviour, and warns before failures, while minimising alerts during legitimate workloads.

The comparative model experiment, the historical workload analysis and a retrospective evaluation against the seven registered cluster events were completed:

- the 21 October stress test on three nodes;
- the 26 October journald watchdog failure;
- the 31 October exporter failures on three nodes.

Alongside them, the static-threshold policy, Isolation Forest and an LSTM forecaster were compared on identical held-out test minutes, and the dashboard's alert engine was replayed on the same period to validate grouping and cooldown (Chapters 7 and 8).

The November fault-injection experiments (2–11 November 2026) were run on the cluster and are recorded in a labelled event register (Section 6.7). Three further held-out experiments were run on 29 November 2026 against the deployed system with every model locked; their protocol and results are in Section 7.9.

The evaluation distinguishes between anomaly designation and verified anomaly detection. An observation receiving an anomaly flag indicates that its resource measurements deviate from the patterns learned during training; it does not, by itself, establish that a hardware failure has occurred. Precision, recall, F1-score and false-positive rate require observations with reliable ground-truth labels. Where such labels were available from controlled experiments, they were used to evaluate detection alongside operational measures: detection latency, warning time before failure and alert frequency.

This staged design allows the study to examine both the statistical behaviour of candidate anomaly-detection algorithms and the practical requirements of operating an inference service within an HPC monitoring environment.

## 6.2 Experimental Workload Conditions

The workload observations used in the study include low-activity operating periods, a user-confirmed stress-test activity on 21 October 2026, and recorded benchmark executions between 28 and 31 October 2026. The benchmark applications represented in the telemetry-alignment dataset are ASCOT5, DFTB+, HPCC and HemelB. The alignment dataset contains 39 job-node records representing 21 unique Slurm jobs. These workload records provide context for interpreting resource utilisation and model flags; they are not ground-truth hardware-failure labels.

For the 21 October stress-test analysis, the telemetry inspection window was defined as 19:15–20:00 UTC, with 30-minute periods before and after it used for comparison. The exact execution start and completion times were not independently established. Accordingly, the inspection period is used for descriptive comparison and must not be presented as a verified execution interval.

For benchmark analysis, Slurm execution records and participating node identifiers were aligned with the corresponding monitoring observations. Where one Slurm job used multiple compute nodes, separate job-node records were retained. This distinction is important when calculating workload counts and when interpreting application-level averages.

## 6.3 Identical-Test-Data Protocol

To compare detectors fairly, every detector is scored on the **same held-out test minutes**: the report's test partition from 29 October 2026, 21:36 UTC, to 31 October 2026, 23:59 UTC. That is 9,072 compute-node minutes, about 2.1 days on three nodes. No threshold, hyperparameter or rule was adjusted after looking at these minutes.

| Detector | What was fitted, and on what | Decision threshold |
| --- | --- | --- |
| Static thresholds | Nothing (fixed dashboard policy, Table 6.10) | Fixed limits |
| Isolation Forest V6 (report model) | 17 features, 300 trees, all rows of the training partition (before 27 Oct 19:12) | 99th percentile of training scores (0.6461 in this re-run; 0.6454 in the saved model) |
| Isolation Forest V7 (dashboard) | 28 features, clean training rows | 99th percentile per node |
| Isolation Forest, workload-aware baseline | 17 features; training and validation partitions, *including healthy benchmark and workload minutes as normal*, excluding registered events | 99th percentile of the fitted rows (0.6392) |
| LSTM forecaster, workload-aware baseline | Same rows as the workload-aware Isolation Forest | 99th percentile of fitted residual scores (3.307) |

The **workload-aware baseline** follows the supervisor's recommendation to include successful, demanding workloads in the normal baseline. The benchmark runs of 28–29 October (validation period) and the user workload bursts of 26–27 October are treated as normal behaviour, not as anomalies.

Each test minute is assigned to one of four **contexts**, using the labels in `labels_1min_v6`:

| Context | Definition | Test minutes |
| --- | --- | --- |
| Registered event | Inside a registered event window (`operational_event_window`) | 53 |
| Healthy workload | A benchmark job or a recorded workload burst, outside any event | 198 |
| Normal / idle | Everything else before 31 October 10:03 UTC | 6,350 |
| Post-restart regime | Minutes after the 31 October 10:03 exporter restarts, when the monitoring stack stayed degraded (Section 7.7) | 2,471 |

A "typical day" means the period *before* the exporter restarts: 1.52 days containing benchmark runs and ordinary use. Alerts per day are reported with the dashboard's own policy: 2-minute persistence and a 30-minute per-node cooldown.

## 6.4 Comparative Model Evaluation Protocol

The six candidate algorithms were evaluated using a common chronological dataset and a consistent preprocessing sequence. Algorithms sensitive to feature scale—One-Class SVM, Local Outlier Factor, PCA, Gaussian Mixture Model and the Autoencoder—used standardisation fitted on training data and applied to validation and testing data. Isolation Forest was trained on the unscaled model feature matrix.

After temporal feature construction and removal of rows with unavailable one-hour history, the six candidate models were fitted to the 42,152-observation training matrix. This is the retained training matrix size; the original chronological training partition contained 42,332 observations.

The comparative evaluation considered model training time and the proportion of validation and testing observations designated as potential anomalies. These designation rates describe the frequency of model flags; they are not measures of detection accuracy. Verified ground-truth labels are required to calculate precision, recall and F1-score.

The testing partition was examined during the model-selection process. It was therefore not preserved as a fully independent final evaluation set. This limitation is considered when interpreting the comparative results in Section 7.2.

## 6.5 Normal-Workload Validation

Normal-workload validation examined whether the models stay quiet during routine operation and legitimate, demanding workloads. This matters because intensive CPU, memory, disk or network activity is not evidence of a fault: legitimate applications produce resource patterns that differ substantially from the low-activity training baseline.

Two sets of healthy workloads were used:

- **October benchmark runs** (ASCOT5, DFTB+, HPCC, HemeLB and MPI diagnostics, 28–31 October), aligned with telemetry through their Slurm execution intervals and used in the offline comparison (Sections 7.5–7.6);
- **a held-out demanding job** (`HO-HEALTHY-01`, 29 November): 8 CPU workers, 2 memory workers using 40% of RAM and 1 disk worker for 40 minutes, run as Slurm job 670 while the deployed system was live and locked (Section 7.9).

For each run, the workload, nodes, job start and end, telemetry, model scores, flags, incidents and notifications were recorded. Benchmark annotations are workload context and are never used as failure labels; any alert raised during a run that completed successfully is counted as a false alarm.

## 6.6 Controlled Anomaly Injection

Controlled injections tested whether the monitoring pipeline responds to specific resource-stress and failure conditions. Each experiment was recorded with its target node, start and end times, failure time where a failure occurred, observed impact and recovery (Section 6.7). For the held-out experiments, the models were fingerprinted before the injections and the experiments were run on separate nodes, so that every alert could be attributed to one injection.

**Table 6.1: Controlled anomaly-injection scenarios and the experiments that covered them.**

| Scenario | Condition created | Relevant telemetry | Experiments (Table 6.2) |
| --- | --- | --- | --- |
| CPU contention | Sustained or bursty processor demand; oversubscription | CPU utilisation, load per core, running processes, CPU pressure stall | INJ-001, NOV-CPUOVER-01, FI-01, FI-02, ANOM-01 |
| Memory pressure and leaks | Sustained allocation, gradual leaks and out-of-memory kills | Memory used %, one-hour memory change, memory pressure stall | NOV-CPUMEM-01, NOV-OOM-01, NOV-MEMLEAK-01, FI-03, **HO-MEMLEAK-01** |
| File-descriptor exhaustion | Descriptor leak until the process limit | Allocated file descriptors | NOV-FD-01, **HO-FDLEAK-01** |
| Filesystem and storage | Root filesystem filling; heavy shared-storage writes; NFS metadata storm | Root filesystem used %, disk I/O, blocked processes, I/O pressure stall | NOV-FS-01, NOV-SEGV-01, NOV-NFS-01 |
| Network degradation | Packet loss towards the NFS server | TCP retransmissions, network throughput | NOV-NET-01 |
| Busy but not progressing | One MPI rank paused while peers spin | Peer CPU and network asymmetry | NOV-MPI-01 |
| Healthy demanding workload (control) | Successful heavy job | All of the above | **HO-HEALTHY-01** |
| High CPU temperature | Not performed | — | None: the KVM guests expose no temperature sensors (`hwmon` collector fails on every scrape) |

Experiments in bold are the held-out experiments evaluated against the locked, live system in Section 7.9.

**Safety.** Every injection had a defined resource limit, a maximum duration and a recovery procedure. The held-out memory leak set its own out-of-memory priority to the maximum (`oom_score_adj = 1000`), so that the kernel killed the leak rather than a system service, and the node stayed up throughout. The procedure and scripts are in `Fault Injections/scripts/held_out_2026-11-29/`.

## 6.7 November Fault-Injection Register

The controlled experiments of 2–11 November 2026 were consolidated from the fault-injection report and Slurm records into a labelled event file, `data/events_november_2026.csv`. It uses the same structure as the October event file, with columns for affected nodes, start, end, observed impact, recovery and verification status. None of these events was used to select features, thresholds or hyperparameters.

**Table 6.2: November 2026 fault-injection and stress experiments.**

| ID | Affected node(s) | Start – end (UTC) | Observed impact | Recovery | Evidence |
| --- | --- | --- | --- | --- | --- |
| INJ-001 | compute003 | 2 Nov 17:33:59 – 17:39:59 | 2 CPU stress workers, 360 s | Workload ended; exit code 0 | Slurm job 35 |
| NOV-NET-01 | compute001 → headnode | 4 Nov 20:46 – 20:48 | 10% outbound packet drop; NFS retries; 5–9 s application pauses | Rule removed | Progress report |
| NOV-CPUMEM-01 | not resolved | 4 Nov 21:28 – 21:38 | 4 cores at 100%, ~90% of 16 GiB RAM | Not recorded | Progress report |
| NOV-FS-01 | headnode | 4 Nov 23:43 – 23:45 | 40 GB write; root filesystem 53% → 94% | Not recorded | Progress report |
| NOV-FD-01 | compute003 | 5 Nov 15:42 – 15:52 | File-descriptor leak to ~1,022 handles; process crashed | Process ended; node up | Progress report |
| NOV-OOM-01 | compute002 | 5 Nov 18:36 – 18:42 | 3 GB cgroup limit exceeded; process killed | Process ended | Progress report |
| NOV-MPI-01 | all compute nodes | 5 Nov 20:31 – 20:48 | Rank paused on compute002; peers at 100% CPU, network 0 bit/s; Slurm still RUNNING | Manual `scancel` | Progress report |
| NOV-MEMLEAK-01 | compute003 | 6 Nov 22:37 – 22:40 | ~200 MB per 10 s up to ~3,000 MB; process killed | Process ended | Progress report |
| NOV-CPUOVER-01 | compute001 | 6 Nov 23:00 – 23:10 | 16 workers on 8 cores | Workload ended | Progress report |
| NOV-SEGV-01 | compute002 | 6 Nov 23:42 – 23:43 | 10 MB writes every 3 s, then SIGSEGV | Process ended | Progress report |
| NOV-NFS-01 | all compute nodes | 6 Nov 23:59 – not recorded | NFS metadata storm; >7.4 M segments in 2 min; D-state processes; cluster lock-up | Not recorded | Progress report |
| FI-01 | compute001 | 11 Nov 07:38:21 – 07:40:22 | 2 workers at 70% for 120 s | Workload ended | Slurm step 185.1 |
| FI-02 | compute002 | 11 Nov 12:46:27 – 12:48:27 | 2 workers at 70% for 120 s | Workload ended | Slurm job 192 |
| FI-03 | compute001, compute003 | 11 Nov 16:59:05 – 17:01:06 | 8 GiB memory worker per node for 120 s | Workload ended | Slurm job 196 |
| ANOM-01 | compute002 | 11 Nov 19:01:09 – 19:03:20 | 2 bursts of 4 workers at 80% | Workload ended | Slurm job 198 |

**Evaluation of these events.** The plan was to export the November telemetry and score it with the frozen models. By the time of the evaluation, Prometheus's 10 GiB size limit had removed all telemetry before about 18:00 UTC on 6 November, so the seven experiments of 2–5 November could no longer be scored from the cluster. The evaluation therefore concentrated on three **held-out experiments** run on 29 November 2026 against the deployed system with every model locked (`HO-*` rows in the register, Section 7.9). For every event the evaluation reports the first warning, the failure time, the warning time and the time at which the administrator was notified.

## 6.8 Evaluation Metrics

The study uses three groups of metrics, one for each capability, plus operational measures. TP, FP, FN and TN are counted per one-minute observation against the registered-event label (Section 4.8), unless stated otherwise.

**Detection metrics.**

\[\mathrm{Precision}=\frac{TP}{TP+FP}\qquad \mathrm{Recall}=\frac{TP}{TP+FN}\qquad F1=\frac{2\,\mathrm{Precision}\cdot\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}}\qquad \mathrm{FPR}=\frac{FP}{FP+TN}\]

- **PR-AUC (average precision).** The area under the precision–recall curve as the threshold varies. A random detector scores the positive prevalence (0.006–0.008 on the real test data), so PR-AUC is reported relative to that chance level.
- **ROC-AUC.** The probability that a randomly chosen positive minute scores higher than a randomly chosen negative one (0.5 = chance, 1.0 = perfect).
- **Event detection.** An event counts as detected if an alert confirmed by 2-minute persistence *starts* between 30 minutes before the event and 15 minutes after its window ends. The **first-alert offset** is the alert start minus the event's recorded start; a negative value means the alert came first.

**Forecasting metrics.**

- **Forecast skill** = 1 − MAE(model) / MAE(persistence), where the persistence forecast assumes the next value equals the current one. Positive skill means the model forecasts better than "no change".
- **MAPE.** The mean absolute percentage error, used for the ARIMA model.

**Failure-prediction metric (synthetic dataset only).**

- **Administrator response time.** The time from the first warning to the recorded `failure_start`. A warning is useful if this time is at least 60 minutes.

**Operational (alert-burden) metrics.**

- **Raw flagged minutes per day.** Every minute above threshold.
- **Confirmed minutes.** Minutes after 2-minute persistence.
- **Episodes.** Separate runs of confirmed alerts per node and event type.
- **Notifications.** Episodes that would send a message after the 30-minute per-node cooldown.
- These counts are reported per *typical cluster-day* (three compute nodes) and per node per hour.
- **Healthy-workload flag rate.** The share of benchmark or burst minutes flagged.

## 6.9 Reproducibility Protocol

Another researcher can reproduce every result in this report from the repository (`KamoMacena/HPC-Predictive-Monitoring`) and the analysis package. The table lists the settings that matter.

| Item | Setting | Where defined |
| --- | --- | --- |
| Cluster | 1 head node (4 vCPU, 7.8 GiB) and 3 compute nodes (8 vCPU, 15 GiB each); KVM guests; Ubuntu 22.04.5; Slurm 21.08.5; NFS 4.2 shared storage | Section 3; `System Information/` |
| Collection | Prometheus, global `scrape_interval: 15s`; Node Exporter on port 9100 on all four nodes; 27 metric families; HTTP API `query_range`, 5 s query step, deduplicated to scrape timestamps | `prometheus.yml`; `HPC_Data_Collection_Methodology_v1.md` |
| Cleaning | Deduplication on (node, series, timestamp); counter resets set to unavailable; gaps over 20 s suppress rates; unavailable values never set to zero; local and NFS filesystems separated | `HPC_Feature_Engineering_DuckDB_v6.ipynb` |
| Features | One-minute mean/min/max/std/p95; 17 model features for V6 (Table 4.2), 28 for V7; log1p and clipping as listed | Same notebook; `model_input_1min_v6.parquet` |
| Labels | Rules in Section 4.8 | `labels_1min_v6.parquet`, `events.csv`, `benchmark_execution_markers_v6.parquet` |
| Split | Chronological by minute: train < 27 Oct 19:12; validation < 29 Oct 21:36; test after (70/15/15) | Section 6.3 |
| Isolation Forest V6 | `n_estimators=300`, `max_samples='auto'`, `max_features=1.0`, `bootstrap=False`, `random_state=42` | `Isolation Forest.ipynb`; `analysis/real_eval.py` |
| Isolation Forest V7 | 28 features; per-node threshold at the 99th percentile of clean training scores | V7 notebook |
| LSTM residual detector | Look-back 30 min; 1 LSTM layer of 48 units; linear head added to the last value; Huber loss; AdamW (lr 5e-4); batch 512; 10 epochs; RobustScaler | `analysis/real_eval.py` |
| Synthetic models | Isolation Forest: 150 trees, `max_samples=0.8`; LSTM: 12-step look-back, 64 units; thresholds at the 99th percentile of August normal scores | `models/V5 model/01–05` |
| Thresholds | 99th percentile of normal fitting scores; never tuned on test data | Section 5.1 |
| Alert policy | Persistence 2; cooldown 30 min; staleness 120 s; static limits as in Table 5.1 | `dashboard/backend/app/config.py` |
| Deployment | FastAPI inference services (systemd, loopback, API key); dashboard backend polls the V7, V8 and V14 services every 5 s | Sections 5.8, 5.10 |
| Held-out validation | Model files fingerprinted (MD5) before the experiments; live scores, incidents and e-mail log exported read-only | Section 7.9; `Fault Injections/scripts/held_out_2026-11-29/` |
| Randomness | All seeds 42 | All scripts |

**Limits of the virtualised environment.**

- The guests expose no `hwmon` sensors, so CPU temperature, fan speed, power, DIMM health and SMART disk data are not observed. No result in this report claims detection of such hardware faults.
- CPU frequency and physical topology are hidden by the hypervisor.
- Contention from other virtual machines on the same host cannot be measured from inside a guest.

# 7. Results and Findings

## 7.1 Exploratory Data Analysis

This section presents the exploratory findings obtained from the monitoring data. It examines resource behaviour during the recorded stress-test inspection window, differences between benchmark workload profiles, temporal workload patterns identified through exploratory clustering, and the quality of the derived telemetry datasets.

### 7.1.1 Resource Behaviour During the Stress-Test Period

A focused analysis was conducted to examine the behaviour of the three compute nodes during a user-confirmed stress-test activity on 21 October 2026. The purpose of this investigation was to understand how resource utilisation changed around the activity and to identify the extent to which the workload affected the monitored compute nodes. This analysis provides additional context for interpreting the resource patterns observed in the telemetry dataset.

The investigation considered three periods: a 30-minute period before the inspection window (18:45–19:15 UTC), a 45-minute inspection window (19:15–20:00 UTC), and a 30-minute period after the inspection window (20:00–20:30 UTC). These periods were compared across compute001, compute002 and compute003 using the 15-second telemetry dataset. The comparison covered eight resource metrics: CPU utilisation, memory utilisation, system load, disk read throughput, disk write throughput, disk I/O time, network receive throughput and network transmit throughput.

The analysis indicated elevated resource activity during the inspection window, particularly in CPU, memory and disk-related measurements. Comparing the observations before, during and after the inspection window provided a basis for examining changes in resource behaviour across the three compute nodes. The post-inspection period was also included to observe whether resource utilisation moved towards the levels recorded before the inspection window.

The stress-test activity requires an important distinction when interpreting these results. Although the user confirmed that a stress test took place on 21 October, its exact execution start and completion times were not independently established. Therefore, 19:15–20:00 UTC represents the selected inspection window used for the telemetry comparison, rather than a verified record of the precise execution interval. The event register later derived each node's onset from the 15-second telemetry (19:23:58–19:46:28 UTC on compute002; from 19:34 on compute001 and compute003); these register times are used in Section 7.7. The observed resource changes can consequently be discussed in the context of the confirmed stress-test activity, but individual changes within this window cannot all be attributed conclusively to the test.

Furthermore, this event was retained as a workload annotation and was not used as a ground-truth hardware failure label. The purpose of the analysis was to characterise resource behaviour under an elevated workload, not to classify the stress test as a system failure. This distinction is important for the subsequent machine-learning experiments, where workload-induced resource utilisation must be distinguished from abnormal behaviour associated with genuine failure conditions.

The comparison therefore provides a reference for understanding how the compute nodes behave during a known period of increased workload activity. It also supports the interpretation of subsequent anomaly-detection results by providing workload context for resource fluctuations that might otherwise be incorrectly interpreted as evidence of a system fault.

**Table 7.1: Comparison of compute-node resource behaviour during the low-activity baseline and the 21 October 2026 stress-test inspection window.**

| Period | Compute node | Observations | CPU mean (%) | CPU P95 (%) | Memory mean (%) | Memory P95 (%) | I/O wait mean (%) | I/O wait P95 (%) | Disk write mean (MiB/s) | Disk I/O time mean (%) | Network RX mean (MiB/s) | Network TX mean (MiB/s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Low-activity baseline | compute001 | 8,594 | 0.0223 | 0.0271 | 2.6708 | 2.7173 | 0.0013 | 0.0063 | 0.0051 | 0.0137 | 0.0007 | 0.0009 |
| Low-activity baseline | compute002 | 8,594 | 0.0199 | 0.0250 | 2.6252 | 2.6807 | 0.0027 | 0.0062 | 0.0045 | 0.0244 | 0.0003 | 0.0008 |
| Low-activity baseline | compute003 | 8,594 | 0.0187 | 0.0208 | 2.6229 | 2.6830 | 0.0021 | 0.0042 | 0.0047 | 0.0202 | 0.0004 | 0.0008 |
| Stress-test inspection | compute001 | 45 | 6.9965 | 43.1994 | 3.7838 | 2.9397 | 1.8684 | 13.5505 | 15.1385 | 5.6985 | 0.0072 | 0.0010 |
| Stress-test inspection | compute002 | 45 | 12.5969 | 53.3594 | 4.0383 | 2.9401 | 1.5402 | 5.5531 | 18.2547 | 5.3671 | 0.0083 | 0.0009 |
| Stress-test inspection | compute003 | 45 | 6.7496 | 40.9148 | 3.8443 | 2.8851 | 1.5298 | 6.5854 | 18.1553 | 5.2384 | 0.0068 | 0.0008 |

Note: The low-activity baseline covers 18–23 October 2026, excluding the approximate stress-test inspection window. The stress-test inspection window covers 21 October 2026, 19:15–20:00 UTC. Each stress-test node has 45 one-minute observations. Disk I/O time is the aggregated disk I/O time percentage feature.

### 7.1.2 Benchmark Workload Characteristics

An additional exploratory analysis was conducted to investigate how different benchmark applications influenced resource utilisation across the three compute nodes. Unlike the earlier stress-test investigation, which focused on a specific period of elevated resource activity, this analysis examined recorded benchmark executions performed between 28 and 31 October 2026.

The purpose was to establish whether different applications exhibited distinct resource-utilisation patterns and whether these patterns were consistent across compute001, compute002 and compute003. This investigation also provides workload context for interpreting unusual resource measurements in the collected telemetry, particularly where intensive benchmark activity may produce behaviour that differs considerably from the low-activity baseline.

#### 7.1.2.1 Benchmark execution records and telemetry alignment

The benchmark analysis used the prepared benchmark-to-telemetry alignment dataset, which contained 39 job-node records representing 21 unique Slurm jobs. The records covered four benchmark applications: ASCOT5, DFTB+, HPCC and HemelB.

The distribution of job-node records was as follows:
**Table 7.2: Distribution of benchmark job-node records by application.**

| Benchmark application | Job-node records | Unique compute-node coverage |
| --- | --- | --- |
| ASCOT5 | 4 | compute001 and compute002 |
| DFTB+ | 8 | compute001, compute002 and compute003 |
| HPCC | 12 | compute001, compute002 and compute003 |
| HemelB | 15 | compute001, compute002 and compute003 |
| Total | 39 |  |

The distinction between job-node records and unique jobs is important because a single multi-node Slurm job can generate separate alignment records for each participating compute node. Consequently, the 39 records should not be interpreted as 39 independent benchmark executions.

Benchmark execution timestamps and node identifiers were used to align the recorded workloads with the corresponding telemetry observations. Resource measurements were examined during benchmark execution, with corresponding pre-execution and post-execution measurements retained for recovery analysis.

#### 7.1.2.2 Resource utilisation across benchmark applications

The initial comparison examined the average resource utilisation associated with each benchmark application. The analysis considered CPU utilisation, memory consumption, I/O wait, disk-write throughput and network traffic.

**Table 7.3: Average resource utilisation associated with recorded benchmark applications.**

| Application | Job-node records | CPU mean (%) | Memory mean (%) | I/O wait mean (%) | Disk write mean (MiB/s) | Network RX mean (MiB/s) | Network TX mean (MiB/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ASCOT5 | 4 | 14.8683 | 3.1714 | 0.2034 | 0.2397 | 0.0620 | 13.4804 |
| DFTB+ | 8 | 5.3910 | 2.9029 | 0.4638 | 0.1155 | 5.8222 | 5.7387 |
| HPCC | 12 | 76.5621 | 23.5058 | 0.0093 | 0.0194 | 52.7035 | 52.7487 |
| HemelB | 15 | 38.6751 | 2.9104 | 0.0126 | 0.0512 | 2.2483 | 2.2500 |

Note: The values represent averages of the per-job-node resource means recorded during benchmark execution. They are not pooled averages across every individual telemetry observation. Network RX and TX represent received and transmitted network throughput, respectively.

The results reveal different resource-utilisation characteristics across the benchmark applications. HPCC exhibited the highest average CPU utilisation, at approximately 76.56%, alongside the highest average memory utilisation, at approximately 23.51%. It also recorded considerably higher network throughput than the other applications, with average receive and transmit rates of approximately 52.70 MiB/s and 52.75 MiB/s, respectively. Its mean I/O wait and disk-write throughput were comparatively low.

HemelB exhibited an average CPU utilisation of approximately 38.68%, while memory utilisation remained relatively low at approximately 2.91%. Its average network receive and transmit rates were both approximately 2.25 MiB/s. This indicates a resource profile characterised by substantial CPU activity without the comparatively high memory utilisation and network throughput observed during HPCC executions.

DFTB+ exhibited lower average CPU utilisation, approximately 5.39%, and memory utilisation of approximately 2.90%. However, its mean I/O wait was approximately 0.46%, the highest among the four applications. Its average network throughput was approximately 5.82 MiB/s for received traffic and 5.74 MiB/s for transmitted traffic. These measurements indicate that the resource behaviour associated with DFTB+ differed from the predominantly CPU- and network-intensive patterns observed for HPCC.

ASCOT5 recorded an average CPU utilisation of approximately 14.87% and memory utilisation of approximately 3.17%. Its average disk-write throughput was approximately 0.24 MiB/s. The network measurements also showed an asymmetric pattern, with average transmit throughput of approximately 13.48 MiB/s compared with receive throughput of approximately 0.06 MiB/s. This observation should be interpreted in the context of the limited number of ASCOT5 records and the fact that the recorded executions involved only compute001 and compute002.

#### 7.1.2.3 Differences in resource behaviour across compute nodes

A further comparison examined the resource profiles of individual compute nodes during the execution of the same benchmark applications. The results showed that the degree of consistency differed between applications.

HPCC exhibited relatively similar CPU utilisation across the three compute nodes. The average CPU utilisation was approximately 78.20% on compute001, 78.92% on compute002 and 72.57% on compute003. Memory utilisation also showed a comparable pattern, with averages ranging from approximately 22.66% to 24.26%.

HemelB displayed a similarly consistent CPU profile across the three nodes. Average CPU utilisation ranged from approximately 38.17% to 39.04%, while memory utilisation remained between approximately 2.81% and 3.07%.

DFTB+ showed greater variation between nodes. Its average CPU utilisation was approximately 1.88% on compute001, 5.32% on compute002 and 12.75% on compute003. However, the number of aligned records was not equal across these nodes: compute001 contributed two records, compute002 five and compute003 one. The node-level differences must therefore be interpreted with consideration of the unequal observation counts.

ASCOT5 was represented by two job-node records on compute001 and two on compute002, with no corresponding compute003 record. Its results consequently do not support a three-node comparison.

These findings indicate that workload characteristics and node-level resource behaviour should be considered together when interpreting monitoring measurements. A single application-level average may conceal differences between individual compute nodes, particularly where the number of recorded executions is limited or unevenly distributed.

#### 7.1.2.4 Post-benchmark resource behaviour

The analysis also compared resource measurements before, during and after benchmark execution to investigate whether resource utilisation moved towards pre-execution levels once workloads ended.

CPU utilisation generally increased during benchmark execution relative to the corresponding pre-execution measurements. For example, during HPCC executions, compute001 recorded an average CPU utilisation of approximately 0.0679% before execution, 78.1956% during execution and 1.1569% after execution. Compute002 recorded 0.0804%, 78.9226% and 0.0531%, respectively, while compute003 recorded 0.0661%, 72.5681% and 0.3755%.

The memory comparison showed that HPCC executions were associated with substantial increases in memory utilisation. Across the three nodes, the during-execution averages ranged from approximately 22.66% to 24.26%, compared with pre-execution levels of approximately 2.71% to 2.94%. The post-execution measurements moved back towards the respective pre-execution levels.

Other resource measurements did not demonstrate an identical recovery pattern for every application and node. In particular, disk-write throughput sometimes remained elevated after execution or differed between the pre-execution, execution and post-execution periods. This indicates that recovery behaviour should be considered separately for each resource metric rather than assuming that all measurements immediately return to their original levels after a benchmark terminates.

Overall, the benchmark analysis demonstrates that legitimate HPC workloads can produce substantially different resource-utilisation patterns. HPCC was associated with high CPU, memory and network activity, while HemelB showed high CPU activity with comparatively low memory utilisation. DFTB+ and ASCOT5 exhibited different combinations of CPU, I/O and network behaviour.

These findings are relevant to the development of the anomaly-detection component because elevated resource utilisation is not necessarily evidence of abnormal system behaviour. Intensive but legitimate benchmark executions can generate measurements that differ substantially from the low-activity baseline. The benchmark records therefore provide useful operational context for interpreting potential anomalies and for assessing whether the monitoring solution can distinguish expected workload-related activity from other unusual resource behaviour.

The analysis is descriptive and based on the available recorded executions. It does not establish that the observed resource patterns are universal characteristics of the applications, nor does it independently confirm that every post-execution measurement represents complete system recovery.

### 7.1.3 Temporal Workload Patterns and Exploratory Clustering

#### 7.1.3.1 Temporal distribution of workload activity

The chronological distribution of resource activity was examined to understand how workload conditions changed throughout the monitoring period. The dataset was divided chronologically into training, validation and testing partitions to preserve the temporal ordering of observations.

For this exploratory analysis, the training partition contained 42,322 observations, the validation partition contained 6,048 observations, and the testing partition contained 12,093 observations. The training period ended on 27 October 2026 at 19:11 UTC, while the validation period ended on 29 October 2026 at 04:47 UTC. The remaining observations formed the testing period, extending to 31 October 2026 at 23:59 UTC.

The training data exhibited a strong concentration of observations around low resource-utilisation levels. For example, the mean CPU utilisation across the training observations was approximately 0.089%, while median CPU utilisation was approximately 0.015%. Memory utilisation had a mean of approximately 2.674%. The distributions of several resource measurements were highly concentrated near zero, with comparatively few observations exhibiting substantially higher activity.

This distribution is consistent with the workload conditions captured during the monitoring period, which included extended periods of low activity alongside benchmark executions and other periods of increased resource utilisation. The concentration of observations around low-activity conditions is an important consideration for subsequent machine-learning development because less frequently observed workload conditions may be difficult to represent adequately during model training.

#### 7.1.3.2 Exploratory K-Means clustering

To investigate whether the telemetry contained distinguishable workload patterns, K-Means clustering was applied to the 17-feature baseline dataset. The clustering procedure used three clusters, with the K-Means++ initialisation method, 20 initialisation runs and a random state of 42.

Before clustering, the existing selective logarithmic transformations were applied to the relevant skewed resource features. The transformed features were subsequently scaled using RobustScaler. The scaler was fitted exclusively on the training partition and then used to transform the other partitions. K-Means was fitted using the training observations only.

Three clusters were selected to investigate whether the telemetry could be organised into broad low-activity, moderate-activity and higher-activity patterns. These descriptions were treated as provisional interpretations rather than predefined labels because K-Means does not inherently understand workload categories. The clusters were interpreted after examining their resulting resource profiles.

The clustering process produced the following distribution:
**Table 7.4: Distribution of K-Means clusters in the training dataset.**

| Cluster | Observations | Percentage | Preliminary interpretation |
| --- | --- | --- | --- |
| Cluster 0 | 42,209 | 99.73% | Dominant low-activity profile |
| Cluster 1 | 45 | 0.11% | Elevated CPU and network activity |
| Cluster 2 | 68 | 0.16% | Elevated disk and I/O activity |
| Total | 42,322 | 100.00% |  |

The results demonstrate a strongly imbalanced cluster distribution. Cluster 0 contained approximately 99.73% of the training observations, while Clusters 1 and 2 contained only 45 and 68 observations, respectively. This indicates that the majority of recorded compute-node observations shared a relatively similar low-activity resource profile, while a much smaller number displayed different combinations of resource activity.

#### 7.1.3.3 Resource characteristics of the identified clusters

The mean resource measurements associated with each cluster were examined to establish the characteristics distinguishing the three groups.

**Table 7.5: Mean resource characteristics of the K-Means clusters.**

| Resource feature | Cluster 0 | Cluster 1 | Cluster 2 |
| --- | --- | --- | --- |
| CPU utilisation (%) | 0.0625 | 17.2992 | 5.0208 |
| CPU busy excluding I/O wait (%) | 0.0485 | 17.2957 | 4.6896 |
| I/O wait (%) | 0.0140 | 0.0035 | 0.3313 |
| Memory utilisation (%) | 2.6739 | 2.8205 | 2.8439 |
| Load average per core (1-minute) | 0.0088 | 0.1308 | 0.1295 |
| Running processes | 1.0744 | 2.5722 | 1.4632 |
| Blocked processes | 0.0012 | 0.0000 | 0.0404 |
| Disk read (MiB/s) | 0.0000 | 0.0001 | 0.0009 |
| Disk write (MiB/s) | 0.0616 | 0.0310 | 1.4135 |
| Disk I/O time (%) | 0.0401 | 0.0391 | 4.2735 |
| Network receive (MiB/s) | 0.0005 | 4.6003 | 0.9217 |
| Network transmit (MiB/s) | 0.0009 | 1.7332 | 0.2598 |

Note: Values represent the mean of the corresponding resource features within each training cluster. Load values are expressed per core.

Cluster 0 represents the dominant low-activity profile. It exhibits very low average CPU utilisation, low system load and negligible network throughput. Its average memory utilisation is approximately 2.67%. These characteristics are consistent with the low-activity operating conditions that account for most observations in the training dataset.

Cluster 1 is characterised by substantially higher CPU and network activity. Its average CPU utilisation is approximately 17.30%, compared with approximately 0.06% in Cluster 0. It also exhibits higher process activity and network throughput, with mean network receive and transmit rates of approximately 4.60 MiB/s and 1.73 MiB/s, respectively. These characteristics suggest a workload profile involving increased computational and network activity.

Cluster 2 exhibits a different resource-use pattern. Its average disk-write throughput is approximately 1.41 MiB/s, while mean disk I/O time is approximately 4.27%. It also has a higher average I/O wait value and a greater number of blocked processes than the other clusters. These characteristics indicate comparatively stronger disk and I/O activity.

The findings demonstrate that the clusters are distinguished by combinations of resource measurements rather than CPU utilisation alone. In particular, the higher CPU and network activity associated with Cluster 1 differs from the disk- and I/O-oriented behaviour of Cluster 2. Consequently, a workload cannot necessarily be characterised by a single resource measurement.

#### 7.1.3.4 Temporal distribution of the training clusters

The temporal distribution of the smaller clusters was investigated to establish when their observations occurred and whether they were concentrated within particular periods.

The daily cluster distribution for the training partition is presented below.

**Table 7.6: Daily distribution of K-Means clusters during the training period.**

| Date (October 2026) | Cluster 0 | Cluster 1 | Cluster 2 |
| --- | --- | --- | --- |
| 18 | 4,314 | 0 | 3 |
| 19 | 4,320 | 0 | 0 |
| 20 | 4,320 | 0 | 0 |
| 21 | 4,320 | 0 | 0 |
| 22 | 4,320 | 0 | 0 |
| 23 | 4,320 | 0 | 0 |
| 24 | 4,320 | 0 | 0 |
| 25 | 4,319 | 0 | 0 |
| 26 | 4,274 | 27 | 16 |
| 27 | 3,382 | 18 | 49 |
| Total | 42,209 | 45 | 68 |

The temporal distribution shows that the smaller clusters were concentrated towards the later part of the training period. Cluster 1 first appeared on 26 October 2026 at 00:41 UTC and its final training observation occurred on 27 October at 17:37 UTC. Its 45 observations were distributed across the compute nodes, with 18 observations on compute001, 18 on compute002 and 9 on compute003.

Cluster 2 covered a wider time range, from 18 October at 06:55 UTC to 27 October at 17:38 UTC. Its 68 observations were distributed as 31 on compute001, 21 on compute002 and 16 on compute003. Although three observations occurred on 18 October, most of the cluster's observations appeared on 26 and 27 October.

This temporal concentration indicates that the less frequently observed resource profiles were not distributed uniformly throughout the training period. Instead, they appeared more frequently towards the later part of the observed training interval, when the cluster experienced additional workload activity.

#### 7.1.3.5 Cluster assignments during the testing period

Following training, the fitted K-Means model was used to assign clusters to the observations in the testing partition. This provided an opportunity to examine whether the resource profiles identified in the training data were also present in the later monitoring period.

The testing partition contained 12,093 observations, distributed as follows:
**Table 7.7: K-Means cluster distribution during the testing period.**

| Cluster | Observations | Percentage |
| --- | --- | --- |
| Cluster 0 | 11,753 | 97.19% |
| Cluster 1 | 279 | 2.31% |
| Cluster 2 | 61 | 0.50% |
| Total | 12,093 | 100.00% |

The daily distribution further illustrates the changing frequency of the identified workload profiles.

| Date | Cluster 0 | Cluster 1 | Cluster 2 |
| --- | --- | --- | --- |
| 29 October 2026 | 3,378 | 39 | 39 |
| 30 October 2026 | 4,218 | 90 | 12 |
| 31 October 2026 | 4,157 | 150 | 10 |

Cluster 1 increased from 39 observations on 29 October to 90 observations on 30 October and 150 observations on 31 October. Cluster 2, in contrast, decreased from 39 observations on 29 October to 12 on 30 October and 10 on 31 October.

These results indicate that the less frequently observed resource profiles continued to appear during the testing period, although their relative distribution changed over time. In particular, the increase in Cluster 1 observations suggests a greater frequency of the CPU- and network-oriented profile during the final days of the monitoring period.

#### 7.1.3.6 Relationship between cluster assignments and benchmark activity

The testing-period cluster assignments were also compared with the recorded benchmark execution windows. The purpose was to determine whether the less frequently observed resource profiles coincided with known benchmark activity.

The alignment process identified 314 unique telemetry observations overlapping recorded benchmark execution windows. The remaining 11,779 observations occurred outside those windows. The total was deduplicated to avoid counting the same telemetry observation more than once when benchmark execution windows overlapped.

**Table 7.8: Distribution of testing-period clusters inside and outside recorded benchmark execution windows.**

| Observation category | Cluster 0 | Cluster 1 | Cluster 2 | Total |
| --- | --- | --- | --- | --- |
| Outside benchmark windows | 11,525 | 197 | 57 | 11,779 |
| Benchmark-aligned | 228 | 82 | 4 | 314 |
| Total | 11,753 | 279 | 61 | 12,093 |

Among benchmark-aligned observations, 82 were assigned to Cluster 1 and four to Cluster 2. In comparison, 197 Cluster 1 observations and 57 Cluster 2 observations occurred outside the recorded benchmark execution windows.

The application-level comparison showed that HPCC contributed 67 observations to Cluster 1 out of 121 unique HPCC-aligned observations. HemelB contributed 11 Cluster 1 observations and four Cluster 2 observations, while DFTB+ contributed four Cluster 1 observations. The nine ASCOT5-aligned observations were all assigned to Cluster 0. These findings demonstrate an association between some benchmark executions and the less common resource profiles, particularly for HPCC. However, the presence of Cluster 1 and Cluster 2 observations outside recorded benchmark windows indicates that the identified resource patterns cannot be attributed exclusively to benchmark activity. Other workload activity or unrecorded system behaviour may also contribute to these observations.

#### 7.1.3.7 Interpretation and research implications

The exploratory clustering analysis provides evidence that the monitored HPC environment exhibited several distinct combinations of resource behaviour. The dominant cluster represents low-activity operating conditions, while the smaller clusters capture observations associated with increased CPU and network activity or elevated disk and I/O activity.

The pronounced imbalance between the clusters reflects the distribution of workload conditions within the collected dataset. It does not, by itself, establish that the smaller clusters represent hardware faults or system failures. They may reflect legitimate benchmark activity, other workload conditions or unusual resource behaviour that requires further investigation.

The clustering analysis also highlights an important consideration for anomaly detection. A model trained predominantly on low-activity observations may assign high anomaly scores to legitimate but less frequently observed benchmark workloads. This creates a risk of false-positive alerts if workload context is not considered when interpreting model outputs.

The K-Means model produced a silhouette score of 0.9954. Although this indicates strong separation according to the calculated silhouette measure, the score must be interpreted alongside the highly imbalanced cluster distribution. The two smaller clusters contain very few observations, and the silhouette score alone does not establish that the identified workload categories are stable, representative or suitable as ground-truth labels.

Therefore, K-Means was used as an exploratory technique for identifying and describing resource-use patterns rather than as a final anomaly classifier. The resulting cluster profiles provide additional context for the subsequent development and evaluation of the machine-learning-based anomaly-detection solution.

### 7.1.4 Data Quality Findings

The following assessment summarises the observed data-quality outcomes for the raw telemetry extraction, the separate 15-second Pandas-based exploratory feature dataset and the strict 17-feature dataset used for clustering. These results are distinct from the DuckDB model-candidate output sizes documented in Section 4.6.3.

A data-quality assessment was conducted to examine the completeness, consistency and suitability of the collected telemetry for subsequent preprocessing and machine-learning development. The assessment considered the original Prometheus extraction, the derived 15-second feature dataset and the final one-minute model-input dataset. Examining these representations separately is important because the absence of missing values in the raw extraction does not necessarily imply that every derived resource measurement is valid. In particular, several features are calculated from cumulative counters and therefore depend on the availability and validity of consecutive observations.

Completeness of the raw telemetry extraction

The consolidated raw dataset contained 49,616,574 records across the four monitored nodes. A full inspection of its five fields—timestamp, node identifier, metric name, labels and value—identified no missing values, invalid timestamps or non-numeric measurement values. This confirms that the extracted records were structurally complete with respect to the fields required for subsequent processing.

The distribution of records across the monitored nodes was not uniform.

**Table 7.9: Distribution of raw telemetry records across monitored nodes.**

| Node | Raw telemetry records | Percentage of records |
| --- | --- | --- |
| compute001 | 13,061,640 | 26.32% |
| compute002 | 12,789,782 | 25.77% |
| compute003 | 12,789,104 | 25.77% |
| headnode | 10,976,048 | 22.12% |
| Total | 49,616,574 | 100.00% |

The differences in raw record counts should not, on their own, be interpreted as evidence of incomplete monitoring on particular nodes. The long-format dataset contains separate time series for individual metric and label combinations. Consequently, the number of records generated by a node is influenced by the metric series and associated labels exposed by that node, including device, processor and filesystem identifiers. Raw record counts therefore provide an indication of the distribution of extracted telemetry, but they are not a direct measure of scrape completeness.

Furthermore, the absence of missing values in the raw CSV fields does not establish that every metric series contains an uninterrupted sequence of observations. Temporal gaps and counter irregularities must be assessed at the individual time-series level, particularly before deriving resource-activity rates.

Quality of the derived 15-second feature dataset

Following the initial processing of the raw telemetry, the derived 15-second dataset contained 322,560 rows and 106 columns. It represented all four nodes, with 80,640 observations per node. The dataset included engineered CPU, memory, disk, network, filesystem and system-load measurements, together with data-quality indicators.
**Table 7.10: CPU measurement validity in the 15-second exploratory dataset.**


The quality checks identified a small number of observations with invalid or unavailable resource measurements. For the compute nodes, the CPU validity checks produced the following results:
| Compute node | Total observations | Valid CPU observations | Invalid CPU observations |
| --- | --- | --- | --- |
| compute001 | 80,640 | 80,634 | 6 |
**Table 7.11: Model-row quality-check outcomes for the compute nodes.**

| compute002 | 80,640 | 80,633 | 7 |
| compute003 | 80,640 | 80,633 | 7 |

Memory and system-load validity checks identified three observations per compute node that did not satisfy the corresponding quality requirements. The model-row quality indicator also identified a small number of observations that were unsuitable for inclusion in the prepared compute-node data:
| Compute node | Observations passing the model-row quality check | Excluded observations |
| --- | --- | --- |
| compute001 | 80,627 | 13 |
| compute002 | 80,633 | 7 |
| compute003 | 80,629 | 11 |

These results indicate that the large majority of the derived observations passed the applicable quality checks. Nevertheless, retaining explicit quality indicators was important because a structurally present observation may still contain a resource measurement that cannot be reliably derived or interpreted.

An additional observation concerns the initial part of the monitoring period. The first 15-second feature record contained unavailable resource measurements and was not considered suitable for model-row inclusion. This is consistent with the need to establish valid measurement intervals when deriving features from cumulative counters. However, the available results do not establish a single definitive cause for every unavailable value in that initial record.

Quality of the final model-input dataset

The strict 17-feature exploratory dataset contained 60,463 observations and represented the three compute nodes. It covered the period from 18 October 2026 at 00:01 UTC to 31 October 2026 at 23:59 UTC. Quality checks on this prepared dataset identified no missing feature values, infinite values or duplicate node-timestamp observations.

This provides evidence that the final model-input representation satisfied the principal structural requirements for the subsequent model-development stage. Each retained observation contained the complete set of 17 features in the prepared feature matrix, and the node-timestamp combination was unique. The head node was not included in this modelling dataset because the model-development objective focused on the operational behaviour of the compute nodes.

The quality of the final dataset should, however, be interpreted in the context of the filtering and preparation applied during feature engineering. The absence of missing or infinite values in the final model input does not mean that the original monitoring data was entirely free of measurement limitations. Rather, it indicates that observations failing the applicable preparation requirements were not retained in the strict model-input dataset.

Implications for the subsequent analysis

The data-quality assessment provides three important observations for the remainder of the study. First, the raw extraction was structurally complete across its five fields, but temporal continuity still required validation at the metric-series level. Second, the derived 15-second dataset contained a small number of observations that did not satisfy the resource-measurement quality checks. Third, the final strict 17-feature dataset contained no missing values, infinite values or duplicate node-timestamp records.

These observations support the use of the prepared dataset for machine-learning development while emphasising the importance of maintaining quality checks throughout the transformation process. In particular, monitoring gaps, counter resets and unavailable measurements must not be interpreted as genuine zero-resource activity. Treating such conditions explicitly helps reduce the risk of introducing artificial patterns into the feature matrix.

The assessment also establishes an important limitation of the collected data: it represents a specific monitoring period from a small-scale, three-compute-node environment. Although the observations provide a useful empirical basis for investigating resource behaviour and anomaly detection, they do not represent every possible workload condition or failure mode that may occur in larger HPC installations. The subsequent experimental validation is therefore necessary to examine how the developed model responds to controlled conditions that may not be sufficiently represented in the collected operational telemetry.

Overall, the data-quality results indicate that the final prepared dataset was structurally suitable for the modelling experiments, while also demonstrating why quality assessment and conservative handling of unavailable measurements are necessary components of an HPC telemetry-processing pipeline.

## 7.2 Comparative Model Benchmarking Results

The six candidate algorithms were compared using model training time and the percentage of validation and testing observations designated as potential anomalies. The results below are taken from the final V6 model-training notebook and correspond to the DuckDB-based 60,475-row candidate dataset and its model-specific 70/15/15 chronological partition.

Following training, a comparative benchmarking exercise was conducted to examine the computational performance and anomaly-designation behaviour of the six candidate algorithms. Two dimensions of comparison were evaluated: model training time (wall-clock duration of the fitting process) and the proportion of observations designated as potential anomalies in the validation and testing datasets.

Benchmarking Results

**Table 7.12: Comparative model benchmarking results.**

| Model | Training Time (s) | Validation Flags (%) | Testing Flags (%) |
| --- | --- | --- | --- |
| Isolation Forest | 2.46 | 0.90 | 6.74 |
| Local Outlier Factor | 7.27 | 1.71 | 24.99 |
| Gaussian Mixture Model | 4.05 | 1.94 | 25.39 |
| PCA (Reconstruction Error) | 0.06 | 1.98 | 25.61 |
| Autoencoder | 30.28 | 1.75 | 25.87 |
| One-Class SVM | 6.38 | 1.95 | 25.98 |

Source: V6 model training notebook, computed over the chronologically partitioned telemetry dataset.

The results reveal a notable divergence in anomaly-designation behaviour. Isolation Forest designated 0.90% of validation observations and 6.74% of testing observations as anomalous. The remaining five algorithms designated between 1.71% and 1.98% of validation observations and between 24.99% and 25.98% of testing observations—a strikingly consistent range suggesting that these algorithms respond similarly to the distributional shift between the training and testing periods.

The elevated flagging rates observed in the testing period across all models are consistent with a distributional shift in cluster behaviour during the final days of the collection period. If the workload composition, node utilisation patterns or external conditions changed between the training and testing periods, models that learned a tight characterisation of training-period normality would be expected to flag a larger proportion of testing-period observations. The critical operational distinction is that Isolation Forest's flagging rate (6.74%) remained within a range that could plausibly be investigated by an administrator, whereas flagging rates approaching 25% would generate alert volumes that are operationally unmanageable—a condition that contributes to the alert fatigue identified in the HPC operations literature (Tuncer et al., 2017).

PCA recorded the shortest training time (0.06 seconds), reflecting the closed-form eigen decomposition underlying its fitting procedure. The Autoencoder required the longest training time (30.28 seconds), consistent with the iterative gradient-based optimisation process inherent in neural network training.

Model Selection Rationale

Based on the benchmarking results, Isolation Forest was selected for the initial deployment of the anomaly detection system. The selection was motivated by three considerations:

- Operationally viable flagging rate. Isolation Forest's lower designation rate reduces the burden of false-positive investigation, a critical factor for adoption in operational HPC environments.
- Computational efficiency. Its 2.46-second training time and linear-complexity inference permit rapid retraining and real-time scoring within the monitoring pipeline.
- Algorithmic robustness. Isolation Forest's random-partitioning mechanism does not require feature scaling, is relatively insensitive to the curse of dimensionality, and degrades gracefully as feature count increases (Liu et al., 2008).
Acknowledged Limitations of the Selection Process

Several limitations of the benchmarking exercise must be documented transparently.

First, the anomaly-flagging percentages represent the proportion of observations designated as anomalous by each model. They do not constitute measures of detection accuracy, as no verified ground-truth anomaly labels are available against which to compute precision, recall or F1-score. A model that flags fewer observations is not necessarily more accurate; it may simply be less sensitive.

Second, the testing dataset was examined during the model-selection process. Consequently, the testing subset was not retained as a fully independent held-out evaluation set in the strict methodological sense. This was addressed by the held-out validation of Section 7.9, in which fresh experiments were run after every model had been locked.

Third, the hyperparameter configurations for the non-selected models were not exhaustively optimised. It is possible that alternative configurations—particularly different contamination rates, kernel parameters for OC-SVM, or architectural choices for the Autoencoder—could yield more competitive results. The benchmarking exercise provides an initial comparative assessment rather than a definitive ranking.

Isolation Forest is therefore described as the model selected for the initial implementation, rather than conclusively established as the optimal anomaly detection algorithm for HPC telemetry.

## 7.3 Findings from the Model-Development Notebooks (V7, V8, ARIMA)

The V7 and V8 notebooks evaluated the deployed model variants on the real cluster before the identical-data comparison in Section 7.5. Their main findings are summarised here with their original evaluation labels.

**Table 7.13: Findings from the V7 (Isolation Forest), V8 (LSTM) and ARIMA notebooks.**

| Finding | Result | Label used |
| --- | --- | --- |
| Separation of each abnormal operating class from idle | ROC-AUC 0.83–0.95; Mann–Whitney *p* < 10⁻²⁷ | Event, stress, benchmark and burst classes compared with idle |
| Ranking on the held-out test period, compute nodes | ROC-AUC 0.879 (benchmark workload), 0.848 (any unusual activity), 0.720 (registered-event window) | V7 score |
| Per-node threshold calibration (V7) compared with one global threshold (V6) | Event-window sensitivity 0.17 → 0.58; balanced accuracy 0.54 → 0.72 | Registered-event window |
| Coverage | At least one alert in each of the 7 registered event windows and in each of the 29 verified workload runs | — |
| Stability under distribution shift | Isolation Forest flagged 6.7% of test minutes; the other five algorithms about 25% | — |
| Unregistered incident | After the 31 Oct exporter restarts, persistent degradation on compute nodes: lost collectors, ~7× runnable processes, 3× scrape duration | Found by the model; not in the register |
| LSTM V8 residual detector | Balanced accuracy 0.95; Cohen's κ 0.46 (workload anomalies) | Benchmark workload |
| LSTM V8 forecasting, 60-minute horizon | Error 44% lower than persistence (network), 33% (CPU), 27% (load) | — |
| ARIMA(2,1,1), hourly cluster anomaly score | One-step MAPE 5.1%; residuals white noise (Ljung–Box *p* = 0.18) | — |

These results show that the scores rank *unusual activity* well (ROC-AUC 0.85–0.88). The next sections test the harder question the supervisor raised: how well the same scores single out *fault-like events* without alerting on healthy work.

## 7.4 Isolation Forest Score Distribution

![Figure 7.1: Isolation Forest V6 score distribution by operating context, with the 99th-percentile training threshold.](research-report-embedded-images/research-report-figure-01.png)

Figure 7.1 shows the Isolation Forest V6 scores of all 60,475 compute-node minutes, grouped by context:

- **Normal minutes cluster at 0.35–0.45.** The 99th-percentile threshold flags 1.00% of training and 0.79% of validation minutes, as designed.
- **Event minutes and healthy-workload minutes both reach high scores.** Heavy legitimate work is as unusual as a fault on a mostly idle cluster, which is the root of the false-alarm problem examined in Section 7.6.
- **After the 31 October exporter restarts the distribution shifts upwards.** This raises the test flag rate to 6.36% (6.74% in the original run) and reflects a lasting change in the monitoring regime, not random noise.

## 7.5 Three-Model Comparison on Identical Test Data

The static-threshold baseline, Isolation Forest (V6, V7 and a workload-aware variant) and the LSTM residual detector were scored on the **same 9,072 test minutes** (Section 6.3). Table 7.14 reports minute-level classification against the registered-event label. Table 7.15 reports event detection and alert burden.

**Table 7.14: Minute-level detection of registered events on identical test minutes (positive prevalence 0.0058; 0.0080 excluding the post-restart regime).**

| Detector | Precision | Recall | F1 | PR-AUC | ROC-AUC | PR-AUC excluding post-restart | ROC-AUC excluding post-restart |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Static thresholds | 0.011 | 0.019 | 0.014 | – | – | – | – |
| Isolation Forest V6 | 0.012 | 0.132 | 0.022 | 0.017 | 0.729 | 0.033 | 0.799 |
| Isolation Forest V7 (per-node) | 0.019 | **0.585** | 0.036 | **0.038** | 0.715 | **0.067** | **0.804** |
| Isolation Forest (workload-aware) | 0.011 | 0.132 | 0.020 | 0.015 | 0.717 | 0.030 | 0.790 |
| LSTM residual detector (workload-aware) | **0.023** | 0.208 | **0.041** | 0.017 | 0.695 | 0.035 | 0.777 |

**Table 7.15: Event detection and alert burden on identical test minutes.**

| Detector | Events detected (of 7) | Healthy-workload minutes flagged | Idle minutes flagged | Notifications per typical day | …during workloads |
| --- | --- | --- | --- | --- | --- |
| Static thresholds | 0 | 8.1% | 0.11% | 2.0 | 2.0 |
| Isolation Forest V6 | 6 | 62.6% | 3.31% | 21.7 | 7.9 |
| Isolation Forest V7 (per-node) | **7** | 66.7% | 4.58% | 25.7 | 9.2 |
| Isolation Forest (workload-aware) | 6 | 64.1% | 3.53% | 21.7 | 7.9 |
| LSTM residual detector | **7** | **23.7%** | 3.75% | 26.3 | 4.6 |

![Figure 7.2: Static thresholds, Isolation Forest and the LSTM on identical held-out test minutes: (a) event minutes flagged, (b) healthy-workload minutes flagged, (c) notifications per typical day.](research-report-embedded-images/research-report-figure-02.png)

**How to read these numbers.** Minute-level precision is low for every detector: 0.01–0.02 overall, and up to 0.07 for V7 when the post-restart regime is excluded. This is expected rather than a failure of the models:

- **Positives are rare.** Registered events cover only 53 of 9,072 test minutes (0.6%), so a random detector would score PR-AUC ≈ 0.006. The learned detectors reach 2.5–8 times this, and their ROC-AUC is 0.70–0.80.
- **The models detect unusual activity, not faults specifically.** The same scores rank workload anomalies with ROC-AUC 0.85–0.88 (Table 7.13). Most minutes above threshold are therefore healthy-but-unusual work or unrecorded activity, which the event label counts as negatives.
- **Event-level detection is high while minute-level recall is moderate.** Events are short (1–24 minutes), and a detector that alerts in the first one or two minutes has done its operational job even if it does not flag every minute of the window.

**Why the models behave differently.**

- **Static thresholds** test one metric at a time against a fixed limit. The stress test raised the one-minute CPU mean to about 70%, below the 95% limit. The service and exporter failures changed no resource enough to cross a limit. The rules' alerts were CPU saturation during HPCC runs. They are quiet but blind to these faults.
- **Isolation Forest V6** scores each minute against the whole normal history. Any rare combination scores high, so it detects abrupt changes at onset but also flags most benchmark minutes. With only 17 resource features, it missed the journald watchdog failure, which barely changed resource use.
- **Isolation Forest V7** adds monitoring-health and peer-comparison features and a threshold per node. These features let it see the journald failure (1.9 minutes before the recorded start) and the exporter failures. The same features also react to the post-restart monitoring regime, so V7 has the highest recall *and* the highest alert volume.
- **The LSTM residual detector** asks whether each minute was predictable from the previous 30. A job start is unpredictable and is flagged; a running job is predictable and mostly is not. It therefore detects all events while flagging the fewest workload minutes. Its forecasts beat persistence for CPU (11.9%) and network receive (5.7%), but not for sparse disk and I/O counters, which are almost always zero at one-minute resolution.

The most sensitive detector (V7) is **not** automatically the best operational choice. Its recall comes with the highest notification volume. The LSTM gives the best balance between detection and false alarms on this data, while static rules remain necessary for hard limits and availability.

## 7.6 False-Alarm Analysis

**What counts as a false alarm.** An alert during a healthy workload is counted as a false alarm only because the evaluation labels establish that the workload was healthy: a Slurm benchmark run that completed successfully (Section 4.8). Alerts in "idle" minutes are reported separately. In the typical-day period, 75% of Isolation Forest's idle-minute flags coincided with measurable but unrecorded activity, such as CPU above 1%, network above 0.5 MiB/s or disk writes above 1 MiB/s. Such activity occurs in only 3.95% of idle minutes, so these alerts are likely to mark real but unlogged work rather than random noise.

### 7.6.1 Healthy workloads that resemble abnormal behaviour

**Table 7.16: Flag rates during verified, successful benchmark runs, by application (real cluster, all splits).**

| Application | Job-node runs | Minutes | Mean CPU % | Mean memory % | Mean network RX (MiB/s) | Static rules flagged | IF V6 | IF V7 | IF workload-aware | LSTM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HPCC | 2 | 22 | 92.4 | 29.2 | 67.5 | 72.7% | 100% | 100% | 100% | 54.5% |
| HemeLB | 5 | 159 | 66.2 | 2.9 | 0.4 | 0% | 57.2% | 59.1% | 58.5% | 16.4% |
| MPI diagnostics | 1 | 12 | 59.3 | 2.9 | 0.0 | 0% | 58.3% | 100% | 66.7% | 50.0% |
| DFTB+ | 3 | 8 | 6.9 | 2.9 | 4.3 | 0% | 87.5% | 87.5% | 87.5% | 37.5% |
| ASCOT5 | 4 | 5 | 6.0 | 3.0 | 0.0 | 0% | 100% | 80.0% | 100% | 100% |

Each application resembles a fault in a different way:

- **HPCC** saturates CPU, memory and network together, which is exactly what a static CPU rule or a fault detector looks for.
- **HemeLB** runs at about 66% CPU with almost no network traffic, a pattern unlike any idle minute.
- **DFTB+** and **ASCOT5** use little CPU but show I/O-wait or network bursts that the training data rarely contained.

**When in a run the alerts occur.** In the first five minutes of a run, Isolation Forest flagged 84.3% of minutes and the LSTM 50.6%. After the first five minutes the LSTM fell to 6.0%, while Isolation Forest stayed at 51.3% (static rules: 13.5% → 3.4%). Job start-up, when memory, CPU and network all change at once, is the main source of workload alerts. The LSTM stops alerting once a job's behaviour becomes predictable.

### 7.6.2 Alerts per node per hour, before and after persistence and grouping

**Table 7.17: Alert-burden stages per detector over a typical cluster-day (1.52 days before the 31 Oct restarts; three compute nodes).**

| Detector | Raw flagged minutes per day | After 2-min persistence | Episodes per day | Notifications per day (30-min cooldown) | Notifications per node per hour | Reduction from persistence | Reduction from grouping + cooldown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Static thresholds | 15.1 | 8.6 | 2.0 | 2.0 | 0.03 | 43.5% | 76.9% |
| Isolation Forest V6 | 219.3 | 149.5 | 42.8 | 21.7 | 0.30 | 31.8% | 85.5% |
| Isolation Forest V7 | 277.9 | 191.6 | 45.4 | 25.7 | 0.36 | 31.0% | 86.6% |
| Isolation Forest (workload-aware) | 230.5 | 156.7 | 42.1 | 21.7 | 0.30 | 32.0% | 86.1% |
| LSTM residual detector | 187.0 | 85.6 | 49.4 | 26.3 | 0.37 | 54.2% | 69.2% |

Persistence alone removes a third (Isolation Forest) to a half (LSTM) of flagged minutes. Grouping confirmed minutes into episodes, and sending at most one notification per node every 30 minutes, removes a further 69–87%. Without these two stages an administrator would face 150–190 confirmed alert minutes a day from Isolation Forest. With them, the figure is about 22 messages, roughly one every 3 hours per node.

### 7.6.3 Reducing alerts during healthy workloads

**Table 7.18: Notifications per typical day with and without the Slurm-benchmark gate.**

| Detector | Without gate | With gate | During workloads (without → with) |
| --- | --- | --- | --- |
| Static thresholds | 2.0 | 2.0 | 2.0 → 2.0 |
| Isolation Forest (workload-aware) | 21.7 | 17.8 | 7.9 → 2.0 |
| LSTM residual detector | 26.3 | 19.8 | 4.6 → 1.3 |

Two measures were evaluated:

1. **Workload-aware baseline.** The benchmark runs and activity bursts were added to the normal training data, following the supervisor's advice. This barely changed Isolation Forest, because only 205 benchmark minutes exist: too few for the model to learn them as normal. A longer baseline with more successful runs is required.
2. **Slurm-benchmark gate.** While a benchmark job runs on a node, a model alert is shown on the dashboard but notified only if a static or availability rule agrees. This cut workload notifications by 75% (Isolation Forest) and 72% (LSTM) without losing any registered event.

![Figure 7.3: Operating points: notifications per typical day against registered events detected, for threshold quantile q and persistence k.](research-report-embedded-images/research-report-figure-03.png)

Figure 7.3 shows the trade-off between alert volume and detection. The registered events lasted only 1–2 minutes, so persistence longer than 2 minutes misses them by construction. The best balance on this data is the **LSTM at q = 99.5 and k = 2: 12.5 notifications per typical day with all 7 events detected**.

## 7.7 Early-Warning Analysis on the Real Cluster

This section applies the capability distinction of Section 1.6 to each recorded event. Table 7.19 records:

- the type of event (controlled experiment, service incident or independently verified failure);
- the first confirmed anomaly alert and its offset from the recorded onset;
- whether the alert was actionable.

**Table 7.19: Real-cluster events: event type, first anomaly alert, recorded onset, lead time and actionability.**

| Event | Node | Event type | Recorded onset (UTC) | First alert (IF V7 / LSTM) | Lead time (min) | Static rules | Actionable? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Stress test | compute002 | Controlled experiment | 21 Oct 19:23:58 | 19:22 / 19:22 | +2.0 / +2.0 | No alert | Informational: known test |
| Stress test | compute003 | Controlled experiment | 21 Oct 19:34:23 | 19:34 / 19:34 | +0.4 / +0.4 | No alert | Informational: known test |
| Stress test | compute001 | Controlled experiment | 21 Oct 19:34:34 | 19:34 / 19:34 | +0.6 / +0.6 | No alert | Informational: known test |
| Journald watchdog timeout and restart | compute001 | Service incident (confirmed; hardware not implicated) | 26 Oct 13:18:55 | 13:17 / 13:33 | +1.9 / −14.1 | No alert | Yes: check `journalctl` and service health |
| Node Exporter start-up failure | compute001 | Service incident | 31 Oct 10:03:32 | 10:03 / 10:03 | +0.5 / +0.5 | No alert | Yes: port 9100 conflict; restart exporter |
| Node Exporter start-up failure | compute002 | Service incident | 31 Oct 10:03:47 | 10:03 / 10:03 | +0.8 / +0.8 | No alert | Yes: as above |
| Exporter failure, `up = 0` for 15 s | compute003 | Monitoring incident | 31 Oct 10:04:04 | 10:03 / 10:03 | +1.1 / +1.1 | Availability rule: `up = 0` | Yes: verify scrape target |

*Lead time is positive when the alert came before the recorded onset. Leads of 0.4–2 minutes reflect one-minute aggregation of an onset recorded from 15-second samples. They are detections at onset, not forecasts.*

None of the seven events is an independently verified hardware failure, and none showed a measurable precursor in the hours before onset. The October evidence therefore supports:

1. **Anomaly detection at onset.** Every event was flagged within about two minutes by V7 and the LSTM. This makes the dashboard actionable for service and monitoring incidents, because each alert carries the node, time, reason and a recommended check.
2. **Metric forecasting.** The LSTM V8 forecasts CPU, load and network 60 minutes ahead better than persistence (Table 7.13).

It does **not** establish validated 60-minute-ahead failure prediction on the real cluster. Three-to-six-hour warning times were obtained only on the synthetic dataset (Section 7.8) and are not claimed for the real cluster. The real-cluster early-warning results are in Section 7.9.

![Figure 7.4: Real-cluster example: the 21 October stress test on compute002. Both models flag the onset; the static CPU rule does not fire.](research-report-embedded-images/research-report-figure-04.png)

## 7.8 Controlled Benchmark: SCC Synthetic Dataset

The synthetic dataset records exact `failure_start` times for gradual failures. It therefore allows a full test of failure prediction that the October cluster data cannot provide. All models were trained on July, had their thresholds fixed on August, and were evaluated once on September.

**Table 7.20: Synthetic dataset: six detectors on identical September test data.**

| Detector | Precision | Recall | F1 | ROC-AUC | False alarms per day (k = 2) | Incidents detected (of 72) | Failures warned ≥ 1 h (of 36) | Median warning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Isolation Forest** | 0.836 | 0.848 | **0.842** | 0.974 | 4.1 | **72** | **36** | **4.9 h** |
| LSTM forecaster | 0.752 | 0.499 | 0.600 | 0.822 | **0.73** | 60 | 23 | 3.8 h |
| Isolation Forest + LSTM | 0.745 | 0.852 | 0.795 | – | 5.0 | 72 | 36 | 4.9 h |
| Health-limit rules | 0.999 | 0.597 | 0.748 | – | 0.03 | 72 | 29 | 2.1 h |
| Robust IQR statistics | 0.709 | 0.397 | 0.509 | 0.796 | 2.5 | 49 | 17 | 2.0 h |
| CPU ≥ 90% rule set | 0.191 | 0.621 | 0.292 | – | 29.3 | 72 | 29 | 2.7 h |

![Figure 7.5: Synthetic dataset: detection performance and false alarms of six detectors on the held-out September month.](research-report-embedded-images/research-report-figure-05.png)

The main synthetic results:

- **Failure prediction.** Isolation Forest warned of all 36 gradual failures 1.9–8.3 hours before failure (median 4.9 hours, minimum 115 minutes), so the ≥ 60-minute target was met for every failure (Figure 7.7). In the example of Figure 7.6, a disk failure on compute-01 was flagged 6.7 hours before the node failed; the health rules fired 3.8 hours later.
- **Busy versus broken.** A naive CPU ≥ 90% rule alerted on 34.94% of healthy busy readings and produced 29.3 false alarms per day. Isolation Forest alerted on 0.11% of the same readings and the LSTM on 0.003% (Figure 7.8).
- **Alert burden.** With 3-minute persistence and the 30-minute cooldown, Isolation Forest would send 5.5 notifications per day for 12 nodes, 1.7 of them false.
- **Unpredictable failures.** The six rack power losses had no precursor; all were caught at onset by the telemetry-loss rule.

These warning times depend on the synthetic failures building up over 2–9 hours. They show what the method can do when degradation is gradual. They are not a measurement of the real cluster.

![Figure 7.6: Synthetic example: early-warning timeline for a disk failure on compute-01.](research-report-embedded-images/research-report-figure-06.png)

![Figure 7.7: Synthetic dataset: time from first warning to failure for each of the 36 gradual failures, by detector.](research-report-embedded-images/research-report-figure-07.png)

![Figure 7.8: Synthetic dataset: share of healthy busy readings that raised an alert, by detector.](research-report-embedded-images/research-report-figure-08.png)

## 7.9 Held-Out Validation on the Live System (29 November 2026)

Sections 7.5–7.7 tested re-implemented detectors offline on October data. This section tests the **deployed, locked system** on fresh experiments that no model or threshold had seen. It answers the questions an administrator would ask: *did I get a warning before the failure, how long did I have to act, and how many alerts do I receive on a normal day?* All scripts and exported data are in `analysis/` (Evidence B); the procedure is in `analysis/README.md`.

### 7.9.1 Experimental protocol

At 14:27:41 UTC on 29 November 2026, MD5 fingerprints of every deployed model and scoring file were recorded (`analysis/inputs/holdout_2026-11-29/FROZEN_MODELS.txt`). Nothing was retrained or re-thresholded afterwards. At 14:27:53 three experiments started at the same time on three different nodes, so each node's alerts can be attributed to one experiment:

**Table 7.21: Held-out experiments, 29 November 2026 (UTC).**

| Event | Node | What was done | Start | Failure | How the failure time was established |
| --- | --- | --- | --- | --- | --- |
| HO-MEMLEAK-01 | compute002 | Memory leak, 64 MB every 10 s, with no job running | 14:27:53 | **15:08:36**: kernel out-of-memory killer ended the process at 15.8 GB | Kernel log (`oom_compute002.txt`) |
| HO-FDLEAK-01 | compute003 | File-descriptor leak, 43 per second, to the 65,536 limit | 14:27:53 | **14:53:31**: process crashed on "too many open files" | Experiment log exit time |
| HO-HEALTHY-01 | compute001 | Demanding healthy job: 8 CPU, 2 memory (40% RAM) and 1 disk worker for 40 min (Slurm job 670) | 14:27:53 | None. Job completed successfully at 15:07:57 | Slurm accounting |

The two failures are real failures of the faulty process: an out-of-memory kill and a crash at the descriptor limit. In both cases the node itself stayed up, because the node had no swap and the leaking process was made the out-of-memory killer's first target. The healthy job is the "busy but not broken" case: any alert it raises is a false alarm.

### 7.9.2 Results: warning time and response time

**Table 7.22: First warning before each failure, by detector (live scores of the locked models).**

| Detector | Memory leak: first warning | Warning before failure | FD leak: first warning | Warning before failure | Healthy job: flagged minutes | Idle minutes flagged before the experiments |
| --- | --- | --- | --- | --- | --- | --- |
| **V14 detector** | 14:33 (memory surge) | **35.6 min** | 14:33 (FD-leak rule) | **20.5 min** | 40 of 40 (CPU contention) | 0% on compute002/003; 100% on compute001 (pre-existing I/O-stall flag) |
| Isolation Forest V7 | flags every minute | not interpretable | flags every minute | not interpretable | 40 of 40 | 50%, 75% and 100% |
| LSTM V8 warning score | flags every minute | not interpretable | flags every minute | not interpretable | 40 of 40 | 100% on every node |
| Static: memory ≥ 88% (P2) | 15:04 | 4.6 min | — | missed | 0 | 0% |
| Static: memory ≥ 95% (P1) | 15:07 | 1.6 min | — | missed | 0 | 0% |
| Static: CPU ≥ 95% / load ≥ 1.25 | — | — | — | missed | 39 / 37 of 40 | 0% |
| **Administrator: dashboard incident** | **14:34:38** (P2, V14) | **34.0 min** | 14:34:38 (same incident) | 18.9 min | **no incident** | — |
| **Administrator: first e-mail** | **15:06:38** (P1, memory ≥ 95%) | **2.0 min** | 15:06:38 | after the failure | **no e-mail** | — |

Source: `analysis/outputs/holdout_event_detection.csv`. Lead time = failure time − first warning.

![Figure 7.9: Held-out experiments of 29 November 2026. (a) Memory leak: V14 warned 35.6 minutes before the out-of-memory kill and forecast the time to 95% within 2 minutes; the first e-mail arrived 2 minutes before the failure. (b) File-descriptor leak: V14 warned 20.5 minutes before the crash; no static rule covers it. (c) Healthy job: V14 and the static CPU rule flagged it every minute, but no incident or e-mail was raised.](research-report-embedded-images/research-report-figure-15.png)

**A real-cluster early-warning example (mentor point 1).** On compute002, V14 flagged a memory surge at 14:33, five minutes after the leak started. At 14:36 it forecast *"memory reaches 95% in ~29 min (+2.41/min)"*, predicting 15:05; memory actually crossed 95% at 15:07, a forecast error of 2 minutes. The process was killed at 15:08:36. The dashboard incident opened at 14:34:38 and named the node, the metric ("memory rising 19 points, limit 10"), the reason ("memory rising fast with no job computing") and a suggested check (`ps aux --sort=-rss | head`). **An administrator watching the dashboard had 34 minutes to act. An administrator relying on e-mail had 2 minutes.**

This is the first real-cluster result in this project that is an early warning rather than a detection at onset. It is one event, injected and gradual by design. It shows that the deployed system *can* give a useful warning for this failure mode. It does not establish a general warning time for real-cluster failures.

### 7.9.3 What each component contributed (mentor point 4)

- **V14** was the only component that warned early and specifically. It caught both leaks within 5 minutes of their start, gave a time-to-exhaustion forecast for memory, and caught the descriptor leak that no static rule covers.
- **Static rules** were precise but late. They caught the memory leak 1.6–4.6 minutes before failure, missed the descriptor leak entirely, and fired continuously on the healthy job (CPU ≥ 95% for 39 of 40 minutes).
- **Isolation Forest V7** flagged 50–100% of *idle* minutes before any experiment started. Its per-node thresholds are the 99th percentile of October scores. Since the node_exporter collector change of 13 November and later baseline drift, live behaviour no longer resembles October, so its flags carry no information about these events. This confirms its demotion to a drift indicator (`reports/Model_Roles_and_Complementarity.md`).
- **LSTM V8's warning score** was above its threshold on every node, every minute. It cannot be used as an alarm, which is why the dashboard uses only its forecast values. Its forecasts are not stored by the deployed service, so their accuracy during these experiments could not be scored. This is a gap to close (Chapter 11).

The components were therefore not ranked by the number of alerts they raise. V14 raised more per-minute flags on the healthy job than the static rules did, yet it is the only component that delivered a usable warning.

### 7.9.4 Healthy workloads and alerts per day (mentor point 2)

**During the healthy job,** V14 flagged CPU contention every minute and the static CPU and load rules fired almost every minute. Yet **no incident was opened and no e-mail was sent** for compute001. The administrator received no false alarm from this run. The exported logs do not identify which alert-engine rule suppressed it (the Slurm job context or the open incident window).

**Over a normal week the picture is less clean.** Table 7.23 counts what the administrator actually received from 23 to 29 November, a week that included HPL and HPCG benchmark runs.

**Table 7.23: Incidents and notifications received by the administrator, 23–29 November 2026 (live dashboard).**

| Day | Incidents opened | P1 | P2 | Opened during a Slurm job | Incidents e-mailed | E-mails sent |
| --- | --- | --- | --- | --- | --- | --- |
| 23 Nov (from 11:50) | 16 | 3 | 13 | 15 | 1 | 0 |
| 24 Nov | 16 | 4 | 12 | 10 | 3 | 20 |
| 25 Nov | 18 | 1 | 17 | 16 | 1 | 5 |
| 26 Nov | 10 | 4 | 6 | 9 | 4 | 26 |
| 27 Nov | 21 | 4 | 17 | 17 | 4 | 24 |
| 28 Nov | 6 | 0 | 6 | 5 | 0 | 0 |
| **Mean of full days (24–28 Nov)** | **14.2** | **2.6** | 11.6 | **11.4** | **2.4** | **15.0** |

Source: `analysis/outputs/live_alert_burden.csv`.

An administrator in a typical day therefore sees **about 14 incidents on the dashboard and is e-mailed about 2–3 of them** (P1 only). Each e-mailed incident produced several e-mail deliveries (six for incident #259), so the 2.4 incidents correspond to about 15 e-mail deliveries a day.

**Most of these incidents are busy-but-healthy alerts.** 73 of the 90 incidents opened while a Slurm job was running, mostly HPL and HPCG benchmarks. 51 of those were load-type alerts: static CPU saturation (26 overall), V14 resource overload (17) and V14 CPU contention (11). All of these were P2, so none was e-mailed, but they make up most of the dashboard's incident list. Only 4 of the 90 incidents were reviewed and labelled by a person (1 real fault, 2 false alarms, 1 expected test), so the false-alarm *rate* cannot be measured from this week; the counts above are an upper bound on what an administrator has to triage.

**Before the alert engine,** V14 flags a large share of node-minutes (`outputs/v14_minute_flags_by_node.csv`, 22–28 Nov): 86% on the head node (mostly a constant count of two "failed collectors" that follows the node_exporter collector change, and "disk almost full" with the root disk at 84%), 58% on compute001 (mostly a persistent I/O-stall flag), and 15% on compute002 and compute003. The alert engine's persistence, grouping and cooldown turn these into the 14 incidents a day above. The persistent head-node and compute001 flags are known issues (Section 10) and should be fixed at the rule level rather than left to the engine.

### 7.9.5 Notification policy finding (mentor point 5)

The e-mail channel works, and grouping works: both leaks were merged into one incident, and one batch of e-mails was sent for it. But **only P1 incidents are e-mailed**, and V14's early warnings are raised as P2. The 34-minute warning was therefore visible on the dashboard only. The P1 e-mail was triggered by the static memory ≥ 95% rule, two minutes before failure.

Grouping by time window also merged two unrelated faults on two nodes (the memory leak and the descriptor leak) into one incident. That reduces e-mail volume but hides the fact that there were two separate problems.

Two changes follow directly, and neither requires retraining any model:

1. E-mail V14 incidents that carry a time-to-exhaustion forecast under one hour (`v14_predicted_exhaustion`, or a surge with a forecast), with the existing cooldown. On this experiment that would have moved the e-mail from 2 minutes to about 32 minutes before the failure.
2. Group incidents by node and fault type, or by Slurm job, rather than by time window alone.

### 7.9.6 Scope of the November evaluation

Of the fifteen November experiments (Table 6.2), the seven of 2–5 November were not evaluated, because Prometheus's 10 GiB size limit had removed their telemetry before the evaluation was run. The eight experiments of 6 and 11 November predate the V14 live score history (which starts on 22 November). Their only live model scores are from Isolation Forest V7, which on live data flags most idle minutes (Section 7.9.3), so they carry no usable detection information. The evaluation was therefore built on the three held-out experiments of 29 November, which were scored live by the locked, deployed system. That is the stronger test, because no model could have been adjusted to them. All fifteen November experiments remain in the register with their full records.

### 7.9.7 What this validation does and does not show

It shows that, on this four-node cluster and for two gradual failure modes the system has rules for (memory leak, descriptor leak), the deployed system detected the problem within 5 minutes, warned 20–36 minutes before the failure, gave a correct forecast and a usable suggested check, and did not page the administrator for a healthy demanding job.

It does not show:

- a general real-cluster warning time: there were two failure events, both injected;
- behaviour for sudden failures (no precursor), network or storage faults, which were not repeated;
- a low daily alert burden: about 14 dashboard incidents a day during a benchmark week is still high;
- anything about hardware failures: no temperature, power or disk-health sensors exist on these virtual machines.

# 8. Operational Evaluation

This chapter evaluates whether the research models can work as a usable monitoring system. It covers the metrics the system expects, how decisions are made, how scores become notifications, and whether each operational requirement is met. The alert logic is implemented in `dashboard/backend/app/config.py` and `alert_engine.py`. The static-threshold rules are defined in Section 5.2.

## 8.1 Metrics the System Expects

Each compute node is evaluated once per collection cycle. The monitoring and alerting logic expects the following inputs:

**Table 8.1: Metrics expected by the alerting and model components.**

| Group | Metric (as used by the system) | Source | Used by |
| --- | --- | --- | --- |
| Availability | `up` (exporter reachable), telemetry age in seconds, Slurm node state | Prometheus, Slurm | Availability rules, maintenance suppression |
| CPU | CPU utilisation %, I/O-wait %, 1-minute load ÷ CPU cores | `node_cpu_seconds_total`, `node_load1` | Static rules, Isolation Forest, LSTM |
| Memory | Memory used %, one-hour change in memory used | `node_memory_*` | Static rules, Isolation Forest, LSTM |
| Storage | Root filesystem used %, `/scratch` (NFS) used %, one-hour change in root used, disk read/write MiB/s, disk I/O time %, outstanding I/O | `node_filesystem_*`, `node_disk_*` | Static rules, Isolation Forest, LSTM |
| Network | Receive/transmit MiB/s, TCP retransmissions/s, interface errors/s | `node_network_*`, `node_netstat_Tcp_*` | Static rules, Isolation Forest, LSTM |
| Processes | Running processes | `node_procs_running` | Isolation Forest, LSTM |
| Monitoring health | Scrape shortfall, collector failures, scrape duration, peer differences | Prometheus self-metrics | Isolation Forest V7, V14 |
| Pressure and descriptors | Pressure-stall information (CPU, I/O and memory stall rates), allocated file descriptors | `node_pressure_*`, `node_filefd_allocated` | V14 |
| Hardware sensors | CPU temperature, fan speed, power | Not exposed by the KVM guests (`hwmon` empty) | Not used; see Section 10 |



## 8.2 How the Models Make Decisions

Each model turns a vector of metrics into one number and compares it with a threshold fixed before testing:

- **Isolation Forest.** score = −`score_samples`(x); flag if score ≥ τ. In V6, τ is the 99th percentile of training scores (0.6454 in the report model). In V7 (the dashboard integration), τ is the same percentile computed separately for each node.
- **LSTM.** score = RMS of standardised forecast errors; flag if score ≥ the 99th percentile of normal-training scores (3.307).
- **V14.** Every node-minute gets a health score per check (the observed value divided by that check's limit). The minute is anomalous when any check reaches 1; the first rule in priority order becomes the alert, and every rule that fired is listed. Each alert carries the metric, value, normal range, a plain-language reason, a suggested check and, where applicable, a time-to-exhaustion forecast (Section 5.10).

The 99th percentile means that, by construction, about 1% of normal training minutes would be flagged. This sets the false-alarm budget explicitly instead of hiding it in a `contamination` parameter. A model flag is always an **advisory P2** signal: the models cannot raise a P1 on their own, because an anomaly is not proof of a fault. Section 7.9.5 shows the cost of this rule: V14's 34-minute early warning was a P2 and was therefore not e-mailed.

## 8.3 From Score to Operator Alert

Figure 8.1 shows the full decision process; each stage below corresponds to a step in the figure.

![Figure 8.1: Decision process from a telemetry sample to an operator alert, as implemented in the dashboard alert engine.](research-report-embedded-images/research-report-figure-09.png)

1. **Evidence.** For every node and cycle, the engine collects evidence from separate sources. Each item records its source, metric, value, threshold and a one-line summary, and the sources are never combined into a fabricated consensus score. Until 22 November the model sources were Isolation Forest (V7) and LSTM (V8), as replayed in Section 8.5. Since 23 November the sources that can open incidents are availability, static thresholds, Slurm and **V14**; V7 feeds a drift tracker and V8 a forecast summary, and neither opens incidents.
2. **Persistence.** An alert is confirmed only after evidence is present for **2 consecutive cycles** (`persistence_ticks = 2`). A single noisy minute is therefore never sent to an administrator. Availability failures (`up = 0`, Slurm DOWN) bypass persistence and are confirmed immediately.
3. **Priority and reason.** The confirmed alert takes the highest priority present (P1 before P2). Its primary reason is chosen with telemetry evidence listed before model flags. The title follows the format `[P2] compute001: Normalized 1m load 1.92x cores (>= 1.25x)`.
4. **Suggested investigation.** Every event type maps to a ready-to-run diagnostic command (`RECOMMENDED_CHECKS_BY_EVENT`). For example, memory pressure suggests `free -h && ps aux --sort=-%mem | head && dmesg -T | grep -i oom`, and high I/O wait suggests `iostat -xz 1 3`.
5. **Grouping into episodes.** Confirmed alerts are grouped into one *episode* per node and event type (`upsert_alert_episode`). While an episode is active, acknowledged or silenced, repeat detections only increase its `alert_points` count. The episode resolves automatically after three consecutive healthy cycles.
6. **Notification with cooldown.** A notification is sent only when a **new** episode opens, and at most once per node every **30 minutes** (`cooldown_minutes = 30`). The external channels are:
   - a webhook (`ALERT_WEBHOOK_URL`, Slack/Teams-compatible);
   - for P1 episodes, email through Brevo to the configured recipients.

   Each email carries the node, priority, source, summary and recommended check.
7. **Operator actions.** In the Incident Management screen the administrator can acknowledge, silence for 30 minutes, resolve or drain the node.



## 8.4 Missing or Outdated Telemetry and Access Control

Missing data is never treated as healthy:

- telemetry older than 120 seconds marks the node **Stale Telemetry** and raises a P2 alert;
- `up = 0` raises a P1 alert;
- each model integration shows its own freshness in the Models Centre.

Access to the dashboard is protected by invitation-only accounts, email one-time-code sign-in and three roles (`super_admin`, `admin`, `viewer`), with an authentication audit trail. Restricted operations are authorised again on the backend, not just hidden in the interface. The inference APIs additionally require an API key (Section 5.8).

The backend test suite (`dashboard/backend/tests`, 20 tests) covers several of these behaviours:

- typed alert sources;
- stale-telemetry and maintenance states;
- separate Isolation Forest and LSTM evidence;
- suppression of false node alerts when Prometheus is offline.

All 20 tests passed when run for this report.


## 8.5 Validation of Grouping and Cooldown in the Alert Engine

To show that grouping and cooldown work in the real code, the held-out test period was replayed minute by minute through the dashboard's unmodified `SmartAlertEngine`. Static-threshold inputs, Isolation Forest flags and LSTM flags were fed to the engine as V7 and V8 signals, and benchmark minutes were given the Slurm state ALLOCATED. Only input and output were redirected:

- a temporary SQLite database;
- a captured webhook sender;
- a replay clock, so that the cooldown follows telemetry time.

![Figure 8.2: Alert funnel from the dashboard alert-engine replay.](research-report-embedded-images/research-report-figure-10.png)

**Table 8.2: Alert-engine replay on the held-out test period (2.1 days, three compute nodes).**

| Stage | Count | Per day |
| --- | --- | --- |
| Minutes with any evidence (all four sources) | 805 | 383 |
| Confirmed after 2-minute persistence | 471 | 224 |
| Episodes (grouped by node and event type) | 192 | 91 |
| Notifications, no cooldown | 192 | 91 |
| **Notifications, 30-minute cooldown (deployed)** | **72** | **34** |
| Notifications, 60-minute cooldown | 55 | 26 |
| Static thresholds and availability only (30-minute cooldown) | 13 | 6.2 |

The figures above validate each stage of the workflow:

- Persistence removed 41% of alert minutes.
- Grouping turned 471 confirmed minutes into 192 episodes, about 2.5 detections per episode.
- The 30-minute cooldown removed a further 62.5% of messages.
- Every episode carried the node, time, priority, reason and a recommended diagnostic command.

These per-day figures cover the whole test period, including the degraded post-restart regime, which accounts for most of the volume (Section 7.7). On a typical day the expected volume is the figure in Table 7.18. The backend unit tests (20 passed) confirm the same behaviours in isolation.


## 8.6 Operational-Readiness Assessment

Table 8.3 assesses the dashboard against the requirements for a usable alert workflow. Each requirement is marked as *implemented and demonstrated*, *implemented and tested* or *partial*. The evidence column says what supports the rating.

**Table 8.3: Operational-readiness requirements and evidence.**

| Requirement | Expected behaviour | Status | Evidence |
| --- | --- | --- | --- |
| Alert identification | Identify the affected node | Implemented and demonstrated | Every episode and notification carries `node_id` (Figure 8.4; sample notifications below) |
| Timestamp | Show when the alert started | Implemented and demonstrated | Episode `start_utc` and `last_seen_utc`; "Started" time in Incident Management |
| Explanation | Show the contributing metrics or features | Implemented and demonstrated for V14 and static rules; partial for V7/V8 | V14 alerts state the metric, value, limit or normal range, reason and forecast (e.g. "memory rising 19 points, limit 10; memory rising fast with no job computing; reaches 95% in ~16 min", incident #258, 29 Nov). V7/V8 show only score and threshold |
| Investigation guidance | Suggest what to inspect | Implemented and demonstrated | `RECOMMENDED_CHECKS_BY_EVENT` command for each event type; "Recommended Diagnostic Check" panel |
| Notification | Send an external notification | Implemented and demonstrated live | Brevo e-mail for new P1 episodes: 87 deliveries recorded 24–29 Nov with sent timestamps (`analysis/inputs/holdout_2026-11-29/dash_emails.csv.gz`). Gap: P2 early warnings are not e-mailed (Section 7.9.5) |
| Alert grouping | Combine related alerts | Implemented and validated | Episodes per node and event type; 471 confirmed minutes became 192 episodes (Table 8.2) |
| Cooldown | Prevent repeated notifications | Implemented and validated | 30-minute per-node cooldown: 192 → 72 notifications (Table 8.2) |
| Authentication | Restrict dashboard access | Implemented and demonstrated | Invitation-only accounts, email one-time-code sign-in, roles, audit trail; backend authorisation; API keys on model services |
| Telemetry health | Identify missing, stale or unavailable metrics | Implemented and tested | Stale after 120 s (P2); `up = 0` (P1); "Prometheus offline" state; model freshness in the Models Centre; unit tests |
| Maintenance awareness | No alerts for drained or maintained nodes | Implemented and tested | Slurm `DRAIN`/`MAINT` suppresses alerts (unit test) |
| Workload-aware notification | Avoid notifying healthy jobs | Partial | The held-out healthy job raised no incident (Section 7.9.4). Over 23–29 Nov, 73 of 90 incidents opened during Slurm jobs, mostly P2 load alerts on healthy benchmarks; none of those was e-mailed |
| Early warning reaches the administrator | Warn before a failure, with time to act | Partial | V14 incident 34 min before an out-of-memory kill; first e-mail 2 min before (Section 7.9.2) |

**Sample notification payloads**, captured from the alert-engine replay of 31 October test data:

```json
{"text": "*[P2] compute-02: LSTM V8 warning score 3.8461 >= threshold 3.3070*\nLSTM V8 warning score 3.8461 >= threshold 3.3070 | Slurm: IDLE", "priority": "P2", "node_id": "compute-02"}
{"text": "*[P2] compute-01: V7 Isolation Forest anomaly score 0.7046 >= node threshold 0.6392*\nV7 Isolation Forest anomaly score 0.7046 >= node threshold 0.6392 | LSTM V8 warning score 8.1880 >= threshold 3.3070 | Slurm: IDLE", "priority": "P2", "node_id": "compute-01"}
```

**Dashboard evidence.** Figures 8.3–8.6 show the deployed dashboard connected to the cluster on 18 November 2026:

- cluster health and node status;
- the Alerts & Incidents screen, with node, time, priority, reason, supporting evidence, the recommended diagnostic check and operator actions;
- the cluster topology;
- live telemetry with collector health.

![Figure 8.3: Dashboard overview: nodes online, CPU and memory use, integration status, node status and recent alerts.](research-report-embedded-images/research-report-figure-11.jpg)

![Figure 8.4: Alerts & Incidents: node, time, priority and reason; supporting telemetry and model evidence; recommended diagnostic check; acknowledge, silence, resolve and drain actions.](research-report-embedded-images/research-report-figure-12.jpg)

![Figure 8.5: Cluster topology with node state, Slurm state and per-node model status.](research-report-embedded-images/research-report-figure-13.jpg)

![Figure 8.6: Live telemetry per node, with pressure-stall information and collector health.](research-report-embedded-images/research-report-figure-14.jpg)

# 9. Discussion

## 9.1 Interpretation of the Main Findings

**The models detect "unusual", and on an idle cluster heavy work is unusual.** Every learned detector ranked unusual activity well: ROC-AUC 0.85–0.88 for workload anomalies and 0.83–0.95 between abnormal classes and idle. All of them detected the registered events at onset. Precision against fault-like events alone was low, because most unusual minutes were healthy benchmarks or unrecorded work. The models are therefore best understood as *anomaly detectors whose alerts need workload context*, not as fault classifiers. This is why Slurm context, persistence and grouping are part of the system and not optional extras.

**Static thresholds and machine learning fail in opposite ways.** The static policy was quiet (2 notifications a day) but missed all seven events, because none crossed a fixed limit. The learned detectors caught every event but alerted on job start-ups. The supervisor's point that "a busy cluster is not necessarily an unhealthy cluster" is borne out on both datasets:

- on the synthetic data, a CPU rule alerted on 35% of healthy busy readings;
- on the real cluster, the static CPU rule's alerts all fell during healthy benchmark runs.

**Each model contributes something different.**

| Model | Contribution supported by the evidence | Limitation supported by the evidence |
| --- | --- | --- |
| Static thresholds | Precise, explainable alerts for hard limits and availability (`up = 0`, stale telemetry, full filesystems) | Missed all 7 real events; on the synthetic data, CPU rules caused 29 false alarms per day |
| Isolation Forest (V6/V7) | Strongest detector when labels are complete (synthetic F1 0.842); earliest warning of gradual failures; V7 detected all 7 real events, including the journald failure | Flags 57–100% of minutes in some benchmark runs; highest alert volume (V7) |
| LSTM (V8 / residual detector) | Detected all 7 real events; tolerates running jobs (6% of minutes after the first five); forecasts CPU, load and network 60 minutes ahead | Misses slow drifts it learns to predict (synthetic thermal faults); needs 30–60 minutes of history; on live data its warning score exceeded its threshold every minute (Section 7.9.3) |
| V14 detector | Only component to warn early on held-out failures (35.6 and 20.5 min); accurate memory forecast; every alert explains itself and suggests a check | Flags many node-minutes before the alert engine (15–86% per node, 22–28 Nov), including persistent collector and I/O-stall flags; covers only failure modes it has rules or rarity checks for |

**Sensitivity is not the same as usefulness.** V7 had the highest minute-level recall (0.585) but also the highest notification volume. The LSTM matched its event detection with far fewer workload alerts, and the static rules were quietest but detected nothing. Choosing the most sensitive model, or the quietest, would each have been wrong. The October evaluation recommended static rules for hard limits, the LSTM for notifications and V7 for investigation. The live, held-out evidence of Section 7.9 changes that recommendation:

- **V14 for incidents**, because it was the only component that gave a usable warning and explained it;
- **static and availability rules** for hard limits and missing telemetry;
- **LSTM V8 forecasts** as context only, because its warning score does not separate normal from abnormal on live data;
- **Isolation Forest V7** as an experimental drift indicator only, until it is recalibrated on November data;
- **e-mail for V14 incidents that carry a time-to-exhaustion forecast**, which would have turned a 2-minute e-mail warning into a 32-minute one.

## 9.2 Comparison with the Research Objectives

| Objective | Status | Evidence |
| --- | --- | --- |
| 1–3. Build the cluster, configure services and install the software | Achieved | Section 3 |
| 4. Collect live metrics with Prometheus | Achieved | 49.6 M samples over 14 days at 15 s |
| 5. Run benchmarks, normal workloads and controlled tests | Achieved | 21 October stress test; benchmark runs on 28–31 October; 15 November experiments (Table 6.2) |
| 6. Clean, organise and label the data | Achieved | DuckDB pipeline; labelling rules (Section 4.8) |
| 7. Train models that separate normal and abnormal behaviour | Achieved for anomaly detection | Tables 7.13 and 7.14 |
| 8. Compare models and score which is most accurate | Achieved | Three-model comparison on identical data (Section 7.5); six-algorithm benchmark; synthetic comparison |
| 9. Dashboard with live health and warnings before failure | Achieved for two held-out injected failures (20–36 min of warning on the dashboard); e-mail warning only 2 min ahead; hours-ahead warning shown on synthetic data only | Sections 7.8, 7.9 and Chapter 8 |

## 9.3 Relation to Previous Work

The results agree with Borghesi et al. (2019) and Molan et al. (2023): models trained on normal behaviour detect abnormal states without failure labels. They also agree with Tuncer et al. (2017) that workload variation is the main source of false alarms. As in Mohammed et al. (2019), combining a time-series model (ARIMA, LSTM) with anomaly detectors gives a fuller picture than either alone. This study adds evidence that such pipelines can be built with lightweight tools on a small *virtualised* cluster, and that the alert workflow (persistence, grouping, cooldown and workload context) matters as much as the choice of model.

# 10. Limitations and Threats to Validity

This chapter sets out the limits of the evidence and how each one affects the interpretation of the results.

**Table 10.1: Threats to validity and their effect on the conclusions.**

| Threat | Description | Effect on interpretation | Mitigation in this study |
| --- | --- | --- | --- |
| Small number of nodes (*external*) | Three compute nodes and one head node | Per-node thresholds and alert volumes may not scale to clusters of hundreds of nodes; alerts per day grow with node count | Results reported per node per hour as well as per cluster-day |
| Short observation period (*external, internal*) | 14 days of real telemetry; 2.1-day test partition | Weekly cycles, rare workloads and slow drifts are under-represented; the test period contains an unusual regime (post-restart) | Post-restart regime reported separately; "typical day" defined explicitly |
| Few verified incidents (*conclusion validity*) | 7 registered events, none an independently verified hardware failure; events lasted 1–24 minutes | Event-level detection rates (7/7, 6/7) are small samples; minute-level precision is dominated by a 0.6% positive prevalence | Results reported at minute and event level with chance levels; no failure-prediction claim for real data |
| Controlled stress versus real failure (*construct validity*) | Stress tests and service restarts are not hardware or application failures | Detecting a stress test shows sensitivity to abrupt change, not the ability to predict genuine failures | The three capabilities are kept separate (Section 1.6) |
| Virtualised rather than bare-metal hardware (*construct, external*) | KVM guests hide the physical topology, CPU frequency and noisy neighbours | Contention from co-hosted VMs may appear as unexplained anomalies; results may differ on bare metal | Stated as a limitation; no physical-host claims |
| Missing hardware sensors (*construct validity*) | No CPU temperature, fan, power, DIMM or SMART data inside the guests | Thermal, power and disk-hardware faults cannot be detected on the cluster. On the synthetic data, removing temperature cut thermal-fault detection from 77.9% to 60.2% | Claims limited to OS-level telemetry; thermal results are synthetic only |
| Incomplete workload labels (*internal validity*) | Only Slurm benchmark runs are labelled; other user activity is not | Some "idle-minute false alarms" are real but unrecorded work, so false-alarm rates are upper bounds | Activity check showed 75% of idle-minute flags coincide with measurable activity; reported separately |
| Reused test partition (*internal validity*) | The October test period was inspected during earlier model selection (V6/V7) | Comparisons on it may be slightly optimistic for V6/V7 | Thresholds fixed by the 99th-percentile rule, never tuned on test minutes; held-out experiments run after the models were locked (Section 7.9) |
| Synthetic-to-real gap (*external validity*) | Synthetic failures degrade over 2–9 hours with clean labels | Synthetic warning times (median 4.9 h) cannot be transferred to the real cluster | Synthetic and real results always reported separately |
| Re-implemented LSTM (*construct validity*) | The identical-data comparison uses a one-step residual LSTM, not the multi-horizon V8 service | Absolute LSTM numbers may differ from the deployed V8 | V8 notebook results reported separately (Table 7.13); same features and baseline as the other detectors |
| Generalisation to other HPC architectures (*external validity*) | One cluster, one scheduler, Ethernet and NFS, CPU-only workloads | GPU, InfiniBand, Lustre or very large clusters may behave differently | Method and code published for replication |
| Few held-out failures (*conclusion validity*) | The held-out validation contains two failures and one healthy job, all on 29 November | The 35.6 and 20.5-minute warnings are examples, not a warning-time distribution | Reported as examples; repetition listed as future work |
| Rules written for the failure modes tested (*construct validity*) | V14's memory-surge and file-descriptor-leak rules were designed with these failure modes in mind | Held-out tests of exactly these modes favour V14; untested modes (sudden crashes, network or storage faults) may be missed | Models locked and fingerprinted before the test; static rules and V7/V8 scored on the same events; untested modes stated in Section 7.9.7 |
| Injected rather than natural failures (*construct validity*) | The leaks were deliberate and paced to fail in 25–40 minutes | Natural leaks may be faster or slower, and warning times scale with the leak rate | Real failure mechanisms used (kernel OOM kill, descriptor-limit crash); rates documented |
| Lost telemetry (*internal validity*) | Prometheus's 10 GiB limit removed telemetry before 6 Nov 18:00 UTC | Seven November experiments could not be scored | Reported as *recorded but not evaluated*; offline export retained for future scoring |

# 11. Conclusion and Future Work

## 11.1 Conclusions

1. **A complete telemetry-to-alert system was built and runs on the cluster.** It covers Prometheus collection, a counter-aware DuckDB feature pipeline, Isolation Forest (V6/V7) and LSTM (V8) services, an alert engine and an authenticated dashboard. It is documented to the level needed for replication.
2. **Anomaly detection is demonstrated on real telemetry.** On identical test data, the per-node Isolation Forest and the LSTM detected all seven registered events within about two minutes of onset; the static-threshold policy detected none.
3. **Metric forecasting is demonstrated for selected metrics.** The LSTM V8 forecasts network, CPU and load 60 minutes ahead with 27–44% less error than persistence. ARIMA forecasts the hourly anomaly score with 5.1% MAPE.
4. **Multi-hour failure prediction is demonstrated only on the synthetic benchmark.** All 36 gradual synthetic failures were warned 1.9–8.3 hours ahead; these times are not claimed for the real cluster.
5. **A real-cluster early warning was demonstrated on held-out experiments, at a scale of minutes, not hours.** With every model locked, the deployed V14 detector warned 35.6 minutes before an out-of-memory kill and 20.5 minutes before a file-descriptor crash, and forecast the time to 95% memory within 2 minutes (Section 7.9). The dashboard showed the warning 34 minutes ahead, but the e-mail policy (P1 only) informed the administrator only 2 minutes ahead. These are two injected gradual failures, not a general warning time.
6. **False alarms come mainly from healthy workloads.** On the live dashboard an administrator received about 14 incidents a day (2.4 of them e-mailed) during a benchmark week; 73 of 90 incidents opened while a Slurm job was running, mostly CPU and load alerts on healthy HPL and HPCG runs. A demanding held-out healthy job raised no incident. Offline, persistence, grouping and cooldown reduce raw alert minutes by 86–91% before they reach an administrator. A Slurm-aware gate removes about three-quarters of the remaining workload alerts.
7. **Each model has a distinct, evidence-based role.** In the deployed system, V14 is the only learned model that raises incidents, because it was the only component that warned early and explained why; static rules handle hard limits and availability; LSTM V8 provides forecasts as context; Isolation Forest V7 is retained only as a drift indicator, because on live data it flags most idle minutes (Section 7.9.3 and `reports/Model_Roles_and_Complementarity.md`).

## 11.2 Research Contribution

The work shows that a lightweight, open-source monitoring pipeline (Prometheus, DuckDB, scikit-learn, PyTorch, FastAPI) can provide useful anomaly detection on a small virtualised HPC cluster. Its main lesson is that operational usefulness depends on the alert workflow and workload context as much as on the detector. It also provides an honest template for keeping anomaly detection, forecasting and failure prediction apart as separate research claims.

## 11.3 Future Work

1. **Score the earlier November experiments.** Replay the frozen V14 detector over the 6 and 11 November experiments (`analysis/v14_replay.py`), and score the six 2–5 November compute-node experiments from the offline raw export.
2. **Repeat the held-out validation at larger scale.** More gradual failures (memory, descriptors, disk filling, NFS slowdown), sudden failures with no precursor, and healthy jobs run on their own, so that warning times and false-alarm rates can be reported as distributions.
3. **E-mail early warnings.** Send V14 incidents that carry a time-to-exhaustion forecast under one hour, with the existing cooldown, and group incidents by node and fault type or by Slurm job rather than by time window (Section 7.9.5).
4. **Remove persistent rule-level noise.** Fix the constant head-node collector count, the compute001 I/O-stall flag (fit per-node PSI limits with the existing `fit_psi_limits()`), and fetch `node_filefd_maximum` so the descriptor-exhaustion forecast can fire.
5. **Store LSTM forecasts.** Save the deployed LSTM V8 forecasts so their accuracy during incidents can be evaluated.
6. **Slurm gate in production.** Implement the gate in `alert_engine.py` for all Slurm jobs, not just benchmarks, and measure notifications per day on live data.
7. **Longer baseline.** Collect a longer normal baseline containing many successful benchmark runs, then retrain the workload-aware models.
8. **Per-feature explanations.** Add per-feature contributions to model alerts, for example the largest standardised residuals or SHAP values.
9. **Real failure prediction.** Define a real-cluster failure-prediction task, with a target event set and horizon, once enough gradual incidents are recorded.

# References

Aksar, B., Sencan, E., Schwaller, B., Aaziz, O., Leung, V.J., Brandt, J., Kulis, B., Egele, M. and Coskun, A.K. (2023) 'Prodigy: Towards unsupervised anomaly detection in production HPC systems', *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC '23)*. ACM.

Ates, E., Zhang, Y., Aksar, B., Brandt, J., Leung, V.J., Egele, M. and Coskun, A.K. (2019) 'HPAS: An HPC performance anomaly suite for reproducing performance variations', *Proceedings of the 48th International Conference on Parallel Processing (ICPP 2019)*. ACM.

Borghesi, A., Bartolini, A., Lombardi, M., Milano, M. and Benini, L. (2019) 'Anomaly detection using autoencoders in high performance computing systems', *Proceedings of the AAAI Conference on Artificial Intelligence*, 33(1), pp. 9428–9433.

Borghesi, A., Di Santi, C., Molan, M., Ardebili, M.S., Mauri, A., Guarrasi, M., Galetti, D., Cestari, M., Barchi, F., Benini, L., Beneventi, F. and Bartolini, A. (2023) 'M100 ExaData: a data collection campaign on the CINECA's Marconi100 Tier-0 supercomputer', *Scientific Data*, 10, 288.

Breunig, M.M., Kriegel, H.-P., Ng, R.T. and Sander, J. (2000) 'LOF: Identifying density-based local outliers', *Proceedings of the 2000 ACM SIGMOD International Conference on Management of Data*, pp. 93–104.

Burns, B., Grant, B., Oppenheimer, D., Brewer, E. and Wilkes, J. (2016) 'Borg, Omega, and Kubernetes', *ACM Queue*, 14(1), pp. 70–93.

Goodfellow, I., Bengio, Y. and Courville, A. (2016) *Deep Learning*. Cambridge, MA: MIT Press.

Grafana Labs (2023) *Grafana documentation*. Available at: https://grafana.com/docs/.

Hevner, A.R., March, S.T., Park, J. and Ram, S. (2004) 'Design science in information systems research', *MIS Quarterly*, 28(1), pp. 75–105.

Hochreiter, S. and Schmidhuber, J. (1997) 'Long short-term memory', *Neural Computation*, 9(8), pp. 1735–1780.

Jolliffe, I.T. (2002) *Principal Component Analysis*. 2nd edn. New York: Springer.

Liu, F.T., Ting, K.M. and Zhou, Z.-H. (2008) 'Isolation Forest', *Proceedings of the 8th IEEE International Conference on Data Mining (ICDM)*, pp. 413–422.

McLachlan, G. and Peel, D. (2000) *Finite Mixture Models*. New York: Wiley.

Mohammed, B., Awan, I., Ugail, H. and Younas, M. (2019) 'Failure prediction using machine learning in a virtualised HPC system and application', *Cluster Computing*, 22, pp. 471–485.

Molan, M., Borghesi, A., Cesarini, D., Benini, L. and Bartolini, A. (2023) 'RUAD: Unsupervised anomaly detection in HPC systems', *Future Generation Computer Systems*, 141, pp. 542–554.

Oates, B.J. (2006) *Researching Information Systems and Computing*. London: Sage.

Oliner, A. and Stearley, J. (2007) 'What supercomputers say: A study of five system logs', *Proceedings of the 37th IEEE/IFIP International Conference on Dependable Systems and Networks (DSN)*, pp. 575–584.

Peffers, K., Tuunanen, T., Rothenberger, M.A. and Chatterjee, S. (2007) 'A design science research methodology for information systems research', *Journal of Management Information Systems*, 24(3), pp. 45–77.

Prometheus Authors (2023) *Prometheus documentation* and *Node Exporter*. Available at: https://prometheus.io/docs/ and https://github.com/prometheus/node_exporter.

Ramírez, S. (2018) *FastAPI*. Available at: https://fastapi.tiangolo.com/.

Schölkopf, B., Platt, J.C., Shawe-Taylor, J., Smola, A.J. and Williamson, R.C. (2001) 'Estimating the support of a high-dimensional distribution', *Neural Computation*, 13(7), pp. 1443–1471.

Schroeder, B. and Gibson, G.A. (2006) 'A large-scale study of failures in high-performance computing systems', *Proceedings of the International Conference on Dependable Systems and Networks (DSN)*, pp. 249–258.

Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F. and Dennison, D. (2015) 'Hidden technical debt in machine learning systems', *Advances in Neural Information Processing Systems 28*, pp. 2503–2511.

Tuncer, O., Ates, E., Zhang, Y., Turk, A., Brandt, J., Leung, V.J., Egele, M. and Coskun, A.K. (2017) 'Diagnosing performance variations in HPC applications using machine learning', *High Performance Computing: ISC High Performance 2017*, LNCS 10266, pp. 355–373. Springer.

Wiggins, A. (2017) *The Twelve-Factor App*. Available at: https://12factor.net/.

Yoo, A.B., Jette, M.A. and Grondona, M. (2003) 'SLURM: Simple Linux Utility for Resource Management', *Job Scheduling Strategies for Parallel Processing (JSSPP 2003)*, LNCS 2862, pp. 44–60. Springer.

**Sources cited in earlier chapters whose full details must be completed from the team's source list before submission:** Almeida (2018); Data Science Clinic Analytics (2025); Fruboes et al. (2025); Google Cloud Technology Insights (2026); Netti et al. (2021); NVIDIA Technical Glossary (2026); Operational Data Analytics Institute (2025); Research Lifestyle Group (2025); ResearchGate Publication Network (2025); Scribd Academic Repository (2024); Springer Nature (2025); Wentzel (2026).

# Appendices

## Appendix A: Review Items and Where They Are Addressed

| Item | Where addressed | Evidence |
| --- | --- | --- |
| Static-threshold decision logic | Sections 5.2, 7.5 | Policy table with rationale; 0/7 events detected; 2.0 notifications per typical day |
| Why the models were selected | Sections 5.1, 7.5 | Model history; selection criteria; role of each model |
| How model scores become operator alerts | Section 8.3, Figure 8.1 | Score → threshold → evidence → persistence → episode → notification |
| False alerts during healthy workloads | Section 7.6 | Per-application flag rates; job-phase analysis; Slurm gate; definition of a false positive |
| Three-model comparison on identical test data | Section 7.5 | Precision, recall, F1, PR-AUC, ROC-AUC, events detected and alert burden |
| Notification grouping and cooldown validation | Section 8.5 | Engine replay: 805 → 471 → 192 → 72 notifications |
| Alerts per node per hour; before and after persistence; grouping | Table 7.17 | 0.03–0.37 notifications per node per hour |
| Early-warning clarification (three capabilities) | Sections 1.6, 7.7, 7.8 | Event type, onset, first alert, lead time, actionability; synthetic and real reported separately |
| November experiments | Sections 6.7 and 7.9.6 | 15 registered experiments; 8 still scorable; 7 lost to Prometheus retention |
| Real-cluster early-warning example: first warning, failure, response time | Section 7.9.2, Figure 7.9 | Memory leak: warning 35.6 min before OOM kill; dashboard 34 min; e-mail 2 min |
| Held-out evaluation on fresh experiments | Section 7.9.1 | Models fingerprinted before three experiments on 29 Nov |
| Separate alerts per typical day (live) | Section 7.9.4, Table 7.23 | 14.2 incidents/day; 2.4 e-mailed; 73 of 90 during Slurm jobs |
| What each model contributes (deployed) | Sections 5.6, 7.9.3; `reports/Model_Roles_and_Complementarity.md` | V14 incidents; LSTM forecasts; V7 drift; static limits |
| Dashboard and operational readiness | Section 8.6 | Requirement table with evidence for each requirement; screenshots; live e-mail deliveries; notification payloads |
| Methodology and reproducibility | Sections 4.2, 4.8, 6.9 | Provenance, labelling rules, splits, hyperparameters, thresholds, deployment |
| Limitations and threats to validity | Chapter 10 | Eleven threats, each with its effect on interpretation |
| Hardware sensor limitation | Sections 6.9, 10 | No `hwmon`, DIMM or SMART data; no hardware-fault claims |
| Which metrics are expected; how the models decide | Sections 8.1 and 8.2 | Input table; decision rules |

## Appendix B: Analysis Scripts and Outputs

| Artefact | Purpose |
| --- | --- |
| `analysis/real_eval.py` | Identical test set; Isolation Forest V6, workload-aware Isolation Forest and LSTM; static policy; comparison tables |
| `analysis/extra_eval.py` | Precision, recall, F1, PR-AUC and ROC-AUC; alert-burden stages; per-application workload analysis |
| `analysis/sweep.py`, `analysis/consensus.py` | Operating-point sweeps (Figure 7.3) |
| `analysis/events_final.py` | Per-event first-alert times (Table 7.19) |
| `analysis/replay_engine.py` | Replay through the dashboard `SmartAlertEngine` (Table 8.2) |
| `analysis/figs_final.py` | Figures for the real-cluster evaluation |
| `analysis/holdout_eval.py` | Held-out experiments and live alert burden (Tables 7.22–7.23) |
| `analysis/figs_holdout.py` | Figure 7.9 |
| `analysis/v14_replay.py` | Replay of the frozen V14 runner over past windows (scratch state only) |
| `analysis/inputs/holdout_2026-11-29/` | Exported live scores, incidents, e-mail log, Prometheus 1-minute data, logs and model fingerprints |
| `Fault Injections/scripts/held_out_2026-11-29/` | Experiment scripts and procedure |
| `analysis/outputs/` | All result tables (CSV/JSON) |
| `data/events_november_2026.csv` | Labelled November register, including the 29 November held-out experiments |
| `models/V5 model/01–05` | Synthetic-dataset notebooks |
| `models/V7 model 1/` | Feature engineering (V6), Isolation Forest (V6/V7) and LSTM (V8) notebooks |

## Appendix C: Prometheus Scrape Configuration

```yaml
global:
  scrape_interval: 15s
scrape_configs:
  - job_name: 'node-exporter'
    static_configs:
      - targets: ['127.0.0.1:9100', '10.100.0.198:9100', '10.100.0.167:9100', '10.100.0.66:9100']
```
