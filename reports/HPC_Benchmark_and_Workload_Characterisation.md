# HPC Benchmark and Scientific Workload Characterisation for Predictive Cluster Monitoring

## Abstract

High-Performance Computing (HPC) environments execute computational workloads with different resource requirements, execution characteristics and communication patterns. These differences influence the behaviour of compute nodes and are reflected in infrastructure monitoring data, including CPU utilisation, memory consumption, network throughput, storage activity and system load averages. Consequently, the interpretation of resource utilisation in HPC environments requires consideration of the applications being executed and their associated computational demands.

This document presents the HPC benchmarks and scientific applications employed in the Predictive HPC Cluster Monitoring using Machine Learning project. The experimental workloads comprise High Performance LINPACK (HPL), the HPC Challenge (HPCC) benchmark suite, Density Functional Tight Binding Plus (DFTB+), HemeLB and ASCOT5. These workloads represent different computational characteristics, ranging from dense numerical computation and memory-intensive operations to parallel scientific simulations and particle-based calculations.

The document examines the computational principles underlying each workload, their expected interactions with HPC resources, and their relevance to machine learning-based anomaly detection and predictive monitoring. It further establishes the experimental data requirements for workload characterisation, including infrastructure telemetry, scheduler information, application configurations, execution intervals, node-level resource distribution and experimental labels.

Particular attention is given to integrating Prometheus monitoring data with Slurm execution records to establish the relationship between workload activity and observed infrastructure behaviour. This integration provides a foundation for distinguishing legitimate workload-dependent resource variations from abnormal system behaviour and investigating potential indicators of node failures.

The document then reports measured evidence from the Mini-HPC cluster for 18 October–12 November 2026. The evidence covers 128 Slurm jobs (125.9 node-hours) and the resource profile of every job on every node:

- **HPL and HPCC** saturate the compute nodes, at 99.5% CPU with 525–933 Mbit/s of inter-node traffic.
- **DFTB+** runs at about a quarter of CPU with steady communication.
- **ASCOT5** shows variable, placement-dependent load.
- **HemeLB**, as executed, shows little node-level activity.

Registered workloads account for only 6.7% of compute-node observations. The accounting investigation establishes that Slurm accounting began on 7 November 2026, when SlurmDBD was installed. Earlier jobs are recovered from the controller journal, which agrees with accounting to the second wherever both sources exist.

**Keywords:** High-Performance Computing, HPC monitoring, workload characterisation, anomaly detection, predictive maintenance, machine learning, Prometheus, Slurm, scientific computing.

---

# 1. Introduction

High-Performance Computing systems are designed to execute computationally intensive applications by distributing processing tasks across multiple processors and compute nodes. These systems support scientific research, engineering simulations, numerical modelling and other applications requiring substantial computational resources.

The operational behaviour of an HPC environment is strongly influenced by the workloads executing on its infrastructure. Different applications may exhibit different computational requirements depending on their underlying algorithms, input datasets, parallelisation strategies and execution configurations.

For instance, applications performing dense matrix operations may generate sustained floating-point computational activity, whereas memory-intensive workloads may place greater demands on the memory subsystem. Distributed scientific simulations may introduce additional communication between compute nodes, while applications involving large simulation datasets may generate substantial filesystem activity.

These differences introduce an important challenge for machine learning-based HPC monitoring: resource utilisation cannot be interpreted independently of workload activity.

An increase in CPU utilisation, memory consumption or network throughput does not necessarily indicate abnormal system behaviour. Such changes may represent legitimate computational activity associated with an executing application.

Therefore, a predictive monitoring system must establish an understanding of normal cluster behaviour under different workload conditions before attempting to identify abnormal operating patterns or potential failures.

## 1.1 Research Context

The project, *Predictive HPC Cluster Monitoring using Machine Learning*, investigates the development of a monitoring platform capable of collecting HPC infrastructure telemetry, identifying abnormal operating conditions and investigating the possibility of predicting potential node failures.

The proposed monitoring architecture incorporates Prometheus for infrastructure metric collection, Node Exporter for node-level telemetry, Slurm for workload and resource-allocation information, Python for data processing and machine learning, and Grafana for monitoring visualisation.

An important component of this research is collecting telemetry under different computational conditions.

Rather than relying exclusively on idle cluster observations or artificially generated data, the experimental approach incorporates standard HPC benchmarks and scientific applications. These workloads provide opportunities to observe how the cluster behaves during different forms of legitimate computational activity.

## 1.2 Purpose of Workload Characterisation

Workload characterisation refers to the investigation of the computational properties and resource requirements of applications executing within a computing environment.

In this research, workload characterisation serves three principal purposes:

1. **Understanding normal system behaviour:** Establishing how different applications influence CPU, memory, storage, network and system-load metrics.
2. **Improving anomaly detection:** Investigating whether machine learning models can distinguish legitimate workload-related resource utilisation from abnormal operating behaviour.
3. **Supporting predictive monitoring:** Establishing whether resource patterns observed during different application executions provide useful contextual information when investigating potential failures.

The workloads considered in this study are HPL, HPCC, DFTB+, HemeLB and ASCOT5.

They represent different computational characteristics and provide a broader experimental basis for examining the relationship between application execution and infrastructure telemetry.

---

# 2. Literature Background

## 2.1 HPC Performance Benchmarking

Performance benchmarking is an established practice in HPC research. Benchmarks provide standardised computational workloads through which the performance characteristics of computing systems can be evaluated.

HPL is a widely recognised benchmark used to evaluate the floating-point performance of distributed-memory systems. It solves dense systems of linear equations using double-precision arithmetic and parallel numerical algorithms (Petitet et al., 2008).

However, computational performance alone does not fully characterise an HPC system. Real scientific applications may exhibit different memory-access patterns, communication requirements and computational behaviour.

Luszczek et al. (2006) introduced the HPC Challenge benchmark suite to examine a broader range of HPC architectural characteristics. Its constituent tests investigate floating-point performance, memory bandwidth, random memory access and inter-process communication.

This broader benchmarking perspective is relevant to the present research because the performance and operational behaviour of an HPC system depend on several interacting hardware and software components.

## 2.2 Scientific Applications as Representative Workloads

Synthetic benchmarks are useful for investigating particular system capabilities. However, scientific applications introduce computational behaviour associated with actual scientific algorithms and simulation requirements.

Hourahine et al. (2020) describe DFTB+ as a software package for efficient approximate density-functional-theory-based atomistic simulations. Its computational requirements depend on the underlying simulation and electronic-structure calculations.

Mazzeo and Coveney (2008) describe HemeLB as a parallel lattice-Boltzmann application designed for fluid-flow simulations in complex geometries. Its implementation incorporates parallel computation and communication-aware domain decomposition.

Varje et al. (2019) present ASCOT5 as a high-performance particle orbit-following application for fusion plasma simulations, developed using hybrid parallelisation techniques.

These applications illustrate the diversity of computational patterns present in scientific HPC workloads.

For monitoring research, this diversity is important because applications that perform different scientific calculations may generate different resource-utilisation profiles even when executing on the same hardware.

## 2.3 Implications for Anomaly Detection

Anomaly detection involves identifying observations or behavioural patterns that deviate from an established representation of normal system behaviour.

In an HPC environment, establishing normal behaviour is challenging because the infrastructure executes applications with different computational requirements.

A monitoring model trained predominantly on idle observations may incorrectly identify legitimate computational activity as anomalous when intensive workloads are executed.

Similarly, a model trained using only one type of benchmark may not adequately represent the resource behaviour of other scientific applications.

Consequently, workload diversity is an important consideration when developing and evaluating anomaly detection models.

The inclusion of HPL, HPCC, DFTB+, HemeLB and ASCOT5 provides a basis for investigating whether machine learning models can accommodate different application-dependent resource patterns.

---

# 3. Experimental Workloads

The experimental workload selection comprises two broad categories.

**HPC performance benchmarks**

- High Performance LINPACK (HPL).
- HPC Challenge (HPCC).

**Scientific computing applications**

- Density Functional Tight Binding Plus (DFTB+).
- HemeLB.
- ASCOT5.

An important methodological distinction is that HPL is itself a component of the standard HPCC benchmark suite. Where HPL and HPCC were executed separately, their execution records should be maintained independently. The broader HPCC execution should also identify its individual test components where possible.

## 3.1 High Performance LINPACK (HPL)

### 3.1.1 Description

High Performance LINPACK (HPL) is a benchmark used to measure the floating-point computational performance of distributed-memory HPC systems.

The benchmark solves a dense system of linear equations using double-precision floating-point arithmetic.

Its computational approach involves parallel LU factorisation with partial pivoting, together with distributed matrix operations and communication between participating processes.

HPL relies on the Message Passing Interface (MPI) for distributed-memory communication and a Basic Linear Algebra Subprograms (BLAS) implementation for numerical operations.

The performance of HPL is generally expressed in floating-point operations per second, commonly GFLOP/s or TFLOP/s.

### 3.1.2 Computational Characteristics

HPL exercises several interconnected components of an HPC environment.

**Processor utilisation:** Dense matrix operations require repeated floating-point calculations. Depending on matrix size and processor allocation, execution can result in sustained computational activity.

**Memory utilisation:** The matrices involved in the computation must be stored in memory. The selected matrix dimensions influence memory requirements.

**Memory bandwidth:** Numerical operations repeatedly access matrix data, making memory movement important to computational performance.

**Inter-process communication:** When HPL executes across multiple nodes, MPI communication is required to coordinate distributed matrix operations.

### 3.1.3 Relevance to Predictive Monitoring

HPL provides a useful workload for investigating how sustained numerical computation influences infrastructure telemetry.

During execution, the monitoring system may observe increased CPU utilisation, changes in system load, increased memory consumption and communication activity when multiple nodes participate.

These observations are important because they represent expected consequences of computational activity rather than necessarily indicating abnormal system conditions.

HPL therefore contributes to establishing a reference profile for computationally intensive execution.

### 3.1.4 Relevant Monitoring Metrics

- CPU utilisation percentage.
- CPU I/O wait percentage.
- Memory utilisation and available memory.
- Load averages.
- Network receive and transmit throughput.
- Network errors.
- CPU temperature, where available.
- Slurm job state and execution duration.

The observed values must be evaluated against the actual HPL configuration, including matrix dimensions, allocated processes and participating nodes.

## 3.2 HPC Challenge (HPCC)

### 3.2.1 Description

The HPC Challenge benchmark suite was developed to evaluate multiple aspects of HPC system performance.

Unlike HPL, which focuses primarily on solving dense systems of linear equations, HPCC incorporates several computational tests that exercise different memory-access and communication patterns.

The standard HPCC suite includes:

| Component | Description |
|---|---|
| HPL | Measures floating-point performance when solving dense linear systems |
| DGEMM | Evaluates double-precision matrix multiplication |
| STREAM | Measures sustainable memory bandwidth |
| PTRANS | Evaluates parallel matrix-transpose communication |
| RandomAccess | Measures random memory updates |
| FFT | Evaluates discrete Fourier transform performance |
| Communication tests | Measure communication bandwidth and latency |

Luszczek et al. (2006) describe HPCC as a benchmark suite intended to assess HPC architectures through computational kernels exhibiting different memory-access characteristics.

### 3.2.2 Computational Characteristics

**Floating-point computation:** HPL and DGEMM exercise processor arithmetic capabilities.

**Memory bandwidth:** STREAM measures sustainable memory bandwidth through vector operations.

**Irregular memory access:** RandomAccess performs random updates to memory locations.

**Network communication:** PTRANS and communication tests exercise data exchange between processors and distributed processes.

**Numerical transformations:** FFT performs discrete Fourier transform operations.

### 3.2.3 Relevance to Predictive Monitoring

HPCC is valuable because it exposes the cluster to multiple computational characteristics through a standardised benchmarking framework.

Its different components allow us to investigate how CPU utilisation, memory behaviour and network communication vary depending on the computational operation being executed.

This helps prevent the experimental dataset from being dominated by one particular computational pattern.

### 3.2.4 Relevant Monitoring Metrics

- CPU utilisation.
- Memory utilisation.
- Available memory.
- Load averages.
- Network receive and transmit throughput.
- Network errors.
- CPU I/O wait.
- Disk activity, where relevant.
- Slurm job state and execution duration.

The analysis should associate individual HPCC components with their execution intervals wherever the available job and application records permit.

## 3.3 Density Functional Tight Binding Plus (DFTB+)

### 3.3.1 Description

DFTB+ is an open-source scientific software package used to perform approximate quantum-mechanical atomistic simulations.

It implements Density Functional Tight Binding (DFTB), an approximation derived from density functional theory.

The method provides computationally efficient approaches for studying the electronic and structural properties of molecules and materials.

DFTB+ supports molecular structure optimisation, electronic structure calculations, molecular simulations and electronic transport calculations.

Hourahine et al. (2020) provide a detailed description of the software architecture, theoretical foundations and computational capabilities of DFTB+.

### 3.3.2 Computational Characteristics

The resource requirements of DFTB+ depend on the simulation configuration, the size of the atomistic system and the calculation being performed.

**Processor utilisation:** Electronic-structure calculations involve numerical operations that can generate sustained CPU activity.

**Memory utilisation:** The application requires memory for matrices, electronic states, numerical data structures and intermediate calculations.

**Memory access:** Numerical calculations involve repeated access to computational data structures.

**Storage operations:** Simulation inputs, intermediate files and output data introduce filesystem activity.

**Parallel computation:** DFTB+ supports parallel execution configurations. Communication requirements depend on the software build and selected execution configuration.

### 3.3.3 Relevance to Predictive Monitoring

DFTB+ introduces a scientific application workload that differs from the computational kernels used by standard HPC benchmarks.

Its calculations provide an opportunity to investigate how application-specific numerical processing influences node-level resource utilisation.

DFTB+ therefore contributes to evaluating whether anomaly detection models trained on benchmark workloads can generalise to scientific application workloads.

### 3.3.4 Relevant Monitoring Metrics

- CPU utilisation.
- Memory utilisation and available memory.
- Load averages.
- CPU I/O wait.
- Disk read and write activity.
- Network throughput, where parallel communication occurs.
- CPU temperature, where available.
- Slurm job state and execution duration.

The simulation configuration should be retained alongside the monitoring data to support meaningful comparisons between executions.

## 3.4 HemeLB

### 3.4.1 Description

HemeLB is a high-performance scientific application developed for the simulation of fluid flow through complex geometries, particularly vascular structures.

The application uses the Lattice Boltzmann Method (LBM), a numerical approach for modelling fluid dynamics.

It is particularly relevant to computational biomedicine, where numerical simulations can be used to investigate blood-flow characteristics in complex vascular networks.

Mazzeo and Coveney (2008) describe HemeLB as a parallel lattice-Boltzmann code designed for large-scale fluid-flow simulations in complex geometries.

### 3.4.2 Computational Characteristics

**Processor utilisation:** The lattice-Boltzmann solver performs repeated numerical operations across the computational lattice.

**Memory utilisation:** The application maintains data associated with lattice sites, fluid distributions and simulation state.

**Memory access:** The solver repeatedly accesses and updates data associated with neighbouring lattice locations.

**Network communication:** HemeLB supports MPI-based parallel execution, requiring communication between participating processes when distributed.

**Computational distribution:** The distribution of computational work across processes and nodes may influence resource utilisation and execution efficiency.

### 3.4.3 Relevance to Predictive Monitoring

HemeLB introduces a parallel scientific simulation with computational and communication characteristics that differ from conventional matrix-based benchmarks.

It is particularly useful for examining how distributed scientific applications influence the relationship between CPU utilisation, memory behaviour and network activity.

Participating compute nodes may exhibit different utilisation levels during execution. Such differences do not automatically indicate abnormal behaviour. They may be associated with workload distribution, process placement or the characteristics of the computational domain.

HemeLB contributes to evaluating whether machine learning models can distinguish expected distributed-workload behaviour from unusual node-level conditions.

### 3.4.4 Relevant Monitoring Metrics

- CPU utilisation.
- Memory utilisation.
- Available memory.
- Load averages.
- Network receive and transmit throughput.
- Network errors.
- CPU I/O wait.
- Node availability.
- Slurm job state and participating nodes.

Where possible, resource utilisation should be compared across all nodes allocated to the same HemeLB job.

## 3.5 ASCOT5

### 3.5.1 Description

ASCOT5 is a high-performance particle orbit-following application used in computational fusion plasma physics.

It is designed to simulate particle trajectories and investigate particle transport, distribution functions and particle losses in magnetic confinement fusion devices, including tokamaks and stellarators.

The application uses Monte Carlo-based particle-following methods and supports different orbit descriptions, including full gyro-orbit and guiding-centre calculations.

Varje et al. (2019) describe ASCOT5 as an application developed using hybrid OpenMP-MPI parallelisation to exploit modern many-core processors.

The software supports simulations involving large numbers of computational markers and uses HDF5 for simulation input and output.

### 3.5.2 Computational Characteristics

**Processor utilisation:** Particle trajectory calculations involve repeated numerical operations. Computational demand is influenced by the number of markers and the complexity of the selected simulation.

**Memory utilisation:** The application maintains particle states, simulation information and intermediate computational data.

**Parallel execution:** ASCOT5 supports parallel computation using MPI and OpenMP, depending on the software build and execution configuration.

**Storage operations:** HDF5 input and output introduce filesystem activity.

### 3.5.3 Relevance to Predictive Monitoring

ASCOT5 expands the workload diversity of the experiment by introducing particle-based scientific computation.

Its computational characteristics differ from the dense matrix operations of HPL and the fluid simulation performed by HemeLB.

This provides an opportunity to examine whether anomaly detection models can recognise different application-dependent resource patterns.

The use of hybrid parallelisation also introduces additional considerations when interpreting CPU utilisation. The distinction between allocated CPU resources, active processes and execution threads is important when investigating the observed resource profile.

### 3.5.4 Relevant Monitoring Metrics

- CPU utilisation.
- Memory utilisation and available memory.
- Load averages.
- Disk read and write activity.
- Network throughput, where MPI communication occurs.
- CPU temperature, where available.
- Slurm resource allocation.
- Job execution duration and exit state.

The number of markers, parallelisation configuration and relevant simulation parameters should be retained as experimental metadata.

---

# 4. Comparative Workload Characterisation

The selected workloads represent different computational approaches and provide complementary experimental conditions.

| Workload | Computational domain | Primary characteristics |
|---|---|---|
| HPL | Numerical linear algebra | Dense matrix operations and floating-point computation |
| HPCC | HPC performance evaluation | Multiple memory-access, computational and communication patterns |
| DFTB+ | Computational chemistry and materials science | Quantum-mechanical atomistic simulation |
| HemeLB | Computational fluid dynamics | Parallel lattice-Boltzmann simulation |
| ASCOT5 | Computational fusion physics | Particle orbit-following and Monte Carlo simulation |

The workloads should not be interpreted as having fixed or universal resource-utilisation profiles.

Their observed behaviour depends on application parameters, input data, software configuration, hardware characteristics and resource allocation.

## 4.1 Expected Relationship with Infrastructure Metrics

| Workload | CPU | Memory | Network | Storage I/O |
|---|---|---|---|---|
| HPL | High computational demand | Matrix-dependent | MPI-dependent | Configuration-dependent |
| HPCC | Varies by test | Important across several tests | Important for communication tests | Test-dependent |
| DFTB+ | Calculation-dependent | Calculation-dependent | Parallelisation-dependent | Input/output-dependent |
| HemeLB | Simulation-dependent | Lattice-dependent | Important for distributed execution | Simulation-dependent |
| ASCOT5 | Marker- and model-dependent | Marker-dependent | Parallelisation-dependent | HDF5-dependent |

This table identifies areas for investigation rather than measured results.

The actual resource characteristics must be established through collected telemetry and corresponding application execution records.

---

# 5. Experimental Workload Dataset and Telemetry Requirements

## 5.1 Purpose of Experimental Data Collection

The purpose of experimental data collection is to establish a relationship between application execution and the operational behaviour of the HPC environment.

For this research, infrastructure telemetry alone is insufficient to explain every observed resource-utilisation pattern.

A CPU utilisation increase, for example, may be associated with a running benchmark, a scientific application, a background operating-system process or abnormal system activity.

The integration of infrastructure telemetry, scheduler information and application-specific metadata provides a more comprehensive representation of cluster behaviour.

The experimental dataset should therefore contain three complementary categories:

1. Infrastructure telemetry.
2. Workload execution metadata.
3. Experimental and operational event information.

These categories should be retained independently before being integrated into the analytical dataset.

## 5.2 Infrastructure Telemetry

Infrastructure telemetry represents the time-series measurements collected from the headnode and compute nodes.

Prometheus provides the central monitoring and time-series collection mechanism, while Node Exporter exposes operating-system and hardware metrics.

The following metric categories are relevant to the research.

### 5.2.1 CPU Metrics

CPU measurements provide information about processor activity and computational demand.

Relevant metrics include:

- CPU utilisation percentage.
- CPU user time.
- CPU system time.
- CPU idle time.
- CPU I/O wait.
- CPU temperature, where available.

These metrics help investigate whether increased processor activity corresponds to legitimate computational execution or unusual operating conditions.

### 5.2.2 Memory Metrics

Memory measurements are necessary for investigating memory consumption and potential memory pressure.

Relevant metrics include:

- Memory utilisation percentage.
- Memory used.
- Memory available.
- Memory total.
- Swap utilisation, where applicable.
- Memory pressure indicators, where available. On the Mini-HPC, the Node Exporter `pressure` collector provides pressure-stall information, but these series are not part of the current telemetry extraction.

Memory exhaustion experiments are particularly relevant when evaluating whether the monitoring system can identify abnormal memory behaviour.

### 5.2.3 Storage and I/O Metrics

Storage measurements provide information about filesystem activity and potential I/O contention.

Relevant metrics include:

- Disk read bytes.
- Disk write bytes.
- Disk I/O operations.
- Disk I/O utilisation.
- Disk space utilisation.
- I/O wait.

These metrics are useful when investigating applications that generate intermediate files, simulation outputs or large datasets.

### 5.2.4 Network Metrics

Network measurements are particularly important in distributed-memory HPC environments.

Relevant metrics include:

- Network received bytes.
- Network transmitted bytes.
- Network receive errors.
- Network transmit errors.
- Network throughput.
- Interface availability.

These observations can help investigate communication behaviour during MPI-based workloads and identify abnormal network conditions.

### 5.2.5 System Load and Availability

Additional operating-system measurements provide information about overall node behaviour.

Relevant metrics include:

- Load average over one minute.
- Load average over five minutes.
- Load average over fifteen minutes.
- Node availability.
- System uptime.
- Operating-system process activity, where available.

These metrics should be interpreted together with CPU count and scheduler allocation.

System load is not equivalent to CPU utilisation. It may include processes waiting for CPU resources or certain uninterruptible operations.

## 5.3 Workload Execution Metadata

Every benchmark or scientific application execution should have an associated experimental record.

This record provides the information required to associate monitoring observations with the workload responsible for the computational activity.

| Data field | Description | Research purpose |
|---|---|---|
| experiment_id | Unique experimental identifier | Traceability |
| application_name | HPL, HPCC, DFTB+, HemeLB or ASCOT5 | Workload identification |
| workload_category | Benchmark or scientific application | Workload classification |
| slurm_job_id | Scheduler job identifier | Telemetry association |
| submission_time_utc | Job submission time | Scheduling analysis |
| start_time_utc | Actual execution start | Temporal alignment |
| end_time_utc | Actual execution completion | Temporal alignment |
| allocated_nodes | Nodes assigned to the job | Node-level analysis |
| allocated_cpus | Allocated CPU resources | Resource context |
| memory_allocation | Requested or allocated memory | Memory analysis |
| application_configuration | Relevant execution parameters | Reproducibility |
| job_state | COMPLETED, FAILED, etc. | Execution outcome |
| exit_code | Reported exit code | Failure investigation |

The actual execution start and completion times should be used when associating telemetry with application activity.

Job submission time must not automatically be treated as execution start time because a submitted job may remain queued before resources become available.

## 5.4 Application-Specific Computational Parameters

The computational requirements of an application depend on its input parameters and execution configuration.

Consequently, recording the application name alone is insufficient for meaningful workload comparisons.

The following application-specific parameters should be retained.

| Application | Parameters to record |
|---|---|
| HPL | Matrix dimension (N), block size (NB), process grid, MPI ranks, BLAS implementation |
| HPCC | Individual benchmark component, problem dimensions, MPI processes and execution configuration |
| DFTB+ | Number of atoms, calculation type, input configuration and parallelisation settings |
| HemeLB | Lattice size, geometry, simulation iterations and MPI processes |
| ASCOT5 | Number of markers, simulation configuration, MPI ranks and OpenMP threads |

These parameters provide context for interpreting differences between executions of the same application.

For example, two HPL executions using different matrix dimensions should not automatically be expected to produce identical memory-utilisation profiles.

Likewise, ASCOT5 simulations involving different marker counts may exhibit different computational requirements.

Where historical configurations are unavailable, the corresponding fields should be marked as unavailable rather than estimated.

## 5.5 Workload Phases and Temporal Behaviour

Applications do not necessarily consume resources uniformly throughout their execution.

A workload may exhibit changes in resource utilisation during initialisation, computation, communication, intermediate processing and result generation.

For analytical purposes, the following execution intervals should be distinguished where sufficient evidence is available:

**Pre-execution interval**

The period immediately preceding the actual job start. This provides information about the node's operating condition before the workload begins.

**Active execution interval**

The period during which the application is executing. This represents the primary workload observation period.

**Completion interval**

The period surrounding application termination and result generation.

**Post-execution interval**

The period after job completion. This helps establish whether resource utilisation returns to its previous operating condition.

These intervals should be derived from scheduler records and application logs where possible.

They should not be treated as precise application phases unless corresponding execution evidence is available.

## 5.6 Node-Level Resource Distribution

HPC applications may execute on one or multiple compute nodes.

Consequently, resource utilisation should be analysed at the individual node level rather than exclusively through cluster-wide averages.

For each participating node, the following information should be retained:

- Node identifier.
- Allocated Slurm jobs.
- CPU utilisation.
- Memory utilisation.
- Network throughput.
- Storage activity.
- Node availability.
- Relevant system events.

For example, when a distributed HemeLB simulation executes across compute001 and compute002, the telemetry from both nodes should be associated with the same experiment and Slurm job.

This allows the research to investigate whether differences in resource utilisation are associated with legitimate workload distribution or unusual node behaviour.

### 5.6.1 Headnode and Compute-Node Separation

The headnode and compute nodes have different operational responsibilities.

The headnode is involved in management activities, including job scheduling, resource allocation and monitoring infrastructure.

Compute nodes primarily execute allocated computational workloads.

Consequently, their monitoring observations should not automatically be treated as equivalent.

The analysis should distinguish:

- Headnode management and scheduler activity.
- Compute-node application execution.
- Monitoring and exporter activity.
- Background operating-system activity.

This distinction is particularly important when evaluating models against telemetry collected from different node roles.

A workload executing on a compute node does not necessarily explain a simultaneous resource-utilisation increase on the headnode.

## 5.7 Normal and Abnormal Behaviour Labels

The experimental dataset should distinguish between legitimate workload activity, abnormal operating conditions and verified failures.

These categories serve different purposes in model development and evaluation.

| Category | Example | Interpretation |
|---|---|---|
| Normal idle | No significant computational workload | Baseline operating behaviour |
| Normal benchmark | HPL or HPCC execution | Legitimate benchmark activity |
| Normal scientific workload | DFTB+, HemeLB or ASCOT5 execution | Legitimate application activity |
| Normal communication | MPI traffic during distributed execution | Expected communication activity |
| CPU anomaly | Controlled CPU contention | Artificially induced abnormal condition |
| Memory anomaly | Controlled memory pressure | Artificially induced abnormal condition |
| I/O anomaly | Controlled storage contention | Artificially induced abnormal condition |
| Network anomaly | Controlled network degradation | Artificially induced abnormal condition |
| Confirmed failure | Verified node or service failure | Operational failure event |

An application name must not automatically determine whether an observation is normal or abnormal.

Similarly, an artificially induced anomaly must not automatically be interpreted as a confirmed hardware failure.

### 5.7.1 Anomaly Detection Labels

For anomaly detection, observations may be classified using controlled experimental evidence and operational investigation.

For example, an observation collected during a controlled CPU contention experiment can be associated with the corresponding injection interval.

However, an anomaly detection model may also operate without labelled training observations, depending on the selected learning approach.

### 5.7.2 Failure Prediction Labels

Failure prediction is a separate objective.

A failure prediction label requires a verified failure event and a defined prediction horizon.

For a one-hour prediction objective, the target can be represented as:

\[
y_{n,t} =
\begin{cases}
1, & \text{if a verified failure begins within } (t,t+60\text{ min}]\\
0, & \text{otherwise}
\end{cases}
\]

Here:

- \(n\) represents a node.
- \(t\) represents the observation time.
- \(y_{n,t}=1\) indicates that a verified failure begins within the following 60 minutes.
- \(y_{n,t}=0\) indicates that no qualifying failure begins within that horizon, subject to adequate observation coverage.

An anomaly is not automatically a positive failure-prediction label.

The distinction prevents the model from learning that every abnormal resource observation necessarily leads to a failure.

## 5.8 Integration of Prometheus and Slurm Data

The integration of Prometheus and Slurm is central to the experimental methodology.

Prometheus provides time-series infrastructure telemetry, while Slurm provides workload execution and resource-allocation information.

Combining these sources allows monitoring observations to be interpreted in the context of application execution.

The integration process should involve:

1. Retrieving time-series measurements for each monitored node.
2. Retrieving Slurm job records and execution intervals.
3. Identifying the nodes allocated to each job.
4. Standardising timestamps to UTC.
5. Associating monitoring observations with active job intervals.
6. Recording overlapping workload periods.
7. Retaining application configurations and experimental identifiers.
8. Creating analytical datasets for workload comparison and machine learning.

A single monitoring observation may be associated with multiple jobs if workloads overlap.

Such observations should not be incorrectly attributed to one application without additional evidence.

---

# 6. Experimental Data Structure and Organisation

## 6.1 Recommended Dataset Structure

To maintain traceability and support reproducible experiments, the research data should be organised into logically separated datasets.

| Dataset | Contents | Primary purpose |
|---|---|---|
| metrics | Time-series infrastructure telemetry | Node monitoring |
| nodes | Node identifiers and infrastructure information | Node metadata |
| jobs | Slurm job execution records | Scheduler context |
| workload_metadata | Application-specific execution parameters | Workload characterisation |
| events | Operational and experimental event records | Event investigation |
| labels | Anomaly and failure-prediction targets | Machine learning |
| data_dictionary | Definitions of metrics and fields | Data interpretation |

This structure separates raw measurements from experimental metadata and derived labels.

The datasets can subsequently be joined using node identifiers, job identifiers, experiment identifiers and timestamps.

## 6.2 Metric Data Structure

The infrastructure metric dataset should retain a consistent structure.

A representative record may contain:

| Field | Description |
|---|---|
| timestamp_utc | Time of measurement |
| node_id | Monitored node |
| up | Node or exporter availability |
| cpu_utilization_percent | CPU utilisation |
| cpu_iowait_percent | CPU I/O wait |
| memory_used_percent | Memory utilisation |
| memory_available_bytes | Available memory |
| load1 | One-minute load average |
| load5 | Five-minute load average |
| load15 | Fifteen-minute load average |
| scratch_used_percent | Scratch storage utilisation |
| disk_read_bytes | Disk read activity |
| disk_write_bytes | Disk write activity |
| disk_io_utilization_percent | Disk I/O utilisation |
| network_receive_bytes | Network receive activity |
| network_transmit_bytes | Network transmit activity |
| network_errors | Network error observations |
| cpu_temperature_celsius | CPU temperature, where available |
| node_uptime_seconds | Node uptime |

This representative structure follows the synthetic reference dataset described in Section 15.1. The Mini-HPC telemetry uses the Node Exporter metric families and engineered features documented in the data collection and feature engineering methodologies. It contains no temperature, scratch-storage or uptime fields.

Metric definitions, units and sampling intervals must be documented in the data dictionary.

Cumulative counters, gauges and derived rates should be distinguished during preprocessing.

For example, network byte counters represent cumulative quantities, whereas network throughput represents a rate of data transfer over time.

The two should not be treated as interchangeable.

## 6.3 Experimental Registry

In addition to the monitoring datasets, an experimental registry should be maintained.

The registry provides a record of every benchmark, application execution and controlled fault-injection experiment.

A recommended structure is:

| Field | Example or description |
|---|---|
| experiment_id | EXP-001 |
| experiment_type | Workload execution |
| application_name | HPL |
| workload_category | Benchmark |
| slurm_job_id | Actual Slurm job identifier |
| start_time_utc | Actual execution start |
| end_time_utc | Actual execution end |
| allocated_nodes | Actual allocated nodes |
| allocated_cpus | Actual allocated CPUs |
| memory_allocation | Actual memory allocation |
| configuration_reference | Input file or configuration path |
| result | COMPLETED, FAILED or other recorded outcome |
| evidence_reference | Relevant log or output file |

The registry should also support controlled abnormal-condition experiments.

For those experiments, additional fields should include:

- Injection type.
- Target node.
- Injection start time.
- Injection end time.
- Injection parameters.
- Associated Slurm job, if applicable.
- Tool used.
- Injection completion status.
- Supporting evidence.

This enables controlled experiments to be reproduced and their monitoring observations to be independently investigated.

## 6.4 Dataset Traceability

Every analytical observation should be traceable to its source.

The research should preserve:

- Original Prometheus measurements.
- Original Slurm records.
- Original application configurations.
- Original application outputs and logs.
- Experimental registry entries.
- Data preprocessing operations.
- Derived anomaly and failure labels.

Raw measurements should remain unchanged.

Cleaning, aggregation, feature extraction and label construction should produce separate derived datasets.

This separation is important for reproducibility and for investigating unexpected model predictions.

---

# 7. Workload-to-Telemetry Analysis

## 7.1 Purpose

Workload-to-telemetry analysis investigates how individual applications influence the observed operational behaviour of the cluster.

It represents the analytical stage between collecting infrastructure metrics and evaluating machine learning models.

Rather than assuming that an application produces a particular resource profile, the analysis should establish its actual behaviour using the collected monitoring observations.

## 7.2 Per-Application Analysis

For each workload, the following measurements should be investigated:

**CPU behaviour**

- Mean CPU utilisation.
- Median CPU utilisation.
- Maximum CPU utilisation.
- CPU I/O wait.
- Variability throughout execution.

**Memory behaviour**

- Mean memory utilisation.
- Maximum memory utilisation.
- Available memory.
- Changes during execution.

**Network behaviour**

- Receive throughput.
- Transmit throughput.
- Network errors.
- Differences between participating nodes.

**Storage behaviour**

- Disk read activity.
- Disk write activity.
- Disk I/O utilisation.
- CPU I/O wait.

**Temporal behaviour**

- Execution duration.
- Changes before and after execution.
- Resource-utilisation variability.
- Application execution phases, where identifiable.

These measurements provide a basis for comparing workload characteristics.

## 7.3 Node-Level Comparison

For distributed workloads, observations should be compared across participating nodes.

The objective is to investigate whether resource utilisation differs between nodes during the same application execution.

For example, if HemeLB executes across two compute nodes, the analysis should establish whether their CPU, memory and network behaviour is comparable or whether differences emerge during execution.

The same principle applies to HPL and distributed HPCC workloads.

Differences should be interpreted in the context of process placement, resource allocation and application configuration.

## 7.4 Headnode Behaviour

The headnode should be analysed separately from compute nodes.

The analysis should investigate:

- CPU utilisation during job submission and scheduling.
- Memory consumption associated with management services.
- Slurm controller activity.
- Prometheus and Grafana activity.
- Monitoring-related resource overhead.
- Unexpected resource changes during compute-node workloads.

This is necessary because the headnode may exhibit operational changes associated with management activities even when no computational application is executing directly on it.

---

# 8. Data Quality, Coverage and Experimental Sufficiency

## 8.1 Importance of Data Quality

The effectiveness of machine learning models depends not only on the quantity of available observations but also on their quality, completeness and representativeness.

A dataset containing millions of monitoring observations may still be unsuitable for evaluating workload-aware anomaly detection if most observations originate from idle periods.

Likewise, a dataset containing many application executions may be insufficient if the execution intervals cannot be associated reliably with monitoring records.

Data sufficiency must therefore be assessed using both statistical coverage and experimental coverage.

## 8.2 Data Coverage Requirements

The following information should be evaluated:

| Coverage dimension | Assessment |
|---|---|
| Application coverage | Number of observations available for each workload |
| Execution coverage | Number of executions per application |
| Node coverage | Number of observations per node |
| Temporal coverage | Duration of monitoring availability |
| Metric coverage | Availability of required monitoring metrics |
| Baseline coverage | Availability of idle and normal observations |
| Anomaly coverage | Availability of controlled abnormal-condition observations |
| Failure coverage | Availability of independently verified failures |
| Configuration coverage | Availability of application parameters |
| Scheduler coverage | Availability of corresponding Slurm records |

## 8.3 Missing Data and Monitoring Gaps

Missing monitoring observations should be investigated before preprocessing.

A missing value may result from:

- Exporter unavailability.
- Prometheus scraping interruptions.
- Node downtime.
- Metric-specific collection limitations.
- Monitoring configuration changes.
- Data processing or extraction errors.

These conditions have different meanings.

For example, a node being unavailable is not equivalent to an ordinary missing CPU measurement.

Missingness should therefore be analysed rather than automatically replaced with zero.

## 8.4 Sampling Frequency and Execution Duration

The Prometheus sampling interval influences the number of observations available during each workload execution.

Short benchmark executions may produce relatively few observations.

For this reason, the execution duration and sampling interval should be considered together.

The analysis should report:

- Sampling interval.
- Number of observations per execution.
- Actual execution duration.
- Missing observations within execution windows.
- Availability of pre-execution and post-execution observations.

## 8.5 Repeated Workload Executions

Repeated executions are important for evaluating whether observed resource patterns are consistent.

A single execution may be influenced by temporary background activity, system state or other environmental conditions.

Where possible, workloads should be executed more than once under comparable configurations.

This makes it possible to investigate:

- Whether similar executions produce comparable resource profiles.
- Whether execution parameters influence utilisation.
- Whether node-level differences are consistent.
- Whether the model generalises across different execution instances.

## 8.6 Workload Imbalance

Uneven data distribution across workload categories may introduce bias into machine learning evaluation.

For example, if idle observations substantially outnumber scientific application observations, the model may learn an incomplete representation of normal cluster behaviour.

Similarly, if one application dominates the training dataset, the model may be less familiar with other legitimate workloads.

The distribution of observations should therefore be examined across workload categories, node roles and execution periods.

However, balancing the dataset should not involve indiscriminately deleting genuine observations. Data selection and weighting should preserve the underlying temporal and operational characteristics of the system.

---

# 9. Relevance to Machine Learning-Based Anomaly Detection

## 9.1 Workload-Dependent Normal Behaviour

A fundamental consideration in this research is that normal HPC behaviour is not represented by one constant resource-utilisation profile.

Different applications generate different computational demands, and these demands may change during execution.

For example, sustained CPU utilisation during HPL execution may be expected, while increased memory consumption during a scientific simulation may be consistent with its computational requirements.

Similarly, network activity during distributed MPI execution may represent normal communication between participating processes.

Consequently, the interpretation of an individual metric should consider the broader system context.

## 9.2 Evaluating Model Generalisation

The selected workloads provide an opportunity to investigate model generalisation across different application types.

For example, a model trained using observations from HPL and HPCC can be evaluated against DFTB+, HemeLB and ASCOT5 execution periods.

This makes it possible to investigate whether the learned representation of normal behaviour extends to scientific workloads that were not dominant in the training data.

Relevant research questions include:

1. Does the model identify legitimate computational activity as anomalous?
2. Does the model respond differently to CPU-intensive and memory-intensive workloads?
3. Can it accommodate differences between single-node and distributed execution?
4. Does including scheduler information improve anomaly interpretation?
5. Can it distinguish unusual resource behaviour from normal application execution phases?

## 9.3 False Positive Considerations

A false positive occurs when normal behaviour is incorrectly classified as abnormal.

In the context of HPC monitoring, this may occur when a model identifies expected workload-related resource utilisation as an anomaly.

For example, high CPU utilisation during HPL execution may be flagged if the model has learned that normal CPU utilisation is generally low.

Such behaviour would reduce the practical usefulness of the monitoring system.

The workload experiments provide a means of evaluating whether the model produces excessive false positives during legitimate computational activity.

## 9.4 Distinguishing Anomalies from Failures

An anomaly and a failure represent different operational concepts.

An anomaly is an observation or behavioural pattern that deviates from an established representation of normal behaviour.

A failure represents an actual loss or degradation of a system component or service.

An anomalous observation does not necessarily result in a failure, and some failures may occur without a sufficiently distinctive preceding anomaly in the available monitoring metrics.

For this reason, the research distinguishes between:

- Normal workload-related behaviour.
- Abnormal resource-utilisation patterns.
- Potential indicators of impending failure.
- Confirmed operational failures.

The selected benchmarks and applications primarily contribute to understanding workload-dependent normal behaviour. Controlled abnormal conditions and verified failure events are required to investigate the other categories.

---

# 10. Experimental Considerations and Limitations

## 10.1 Application Configuration

The same application may produce different resource-utilisation patterns under different configurations.

For example, HPL matrix dimensions, HemeLB lattice resolution and ASCOT5 marker counts influence computational requirements.

Application identity alone is therefore insufficient for describing an experiment.

Relevant input parameters and execution configurations should be retained.

## 10.2 Short Execution Periods

Some benchmark executions may be too short to produce sufficient monitoring observations at the selected Prometheus sampling interval.

Short executions should be interpreted carefully because they may not provide enough observations to establish a meaningful time-series profile.

## 10.3 Resource Allocation

Experiments executed with different CPU allocations, memory limits and node counts are not necessarily directly comparable.

The allocated resources should be recorded and considered when comparing workload behaviour.

## 10.4 Concurrent Workloads

When several applications execute simultaneously, observed infrastructure metrics may represent combined resource demands.

Such observations cannot necessarily be attributed to one application.

Where concurrent execution occurs, allocation information for all relevant jobs should be retained.

## 10.5 Monitoring Coverage

Not every infrastructure characteristic is necessarily available through the same exporter or monitoring interface.

For example, CPU temperature and detailed hardware-health indicators may require additional collectors or hardware-specific interfaces. On the Mini-HPC, the Node Exporter `hwmon` and `rapl` collectors fail on every scrape because the nodes are virtual machines, so temperature and power measurements are unavailable.

The absence of a metric should not automatically be interpreted as a normal measurement.

## 10.6 Job Failures and Scientific Validity

A failed Slurm job does not automatically establish that a hardware failure occurred.

Failures may result from application errors, incorrect configurations, resource limits, software dependencies or infrastructure problems.

Similarly, successful job completion does not necessarily demonstrate that the scientific calculation produced a valid result.

Job states, exit codes, application logs and system logs should therefore be interpreted together.

---

# 11. Contribution to the Research Objectives

The workload experiments contribute to several project objectives.

| Research objective | Contribution |
|---|---|
| Infrastructure monitoring | Generate telemetry under different computational conditions |
| Normal behaviour characterisation | Establish workload-dependent resource-utilisation patterns |
| Anomaly detection | Investigate whether normal computational activity is incorrectly flagged |
| Model generalisation | Evaluate model behaviour across different application types |
| Node-level analysis | Investigate resource differences between participating compute nodes |
| Scheduler integration | Associate infrastructure telemetry with application execution |
| Dataset development | Build a workload-aware experimental dataset |
| Failure prediction | Provide workload context when investigating potential early-warning indicators |

The central contribution is the introduction of computational diversity into the monitoring experiments.

Rather than evaluating models only against idle periods or one benchmark, the research considers multiple forms of HPC activity.

This provides a more representative basis for evaluating anomaly detection in an environment designed to execute different scientific applications.

---

# 12. Conclusion

This document has examined the HPC benchmarks and scientific applications employed in the Predictive HPC Cluster Monitoring using Machine Learning project.

HPL and HPCC provide standardised approaches for exercising computational, memory and communication characteristics of HPC systems.

DFTB+, HemeLB and ASCOT5 introduce scientific application workloads with different computational requirements, parallelisation approaches and execution characteristics.

Together, these workloads provide a foundation for investigating the relationship between application execution and infrastructure telemetry.

Their inclusion is particularly relevant to machine learning-based anomaly detection because normal HPC behaviour is inherently dependent on the workload being executed.

High CPU utilisation, increased memory consumption or elevated network throughput cannot be interpreted as abnormal without considering the computational activity responsible for those observations.

The integration of Prometheus telemetry, Slurm execution records and application-specific metadata provides a means of establishing this operational context.

Furthermore, the experimental data requirements presented in this document establish a framework for assessing dataset completeness, workload diversity, temporal alignment and label reliability.

Ultimately, the objective is to investigate whether machine learning models can distinguish legitimate workload-dependent variations from abnormal system behaviour and whether these observations can contribute to identifying potential indicators of node or cluster failures.

---

# 13. References

## 13.1 Peer-Reviewed Literature

**[1] HPL**

Petitet, A., Whaley, R.C., Dongarra, J. and Cleary, A. (2008). *HPL – A Portable Implementation of the High-Performance LINPACK Benchmark for Distributed-Memory Computers*. Innovative Computing Laboratory, University of Tennessee.

Available at: https://icl.utk.edu/hpl/

**[2] HPCC**

Luszczek, P.R., Bailey, D.H., Dongarra, J.J., Kepner, J., Lucas, R.F., Rabenseifner, R. and Takahashi, D. (2006). The HPC Challenge (HPCC) benchmark suite. In: *Proceedings of the 2006 ACM/IEEE Conference on Supercomputing*.

https://doi.org/10.1145/1188455.1188677

**[3] DFTB+**

Hourahine, B., Aradi, B., Blum, V., Bonafé, F., Buccheri, A., Camacho, C. et al. (2020). DFTB+, a software package for efficient approximate density functional theory based atomistic simulations. *The Journal of Chemical Physics*, 152, 124101.

https://doi.org/10.1063/1.5143190

**[4] HemeLB**

Mazzeo, M.D. and Coveney, P.V. (2008). HemeLB: A high performance parallel lattice-Boltzmann code for large scale fluid flow in complex geometries. *Computer Physics Communications*, 178(12), pp. 894–914.

https://doi.org/10.1016/j.cpc.2008.02.013

**[5] HemeLB Performance Analysis**

Groen, D., Hetherington, J., Carver, H.B., Nash, R.W., Bernabeu, M.O. and Coveney, P.V. (2013). Analyzing and Modeling the Performance of the HemeLB Lattice-Boltzmann Simulation Environment. *Journal of Computational Science*, 4(5), pp. 412–422.

https://doi.org/10.1016/j.jocs.2013.03.002

**[6] ASCOT5**

Varje, J., Särkimäki, K., Kontula, J., Ollus, P., Kurki-Suonio, T., Snicker, A. and Hirvijoki, E. (2019). High-performance orbit-following code ASCOT5 for Monte Carlo simulations in fusion plasmas.

https://arxiv.org/abs/1908.02482

## 13.2 Official Technical Documentation

**[7] HPL Documentation**

Innovative Computing Laboratory. HPL: A Portable Implementation of the High-Performance LINPACK Benchmark.

https://icl.utk.edu/hpl/

**[8] HPCC Documentation**

HPC Challenge. HPC Challenge Benchmark Suite.

https://www.hpcchallenge.org/hpcc/

**[9] DFTB+ Documentation**

DFTB+. About DFTB+ and its computational capabilities.

https://www.dftbplus.org/about/index.html

**[10] HemeLB Source Repository**

HemeLB Development Team. HemeLB: High-performance lattice-Boltzmann simulation software.

https://github.com/hemelb-codes/hemelb

**[11] ASCOT5 Documentation**

ASCOT5 Development Team. ASCOT5: High-performance orbit-following code for fusion plasma physics and engineering.

https://ascot4fusion.github.io/ascot5/

---

# 14. Document Information

| Attribute | Description |
|---|---|
| Project | Predictive HPC Cluster Monitoring using Machine Learning |
| Document | HPC Benchmark and Scientific Workload Characterisation |
| Document type | Research literature and experimental methodology |
| Primary focus | Workload characteristics and their relevance to anomaly detection |
| Benchmark workloads | HPL and HPCC |
| Scientific applications | DFTB+, HemeLB and ASCOT5 |
| Monitoring technologies | Prometheus, Node Exporter and Slurm |
| Analytical technologies | Python and Scikit-learn |
| Research application | HPC anomaly detection and predictive monitoring |
| Version | 4 — integrated with measured workload profiles and corrected accounting findings (17 November 2026) |
| Evidence period | Mini-HPC telemetry and Slurm records, 18 October–12 November 2026 (UTC) |

**Research principle:** High resource utilisation is not inherently abnormal. Its interpretation must consider the executing workload, resource allocation, temporal behaviour and supporting system evidence.

**Evidence principle:** Literature establishes the computational characteristics of the selected software. Claims about actual resource behaviour on the experimental cluster must be supported by Prometheus measurements, Slurm execution records and experimental observations.

---

# 15. Empirical Cluster Data and Experimental Evidence

This section complements the literature and methodology of Sections 1–14 with evidence from the Mini-HPC environment.

Sections 1–14 describe the computational characteristics *expected* of each workload. This section reports what was *measured*. Every quantitative statement here is computed from one of four sources:

- the Prometheus telemetry of the three compute nodes (18 October–12 November 2026, 15-second resolution);
- Slurm accounting;
- the Slurm controller and node daemon journals;
- the canonical experiment register (version `2026-11-16-v3`).

Expected behaviour is not presented as a measured result unless it is supported by these sources.

## 15.1 Synthetic Reference Dataset (July–September 2026)

The project also holds a separate tabular dataset made up of `metrics.csv`, `nodes.csv`, `events.csv`, `labels.csv` and `data_dictionary.csv`. Its metadata records a deterministic random seed (`20261009`) and simulated workload states lasting between 30 minutes and 18 hours. **The dataset is therefore generated by simulation; it is not a record of the Mini-HPC cluster.** Its structure confirms this:

- it describes 12 nodes, whereas the Mini-HPC has four;
- it contains event types that never occurred on the Mini-HPC, such as `thermal_shutdown`, `power_loss` and `disk_failure`.

**Table 15.1.** Summary of the synthetic reference dataset (as documented).

| Attribute | Recorded value |
|---|---:|
| Period | 1 July–30 September 2026 |
| Simulated nodes | 12 |
| Metric records | 317,952 |
| Records per node | 26,496 (identical for every node) |
| Metric columns | 19 |

The columns cover the following measurements:

- CPU utilisation, CPU I/O wait and CPU temperature;
- memory utilisation and available memory;
- load averages;
- scratch-storage utilisation;
- disk read and write activity, and disk I/O utilisation;
- network receive and transmit activity, and network errors;
- node uptime.

The identical record count per node is a property of the generator, not evidence of uninterrupted monitoring.

![Figure 1](images/figure-01.png)

**Figure 1.** Event-table rows by event type in the synthetic dataset. The values are row counts, not counts of independent incidents: one event may span several rows.

![Figure 2](images/figure-02.png)

**Figure 2.** Missing values in selected metrics of the synthetic dataset. Missing values must be investigated per node and timestamp before any imputation, and must never be replaced with zero.

The synthetic dataset is appropriate for developing and testing data pipelines. It is **not** evidence about the behaviour of the Mini-HPC workloads. It must not be pooled with Mini-HPC telemetry, nor used to report detection or prediction performance for the cluster.

## 15.2 Cluster and Scheduler Context

The experiments ran on the Mini-HPC cluster (`ClusterName=mini-hpc`): three compute nodes (`compute001`–`compute003`) managed by a headnode. Slurm reports 8 CPUs and 16,016 MB of real memory per compute node. Two independent sources agree with this:

- Prometheus records `node_memory_MemTotal_bytes` of 15.64 GiB, which is 16,016 MiB.
- Prometheus records eight virtual CPUs per compute node.

The compute nodes have no swap and mount shared storage from the headnode over NFS. Accounting is stored by SlurmDBD in MySQL (Section 16).

## 15.3 Observed Workload Inventory

Every Slurm job in the study period has an execution record from one of two sources:

- **Jobs 55–199:** Slurm accounting (`sacct -X`, exported in UTC).
- **Jobs 2–54:** the Slurm controller journal (`slurmctld`), for jobs that ran before accounting existed (Section 16.3).

Jobs were grouped into workload families by the job name recorded in accounting, for example `hpl-night`, `hpcc-full`, `dftb-480-evening`, `hemelb-phased` and `ascot-3node-full`. Two pre-accounting jobs could also be identified from the register: Job 34 (HPL) and Job 51 (ASCOT5). The controller journal does not record job names, so the remaining jobs before 7 November are reported as *unattributed*.

Three jobs named `llama-*` correspond to LLM inference, a workload not included in the experimental plan of Section 3. Jobs that ran fault injections are reported separately in Section 15.6.

**Table 15.2.** Workload inventory, 18 October–12 November 2026. Node-hours are execution duration multiplied by the number of allocated nodes.

| Workload family | Jobs | Multi-node jobs | Node-hours | Median duration (min) | Jobs shorter than 2 min |
|---|---:|---:|---:|---:|---:|
| HPL | 12 | 12 | 19.9 | 32.4 | 0 |
| HPCC | 10 | 10 | 15.9 | 41.4 | 0 |
| DFTB+ | 9 | 9 | 14.4 | 54.1 | 1 |
| HemeLB | 16 | 16 | 45.9 | 32.3 | 3 |
| ASCOT5 | 26 | 19 | 17.5 | 11.0 | 9 |
| LLM inference | 3 | 1 | 0.1 | 1.7 | 2 |
| Unattributed (pre-accounting) | 17 | 15 | 10.4 | 12.0 | 2 |
| Test / interactive | 35 | 17 | 1.6 | 0.1 | 24 |
| **Total** | **128** | **99** | **125.9** | | **41** |

The 125.9 node-hours of registered workload represent **6.7%** of the 1,872 node-hours the three compute nodes were observed over the 26 days. Activity is concentrated after 7 November (Figure 3).

![Figure 3](images/figure-03.png)

**Figure 3.** Timeline of Slurm jobs by workload family, together with controlled fault injections, planned stress tests and log-confirmed operational faults. Each row is a workload family; position, not colour, identifies the family. The dashed line marks the installation of Slurm accounting.

Execution durations range from under one second to 150 minutes (Figure 4). This matters for monitoring because telemetry is sampled every 15 seconds:

- A job shorter than 15 seconds may leave no sample at all.
- A job shorter than two minutes yields at most eight samples, too few to characterise a resource profile.

Forty-one jobs, mostly tests and short ASCOT5 runs, fall below two minutes. For example, the HPCC validation run Job 10 (29 October, 10:52:25–10:52:28 UTC, `compute003`; HPL N = 1,000, 49.48 GFLOP/s, residual check passed) lasted three seconds. It is therefore effectively invisible in the telemetry. Its value lies in validating the software installation, not in characterising HPCC's resource behaviour.

![Figure 4](images/figure-04.png)

**Figure 4.** Execution duration of every Slurm job (logarithmic scale), with the number of jobs and the node-hours of each family. Reference lines mark one 15-second sample and eight samples (two minutes).

## 15.4 Measured Resource Profiles

For every job and allocated node, resource statistics were computed from the 15-second telemetry. To avoid attributing one job's load to another, only the samples in which that job was the *sole* registered activity on the node were used. For HPL, HPCC, DFTB+ and HemeLB this covered 99.8–100% of samples; for ASCOT5 it covered 95.6%. Job–node pairs with fewer than eight such samples were excluded. Table 15.3 summarises the results, and Figure 5 shows every job–node value.

**Table 15.3.** Measured resource profiles: medians across job–node pairs, with the maximum where stated. The idle baseline is the mean over all samples with no registered event or allocation.

| Workload family | Job–node pairs | CPU utilisation, mean (%) | CPU utilisation, 95th percentile (%) | Peak memory used, median / max (%) | Network receive (Mbit/s) | Load average (1 min) |
|---|---:|---:|---:|---:|---:|---:|
| HPL | 36 | 99.5 | 100.0 | 42.0 / 44.6 | 933 | 7.76 |
| HPCC | 30 | 99.5 | 100.0 | 61.5 / 82.9 | 525 | 7.82 |
| DFTB+ | 16 | 25.6 | 26.1 | 3.1 / 3.5 | 365 | 1.99 |
| HemeLB | 40 | 2.7 | 7.3 | 2.7 / 4.8 | 0.15 | 0.23 |
| ASCOT5 | 36 | 58.5 | 69.4 | 3.2 / 15.3 | 0.04 | 4.76 |
| Unattributed (pre-accounting) | 36 | 74.7 | 75.0 | 3.1 / 75.8 | 0.02 | 5.80 |
| *Idle baseline* | — | *0.18* | *1.42 (99th percentile)* | *2.71 (mean)* | *0.32* | *0.015* |

![Figure 5](images/figure-05.png)

**Figure 5.** Resource profile of each job on each node (dots), the median per family (bar) and the idle baseline (dashed line). Network receive is shown on a logarithmic scale.

The measurements support five observations.

1. **HPL and HPCC saturate the compute nodes.**
   - CPU utilisation is effectively 100% on every node.
   - The load average settles near 7.8, matching the eight vCPUs.
   - Inter-node traffic is substantial and symmetric (about 930 Mbit/s for HPL and 525 Mbit/s for HPCC).

   The two benchmarks cannot be told apart by CPU behaviour alone. They differ in memory: HPL peaks at about 42% of memory. HPCC runs fall into two groups, peaking near 40% or near 83%, which is consistent with different problem sizes in different configurations.
2. **DFTB+ is moderately loaded and communication-bound.** Its two-node runs use about a quarter of each node's CPU, roughly two of eight vCPUs, with steady traffic of about 365 Mbit/s in each direction and little memory. This profile is far from the benchmark profile, and a detector trained on benchmarks would need to accommodate it.
3. **HemeLB runs show almost no node-level activity.** The median CPU utilisation is 2.7%, even though HemeLB accounts for the largest share of workload node-hours (45.9). In the longest runs (`hemelb-phased`, 150 minutes), only `compute001` shows a brief burst of about 13% at the start, after which all three nodes remain near idle (Figure 6). Some shorter HemeLB runs reached 25% or 73%. The telemetry therefore does not establish that the long HemeLB runs performed sustained computation. Their application output should be checked before they are used as examples of HemeLB behaviour (Section 19).
4. **ASCOT5 is variable.**
   - CPU utilisation is moderate to high (median 58.5%), with regular periodic dips.
   - Memory is low, except in the high-memory configurations (up to 15%).
   - Network traffic is negligible in most runs, but reaches about 1.8 Gbit/s in a few distributed configurations.
5. **Every workload family is clearly separated from the idle baseline,** and the families differ from one another. A single global notion of "normal" therefore cannot accommodate all of them. This finding supports the workload-aware monitoring principle of Section 9.

## 15.5 Node-Level Behaviour During Distributed Execution

Section 7.3 called for comparing resource use across the nodes of one distributed job. Figure 6 does this for one representative run of each family.

![Figure 6](images/figure-06.png)

**Figure 6.** CPU utilisation of each allocated node during one representative run per family, from five minutes before the start to five minutes after the end. The shaded region is the execution interval. In the HPL and HPCC panels, the three node traces coincide almost exactly.

Three patterns emerge:

- **Uniform load.** HPL and HPCC load all nodes identically.
- **Placement imbalance.** ASCOT5 shows a persistent imbalance: `compute001` runs roughly 15 percentage points higher than the other two nodes throughout the run, with synchronised periodic dips on all nodes. This is consistent with uneven rank or thread placement and is not an anomaly.
- **Edge behaviour.** DFTB+ loads its two nodes identically. Its panel also shows why the pre- and post-execution intervals of Section 5.5 matter: the run is immediately preceded and followed by other DFTB+ jobs at different load levels.

These patterns show why per-node anomaly scores must be interpreted together with the job's allocation. A node that runs hotter than its peers inside a distributed job is not necessarily abnormal.

## 15.6 Job 51 and Controlled Abnormal-Condition Experiments

Job 51 shows why application execution, fault-injection events and telemetry must be represented separately. The register contains two entries associated with it:

| Record | Classification | UTC interval | Node scope |
|---|---|---|---|
| `nov05_ascot_job51` | Benchmark workload, aborted | 5 Nov, 18:31:21–18:48:09 | compute001, compute002, compute003 |
| `nov05_distributed_mpi_stall` | Controlled fault injection | 5 Nov, 18:35:13–18:48:09 | compute001, compute002, compute003 |

The MPI-stall injection is nested within the ASCOT5 parent job. These are one workload and one event within it, not two independent executions. Three sources corroborate the job:

- The controller journal records its allocation at 18:31:21 UTC on `compute[001-003]` and a kill request at 18:48:09 UTC.
- The node daemons record the launch independently on each node: `compute001` batch launch at 18:31:21.350; step `51.0` task launch at 18:31:21.514 on `compute002` and `compute003`.
- The telemetry shows `compute002` ceasing CPU activity at 18:35:13 while `compute001` and `compute003` continue spinning until the cancellation.

Job 51 has no accounting record because accounting did not yet exist (Section 16.3).

The controlled experiments recorded in Slurm accounting are listed below.

| Experiment | Target | Method | UTC interval |
|---|---|---|---|
| CPU contention, step 185.1, within HPCC Job 185 | compute001 | `stress-ng`, 2 CPU workers at 70%, 120 s (completed after 120.04 s) | 11 Nov, 07:38:21–07:40:22 |
| FI-02-CPU, Job 192 | compute002 | CPU fault injection | 11 Nov, 12:46:29–12:48:29 |
| FI-03-MEM, Job 196 | compute001, compute003 | Memory-pressure injection | 11 Nov, 16:59:07–17:01:08 |
| ANOM-01-CPU, Job 198 | compute002 | CPU anomaly | 11 Nov, 19:01:11–19:03:21 |

A successfully completed injection command shows that the tool performed the requested action. It does not by itself establish the size of the resulting anomaly on the node. These injections are controlled abnormal conditions, not hardware failures, and they are not positive targets for failure prediction (Section 5.7.2).

## 15.7 Composition of the Observations

Figure 7 shows how the compute-node observations divide among registered contexts on each day.

![Figure 7](images/figure-07.png)

**Figure 7.** Daily share of compute-node observations by registered context (canonical register v3).

**Table 15.4.** Compute-node observations by registered context, 18 October–12 November 2026 (449,277 node-observations).

| Context | Observations | Share |
|---|---:|---:|
| No registered event or allocation | 413,585 | 92.06% |
| Slurm workload | 29,910 | 6.66% |
| Operational fault (log-confirmed) | 3,543 | 0.79% |
| Planned stress test | 1,110 | 0.25% |
| Controlled fault injection | 1,096 | 0.24% |
| Unconfirmed stall | 33 | 0.01% |

The data confirm the operational account of the period:

- 18–25 October was almost entirely idle, apart from the 21 October stress test.
- Light activity followed from 26 October. On 27 October the two NFS outages account for about a fifth of the day.
- Workloads dominate from 8 November, reaching about half of all observations on 9 and 11 November.

The imbalance is substantial: workload observations are outnumbered roughly 14 to 1 by observations with no registered activity, and those are concentrated in the period before 7 November. A model trained mainly on the earlier period would learn a predominantly idle notion of normal behaviour, which is the risk described in Section 8.6.

---

# 16. Slurm Accounting Reliability and Historical Evidence Reconciliation

## 16.1 Accounting Data Sources

Two accounting exports were examined:

- **Parent jobs:** `~/telemetry_v7/slurm_authoritative_jobs.psv`, produced with `sacct -X` for the window 18 October–13 November 2026. It contains 120 parent-job records.
- **Job steps:** `~/telemetry_v7/slurm_job_steps.psv`. It contains 3,079 records: 120 parent records and 2,959 steps.

Although the requested window begins on 18 October, **all 120 parent records are Jobs 55–199**, with start times between 7 November 18:56:21 UTC and 11 November 19:48:40 UTC. The export contains no job from before 7 November.

`Account` and `MaxRSS` are blank in every parent record, and `MaxRSS` is blank in every step. Parent jobs and steps are different accounting entities and must not be added together when counting executions.

## 16.2 Current Accounting Database

The accounting database (`slurm_acct_db`) contained 150 rows in `mini-hpc_job_table` and 4,408 in `mini-hpc_step_table`. All 150 job rows had `deleted = 0`. The earliest submission was on 7 November 2026 at 18:56:20 UTC, and the latest was on 17 November at 14:29:19 UTC.

At least one job that had not yet started had `time_start = 0`. Converted naively, this would appear as 1 January 1970, and it must not be read as a real start time. No row exists for Job 51, and no rows exist for 4–6 November.

## 16.3 Origin of the Accounting Coverage Boundary

The export and the database are consistent. Both begin with Job 55 on 7 November at 18:56, and the database's additional 30 rows are consistent with jobs submitted after the export window ended. The absence of earlier jobs is explained by the headnode's command history, which records the configuration and installation of SlurmDBD on that evening (Table 16.1).

**Table 16.1.** SlurmDBD installation on 7 November 2026 (UTC). The source is the headnode command (sudo) log, except for the MySQL start, which is taken from the MySQL service history.

| Time | Command |
|---|---|
| 18:33:55–18:36:30 | Creation of `/etc/slurm/slurmdbd.conf`, with ownership `slurm:slurm` and mode `600` |
| 18:39:49 | MySQL service started |
| 18:47:56 | Final edit of `slurmdbd.conf` |
| 18:49:01 | `systemctl enable --now slurmdbd` |
| 18:49:38 | `apt install -y slurmdbd` |
| 18:50:00 | `systemctl enable --now slurmdbd` |
| 18:56:21 | First accounting record (Job 55 starts) |

The SlurmDBD package was installed at 18:49:38, and the first accounting record follows seven minutes later. **Job accounting storage was therefore not in operation before 7 November.** The records of Jobs 2–54 were never written to the database; they were not lost from it.

Earlier status checks of `slurmdbd` (for example, on 30 October) do not contradict this. They show that the service was queried, not that it was running.

## 16.4 Recovery of Pre-Accounting Jobs from the Controller Journal

The Slurm controller logs every allocation (`sched: Allocate JobId=…`) and every completion (`_job_complete … done`, `Time limit exhausted`, `REQUEST_KILL_JOB`) to the system journal. The journal was exported in UTC for 18 October–13 November, and every job was reconstructed from it.

Validation is possible for the 114 jobs that appear in both the journal and accounting. For all of them, the start and end times agree **to the second**. On that basis, the journal is used as the record of the 53 jobs that ran before accounting existed. Figure 8 shows the coverage.

![Figure 8](images/figure-08.png)

**Figure 8.** Evidence available for each Slurm job, by start date. Before 7 November, jobs are recorded only in the controller journal. From 7 November, the journal and accounting record the same jobs with identical times.

The journal has two limitations:

- It does not record job names, so most pre-accounting jobs cannot be assigned to an application (the *unattributed* family in Section 15.3).
- It does not record resource usage.

## 16.5 Resource-Usage Collection Configuration

The Slurm configuration contains:

```ini
JobAcctGatherFrequency=30
JobAcctGatherType=jobacct_gather/none
```

The `jobacct_gather/none` plugin disables job resource sampling, and the configured frequency has no effect while it is set. This explains why `MaxRSS`, `AveRSS`, `MaxVMSize` and related usage fields are empty in every export. Empty fields must not be interpreted as zero usage. Prometheus telemetry is the source of node-level resource measurements in this research (Section 15.4).

## 16.6 Service and Configuration Observations

- **MySQL restarts.** MySQL stopped and restarted around 06:38 UTC on 13 November and around 21:38 UTC on 16 November. No gap in job numbering or accounting coverage has been associated with these restarts.
- **Configuration mismatch.** On 5 November, the controller journal repeatedly warned that the compute nodes appeared to have a different `slurm.conf` from the controller. This is a confirmed operational observation, but it has no bearing on the accounting boundary explained in Section 16.3.

## 16.7 Conclusions of the Accounting Investigation

1. Slurm accounting began on 7 November 2026 at 18:56 UTC, immediately after SlurmDBD was installed. Jobs before that date were never recorded in the database.
2. The parent-job export and the database agree; there is no discrepancy between them.
3. Jobs 2–54, including Job 51, are recovered from the controller journal. The journal matches accounting to the second wherever both exist.
4. Job resource-usage gathering was disabled (`jobacct_gather/none`), so Slurm provides no historical per-job memory or CPU usage.
5. Pre-accounting job names are unavailable, which limits the attribution of earlier workloads to specific applications.

---

# 17. Reconciliation Results and Data Interpretation

## 17.1 Canonical Experiment Register

The canonical register is `canonical_hpc_experiment_register_20261116_v8.csv`, register version `2026-11-16-v3`. It contains 166 records:

- 136 records carry a Slurm JobID reference. They contain 135 distinct references, because Job 51 appears twice.
- 30 records carry no JobID.
- 155 windows can be joined to telemetry rows, and 11 records are kept unjoined, with a documented resolution.

Of the distinct JobID references, 94 parent jobs were matched against the accounting export. The 41 unmatched references are explained by Section 16:

- 38 are JobIDs 5–51, which ran before accounting existed and are verified from the controller journal instead.
- The remainder are step-level or composite references, such as step `185.1`, which must be linked to its parent Job 185.

## 17.2 Parent-Job Validation

| Validation measure | Result |
|---|---:|
| Exact parent-job matches checked | 94 |
| Timestamp mismatches exceeding 60 seconds | 0 |
| Node-allocation mismatches | 0 |
| Records with missing timestamps | 0 |

Combined with the second-level agreement between controller journal and accounting (Section 16.4), this supports the accuracy of the register's job timestamps and node allocations. It does not, by itself, validate the event type, fault mechanism or causal interpretation of a record. Those rest on the host-log, telemetry and operator evidence cited in each register entry.

## 17.3 Records Without a JobID

The 30 records without a JobID are events that were not scheduled through Slurm. They fall into four groups:

- planned stress tests run directly with `stress-ng` or `iperf3`;
- fault injections run through `sudo` or `systemd-run`;
- log-confirmed operational faults, namely the 26–27 October storage and NFS incidents;
- an unconfirmed telemetry stall.

Their timing comes from host journals, kernel logs, operator reports converted from local time (UTC+2), and telemetry. A Slurm join is not applicable to them.

---

# 18. Implications for Workload-Aware Monitoring and Model Evaluation

The measured evidence confirms the central methodological position of this document: resource utilisation cannot be interpreted without workload context. It also makes that position concrete.

1. **Normal behaviour is multi-modal.**
   - HPL and HPCC saturate CPU and network.
   - DFTB+ runs at a quarter of CPU with steady communication.
   - ASCOT5 is variable and placement-dependent.
   - HemeLB, as executed here, is nearly idle.

   A detector whose notion of normal behaviour is learnt from the predominantly idle period before 7 November (Figure 7) will flag most legitimate workloads as anomalous. The workload profiles in Table 15.3 provide a measured basis for a workload-aware alternative.
2. **Scheduler context is available and reliable from 7 November.** Before that date it must come from the controller journal, which supplies times and nodes but not job names.
3. **Short jobs are unobservable at the monitoring resolution.** Jobs shorter than two minutes should not be used to characterise workloads. Those shorter than 15 seconds should not be expected to appear in the telemetry at all.
4. **Parent jobs, steps, nested injections and telemetry windows are different entities.** The data model must preserve these distinctions to avoid double counting and incorrect labels.
5. **Controlled anomalies and confirmed failures remain separate.** An injection is evidence of a deliberately induced abnormal condition. It is not a positive target for one-hour-ahead failure prediction.
6. **The synthetic dataset and the Mini-HPC telemetry are distinct.** The synthetic July–September dataset may support pipeline development, but conclusions about the cluster must rest on the Mini-HPC data alone.

---

# 19. Limitations and Outstanding Work

1. **HemeLB execution.** The long `hemelb-phased` runs show almost no node-level activity. It has not been established whether they computed as intended, ran with very few processes or were waiting. Their application logs should be checked before HemeLB results are interpreted.
2. **Pre-accounting job names.** For most jobs before 7 November, the application is unknown (17 jobs, 10.4 node-hours).
3. **Repetition and configuration.** Some families have few comparable runs, and application parameters are not yet linked to every job. Examples are the HPL matrix size, the HPCC problem size (Section 15.4) and the ASCOT5 marker counts.
4. **Unplanned workload.** LLM inference appears in the job history but is outside the experimental design and has only three short runs.
5. **Resource accounting.** Slurm resource gathering is disabled, so per-job usage is available only from node-level telemetry. It is therefore confounded when jobs share a node, which happens rarely here (95.6–100% of samples were job-exclusive).
6. **Hardware telemetry.** CPU temperature and other hardware sensors are unavailable on the virtualised nodes (see the data collection methodology). Items marked "CPU temperature, where available" in Section 3 cannot be measured on this cluster.
7. **Register follow-up.** The 11 unjoined register records and the step-level and composite references require continued, evidence-led review.
8. **Ground truth.** Controlled fault-injection labels should be validated against the retained scripts and the measured telemetry response before being used as ground truth.

## 19.1 Priority Follow-Up Actions

| Priority | Action | Expected outcome |
|---|---|---|
| High | Check HemeLB application output for the `hemelb-phased` and `hemelb-B-long` runs | Establish whether these runs are valid HemeLB workload examples |
| High | Record application parameters for every retained run | Enable like-for-like comparison of runs |
| High | Enable a job resource-gathering plugin (for example `jobacct_gather/cgroup`) in a controlled test | Obtain per-job memory and CPU usage for future runs |
| Medium | Repeat each workload family under fixed configurations within the fresh experiment campaign | Assess the repeatability of the profiles in Table 15.3 |
| Medium | Recover job names for Jobs 2–54 from batch scripts or shell history where available | Reduce the unattributed workload family |
| Medium | Compare controller and compute-node `slurm.conf` files | Resolve the configuration-mismatch warnings |
| Low | Decide whether LLM inference belongs in the experimental design | Either characterise it properly or exclude it explicitly |

---

# 20. Overall Conclusion

The selected benchmarks and scientific applications provide a diverse basis for characterising workload-dependent behaviour on the Mini-HPC cluster.

The measured telemetry confirms that the workloads produce distinct and reproducible resource signatures:

- HPL and HPCC saturate CPU (99.5%) with heavy inter-node traffic;
- DFTB+ runs at about a quarter of CPU with steady communication;
- ASCOT5 runs at variable, placement-dependent load;
- HemeLB, as executed, shows little node-level activity.

All of these differ markedly from the idle baseline, against which more than 92% of the observations were collected.

The accounting investigation resolved the question left open in earlier versions of this document. Slurm accounting began on 7 November 2026, when SlurmDBD was installed, so earlier jobs were never recorded rather than lost. Those jobs have been recovered from the controller journal, which agrees with accounting to the second wherever both exist. Two constraints remain:

- job resource gathering was disabled;
- names of the pre-accounting jobs are unavailable.

Node-level telemetry is therefore the authoritative source of resource measurements.

The evidence supports a multi-source methodology:

- **Prometheus** for measured node behaviour;
- **Slurm accounting and the controller journal** for execution context;
- **host logs** for faults and injections;
- **the canonical register** for provenance.

The research must continue to distinguish normal workload-dependent behaviour, controlled anomalies, potential failure indicators and confirmed failures. An anomaly is not automatically a failure, and a controlled injection is not evidence of an impending hardware failure.

**Research principle:** High resource utilisation is not inherently abnormal. Its interpretation must consider the executing workload, resource allocation, temporal behaviour and supporting system evidence.

**Evidence principle:** Literature establishes expected computational characteristics. Claims about actual cluster behaviour must be supported by measured telemetry, verified execution records and traceable experimental evidence.
