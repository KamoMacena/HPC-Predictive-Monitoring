# Fault Injection and Failure Characterisation in High-Performance Computing

### Research Report on Fault-Injection Experiments for Predictive HPC Cluster Monitoring

**Document type:** Research report and experimental study overview  \
**Research area:** HPC dependability, resilience engineering, fault injection and system monitoring  \
**Project:** Predictive HPC Cluster Monitoring  \
**System under study:** Three-node Slurm-managed HPC cluster with shared storage  \
**Experimental period covered:** 2–11 November 2026  \
**Version:** 1.0

---

## Abstract

Fault injection is an experimental method used to introduce controlled faults or fault-like conditions into a computing system in order to examine how the system responds. In high-performance computing (HPC), these experiments are important because scientific applications depend on coordinated execution across compute nodes, communication networks, shared storage, operating-system resources and parallel runtime environments. A disturbance in one component may remain local, interrupt an individual process, delay communication between MPI ranks, or propagate into a wider application or service disruption.

This report documents the fault-injection and related subsystem stress experiments conducted on the project’s Slurm-managed HPC cluster. The scenarios cover CPU contention and oversubscription, memory pressure and leaks, cgroup-limited out-of-memory termination, network packet loss, storage-capacity pressure, NFS metadata activity, file-descriptor exhaustion, distributed MPI stalls and application-level segmentation faults. For each scenario, the report explains the fault model, the purpose of the experiment, the intervention recorded in the project evidence, the system behaviour being investigated and the telemetry or logs that are relevant to its analysis.

The report also distinguishes controlled fault injection from subsystem performance testing, anomaly stimulation, ordinary scientific workloads and unplanned operational incidents. This distinction is important when interpreting monitoring data: a stress process that completes successfully does not necessarily mean that a system failure occurred, and an abnormal telemetry interval is not automatically a valid failure label. The final sections describe the experimental evidence requirements and explain how the recorded interventions can support anomaly detection and future failure prediction without confusing these two objectives.

## Keywords

HPC, fault injection, system resilience, dependability, CPU contention, memory pressure, network impairment, NFS, MPI, Slurm, Prometheus, anomaly detection, failure prediction.

---

## Executive Summary

The experiments were designed to expose the HPC cluster and its monitoring pipeline to selected operating conditions that may not be adequately represented by normal scientific workloads alone. Through controlled resource-pressure conditions, communication impairments, process-level failures and shared-filesystem workloads, the study examined the behaviour of affected nodes, dependent services and distributed applications before, during and after each intervention. The experiments aimed to characterise the resulting system responses and identify observable changes in cluster behaviour under these conditions.

**The principal experimental domains were:**

The experimental investigation covered six principal domains of HPC system behaviour:

1. **CPU and scheduling:** CPU contention, resource starvation and CPU oversubscription.

2. **Memory**: Controlled memory pressure, progressive memory allocation, memory leakage and cgroup-constrained process termination.

3. **Network communication**: Partial packet loss and high-volume interconnect traffic.

4. **Storage and filesystems**: Local I/O performance, filesystem capacity pressure and shared NFS metadata activity.

5. **Operating-system resources**: File-descriptor leakage and resource exhaustion.

6. **Distributed applications**: MPI progress stalls and application-level process termination through segmentation faults (SIGSEGV).

These domains represent the range of resource and application behaviours investigated within the experimental study. They include controlled fault injections, resource stress tests and anomaly-inducing workloads. The classification of an experiment is based on the condition introduced and its intended effect; the occurrence of a system-level failure is established separately through experimental evidence.

![Overview of the documented HPC fault and stress scenarios](images/00_visual_overview.png)

*Figure 1. Overview of the fault and stress scenarios examined in the cluster study. The illustration is conceptual and does not represent measured results.*

## 1. Introduction

### 1.1 Background

High-performance computing systems combine processors, memory, storage, interconnects, operating systems, job schedulers and parallel programming environments to execute computationally intensive workloads. Their performance and availability depend on the coordinated operation of these components. In a distributed application, processes may execute on different nodes while exchanging messages, synchronising at execution points and accessing common storage services.

This interdependence means that a local problem can affect the progress of a wider application. Network packet loss may delay communication; an NFS service slowdown may block filesystem operations on several compute nodes; memory pressure may cause an application process to be terminated; and a paused MPI rank may leave other ranks waiting at communication or synchronisation points. The resulting symptoms may appear across several monitoring domains rather than in a single metric.

Fault-injection research provides a controlled way to investigate these conditions. Instead of waiting for a naturally occurring event, a researcher selects a fault model, specifies where and how it will be introduced, and observes the system response. The objective is to understand the relationship between the intervention and the resulting behaviour, not simply to make the cluster fail.

### 1.2 Rationale for Controlled Fault Injection

Naturally occurring failures provide important operational evidence, but they can be infrequent, unpredictable and difficult to reproduce. Their exact start time, initiating cause and impact scope may also be uncertain. Controlled fault injection makes it possible to investigate selected failure conditions under defined experimental parameters and within bounded execution intervals. This provides a more structured basis for observing system behaviour, assessing the effectiveness of monitoring mechanisms and evaluating the response of HPC resources to controlled fault conditions.

For a predictive HPC monitoring system, this is useful because normal scientific benchmarks do not necessarily exercise every failure mechanism. A healthy HPL or scientific simulation run may produce high CPU utilisation and network traffic without representing a fault. Conversely, a memory leak, file-descriptor leak or NFS stall may produce important degradation patterns that are not represented adequately by ordinary benchmark execution.

The experiments in this study were therefore selected to exercise several distinct resource and application domains. These conditions provide examples for examining how telemetry changes under controlled pressure and how those changes relate to process, scheduler and application behaviour.

### 1.3 Research Aim

The primary aim of this study is to investigate the effects of selected fault and resource-pressure conditions on the behaviour and observable state of a small-scale High-Performance Computing (HPC) cluster. The study seeks to characterise the resulting system responses and establish an evidence-based experimental record to support the development and evaluation of predictive HPC monitoring approaches.
The specific objectives are to:

- introduce or reproduce CPU, memory, network, storage, filesystem, operating-system and application-level conditions;
- observe the effects of each intervention on the target node and any dependent nodes or services;
- identify the telemetry and system logs that can help distinguish one fault class from another;
- compare pre-intervention, intervention and recovery behaviour;
- preserve exact execution parameters, target nodes, Slurm job context and evidence status; and
- provide reliable event annotations that can be considered separately for anomaly detection and future failure prediction.

### 1.4 Scope

This report focuses on the scenarios recorded in the project’s progress report and November experiment register. It includes confirmed 11 November FI-01, FI-02 and FI-03 records, as well as earlier report-described scenarios from 2–6 November. It also records related subsystem stress tests and anomaly stimulation where those activities help explain the experimental programme. It does not claim that every recorded stress test caused a failure, nor that every report-described event has been independently verified using its original logs.

---

## 2. Conceptual Foundations

### 2.1 Fault, error and failure

A fault is defined as the hypothesised cause of an incorrect system state or behaviour. Within the context of this study, examples include CPU contention, imposed memory constraints, network packet loss and process-level error conditions.

An error refers to an incorrect internal state that may arise as a consequence of a fault. Depending on the system's ability to detect and contain the error, it may remain confined to the affected component or propagate to other components, potentially resulting in an observable failure.

A failure is defined as an externally observable deviation of a component or system from its expected service or operational behaviour. Examples relevant to this study include the unexpected termination of an application process, a distributed application ceasing to make progress, and filesystem operations remaining blocked.

These concepts represent distinct stages in the relationship between a fault, its potential consequences and the resulting system behaviour. Therefore, they are treated separately throughout the experimental analysis. For example, executing a CPU stress process constitutes an intervention intended to introduce resource contention, whereas increased CPU utilisation represents an observable system response. An application slowdown or process termination constitutes a further outcome that must be independently established through experimental evidence.

### 2.2 Fault injection and resilience

Fault injection is an experimental assessment technique used to investigate system behaviour under deliberately introduced fault conditions or selected resource-stress scenarios. It does not, in itself, provide fault tolerance or improve system resilience. Rather, it enables the evaluation of existing system mechanisms, including fault detection, containment, recovery, checkpointing, application restart and monitoring.

In the context of High-Performance Computing (HPC), resilience refers to the ability of a system or application to sustain useful computation, tolerate disruptions, recover from faults and limit the propagation or impact of failures. Since HPC environments rely on distributed computation across multiple processes and compute nodes, resilience assessment must also consider interdependencies among computational resources, communication networks and shared services. Consequently, a local fault or resource degradation may affect other components and potentially disrupt the execution or progress of a distributed application.

### 2.3 Anomaly detection and failure prediction

The project considers two different monitoring objectives:

- **Anomaly detection** identifies behaviour at the current time that differs from the expected operating regime.
- **Future failure prediction** estimates whether a specifically defined failure event will begin within a future prediction horizon.

A fault injection may create abnormal telemetry without causing a failure. For example, a CPU contention experiment may finish successfully while producing high CPU utilisation. This can be useful for anomaly analysis, but it must not automatically be labelled as a node failure. Similarly, a process terminated by a cgroup memory limit represents a process-level failure, not necessarily failure of the compute node.

---

## 3. Experimental Environment and General Method

### 3.1 Cluster context

The experiments were conducted within a small-scale High-Performance Computing (HPC) environment managed by the Slurm workload manager. The cluster comprised three compute nodes (compute001, compute002 and compute003), supported by a headnode providing shared services, including the shared /mnt/shared filesystem. The monitoring infrastructure utilised Prometheus and Node Exporter to collect host-level time-series telemetry, while Slurm accounting records and experimental outputs provided additional workload and execution context.

The experimental environment was used to investigate both node-local and distributed operating conditions. Certain interventions targeted individual compute nodes, whereas others involved communication between nodes or concurrent activity involving the shared filesystem. Experiments conducted exclusively on the headnode are identified separately and are not classified as compute-node faults. This distinction provides a consistent basis for describing the target of each intervention and interpreting its effects within the cluster.

### 3.2 General experimental procedure

The following procedure provides a consistent approach for conducting each experiment:

1. Identify the resource, service or application behaviour to be examined.
2. Select an intervention that represents the intended fault model.
3. Identify the target node or nodes and record any concurrent Slurm workload.
4. Capture the system state before the intervention.
5. Apply the intervention using the recorded command, script or operating-system mechanism.
6. Observe the system while the intervention is active.
7. Stop the intervention or allow the bounded test to complete.
8. Observe the recovery interval and record whether the system returns to its previous operating regime.
9. Preserve command output, Slurm accounting, system logs and telemetry references.

The start and end of a stress command do not necessarily represent the start and end of its system impact. For example, NFS clients may continue retrying after a network impairment is removed, and resource utilisation may take time to return to baseline after a process terminates.
--

## 4. Fault-Injection and Resource-Pressure Experiments

This section presents the selected fault-injection and resource-pressure scenarios investigated in the study. For each scenario, it describes the experimental objective, the intervention documented in the project evidence and the system behaviour intended for observation. The expected observations are treated as research hypotheses rather than assumed outcomes. Accordingly, the discussion does not imply that every anticipated metric change or system response occurred during every experimental run. Actual outcomes are distinguished from expected behaviour and are interpreted according to the available experimental evidence.

### 4.1 CPU Contention and CPU Starvation

#### 4.1.1 Description of the fault

CPU contention occurs when multiple runnable processes compete for a limited number of processor cores or available CPU time. Deliberately introducing CPU-intensive workloads can increase processor demand and reduce the computational capacity available to concurrently executing applications or system services.

CPU starvation represents a more specific condition in which a process receives insufficient processor time to make progress at the expected rate. Although CPU contention may contribute to starvation, high processor utilisation does not necessarily indicate that starvation has occurred.

#### 4.1.2 Aim of the experiment

The aim of the experiment was to investigate how controlled CPU contention influences host-level telemetry and workload behaviour within the HPC environment. The intervention was intended to generate observable changes in processor utilisation, CPU idle time, load averages and runnable task activity, providing an opportunity to examine how resource contention is reflected in the collected monitoring data.

This experiment was particularly relevant to the development of the predictive monitoring model because high CPU utilisation is also a normal characteristic of many HPC scientific workloads. The resulting telemetry was therefore intended to support the identification and analysis of CPU-related behavioural patterns, helping to distinguish normal computational activity from abnormal resource contention. These observations contribute to the development and evaluation of machine-learning approaches for detecting anomalous cluster behaviour.

#### 4.1.3 Method and recorded configurations

The project records contain several CPU-related experiments:

| Experiment | Target and configuration | Recorded execution | Evidence status |
|---|---|---|---|
| INJ-001, Slurm Job 35 | `compute003`; two CPU workers | 2 November 2026, 17:33:59–17:39:59 UTC; 360 seconds | stress-ng completion and exit code 0 recorded; CPU binding warning noted |
| CPU and memory starvation | Compute node not resolved; four CPU cores at 100% and approximately 90% of 16 GiB RAM | 4 November, 21:28–21:38 | Described in the progress report; target node still unresolved |
| CPU oversubscription | `compute001`; 16 computational workers against an eight-core allocation | 6 November, 23:00–23:10 | Described in the progress report; retain allocation and worker details for verification |
| FI-01 | `compute001`; two stress-ng workers at 70% requested load for 120 seconds | 11 November, 07:38:21–07:40:22 UTC; Slurm step `185.1` within HPCC Job `185` | Confirmed stress-ng execution; 120.04 seconds; exit code 0 |
| FI-02, Job 192 | `compute002`; two workers at 70% for 120 seconds | 11 November, 12:46:27–12:48:27 UTC | Supplemental record reports the test as passed |

FI-01 produced 113,715 bogo operations. Its recorded throughput was 947.49 operations per second by wall time and 1,082.79 operations per second by CPU time. The stress-ng process completed with exit code 0. It ran during the parent HPCC workload, Job 185, so both the scientific benchmark and the fault-injection step must be retained as separate annotations.

#### 4.1.4 Expected observations

The CPU contention experiments were intended to produce observable changes in host-level telemetry and workload behaviour. The following indicators were considered relevant to the analysis:

- Increased CPU utilisation and reduced CPU idle time during periods of elevated processor demand.

- Increased runnable task counts and load averages, indicating greater demand for available processing resources.

- Potential changes in context-switch rates and scheduler activity.

- Changes in per-process CPU consumption and Slurm job-step accounting.

- Possible reductions in computational throughput or slower iteration progress in concurrently executing applications.

- A gradual return towards the pre-intervention operating regime following the termination of the stress processes.

These observations provide indicators for examining how CPU contention is reflected in the collected monitoring data. The resulting telemetry can support feature analysis and the identification of CPU-related behavioural patterns during model development and evaluation.

However, the expected indicators are not assumed to occur in every experiment. Their presence, magnitude and duration must be established through the collected telemetry and corresponding workload records. Furthermore, increased CPU utilisation alone does not establish CPU starvation or application degradation, as high processor utilisation may also result from normal scientific computation.


![Illustration of CPU contention across compute nodes](images/01_cpu_contention.png)

*Figure 2. Conceptual representation of competing CPU workers consuming processor capacity and affecting other work on a compute node.*

#### 4.1.5 Interpretation
The available experimental records confirm that the stress workloads associated with INJ-001, FI-01 and FI-02 completed according to their recorded execution outcomes. However, successful execution of a stress workload does not independently establish that a compute node experienced a failure or that a concurrently executing scientific application suffered performance degradation.

These experiments therefore provide controlled CPU resource-pressure scenarios for examining the relationship between increased processor demand and observable changes in cluster telemetry. The corresponding CPU metrics, workload information and Slurm accounting records must be analysed to determine the extent, duration and characteristics of the resulting system responses.

From a machine-learning perspective, the collected telemetry provides experimental observations that can support the analysis of CPU-related behavioural patterns and the identification of potential anomalies. Nevertheless, the presence of CPU contention or elevated utilisation should not automatically be interpreted as evidence of a failure or a future failure event. Such classifications must be established independently using the study's defined event criteria and supporting evidence.

## 4.2 Memory Pressure and Memory Exhaustion

### 4.2.1 Description of the fault

Memory pressure occurs when a process or workload consumes a substantial proportion of the available system memory, thereby reducing the memory capacity available to other processes and system operations. Memory exhaustion occurs when the applicable memory allocation boundary is reached and additional memory requests can no longer be satisfied. This boundary may be determined by the physical memory available to the host or by a resource limit imposed on an individual process or group of processes through a control group (cgroup).

The distinction between host-level memory exhaustion and cgroup-limited memory exhaustion is important because a process may be terminated after reaching its configured cgroup memory limit even when physical memory remains available on the host.

### 4.2.2 Aim of the experiment

The aim of the experiments was to investigate how controlled memory allocation affects memory utilisation and availability within the HPC environment, and to examine how these changes are reflected in the collected monitoring telemetry. The experiments were intended to expose memory-related behavioural patterns, including declining available memory, increasing memory consumption and process termination under constrained allocation conditions.

This scenario is particularly relevant to predictive HPC monitoring because memory pressure may develop independently of high CPU utilisation. Consequently, the analysis of memory-related telemetry is necessary to investigate abnormal resource-consumption patterns that may not be adequately represented by processor metrics alone.

### 4.2.3 Method and recorded configurations

| Experiment | Target and configuration | Recorded execution | Evidence status |
|---|---|---|---|
| Combined CPU/memory starvation | Target node unresolved; four CPU cores at 100%, approximately 90% of 16 GiB RAM | 4 November, 21:28–21:38 | Report-described; do not infer the target node |
| Cgroup-limited OOM | `compute002`; systemd-run cgroup with a 3 GB memory limit; script wrote 5 MB to `/mnt/shared` every ten seconds and allocated about 100 MB additional memory per interval | 5 November, 18:36–18:42 | Progress report describes process termination after the configured limit was exceeded |
| FI-03, Job 196 | `compute001` and `compute003`; one 8 GiB memory worker per node for 120 seconds | 11 November, 16:59:05–17:01:06 UTC | Supplemental record reports successful completion |

### 4.2.4 Expected observations

The experiments were intended to expose the following memory-related indicators:

   - Decreasing free and available memory during periods of increased memory allocation.

   - Increasing memory utilisation and process- or cgroup-level memory consumption.

   - Potential swap activity and memory-reclamation behaviour, where enabled.

   - Memory allocation failures or OOM-related process termination.

   - Changes in process counts and application execution status.

   - Recovery in available memory following termination of the memory-allocation process.

For cgroup-limited experiments, the relevant allocation boundary is the configured cgroup memory limit rather than the total physical memory available to the host. A process may therefore be terminated when this limit is reached even if the host retains available physical memory.

These indicators provide a basis for examining how memory pressure and memory exhaustion are represented in the collected telemetry. Their presence, magnitude and duration must be established through the monitoring data and supporting system records rather than assumed from the experimental configuration.

![Illustration of memory pressure and progressive allocation](images/02_memory_pressure_leak.png)

*Figure 3. Conceptual illustration of progressive memory consumption and declining available memory.*

#### 4.2.5 Interpretation

FI-03 represents a bounded memory-pressure experiment involving compute001 and compute003, with an allocation of 8 GiB per node for a duration of 120 seconds. The supplemental experimental record reports successful completion. However, this outcome establishes the completion of the configured memory-pressure workload and does not, by itself, demonstrate node failure or physical-memory exhaustion.

The cgroup-limited OOM experiment conducted on 5 November represents a different experimental condition. In this case, the process on compute002 operated under a configured memory limit of 3 GB, and the available project evidence describes process termination after the limit was reached. This constitutes a process-level termination under a constrained memory allocation boundary and should not be interpreted as evidence of whole-node physical-memory exhaustion.

The two experiments must therefore remain separate in the experimental event register because they represent different memory-related conditions and outcomes. Their corresponding telemetry should be analysed independently to investigate the characteristics of bounded memory pressure and cgroup-enforced memory exhaustion.

From a machine-learning perspective, these experiments provide different examples of memory-related system behaviour for examining resource-consumption patterns and potential anomalies. Their experimental configurations and recorded outcomes must be preserved separately when associating telemetry observations with event labels.

## 4.3 Progressive Memory Leak

### 4.3.1 Description of the fault

A memory leak occurs when a process continues to allocate memory without adequately releasing memory that is no longer required. Unlike a sudden increase in memory consumption, a memory leak may produce a gradual and sustained upward trend in memory utilisation. If the condition persists, available memory may progressively decrease, potentially resulting in allocation failures, resource exhaustion or process termination.

### 4.3.2 Aim of the experiment
A memory leak occurs when a process continues to allocate memory without adequately releasing memory that is no longer required. Unlike a sudden increase in memory consumption, a memory leak may produce a gradual and sustained upward trend in memory utilisation. If the condition persists, available memory may progressively decrease, potentially resulting in allocation failures, resource exhaustion or process termination.

4.3.2 Aim of the Experiment

The aim of the experiment was to investigate the temporal characteristics of gradual memory consumption and determine how memory growth is reflected in the monitoring telemetry before a terminal resource event occurs.

This scenario is particularly relevant to predictive HPC monitoring because memory leaks may develop progressively rather than appearing as isolated resource-utilisation spikes. Analysing the rate and persistence of memory growth may therefore provide useful information for identifying abnormal resource-consumption patterns that would not necessarily be apparent from a single memory-utilisation measurement. The resulting observations can support feature analysis and the development of machine-learning approaches for detecting memory-related anomalies.


#### 4.3.3 Method and recorded project scenario

The progress report records a memory-leak process on `compute003` on 6 November, from 22:37 to 22:40. The process reportedly allocated approximately 200 MB every ten seconds while using only 3–5% of one CPU core. Memory consumption reached approximately 3,000 MB, after which the kernel terminated the process.

#### 4.3.4 Expected observations

The following measurements are relevant to analysing the reported memory-growth behaviour:

- process memory consumption, including resident set size (RSS), where available;
- host-level available and used memory;
- the rate and persistence of memory growth over successive observations;
- cgroup memory usage and limits, if the process was subject to a cgroup constraint;
- page-fault and swap activity, where applicable;
- process state, exit status and termination signal; and
- kernel OOM messages or memory-event counters that identify the termination mechanism.
The rate of memory growth should be considered alongside the absolute memory level. CPU utilisation may remain relatively low during a memory leak, which illustrates why CPU measurements alone are insufficient to characterise this condition. These are expected indicators; their actual presence and magnitude must be established from the telemetry and supporting records.

#### 4.3.5 Interpretation

The progress report describes a progressive memory-allocation scenario on compute003 that ended with process termination. This supports treating the event as a reported process-level resource failure. However, the precise termination mechanism should only be identified as an OOM event if supported by kernel logs, cgroup records or equivalent system evidence.

For the machine-learning study, the telemetry associated with this interval may be examined for sustained memory growth and changes in available memory. The event should not automatically be labelled as a compute-node failure. Its use in anomaly detection or failure-prediction evaluation depends on the event definition adopted for the model and the completeness of the supporting evidence.

## 4.4 Cgroup-Limited Out-of-Memory Termination

#### 4.4.1 Description of the fault

A cgroup memory limit constrains the memory that a process or group of processes can consume. When the applicable limit is reached, the kernel may invoke the cgroup out-of-memory (OOM) handling mechanism and terminate one or more processes. This provides a way to investigate process-level memory exhaustion without deliberately exhausting all physical memory on the compute node.

A cgroup-triggered OOM event must be distinguished from host-level memory exhaustion. The former occurs at a configured control-group boundary; the latter concerns the memory resources available to the host as a whole.

#### 4.4.2 Aim of the experiment

The aim was to examine the relationship between memory consumption and process termination at a configured resource boundary. The experiment was also intended to provide a case for distinguishing process-specific memory constraints from whole-host memory exhaustion in the monitoring data and supporting system records.

#### 4.4.3 Method and recorded project scenario

The 5 November experiment targeted `compute002`. A script ran inside a `systemd-run` control group with a 3 GB memory limit. According to the progress report, the script wrote 5 MB to `/mnt/shared` every ten seconds and allocated approximately 100 MB of additional memory during each interval. Memory usage reportedly approached 3,000 MB, after which the kernel terminated the process when a further allocation exceeded the configured limit. The recorded period is 18:36–18:42.

#### 4.4.4 Expected observations

Relevant evidence for this experiment includes:

- the configured cgroup memory limit;
- cgroup memory consumption over time;
- process RSS and, where available, virtual memory usage;
- cgroup OOM event counters and memory-event records;
- kernel messages identifying OOM handling or process termination;
- process exit status and termination signal; and
- the associated Slurm job and step state, if the process was launched within a scheduled job.

The gradual increase in memory consumption should be distinguished from the terminal event at which the process is killed. The host may retain available physical memory after the cgroup limit is reached.
  
![Illustration of a cgroup memory limit and OOM termination](images/03_cgroup_oom.png)

*Figure 4. Conceptual representation of a process reaching a configured cgroup memory boundary and being terminated.*

#### 4.4.5 Interpretation

The project report describes a process termination after the configured 3 GB cgroup boundary was reached. The appropriate interpretation is therefore a reported process-level termination under a constrained memory allocation, rather than proof of whole-node physical-memory exhaustion.

For telemetry analysis, the event provides an example of memory growth followed by a process-level terminal outcome. The cgroup configuration and kernel evidence are important for validating the mechanism and for ensuring that any event label describes the process-level outcome rather than incorrectly identifying a node failure.

## 4.5 Network Grey Failure and Packet Loss

#### 4.5.1 Description of the fault

A network grey failure is a partial or intermittent communication impairment in which an endpoint or network path may remain reachable while packet loss, delay or unreliable delivery disrupts communication. Unlike a complete network outage, some traffic may continue to pass successfully. Such conditions can produce intermittent application delays and retries without making the affected node entirely unreachable.

#### 4.5.2 Aim of the experiment

The aim was to investigate whether controlled packet loss on the communication path between a compute node and the headnode produces observable network degradation and whether the resulting effects extend to NFS operations that depend on that path. This scenario is relevant to distributed HPC monitoring because communication impairment may reduce application progress even when nodes remain operational and partially connected.

#### 4.5.3 Method and recorded project scenario

The progress report describes an `nftables` rule applied on `compute001` to randomly drop 10% of outgoing packets sent to the headnode. The reported interval is 4 November, 20:46–20:48. The NFS client reportedly entered retry behaviour, and application operations paused for approximately 5–9 seconds at a time. Kernel messages included `nfs: server headnode not responding` and timeout-related messages in `dmesg` until communication resumed.

#### 4.5.4 Expected observations

The experiment was intended to expose:

- packet drops and network errors on the affected interface or path;
- TCP retransmissions and delayed acknowledgements, where available;
- increases in request latency and retry activity;
- NFS timeout or server-not-responding messages;
- intermittent pauses in application operations; and
- recovery after the packet impairment is removed.

Network throughput alone is insufficient to characterise this condition. A partially available path may continue to transfer data while packet loss and retransmissions cause substantial delays. The actual changes must be verified against network counters, system logs and telemetry.

![Illustration of network grey failure and partial packet loss](images/04_network_grey_failure.png)

*Figure 5. Conceptual representation of partial packet loss between a compute node and the headnode.*

#### 4.5.5 Interpretation

The event is described in the progress report as a network impairment affecting communication between compute001 and the headnode, with reported consequences for NFS client operations. Until the original rule, counters and aligned logs are recovered, the reported 10% packet-drop configuration and the detailed impact timing should be treated as report-derived rather than independently verified.

The event should be classified as a reported network fault intervention with an NFS client impact, not as a complete node outage. For the monitoring study, its telemetry may be useful for examining whether network and filesystem indicators change together during a communication impairment. A causal relationship between individual metrics and the reported pauses must be supported by aligned evidence.

## 4.6 Interconnect Throughput and Network Stress Testing

#### 4.6.1 Description and aim

Interconnect stress testing generates traffic between nodes to measure throughput and observe network behaviour under load. It is useful for characterising network performance and the monitoring response to high traffic volumes. However, traffic generation alone is not a fault injection unless a specific communication impairment is deliberately introduced.

The aim of the recorded tests was to exercise node-to-node communication and obtain performance observations that could provide context for interpreting network telemetry during other experiments.

#### 4.6.2 Recorded project activity

The progress report describes an earlier test in which `compute001` and `compute002` acted as receiving endpoints while `compute003` generated traffic towards both nodes during 13:57–14:02. A separate high-speed test on 6 November used four parallel `iperf` streams from `compute003` to `compute001` for 60 seconds. The report gives a throughput figure of 16.2 Gbit/s.

#### 4.6.3 Expected observations

Relevant indicators include transmitted and received bytes, interface throughput, packet counters, errors, drops, CPU utilisation associated with network processing and any changes in application communication performance. The results should be compared against the actual network configuration and interface counters.

#### 4.6.4 Interpretation

The reported 16.2 Gbit/s result requires validation against the raw iperf output, stream aggregation and the physical or virtual network configuration. These activities should remain classified as network throughput or stress tests unless evidence establishes that a defined communication impairment was introduced. Their telemetry can provide workload and performance context, but the tests should not be counted as network failure events.

### 4.7 Disk I/O and Storage-Capacity Pressure

#### 4.7.1 Description of the scenarios

Disk I/O pressure and filesystem-capacity pressure represent different storage conditions. I/O stress increases read and write activity and may produce queueing, elevated latency or increased I/O wait. Filesystem-capacity pressure progressively consumes available space and may eventually prevent additional writes. The two conditions can affect different metrics and should be analysed separately.

#### 4.7.2 Aim of the experiments

The aim of the I/O tests was to characterise local storage behaviour under a defined access pattern. The separate capacity-pressure experiment was intended to examine the telemetry associated with a progressive reduction in available filesystem space. These scenarios provide storage-related observations for the monitoring study and allow storage activity to be considered independently of CPU utilisation.

#### 4.7.3 Method and recorded project results

The progress report describes `fio` testing using `libaio`, queue depth 16, 4 KiB random reads and writes, a 2 GB test file and a reported runtime of 180 seconds per node. The recorded averages were:

| Compute node | Read performance | Write performance |
|---|---:|---:|
| `compute001` | 284 IOPS (1,136 KiB/s) | 283 IOPS (1,132 KiB/s) |
| `compute002` | 275 IOPS (1,100 KiB/s) | 273 IOPS (1,092 KiB/s) |
| `compute003` | 274 IOPS (1,096 KiB/s) | 272 IOPS (1,089 KiB/s) |

The separate capacity-pressure test reportedly wrote approximately 40 GB of data to the headnode root filesystem on 4 November, between 23:43 and 23:45. The progress report states that filesystem utilisation increased from 53% to 94%. This was a headnode experiment, not a compute-node local-disk intervention.

#### 4.7.4 Expected observations

For the I/O test, relevant indicators include read/write throughput, IOPS, I/O time, I/O wait, queue depth and operation latency. For the capacity test, the main measurements are filesystem used bytes, available bytes, percentage utilisation and inode availability. The mount point and host must be recorded for correct interpretation.

![Illustration of disk I/O activity and storage pressure](images/05_disk_io_pressure.png)

*Figure 6. Conceptual illustration of concurrent storage read/write activity and I/O pressure.*

![Illustration of progressive filesystem-capacity consumption](images/06_filesystem_capacity.png)

*Figure 7. Conceptual illustration of filesystem space being consumed during the capacity-pressure test.*

#### 4.7.5 Interpretation

The fio measurements are subsystem performance results and should not be classified as evidence of a storage failure. They provide workload context for understanding local storage behaviour under the tested access pattern.

The reported 40 GB write is a headnode root-filesystem capacity-pressure experiment. It must not be described as a compute-node local-disk failure. The reported change from 53% to 94% utilisation should be treated as a project-record observation until corroborated by the original command output or filesystem measurements.

### 4.8 NFS and Shared-Filesystem Metadata Pressure

#### 4.8.1 Description of the fault model

Metadata-intensive workloads generate high rates of operations such as file lookup, creation, opening, closing, attribute retrieval and directory traversal. These operations can place substantial demand on a shared filesystem service even when relatively little file content is transferred. If the server cannot service requests promptly, NFS clients may retry operations or remain blocked while waiting for filesystem responses.

The compute nodes used a hard NFS mount. Under a hard-mount configuration, operations may continue retrying when the server is slow or unavailable. Processes waiting for filesystem operations may enter uninterruptible sleep (D state), and termination signals may not complete until the blocked operation returns.

#### 4.8.2 Aim of the experiments

The aim was to investigate whether concurrent access to /mnt/shared could create a shared-filesystem bottleneck and whether metadata request pressure could affect multiple compute nodes. This scenario is relevant to predictive monitoring because a shared-storage problem may interrupt application progress across several nodes even when compute-node CPU utilisation is low.

#### 4.8.3 Recorded project activity

The project records describe two distinct phases of NFS-related stress.

Subsystem NFS and metadata stress. During the 3.2.3 phase on 4 November, simultaneous storage stress tests were launched from compute nodes against /mnt/shared between approximately 16:37 and 17:35. compute002 reportedly completed at approximately 16:40, while compute001 and compute003 froze and were subsequently terminated forcefully. The progress report attributes the behaviour to the NFS-Ganesha service on the headnode being unable to service concurrent requests quickly enough. Lock and metadata contention are discussed as suspected contributors; the report also notes that server-side logs and RPC evidence are required to establish the definitive root cause.

NFS metadata storm. A more severe metadata workload reportedly began on 6 November at 23:59 and involved all three compute nodes generating intensive metadata activity against shared storage on the headnode. The report states that no file contents were transferred, but more than 7.4 million network packet segments were generated within two minutes. Processes reportedly entered D state and the cluster experienced a severe lockup. The exact end time is not recorded.

Related activity records also mention stress-ng HDFS and directory tests on compute002 and compute003, and six MPI ranks performing directory stress across all three compute nodes. These activities should be retained as related filesystem-stress evidence rather than merged into the two events above without timestamp-level corroboration.

#### 4.8.4 Expected observations

The experiment was intended to expose:

- increased NFS request rate and request latency;
- NFS retransmissions, timeouts or server-not-responding messages;
- elevated blocked-process counts and processes in `D` state;
- increasing system load with potentially low CPU utilisation;
- stalled filesystem operations and reduced application progress;
- correlated effects across multiple compute nodes; and
- recovery behaviour after the shared service or network path is restored.

Bulk network throughput may not adequately represent metadata pressure. Request rate, latency, RPC statistics, client wait states and server-side service metrics are important to this analysis.

![Illustration of NFS metadata pressure and shared-storage contention](images/07_nfs_metadata_pressure.png)

*Figure 8. Conceptual illustration of metadata requests converging on a shared NFS service and causing client-side waits.*

#### 4.8.5 Interpretation

The progress report identifies the NFS path as a major bottleneck under the tested conditions. It discusses NFS-Ganesha service capacity and lock or metadata contention as suspected contributors, rather than as a conclusively established root cause. NFS-Ganesha logs, RPC statistics, server resource telemetry and client-side evidence are required for stronger causal attribution. The exact end and recovery timeline of the 6 November metadata storm remain unresolved in the available report.

For the machine-learning study, these scenarios may provide examples of shared-service degradation and cross-node effects. However, the reported events should only be used as precisely timed labels where their onset, affected nodes and outcome can be supported by evidence. Uncertain intervals should remain qualified in the event register rather than being assigned exact labels by inference.

## 4.9 File-Descriptor Leak and Exhaustion

### 4.9.1 Description of the fault

A file descriptor is an operating-system handle used by a process to access an open file, socket, pipe or similar resource. A file-descriptor leak occurs when a process repeatedly opens resources without closing those that are no longer required. The process may eventually reach its descriptor limit and fail to open additional files or sockets.

#### 4.9.2 Aim of the experiment

The aim was to examine an operating-system resource-exhaustion condition that may not be accompanied by high CPU or memory utilisation. The experiment provides an opportunity to investigate whether descriptor growth and the resulting process-level outcome can be identified using process and system evidence, in addition to host-level telemetry.

#### 4.9.3 Method and recorded project scenario

The progress report records a Python script on `compute003` on 5 November, 15:42–15:52. The script opened a new file handle on `/mnt/shared` every 0.4 seconds without closing previously opened handles. The report records approximately 1,022 open file descriptors before the process crashed.

#### 4.9.4 Expected observations

Relevant indicators include the number of open file descriptors per process, process limits, open-file errors, process exit status, application logs and kernel messages. The expected pattern is a gradual increase in descriptor use followed by an abrupt error or process termination when the applicable limit is reached.

![Illustration of file-descriptor exhaustion](images/08_fd_exhaustion.png)

*Figure 9. Conceptual illustration of a process accumulating open file descriptors until its resource limit is reached.*

#### 4.9.5 Interpretation

The reported scenario represents process-level operating-system resource exhaustion. It should be distinguished from CPU, memory and filesystem-capacity exhaustion. The exact process limit, original script output and termination evidence should be retained where available. The process crash does not, by itself, establish that compute003 became unavailable.

### 4.10 Distributed MPI Stall

#### 4.10.1 Description of the fault

An MPI application distributes work across multiple processes, or ranks, which communicate and synchronise during execution. If one rank stops responding, other ranks may wait for messages or synchronisation operations. The application may consequently cease making useful progress even though the Slurm allocation and participating processes remain active.

#### 4.10.2 Aim of the experiment

The aim was to examine the relationship between scheduler-level job state and application-level progress. This scenario is relevant to predictive HPC monitoring because a job reported as RUNNING does not necessarily indicate that the application is performing useful computation.

#### 4.10.3 Method and recorded project scenario

The progress report describes an ASCOT5 distributed stall on 5 November, 20:31–20:48. The application on `compute002` was paused while other participating nodes waited for the paused rank to respond to MPI synchronisation or communication operations. The report states that CPU utilisation remained at 100% on `compute001` and `compute003`, while network traffic fell to 0 bit/s. Slurm continued to report the job as `RUNNING` for more than 17 minutes, until it was manually cancelled using `scancel`.

#### 4.10.4 Expected observations

The experiment was intended to expose:

- a mismatch between Slurm job state and useful application progress;
- absent or stalled MPI communication;
- rank-level waiting or synchronisation behaviour;
- high CPU activity on some nodes while the distributed application makes no progress;
- reduced network traffic during the stall; and
- recovery or job termination after cancellation or intervention.

The analysis should correlate Slurm accounting, application output, MPI/runtime messages, process state and network measurements. A single metric is insufficient to establish a distributed application stall.

![Illustration of a distributed MPI stall](images/09_mpi_stall.png)

*Figure 10. Conceptual illustration of one paused MPI rank causing other participating ranks to wait.*

#### 4.10.5 Interpretation

This is an application-level distributed stall, not automatically a compute-node crash. The project report describes the behaviour and manual cancellation, but the original application and MPI logs should be retained to support a detailed reconstruction of the pause and recovery sequence.For model development, the event may be considered an application-progress failure only if the stall criteria and event onset are defined and supported by the available evidence.

### 4.11 Application-Level Failure Using SIGSEGV

#### 4.11.1 Description of the fault

A segmentation fault (SIGSEGV) occurs when a process attempts an invalid memory access. The signal normally causes the affected process to terminate unless it is handled in a manner that allows execution to continue. A segmentation fault represents an application-level failure and does not necessarily imply that the host operating system or compute node has failed.

#### 4.11.2 Aim of the experiment

The aim was to examine whether the monitoring and experiment-recording process can identify an abrupt application termination and distinguish it from a node outage. This distinction is important because a compute node may remain available to Slurm and other workloads after an individual application process crashes.


#### 4.11.3 Method and recorded project scenario

The progress report describes a job on `compute002` on 6 November, 23:42–23:43. The job wrote 10 MB blocks to shared storage every three seconds before a segmentation fault was triggered to simulate an application-level software failure. The process terminated abruptly. The report also notes a decrease in network throughput, but states that the relationship between the process crash and the network change should be assessed against the raw metric timeline.

#### 4.11.4 Expected observations

Relevant evidence includes the process exit status, signal information, application standard output and error, kernel logs, Slurm job/step state, node availability and any changes in application-generated network or storage activity. A process termination should be visible even if the node remains operational.

![Illustration of an application process terminating through SIGSEGV](images/10_sigsegv.png)

*Figure 11. Conceptual illustration of an application process terminating after an invalid memory access.*

#### 4.11.5 Interpretation

The reported scenario represents an application-level failure. The node should not be labelled as failed solely because the application process terminated. Any accompanying decrease in network throughput must be treated as a reported correlation until the raw telemetry and other workload activity have been examined. The original job output and system records are required to verify the signal and termination details.
---

## 5. Related Experiments That Must Be Classified Separately

### 5.1 Early CPU, memory and filesystem stress tests

The November experiment register records subsystem stress activity on compute002 and compute003 during 1–3 November. The CPU and memory stress configuration used eight CPU workers with the matrixprod method and two virtual-memory workers allocating 2 GB each, with a ten-minute timeout. The same activity register records filesystem stress using stress-ng HDFS and directory tests, and six MPI ranks conducting directory stress across all three compute nodes.

These tests are useful for exercising monitoring metrics and observing resource behaviour. They should remain classified as subsystem stress tests unless the original command output establishes a deliberate fault model and a corresponding failure outcome. Their telemetry can provide workload context, but the tests should not automatically be used as failure labels.

### 5.2 Disk I/O performance tests

The `fio` tests described in Section 4.7 measured local storage performance using a defined random read/write workload. Their reported IOPS values are benchmark observations, not evidence of storage failure. They should be retained as performance context for interpreting later I/O-related behaviour.

### 5.3 Interconnect throughput tests

The iperf runs generated traffic to characterise network throughput. High throughput is not a fault by itself. The reported 16.2 Gbit/s result requires validation against the original output and network configuration before it is used as a measured performance conclusion.

### 5.4 ANOM-01 CPU Burst Experiment

The supplemental record identifies ANOM-01, Slurm Job 198, on compute002, with four workers at 80% requested load in two 20-second bursts. It reportedly completed on 11 November between 19:01:09 and 19:03:20 UTC. The experiment was explicitly classified as an anomaly test, not a failure injection.

Its purpose was to create short-duration CPU activity and examine transient deviations in telemetry. It may support anomaly-detection analysis, but it must not be counted as a confirmed failure event. Its use in model development should preserve its anomaly-stimulation classification and the distinction between the injected workload and any independently observed system response

### 5.5 Normal scientific workloads

HPL, HPCC, DFTB+, ASCOT5, HemeLB and Llama benchmark runs are scientific or application workloads. High CPU utilisation, memory consumption, network traffic or filesystem activity during these runs may be expected. They provide workload context and should be preserved as such rather than relabelled as fault injections.

### 5.6 Unplanned workload incidents

The progress report describes an unplanned HPCC freeze on 31 October at approximately 08:30. HPCC was launched across all eight allocated cores on each of the three compute nodes. The application reportedly froze while 24 processes competed for access to the shared /mnt/shared NFS mount on the headnode. The incident motivated more focused NFS and metadata stress tests.

This event is valuable operational evidence of a shared-storage bottleneck under the reported workload. It should remain classified as an observed incident rather than a controlled fault injection unless a deliberate intervention and its start time can be established from the original records. Its use as a labelled event requires evidence sufficient to define the incident interval, affected components and outcome.

---

## 6. Metrics and Evidence Required for Analysis

The value of each experiment for model development depends on whether its response can be observed with sufficient temporal resolution and supporting workload context. The following metric groups are relevant to the recorded scenarios. The availability of a metric in the monitoring dataset must be checked before it is treated as an observed feature

### 6.1 CPU and scheduling metrics

CPU time by mode, CPU utilisation, load averages, runnable processes, blocked processes, context switches and process-level CPU activity are useful for identifying contention and distinguishing CPU-bound work from I/O-blocked tasks. High load average is not equivalent to high CPU utilisation. A large number of uninterruptible tasks can increase system load while CPU utilisation remains comparatively low.

### 6.2 Memory metrics

Total, free and available memory, memory utilisation, swap activity, page faults, process RSS, cgroup memory usage and OOM events are relevant to pressure and exhaustion tests. For leak experiments, the rate and persistence of memory growth should be analysed alongside the current memory level. Host-level memory metrics should not be assumed to reveal cgroup-level limits or process-level termination causes unless those data are collected separately.

### 6.3 Network metrics

Receive and transmit bytes, packet counts, errors, drops, retransmissions, connection state and application communication activity are relevant to network fault analysis. Throughput alone cannot establish packet loss or communication health. Where the monitoring pipeline does not expose retransmissions, packet captures, firewall counters or other supporting records may be required.

### 6.4 Storage and filesystem metrics

Read/write throughput, IOPS, I/O time, queueing, I/O wait, filesystem used and available bytes, inode usage, NFS request activity, RPC errors and server-side service measurements are relevant. Metadata-intensive workloads may generate high request rates without transferring much file content. Client-side host metrics alone may not fully characterise server-side NFS saturation.

### 6.5 Process and application evidence

Process state, exit code, signal, application output, MPI/runtime messages, checkpoint activity and application progress markers help distinguish host health from application health. Slurm job state is useful context but is not sufficient to determine whether an application is making progress. Process-level failures and application stalls should be labelled at their actual scope.

### 6.6 Evidence hierarchy

For the final experimental record, the evidence should be retained in the following order of preference:

1. Original command output and experiment log.
2. Slurm job and step accounting, including timestamps, node list, state and exit code.
3. System and kernel logs aligned with the event.
4. Prometheus samples and Grafana views with the exact query and time range.
5. Progress reports and experiment notes.
6. Prepared scripts or expected filenames without execution evidence.

A script existing on disk demonstrates that an execution procedure was prepared, not that it was executed. A Slurm submission demonstrates that a job was submitted, not necessarily that the intended intervention ran. A successful stress-tool exit demonstrates that the stress tool completed, not that a system failure occurred. The evidence status should reflect these distinctions.
---

## 7. Experimental Design and Result Interpretation

### 7.1 Baseline and workload context

Each intervention should be compared with an appropriate baseline. In an HPC environment, the baseline should not automatically be idle operation. A healthy scientific workload may operate at high CPU, memory, network or storage utilisation. The relevant comparison is between the expected behaviour for the workload and the behaviour observed during and after the intervention.

For model development, workload context is particularly important because the same metric value may have different meanings under different applications or execution phases. Baseline comparisons should therefore account for concurrent Slurm jobs, node role and relevant application activity where those records are available.

### 7.2 Intervention intensity and duration

The actual worker count, load target, memory amount, cgroup limit, packet-loss rate, traffic stream count, I/O block size, queue depth, test-file size and duration should be preserved. Where a tool reports its actual runtime and exit status, those values should be recorded rather than relying only on the requested configuration. Requested settings and measured outcomes should not be treated as interchangeable.

### 7.3 Pre-injection, injection and recovery intervals

The evidence should distinguish:

- **Pre-injection baseline:** the system and workload state before the intervention.
- **Injection interval:** the period during which the fault or stress mechanism is active.
- **Impact interval:** the period in which an observable effect is first detected and remains present.
- **Recovery interval:** the period after the intervention ends while the system returns to its normal operating regime.

These intervals may overlap or differ. The first observable impact may occur after an intervention begins, and recovery may continue after the command exits.

### 7.4 Reproducibility and safe execution

A reproducible experiment requires the exact script or command, parameters, target nodes, software environment, workload context, timestamp, Slurm job identifier and outcome. Repeated runs can help distinguish stable behaviour from incidental variation, but they should not be treated as statistically independent if they share residual system state or overlapping workloads.

Fault injection can affect shared infrastructure. The scope should be explicit, the duration bounded where possible, and a recovery procedure documented. Shared storage and monitoring services require particular care because an NFS disruption can affect all compute nodes. Recovery commands and service restarts should be included in the operational record.

### 7.5 Event-record structure

For each experiment, preserve the following information:

| Field | Description |
|---|---|
| Experiment ID | Stable identifier, such as INJ-001, FI-01 or FI-03 |
| Event class | Fault injection, stress test, anomaly test, benchmark or observed incident |
| Fault domain | CPU, memory, network, storage, filesystem, process, application or distributed system |
| Fault model | Specific mechanism, such as packet loss or cgroup OOM |
| Target nodes | Nodes where the intervention was applied |
| Impacted nodes | Nodes where effects were observed |
| Start and end time | Exact UTC interval, where known |
| Slurm job and step | Parent job and child step, where applicable |
| Workload context | Concurrent scientific application or benchmark |
| Command or script | Exact intervention mechanism |
| Parameters | Worker count, percentage, memory limit, duration and other settings |
| Execution status | Submitted, started, completed, failed, cancelled or unknown |
| Observed outcome | Evidence-based description of what happened |
| Recovery time | Time at which the system returned to baseline, if known |
| Evidence paths | Log, report, Slurm output and system-log locations |
| Evidence status | Confirmed, corroborated, reported, incomplete or unverified |

Unknown values should remain missing. Event times or target nodes should not be estimated from nearby Grafana activity or benchmark jobs unless their relationship is independently established.

---

## 8. Relevance to Machine-Learning-Based Monitoring

## 8.1 Role of the Experiments in Model Development
The experiments were conducted as part of the development and evaluation of the predictive HPC monitoring approach. They provide controlled examples of resource pressure, communication impairment, process-level termination and distributed application behaviour, together with opportunities to examine the corresponding monitoring telemetry. Their role is to help characterise how different operating conditions are represented in the collected time-series data and to support the investigation of features relevant to anomaly detection and failure prediction.

The experiments do not automatically constitute labelled node failures. Their contribution to model development depends on the event class, the observed outcome, the quality of the timestamps and the scope of the event. A successful resource-pressure intervention may provide an example of unusual telemetry without providing a positive failure label.

### 8.2 Anomaly detection

Anomaly detection identifies behaviour in current or recent telemetry that differs from the expected operating regime. The experiments provide candidate examples of conditions that may produce unusual patterns, including sustained CPU contention, transient CPU bursts, declining available memory, progressive memory growth, packet loss, storage pressure, increased NFS request activity, blocked processes and loss of distributed application progress.

An anomaly label should describe the interval in which abnormal behaviour is observed, according to the study's anomaly criteria. It should not automatically assert that a node failed. Normal scientific workloads must also be represented because high CPU utilisation, memory consumption and network activity may be expected during productive computation.

### 8.2 Future failure prediction

Failure prediction is a separate objective from anomaly detection. In this project, the prediction task concerns whether a qualifying failure event will begin within the defined future 60-minute horizon. The target event must be specified precisely, including its scope and onset criteria. Process termination, application crash, application-progress failure, node unavailability and shared-service failure are different outcomes and should not be combined into one label without an explicit research definition.

A successful CPU stress test is not a failure label simply because it produces high CPU utilisation. It may be useful for anomaly analysis or as a controlled resource-pressure observation. It can only contribute to a failure-precursor analysis where a separately defined qualifying failure occurs later and the temporal relationship is supported by evidence.

A cgroup OOM termination can be treated as a process-level failure if that is within the defined target scope. A SIGSEGV is an application-level failure. An MPI stall may be treated as an application-progress failure if the stall criteria and onset are defined and evidenced. None of these should automatically be treated as a node failure. The target definition used for the 60-minute prediction task must determine which event classes count as positive outcomes.

### 8.3 Event labels and temporal alignment

The event record should distinguish intervention start, intervention end, first observable impact, confirmed failure onset, recovery start and return to baseline. These times may differ. The prediction target should use the defined onset of a qualifying failure rather than assuming that intervention start and failure start are identical.

For a 60-minute prediction horizon, a telemetry window should be labelled positive only when a qualifying failure begins within the subsequent 60 minutes, according to the project's event-definition and censoring rules. Anomaly intervals and intervention intervals should be retained as separate annotations. Events with uncertain onset, unresolved target nodes or insufficient outcome evidence should not be assigned precise positive failure labels without further corroboration.

### 8.4 Avoiding data leakage

Adjacent telemetry windows from the same injection should not be randomly split across training and evaluation if this allows highly similar observations from one experimental run to appear in both sets. Where appropriate, splitting should be performed by experiment run, event, node or time period. Intervention metadata should not be used as a model feature if it will not be available to the operational monitoring system at inference time.

The event register may be used to create labels and support evaluation, but identifiers, script names or explicit injection markers should not inadvertently reveal the target label to the model. Feature construction and data splitting should preserve the distinction between information available at prediction time and information recorded only after an event.

### 8.5 Class imbalance and representativeness

Injected events may be much less frequent than normal workload intervals and may overrepresent the selected fault mechanisms. A model trained only on injected conditions may learn the signature of an injection tool rather than general failure precursors. For example, stress-ng CPU load is not identical to contention caused by another scientific application, and firewall-generated packet loss is not identical to a failing physical switch.

Injected telemetry should therefore complement normal scientific workloads and naturally observed incidents. Results should be reported separately by fault class and, where possible, by independent experiment run. The representativeness of each experiment should be considered when interpreting model performance and claims about generalisation.

---

## 9. Experimental Register and Evidence Status

The table below consolidates the project records used in this report. The evidence status describes the level of support available in the records reviewed for this report.

| Date | Experiment / scenario | Target | Classification | Evidence status |
|---|---|---|---|---|
| 2 Nov | INJ-001 CPU stress, Job 35 | `compute003` | CPU stress / resource pressure | stress-ng completion, 360 seconds and exit code 0 recorded |
| 4 Nov | Network grey failure, 10% packet loss | `compute001` to headnode | Network fault injection | Described in progress report; original rule and counters should be retained |
| 4 Nov | CPU and memory starvation | Compute node; exact target unresolved | Resource-pressure intervention | Reported; target and original command require verification |
| 4 Nov | 40 GB root-filesystem write | Headnode | Storage-capacity pressure | Reported; filesystem utilisation described as 53% to 94% |
| 5 Nov | File-descriptor leak | `compute003` | OS resource leak | Reported; approximately 1,022 descriptors |
| 5 Nov | Cgroup-limited OOM | `compute002` | Process-level memory failure | Reported; 3 GB cgroup limit |
| 5 Nov | Distributed MPI stall | All three compute nodes; application paused on `compute002` | Application-level distributed stall | Reported; Slurm remained `RUNNING` until manual cancellation |
| 6 Nov | High-speed interconnect traffic | `compute003` to `compute001` | Network stress test | Reported; 16.2 Gbit/s requires validation |
| 6 Nov | Linear memory leak | `compute003` | Memory-leak experiment | Reported; approximately 200 MB per 10 seconds |
| 6 Nov | CPU oversubscription | `compute001` | CPU resource stress | Reported; 16 workers against eight-core allocation |
| 6 Nov | SIGSEGV application crash | `compute002` | Application-level fault injection | Reported |
| 6 Nov | NFS metadata storm | All compute nodes and shared storage | Shared-filesystem stress / severe incident | Reported; start recorded, end unresolved |
| 11 Nov | FI-01 CPU contention, step `185.1` | `compute001` | CPU injection during HPCC Job 185 | Confirmed stress-ng execution, 120.04 seconds, exit code 0 |
| 11 Nov | FI-02 CPU contention, Job 192 | `compute002` | Controlled CPU injection | Supplemental record reports passed |
| 11 Nov | FI-03 memory pressure, Job 196 | `compute001`, `compute003` | Controlled memory-pressure injection | Supplemental record reports passed; 8 GiB per node, 120 seconds |
| 11 Nov | ANOM-01 CPU bursts, Job 198 | `compute002` | Anomaly stimulation, not fault injection | Completed; two 20-second bursts at 80% |


---
---

## 11. Conclusion

The fault-injection and subsystem stress experiments provide a structured basis for examining how the project’s HPC cluster responds to selected resource, communication, storage, operating-system and application-level conditions. The documented scenarios include CPU contention and oversubscription, memory pressure and progressive memory growth, cgroup-limited process termination, partial network packet loss, storage-capacity pressure, NFS metadata activity, file-descriptor exhaustion, distributed MPI stalls and application-level crashes.

The experiments form part of the development and evaluation process for the predictive HPC monitoring approach. They extend the monitoring observations beyond ordinary scientific benchmark execution and provide controlled examples for investigating how different operating conditions are represented in host-level telemetry and supporting execution records. They also illustrate that HPC behaviour is cross-layer: the state of a process, compute node, network path, shared filesystem and scheduler may be interdependent.

The machine-learning objectives must nevertheless remain distinct. Anomaly detection concerns identifying deviations from expected behaviour in current or recent telemetry. Failure prediction concerns estimating whether a specifically defined qualifying failure will begin within the future 60-minute horizon. An injected condition, an anomalous telemetry interval and a confirmed failure are not interchangeable labels. Each event must be classified according to its actual scope and supported outcome before it is used in model development or evaluation.

The research value of the experiments therefore depends on accurate event documentation and temporal alignment. Each intervention should be associated with its target, parameters, workload context, execution interval, observed impact and recovery behaviour, with uncertainty retained where primary evidence is incomplete. Confirmed interventions, stress tests, anomaly tests, benchmarks and unplanned incidents must remain separately classified. This approach supports more reliable telemetry analysis, reduces the risk of incorrect training labels and provides a defensible basis for evaluating machine-learning-based HPC monitoring.


## References

The following literature provides the research foundations for the concepts and methods discussed in this report.

1. Avizienis, A., Laprie, J.-C., Randell, B., & Landwehr, C. (2004). Basic concepts and taxonomy of dependable and secure computing. *IEEE Transactions on Dependable and Secure Computing, 1*(1), 11–33. https://doi.org/10.1109/TDSC.2004.2
2. Netti, A., Kiziltan, Z., Babaoglu, O., Sîrbu, A., Bartolini, A., & Borghesi, A. (2018). FINJ: A Fault Injection Tool for HPC Systems. In *Euro-Par 2018: Parallel Processing*. https://www.cs.unibo.it/babaoglu/papers/pdf/Europar2018_FINJ
3. Naughton, T. J. III (2014). *Towards a Resilience Investigation Framework for High Performance Computing Environments*. Oak Ridge National Laboratory. https://www.ornl.gov/publication/towards-resilience-investigation-framework-high-performance-computing
4. Stott, D. T., et al. NFTAPE: A framework for assessing dependability in distributed systems with fault injection. University of Illinois DEPEND research group: https://depend.csl.illinois.edu/our-research/nftape-2/
5. Guan, Q., DeBardeleben, N., Blanchard, S., Fu, S., Davis, C. H., & Jones, W. M. (2016). Analyzing the Robustness of HPC Applications Using a Fine-Grained Soft Error Fault Injection Tool. In *Innovative Research and Applications in Next-Generation High Performance Computing*, pp. 277–305. https://doi.org/10.4018/978-1-5225-0287-6.ch011
6. Chang, C.-K., Lym, S., Kelly, N., Sullivan, M. B., & Erez, M. (2018). Evaluating and Accelerating High-Fidelity Error Injection for HPC. In *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC)*. https://research.nvidia.com/publication/2018-11_evaluating-and-accelerating-high-fidelity-error-injection-hpc
7. Marsh, W., et al. (2004). Assessing Fault Sensitivity in MPI Applications. In *Proceedings of the IEEE International Conference on Cluster Computing*. https://www.renci.org/wp-content/pub/papers/HPC/clu04.pdf
8. Egwutuoha, I. P., Levy, D., Selic, B., & Chen, S. (2013). A survey of fault tolerance mechanisms and checkpoint/restart implementations for high performance computing systems. *The Journal of Supercomputing, 65*, 1302–1326. https://doi.org/10.1007/s11227-013-0884-0
9. Cappello, F., Geist, A., Gropp, B., Kale, L., Kramer, B., & Snir, M. (2009). Toward exascale resilience. *The International Journal of High Performance Computing Applications, 23*(4), 374–388.
10. Fault tolerance of MPI applications in exascale systems: The ULFM solution. (2020). *Future Generation Computer Systems*. https://doi.org/10.1016/j.future.2020.01.026
11. Di Martino, C., Kalbarczyk, Z., Iyer, R. K., Baccanico, F., Fullop, J., & Kramer, W. (2014). Lessons learned from the analysis of system failures at petascale: The case of Blue Waters. In *Proceedings of the IEEE/IFIP International Conference on Dependable Systems and Networks*, 610–621.
12. El-Sayed, N., & Schroeder, B. (2013). Reading between the lines of failure logs: Understanding how HPC systems fail. In *Proceedings of the IEEE/IFIP International Conference on Dependable Systems and Networks*.
13. Das, A., Mueller, F., Siegel, C., & Vishnu, A. (2018). DESH: Deep learning for system health prediction of lead times to failure in HPC. In *Proceedings of the ACM International Symposium on High-Performance Parallel and Distributed Computing*, 40–51.
14. Cinque, M., & Pecchia, A. (2017). On the injection of hardware faults in virtualized multicore systems. *Journal of Parallel and Distributed Computing*, 50–61. https://doi.org/10.1016/j.jpdc.2017.03.004


