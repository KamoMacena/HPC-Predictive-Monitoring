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

The purpose of the experiments was to expose the cluster and its monitoring pipeline to selected operating conditions that may be difficult to capture through normal scientific workloads alone. By introducing resource pressure, communication impairment, process-level failures and shared-filesystem workloads, the study sought to observe how the affected node, dependent services and distributed applications behave before, during and after an intervention.

The principal experimental domains were:

1. **CPU and scheduling:** contention, starvation and oversubscription.
2. **Memory:** controlled pressure, progressive allocation, memory leakage and cgroup-limited process termination.
3. **Network communication:** partial packet loss and high-volume interconnect traffic.
4. **Storage and filesystems:** local I/O performance, filesystem capacity consumption and shared NFS metadata activity.
5. **Operating-system resources:** file-descriptor leakage and exhaustion.
6. **Distributed applications:** MPI progress stalls and application process termination through `SIGSEGV`.

The evidence is not equally complete for every experiment. The 11 November Slurm experiments FI-01, FI-02 and FI-03 have supplemental execution records. Several 4–6 November scenarios are described in the project progress report but still require their original command output, kernel or service logs, and precise event alignment for independent verification. The report therefore preserves the difference between confirmed execution, report-described events and experiments whose exact outcome or scope remains incomplete.

The figures included in this document are conceptual illustrations of the fault mechanisms. They are intended to explain the scenarios and are not plots of measured Prometheus telemetry.

![Overview of the documented HPC fault and stress scenarios](images/00_visual_overview.png)

*Figure 1. Overview of the fault and stress scenarios examined in the cluster study. The illustration is conceptual and does not represent measured results.*

## 1. Introduction

### 1.1 Background

High-performance computing systems combine processors, memory, storage, interconnects, operating systems, job schedulers and parallel programming environments to execute computationally intensive workloads. Their performance and availability depend on the coordinated operation of these components. In a distributed application, processes may execute on different nodes while exchanging messages, synchronising at execution points and accessing common storage services.

This interdependence means that a local problem can affect the progress of a wider application. Network packet loss may delay communication; an NFS service slowdown may block filesystem operations on several compute nodes; memory pressure may cause an application process to be terminated; and a paused MPI rank may leave other ranks waiting at communication or synchronisation points. The resulting symptoms may appear across several monitoring domains rather than in a single metric.

Fault-injection research provides a controlled way to investigate these conditions. Instead of waiting for a naturally occurring event, a researcher selects a fault model, specifies where and how it will be introduced, and observes the system response. The objective is to understand the relationship between the intervention and the resulting behaviour, not simply to make the cluster fail.

### 1.2 Motivation

Naturally occurring failures provide important operational evidence, but they can be infrequent, unpredictable and difficult to reproduce. Their exact start time, initiating cause and impact scope may also be uncertain. Controlled fault injection makes it possible to study selected conditions with known intervention parameters and a bounded execution interval.

For a predictive HPC monitoring system, this is useful because normal scientific benchmarks do not necessarily exercise every failure mechanism. A healthy HPL or scientific simulation run may produce high CPU utilisation and network traffic without representing a fault. Conversely, a memory leak, file-descriptor leak or NFS stall may produce important degradation patterns that are not represented adequately by ordinary benchmark execution.

The experiments in this study were therefore selected to exercise several distinct resource and application domains. These conditions provide examples for examining how telemetry changes under controlled pressure and how those changes relate to process, scheduler and application behaviour.

### 1.3 Aim of the study

The primary aim is to investigate how selected fault and resource-pressure conditions affect the behaviour and observable state of a small HPC cluster, and to document the resulting evidence for use in predictive monitoring research.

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

A **fault** is the hypothesised cause of an incorrect system state or behaviour. In these experiments, examples include CPU contention, a configured memory limit, packet loss or a process-level error.

An **error** is an incorrect internal state that may result from a fault. The error may be detected and contained, or it may propagate into an observable failure.

A **failure** is an externally observable deviation from the service expected of a component or system. Examples include an application process terminating unexpectedly, a distributed application ceasing to make progress, or a filesystem operation remaining blocked.

These terms describe different stages and must not be used interchangeably. For example, running a CPU stress process is an intervention. Increased CPU utilisation is an observed response. An application slowdown or process termination would be a further outcome that must be evidenced independently.

### 2.2 Fault injection and resilience

Fault injection is an assessment technique used to investigate system behaviour under selected conditions. It does not itself provide fault tolerance. Instead, it can be used to assess whether detection, containment, recovery, checkpointing, restart or monitoring mechanisms behave as expected.

Resilience in HPC concerns the ability of a system or application to continue useful computation, tolerate disruptions, recover from faults or limit the effects of failures. Because HPC workloads are distributed, resilience analysis must account for resource dependencies and the propagation of local problems across processes and nodes.

### 2.3 Anomaly detection and failure prediction

The project considers two different monitoring objectives:

- **Anomaly detection** identifies behaviour at the current time that differs from the expected operating regime.
- **Future failure prediction** estimates whether a specifically defined failure event will begin within a future prediction horizon.

A fault injection may create abnormal telemetry without causing a failure. For example, a CPU contention experiment may finish successfully while producing high CPU utilisation. This can be useful for anomaly analysis, but it must not automatically be labelled as a node failure. Similarly, a process terminated by a cgroup memory limit represents a process-level failure, not necessarily failure of the compute node.

---

## 3. Experimental Environment and General Method

### 3.1 Cluster context

The experiments were conducted on the project’s small HPC environment, managed through Slurm and consisting of three compute nodes (`compute001`, `compute002` and `compute003`) with a headnode providing shared services, including the shared `/mnt/shared` filesystem. The monitoring work uses Prometheus and Node Exporter for host-level time-series telemetry, with Slurm accounting and experiment output providing workload and execution context.

The cluster was used to examine both node-local and distributed conditions. Some interventions affected one compute node, while others involved traffic between nodes or simultaneous shared-filesystem activity. A headnode-only experiment is identified as such and is not described as a compute-node fault.

### 3.2 General experimental procedure

The general approach for each experiment is:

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

### 3.3 Role of scripts and Slurm jobs

The scripts accompanying this report are the execution artefacts for the experiments. They should be kept as separate files so that each intervention can be inspected and reproduced independently of the explanatory report. Slurm provides job allocation and scheduling context; the shell scripts and system utilities perform the fault or stress operation itself.

When adding scripts to this folder, retain the exact command parameters used in the recorded experiment. Where possible, each script should print the experiment identifier, hostname, UTC start and end times, parameters, exit status and output-file location. A prepared script is evidence of preparation, not proof that the experiment was executed. Execution must be supported by job accounting and/or the script’s output log.

---

## 4. Fault-Injection and Resource-Pressure Experiments

This section explains the purpose of each fault scenario, the intervention recorded in the project evidence and the system behaviour that the experiment was intended to expose. The expected observations are research hypotheses; they are not claims that every listed metric changed during every run.

### 4.1 CPU Contention and CPU Starvation

#### 4.1.1 Description of the fault

CPU contention occurs when multiple runnable processes compete for a limited number of processor cores or CPU time. A stress process can deliberately occupy processor time and reduce the capacity available to a scientific application or system service. CPU starvation is a more specific condition in which a process receives insufficient processor time to make expected progress.

#### 4.1.2 Aim of the experiment

The aim was to examine how deliberate CPU demand affects processor utilisation, runnable work and application progress. The scenario is particularly relevant to HPC because high CPU utilisation is normal during many scientific workloads. The monitoring system must therefore distinguish productive computation from resource contention that degrades another workload.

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

The following indicators are relevant when analysing CPU contention:

- increased CPU busy time and reduced idle time;
- increased runnable task count and load average;
- possible growth in context switches and scheduler activity;
- reduced throughput or slower iteration progress from a concurrently running application;
- changes in per-process CPU consumption and Slurm job-step accounting; and
- a recovery trend after the stress workers stop.

High CPU utilisation alone does not establish CPU starvation. Application progress, process scheduling and workload context are needed to determine whether useful computation was impaired.

![Illustration of CPU contention across compute nodes](images/01_cpu_contention.png)

*Figure 2. Conceptual representation of competing CPU workers consuming processor capacity and affecting other work on a compute node.*

#### 4.1.5 Interpretation

The successful completion of INJ-001, FI-01 and FI-02 confirms that the stress workload ran to completion according to the available records. It does not by itself prove that the node failed or that a concurrent scientific application experienced a failure. These runs are useful resource-pressure examples and should be analysed alongside the actual CPU and workload telemetry.

### 4.2 Memory Pressure and Memory Exhaustion

#### 4.2.1 Description of the fault

Memory pressure occurs when a process or workload consumes a substantial portion of available memory, leaving less capacity for other work. Memory exhaustion occurs when an allocation boundary is reached and further memory requests cannot be satisfied. The boundary may be the physical memory available to a host or a limit imposed on an individual process through a cgroup.

#### 4.2.2 Aim of the experiment

The aim was to observe how memory demand develops under controlled allocation and whether the monitoring environment can capture declining available memory, changes in memory utilisation and process termination. This scenario is important because memory pressure can develop while CPU utilisation remains relatively low.

#### 4.2.3 Method and recorded configurations

| Experiment | Target and configuration | Recorded execution | Evidence status |
|---|---|---|---|
| Combined CPU/memory starvation | Target node unresolved; four CPU cores at 100%, approximately 90% of 16 GiB RAM | 4 November, 21:28–21:38 | Report-described; do not infer the target node |
| Cgroup-limited OOM | `compute002`; systemd-run cgroup with a 3 GB memory limit; script wrote 5 MB to `/mnt/shared` every ten seconds and allocated about 100 MB additional memory per interval | 5 November, 18:36–18:42 | Progress report describes process termination after the configured limit was exceeded |
| FI-03, Job 196 | `compute001` and `compute003`; one 8 GiB memory worker per node for 120 seconds | 11 November, 16:59:05–17:01:06 UTC | Supplemental record reports successful completion |

#### 4.2.4 Expected observations

The experiment was intended to expose:

- decreasing free and available memory;
- increasing memory utilisation and process/cgroup memory consumption;
- possible swap activity or memory-reclaim behaviour, if enabled;
- allocation failures or OOM-related process termination;
- changes in process counts and application status; and
- recovery in available memory after the allocation process exits.

For a cgroup-limited test, the relevant boundary is the cgroup memory ceiling. A process can be killed after reaching that limit even when the host still has physical memory available.

![Illustration of memory pressure and progressive allocation](images/02_memory_pressure_leak.png)

*Figure 3. Conceptual illustration of progressive memory consumption and declining available memory.*

#### 4.2.5 Interpretation

FI-03 is a bounded memory-pressure experiment that the supplemental record reports as passed. It should not be treated as proof of node failure. The 5 November cgroup OOM scenario is a process-level failure at a configured 3 GB boundary, not proof of whole-node physical-memory exhaustion. These two memory experiments must remain separate in the event register because they represent different fault models and outcomes.

### 4.3 Progressive Memory Leak

#### 4.3.1 Description of the fault

A memory leak occurs when a process repeatedly allocates memory without releasing memory that is no longer required. Unlike a sudden allocation spike, a leak can produce a gradual upward trend in memory consumption and may eventually cause allocation failure or process termination.

#### 4.3.2 Aim of the experiment

The purpose was to examine whether gradual memory growth can be observed before a terminal resource event. This is important for predictive monitoring because the rate of increase may provide information that is not visible from a single memory-utilisation reading.

#### 4.3.3 Method and recorded project scenario

The progress report records a memory-leak process on `compute003` on 6 November, from 22:37 to 22:40. The process reportedly allocated approximately 200 MB every ten seconds while using only 3–5% of one CPU core. Memory consumption reached approximately 3,000 MB, after which the kernel terminated the process.

#### 4.3.4 Expected observations

Relevant measurements include process memory growth, host available memory, memory utilisation, cgroup usage if applicable, page faults, swap activity and kernel OOM records. The rate of memory growth should be examined in addition to the absolute memory level. CPU activity may remain modest, demonstrating why CPU-only monitoring is insufficient for this fault class.

#### 4.3.5 Interpretation

The report describes a progressive memory-growth scenario ending in process termination. The original script and kernel/OOM evidence should be retained to verify the precise mechanism and timing. The experiment should be represented as a process/resource failure, not automatically as a compute-node outage.

### 4.4 Cgroup-Limited Out-of-Memory Termination

#### 4.4.1 Description of the fault

A cgroup memory limit constrains the memory that a process group can consume. When the process exceeds the configured boundary, the kernel may invoke the cgroup OOM handling mechanism and terminate a process. This provides a controlled way to study process-level memory failure without intentionally exhausting all physical memory on a node.

#### 4.4.2 Aim of the experiment

The purpose was to observe the relationship between memory growth and process termination at a known resource boundary. The experiment also tests whether the monitoring records can distinguish a process-specific memory limit from whole-host memory exhaustion.

#### 4.4.3 Method and recorded project scenario

The 5 November experiment targeted `compute002`. A script ran inside a `systemd-run` control group with a 3 GB memory limit. According to the progress report, the script wrote 5 MB to `/mnt/shared` every ten seconds and allocated approximately 100 MB of additional memory during each interval. Memory usage reportedly approached 3,000 MB, after which the kernel terminated the process when a further allocation exceeded the configured limit. The recorded period is 18:36–18:42.

#### 4.4.4 Expected observations

The relevant evidence includes cgroup memory usage, the configured memory limit, process RSS, OOM event counters, kernel messages, process exit status and the Slurm job state. A sharp termination event should be distinguished from the gradual increase in memory usage leading up to it.

![Illustration of a cgroup memory limit and OOM termination](images/03_cgroup_oom.png)

*Figure 4. Conceptual representation of a process reaching a configured cgroup memory boundary and being terminated.*

#### 4.4.5 Interpretation

The correct interpretation is that a process exceeded its configured cgroup memory boundary. This is not evidence that all physical memory on `compute002` was exhausted. The cgroup configuration and kernel log should accompany the event label wherever the original records are available.

### 4.5 Network Grey Failure and Packet Loss

#### 4.5.1 Description of the fault

A network grey failure is a partial or intermittent communication failure. The endpoint or network path may remain reachable, but packet loss, delay or unreliable delivery can interrupt application communication. This differs from a complete network outage because some communication continues to succeed.

#### 4.5.2 Aim of the experiment

The purpose was to examine whether controlled packet loss on a node-to-headnode path produces observable communication degradation and whether the impact propagates into NFS operations that depend on that path. This is relevant to distributed HPC workloads because delayed communication can reduce application progress without making the node completely unreachable.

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

Network throughput alone is not sufficient to characterise the event. Packet loss can cause severe delays even when the path remains partly available.

![Illustration of network grey failure and partial packet loss](images/04_network_grey_failure.png)

*Figure 5. Conceptual representation of partial packet loss between a compute node and the headnode.*

#### 4.5.5 Interpretation

The event is described in the progress report, but the original `nftables` command, rule counters, packet-capture evidence and precise system-log alignment should be retained before treating the packet-drop percentage and reported impact as independently verified. The event should be classified as a network fault intervention with an NFS client impact, rather than a complete node outage.

### 4.6 Interconnect Throughput and Network Stress Testing

#### 4.6.1 Description and aim

Interconnect stress testing generates traffic between nodes to measure throughput and observe the behaviour of the network path under load. It is useful for understanding the network capacity and monitoring response, but high traffic generation is not itself a fault injection unless a specific impairment is deliberately introduced.

#### 4.6.2 Recorded project activity

The progress report describes an earlier test in which `compute001` and `compute002` acted as receiving endpoints while `compute003` generated traffic towards both nodes during 13:57–14:02. A separate high-speed test on 6 November used four parallel `iperf` streams from `compute003` to `compute001` for 60 seconds. The report gives a throughput figure of 16.2 Gbit/s.

#### 4.6.3 Expected observations

Relevant indicators include transmitted and received bytes, interface throughput, packet counters, errors, drops, CPU utilisation associated with network processing and any changes in application communication performance. The results should be compared against the actual network configuration and interface counters.

#### 4.6.4 Interpretation

The 16.2 Gbit/s figure requires validation against raw `iperf` output, interface counters, stream aggregation and the virtual or physical network configuration. These experiments should remain classified as throughput or network stress tests unless a defined communication impairment was applied.

### 4.7 Disk I/O and Storage-Capacity Pressure

#### 4.7.1 Description of the scenarios

Disk I/O pressure and filesystem-capacity pressure are distinct. I/O stress increases read/write operations and may produce queueing or latency. Capacity pressure progressively consumes free filesystem space and may eventually prevent additional writes.

#### 4.7.2 Aim of the experiments

The aim of the I/O tests was to characterise local storage behaviour under a defined access pattern. The capacity-pressure experiment was intended to observe the telemetry pattern associated with a progressive reduction in available filesystem space. These scenarios help determine whether the monitoring environment captures storage activity and capacity changes independently of CPU utilisation.

#### 4.7.3 Method and recorded project results

The progress report describes `fio` testing using `libaio`, queue depth 16, 4 KiB random reads and writes, a 2 GB test file and a reported runtime of 180 seconds per node. The recorded averages were:

| Compute node | Read performance | Write performance |
|---|---:|---:|
| `compute001` | 284 IOPS (1,136 KiB/s) | 283 IOPS (1,132 KiB/s) |
| `compute002` | 275 IOPS (1,100 KiB/s) | 273 IOPS (1,092 KiB/s) |
| `compute003` | 274 IOPS (1,096 KiB/s) | 272 IOPS (1,089 KiB/s) |

The separate capacity-pressure test wrote approximately 40 GB of raw data to the headnode root filesystem on 4 November, 23:43–23:45. The report states that filesystem utilisation increased from 53% to 94%.

#### 4.7.4 Expected observations

For the I/O test, relevant indicators include read/write throughput, IOPS, I/O time, I/O wait, queue depth and operation latency. For the capacity test, the main measurements are filesystem used bytes, available bytes, percentage utilisation and inode availability. The mount point and host must be recorded for correct interpretation.

![Illustration of disk I/O activity and storage pressure](images/05_disk_io_pressure.png)

*Figure 6. Conceptual illustration of concurrent storage read/write activity and I/O pressure.*

![Illustration of progressive filesystem-capacity consumption](images/06_filesystem_capacity.png)

*Figure 7. Conceptual illustration of filesystem space being consumed during the capacity-pressure test.*

#### 4.7.5 Interpretation

The `fio` measurements are subsystem performance results and should not be labelled as a storage failure. The 40 GB write is a headnode root-filesystem capacity-pressure experiment. It must not be described as a compute-node local-disk failure because the reported target was the headnode.

### 4.8 NFS and Shared-Filesystem Metadata Pressure

#### 4.8.1 Description of the fault model

Metadata-intensive workloads generate high rates of operations such as file lookup, creation, opening, closing, attribute retrieval and directory traversal. These operations can place heavy demand on a shared filesystem service even when little file content is transferred. If the server cannot service requests promptly, NFS clients may retry or block while waiting for filesystem operations to complete.

The compute nodes used a hard NFS mount. Under a hard-mount configuration, operations can continue retrying when the server is slow or unavailable. Processes blocked in kernel I/O may enter uninterruptible sleep (`D` state), and ordinary termination signals may not complete until the blocked operation returns.

#### 4.8.2 Aim of the experiments

The purpose was to investigate whether concurrent access to `/mnt/shared` could create a shared-storage bottleneck and whether metadata request pressure could affect several compute nodes simultaneously. This scenario is important because a shared-filesystem problem can cause cluster-wide application stalls even when compute-node CPU utilisation is low.

#### 4.8.3 Recorded project activity

The project records describe two distinct phases of NFS-related stress:

**Subsystem NFS and metadata stress.** During the 3.2.3 phase on 4 November, simultaneous storage stress tests were launched from compute nodes against `/mnt/shared` between approximately 16:37 and 17:35. `compute002` reportedly completed at approximately 16:40, while `compute001` and `compute003` froze and were subsequently terminated forcefully. The progress report attributes the behaviour to the NFS-Ganesha service on the headnode being unable to service concurrent requests quickly enough. Lock and metadata contention are discussed as suspected contributors, but the report notes that server-side logs and RPC evidence are needed to establish the definitive root cause.

**NFS metadata storm.** A more severe metadata workload began on 6 November at 23:59 and involved all three compute nodes generating intensive metadata activity against shared storage on the headnode. The report states that no file contents were transferred, but more than 7.4 million network packet segments were generated within two minutes. Processes reportedly entered `D` state and the cluster experienced a severe lockup. The exact end time is not recorded.

Related activity records also mention stress-ng HDFS and directory tests on `compute002` and `compute003`, and six MPI ranks performing directory stress across all three compute nodes. These activities should be retained as related filesystem stress evidence rather than merged into the two events above without timestamp-level corroboration.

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

The progress report identifies the NFS path as a major bottleneck under the tested conditions. It discusses NFS-Ganesha service capacity and lock or metadata contention as suspected contributors, not as a conclusively proven root cause. NFS-Ganesha logs, RPC statistics, server resource telemetry and client-side evidence are required for stronger causal attribution. The metadata storm's exact end and recovery timeline remain unresolved in the available report.

### 4.9 File-Descriptor Leak and Exhaustion

#### 4.9.1 Description of the fault

A file descriptor is an operating-system handle used by a process to access an open file, socket, pipe or similar resource. A file-descriptor leak occurs when a process repeatedly opens resources without closing those that are no longer required. The process may eventually reach its descriptor limit and fail to open additional files or sockets.

#### 4.9.2 Aim of the experiment

The purpose was to examine a form of operating-system resource exhaustion that is not necessarily reflected by high CPU or memory utilisation. The experiment tests whether descriptor growth and the resulting process failure can be identified from process-level and system-level evidence.

#### 4.9.3 Method and recorded project scenario

The progress report records a Python script on `compute003` on 5 November, 15:42–15:52. The script opened a new file handle on `/mnt/shared` every 0.4 seconds without closing previously opened handles. The report records approximately 1,022 open file descriptors before the process crashed.

#### 4.9.4 Expected observations

Relevant indicators include the number of open file descriptors per process, process limits, open-file errors, process exit status, application logs and kernel messages. The expected pattern is a gradual increase in descriptor use followed by an abrupt error or process termination when the applicable limit is reached.

![Illustration of file-descriptor exhaustion](images/08_fd_exhaustion.png)

*Figure 9. Conceptual illustration of a process accumulating open file descriptors until its resource limit is reached.*

#### 4.9.5 Interpretation

This is a process-level operating-system resource exhaustion scenario. It must be distinguished from CPU, memory and filesystem-capacity exhaustion. The exact process limit and original script output should be retained where available.

### 4.10 Distributed MPI Stall

#### 4.10.1 Description of the fault

An MPI application distributes work across multiple processes, or ranks, which communicate and synchronise during execution. If one rank stops responding, other ranks may wait for messages or synchronisation operations. The application may cease making useful progress even though the Slurm allocation and processes remain active.

#### 4.10.2 Aim of the experiment

The purpose was to examine the difference between scheduler-level job state and application-level progress. The scenario is relevant to predictive HPC monitoring because a job reported as `RUNNING` is not necessarily performing useful computation.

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

The analysis should correlate Slurm accounting, application output, MPI/runtime messages, process state and network measurements. A single metric is insufficient to prove a distributed application stall.

![Illustration of a distributed MPI stall](images/09_mpi_stall.png)

*Figure 10. Conceptual illustration of one paused MPI rank causing other participating ranks to wait.*

#### 4.10.5 Interpretation

This is an application-level distributed stall, not automatically a compute-node crash. The project report describes the behaviour and manual cancellation, but the original application and MPI logs should be retained to support a detailed reconstruction of the pause and recovery sequence.

### 4.11 Application-Level Failure Using SIGSEGV

#### 4.11.1 Description of the fault

A segmentation fault (`SIGSEGV`) occurs when a process attempts an invalid memory access. It causes the affected process to terminate unless the signal is handled in a manner that allows the program to continue. It is an application-level failure and does not necessarily imply that the host operating system or compute node has failed.

#### 4.11.2 Aim of the experiment

The purpose was to examine whether the monitoring and experiment-recording process can identify an abrupt application termination and distinguish it from a node outage. This is important because an HPC node can remain available to Slurm and other jobs after one application process crashes.

#### 4.11.3 Method and recorded project scenario

The progress report describes a job on `compute002` on 6 November, 23:42–23:43. The job wrote 10 MB blocks to shared storage every three seconds before a segmentation fault was triggered to simulate an application-level software failure. The process terminated abruptly. The report also notes a decrease in network throughput, but states that the relationship between the process crash and the network change should be assessed against the raw metric timeline.

#### 4.11.4 Expected observations

Relevant evidence includes the process exit status, signal information, application standard output and error, kernel logs, Slurm job/step state, node availability and any changes in application-generated network or storage activity. A process termination should be visible even if the node remains operational.

![Illustration of an application process terminating through SIGSEGV](images/10_sigsegv.png)

*Figure 11. Conceptual illustration of an application process terminating after an invalid memory access.*

#### 4.11.5 Interpretation

The scenario represents an application-level fault. The node should not be labelled as failed solely because the application process terminated. Any accompanying decrease in network throughput must be treated as a reported correlation until the raw telemetry and other workload activity have been checked.

---

## 5. Related Experiments That Must Be Classified Separately

### 5.1 Early CPU, memory and filesystem stress tests

The November experiment register records subsystem stress activity on `compute002` and `compute003` during 1–3 November. The CPU and memory stress configuration used eight CPU workers with the `matrixprod` method and two virtual-memory workers allocating 2 GB each, with a ten-minute timeout. The same activity register records filesystem stress using stress-ng HDFS and directory tests, and six MPI ranks conducting directory stress across all three compute nodes.

These tests are useful for exercising monitoring metrics and observing resource behaviour. They should remain classified as subsystem stress testing unless the original command output establishes a deliberate fault model and a corresponding failure outcome.

### 5.2 Disk I/O performance tests

The `fio` tests described in Section 4.7 measured local storage performance using a defined random read/write workload. Their reported IOPS values are benchmark observations, not evidence of storage failure. They should be retained as performance context for interpreting later I/O-related behaviour.

### 5.3 Interconnect throughput tests

The `iperf` runs generated traffic to characterise network throughput. High throughput is not a fault by itself. The reported 16.2 Gbit/s result requires validation against the original output and the network configuration before being used as a measured performance conclusion.

### 5.4 ANOM-01 CPU Burst Experiment

The supplemental record identifies ANOM-01, Slurm Job 198, on `compute002`, with four workers at 80% in two 20-second bursts. It completed on 11 November between 19:01:09 and 19:03:20 UTC. The experiment was explicitly classified as an anomaly test, not a failure injection.

Its purpose was to create short-duration CPU activity and examine transient deviations in telemetry. It can support anomaly-detection analysis, but it must not be counted as a confirmed failure event.

### 5.5 Normal scientific workloads

HPL, HPCC, DFTB+, ASCOT5, HemeLB and Llama benchmark runs are scientific or application workloads. High CPU utilisation, memory consumption, network traffic or filesystem activity during these runs may be expected. They provide workload context and should be preserved as such rather than relabelled as fault injections.

### 5.6 Unplanned workload incidents

The progress report describes an unplanned HPCC freeze on 31 October at approximately 08:30. HPCC was launched across all eight allocated cores on each of the three compute nodes. The application repeatedly froze while 24 processes competed for access to the shared `/mnt/shared` NFS mount on the headnode. The incident motivated more focused NFS and metadata stress tests.

This event is valuable operational evidence of a shared-storage bottleneck under the tested workload. It should remain an observed incident rather than a controlled fault injection unless a deliberate intervention at a known time can be established from the original records.

---

## 6. Metrics and Evidence Required for Analysis

The value of a fault-injection experiment depends on whether the response can be observed with sufficient temporal resolution and supporting context. The following metric groups are relevant to the recorded scenarios.

### 6.1 CPU and scheduling metrics

CPU time by mode, CPU utilisation, load averages, runnable processes, blocked processes, context switches and process-level CPU activity are useful for identifying contention and distinguishing CPU-bound work from I/O-blocked tasks. High load average is not equivalent to high CPU utilisation. A large number of uninterruptible tasks can raise system load while CPU utilisation remains low.

### 6.2 Memory metrics

Total, free and available memory, memory utilisation, swap activity, page faults, process RSS, cgroup memory usage and OOM events are relevant to pressure and exhaustion tests. For leak experiments, the rate of memory growth should be analysed alongside the current memory level.

### 6.3 Network metrics

Receive and transmit bytes, packet counts, errors, drops, retransmissions, connection state and application communication activity are relevant to network fault analysis. Throughput alone cannot establish packet loss or communication health.

### 6.4 Storage and filesystem metrics

Read/write throughput, IOPS, I/O time, queueing, I/O wait, filesystem used and available bytes, inode usage, NFS request activity, RPC errors and server-side service measurements are relevant. Metadata-intensive workloads may generate high request rates without transferring much file content.

### 6.5 Process and application evidence

Process state, exit code, signal, application output, MPI/runtime messages, checkpoint activity and application progress markers help distinguish host health from application health. Slurm job state is useful context but is not sufficient to determine whether an application is making progress.

### 6.6 Evidence hierarchy

For the final experimental record, the evidence should be retained in the following order of preference:

1. Original command output and experiment log.
2. Slurm job and step accounting, including timestamps, node list, state and exit code.
3. System and kernel logs aligned with the event.
4. Prometheus samples and Grafana views with the exact query and time range.
5. Progress reports and experiment notes.
6. Prepared scripts or expected filenames without execution evidence.

A script existing on disk proves preparation, not execution. A Slurm submission proves that a job was submitted, not necessarily that the intended intervention ran. A successful stress-tool exit proves that the stress tool completed, not that a system failure occurred.

---

## 7. Experimental Design and Result Interpretation

### 7.1 Baseline and workload context

Each intervention should be compared with an appropriate baseline. In an HPC environment, the baseline should not automatically be idle operation. A healthy scientific workload may operate at high CPU, memory, network or storage utilisation. The relevant comparison is between expected behaviour for that workload and the behaviour observed after the intervention.

### 7.2 Intervention intensity and duration

The actual worker count, load target, memory amount, cgroup limit, packet-loss rate, traffic stream count, I/O block size, queue depth, test-file size and duration should be preserved. Where a tool reports its actual runtime and exit status, those values should be recorded rather than relying only on the requested configuration.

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

### 8.1 Anomaly detection

Anomaly detection asks whether the current telemetry differs from expected behaviour. The experiments provide examples of conditions that may produce abnormal patterns, including sustained CPU contention, transient CPU bursts, declining available memory, progressive memory growth, packet loss, storage pressure, rising NFS request activity, blocked processes and loss of distributed application progress.

An anomaly label should describe the interval in which abnormal behaviour is observed. It should not automatically assert that a node failed.

### 8.2 Future failure prediction

Future failure prediction asks whether a defined failure event will occur within a future horizon. The target event must be specified precisely. A process termination, application crash, node unavailability or shared-service failure are different target classes and should not be combined without a clear definition.

A successful CPU stress test is not a failure label simply because it produces high CPU utilisation. It may be an anomaly example or a controlled resource-pressure observation. It becomes a precursor example only if a separately defined failure occurs later and the temporal relationship is valid for the prediction task.

A cgroup OOM termination can be labelled as a process-level failure. A SIGSEGV is an application-level failure. An MPI stall can be treated as an application-progress failure if the stall criteria and event onset are defined and supported by evidence. None of these should automatically be treated as a node failure.

### 8.3 Event labels and temporal alignment

The event record should distinguish intervention start, intervention end, first observable impact, confirmed failure onset, recovery start and return to baseline. These times may differ. The model's prediction target should use the defined event onset rather than assuming that injection start and failure start are identical.

### 8.4 Avoiding data leakage

Adjacent telemetry windows from the same injection should not be randomly split across training and evaluation if doing so allows nearly identical conditions to appear in both sets. Where appropriate, split by experiment run, event, node or time period. Intervention metadata should not be used as a model feature if it will not be available to the operational model at inference time.

### 8.5 Class imbalance and representativeness

Injected events may be much less frequent than normal workload intervals and may overrepresent the selected fault mechanisms. A model trained only on injected conditions may learn the signature of the injection tool rather than general failure precursors. For example, stress-ng CPU load is not identical to contention caused by another scientific application, and firewall-generated packet loss is not identical to a failing physical switch.

Injected telemetry should therefore complement normal workloads and naturally observed incidents. Results should be reported separately by fault class and, where possible, by independent experiment run.

---

## 9. Experimental Register and Evidence Status

The table below consolidates the project records used in this report. It is not a claim that every event has a complete primary log.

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

### 9.1 Evidence hierarchy

For final dataset construction, use original command output and experiment logs wherever possible, followed by Slurm job and step accounting, aligned system and kernel logs, Prometheus samples and Grafana views with reproducible queries, and then progress reports or experiment notes. Prepared scripts without execution output should remain classified as unverified.

### 9.2 Outstanding verification points

The following limitations should remain visible until primary evidence is recovered:

- the exact target node and command for the 4 November CPU/memory starvation experiment;
- the original `nftables` rule, counters and packet-capture evidence for the 4 November grey failure;
- the exact commands and process/kernel output for several 4–6 November scenarios;
- server-side NFS-Ganesha logs, RPC statistics and detailed latency evidence for the shared-filesystem events;
- the exact end and recovery time of the 6 November NFS metadata storm; and
- the raw `iperf` output and interface configuration needed to validate the reported 16.2 Gbit/s result.

The 11 November FI-03 record provides a confirmed interval for the 8 GiB-per-node memory-pressure event. Earlier notes mention a separate memory-pressure activity with incomplete timing. These references should not be combined or counted as an additional event without supporting evidence.

---

## 10. Limitations and Threats to Validity

### 10.1 Construct validity

Construct validity concerns whether the intervention represents the condition being studied. CPU stress is a proxy for CPU contention; it does not reproduce every cause of CPU starvation. A cgroup OOM event represents a configured process memory boundary, not defective physical memory or necessarily whole-node memory exhaustion. Each conclusion should remain at the level of the mechanism actually introduced.

### 10.2 Internal validity

Internal validity concerns whether the observed effect can be attributed to the intervention. Concurrent scientific workloads, background services, other injections, residual system pressure and monitoring delays can affect the interpretation. FI-01 occurred within parent HPCC Job 185. Both activities must therefore be represented in the event record.

### 10.3 External validity

The experiments were conducted on a small cluster with a particular compute, network, scheduler and shared-storage configuration. The results describe behaviour under the tested environment and should not be generalised automatically to all HPC systems.

### 10.4 Measurement validity

Host-level metrics do not expose every relevant internal state. Node Exporter metrics may not provide MPI rank health, application progress, NFS server queueing or exact failure causes. Additional application instrumentation, kernel logs, scheduler accounting and server-side telemetry may be required.

### 10.5 Temporal validity

Timestamps from Slurm, system logs, Prometheus and injection scripts may differ in precision or clock alignment. Event records should use UTC and document timestamp precision. A scrape interval also means that the exact onset of a metric change may be bounded by adjacent samples.

### 10.6 Injection fidelity and recovery

A software-generated condition may reproduce a visible resource effect without reproducing the full causal mechanism of a physical or naturally occurring fault. In addition, system effects may persist after an injection stops. Memory may not be released immediately, NFS clients may continue retrying, and blocked processes may remain in kernel I/O. Recovery must be measured rather than assumed.

---

## 11. Conclusion

The fault-injection and subsystem stress experiments provide a structured way to examine how the project’s HPC cluster responds to selected resource, communication, storage, operating-system and application-level conditions. The documented scenarios include CPU contention and oversubscription, memory pressure and progressive leaks, cgroup-limited process termination, partial network packet loss, storage-capacity pressure, NFS metadata activity, file-descriptor exhaustion, distributed MPI stalls and application crashes.

The experiments are useful because they extend monitoring observations beyond ordinary scientific benchmark execution. They also demonstrate that HPC degradation is cross-layer: the behaviour of a process, node, network path, shared filesystem and scheduler may be interdependent. For this reason, interpretation should use correlated metrics and execution evidence rather than relying on a single utilisation value or scheduler state.

The research value of the experiments depends on accurate documentation. Each intervention should be associated with its target, parameters, workload context, execution interval, observed impact and recovery behaviour. Confirmed fault injections, stress tests, anomaly tests, benchmarks and unplanned incidents must remain separately classified. This preserves the validity of later analysis and reduces the risk of introducing incorrect labels into the machine-learning dataset.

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

## Project Records

The project-specific experiment descriptions and status classifications in this report are based on:

- `Progress_Report_Revised.pdf`, reporting period 26 October–6 November 2026, particularly the subsystem stress, fault-injection, monitoring and limitations sections.
- `Pasted text(20261116-234159).txt`, containing the November experiment register, FI-01 details, supplemental FI-02/FI-03/ANOM-01 records and fault-injection log locations.
- The recorded Slurm and stress-ng evidence for HPCC Job 185 and step `185.1`.

**Source limitation:** The project records do not provide complete primary logs for every reported 4–6 November scenario. Where the progress report is the available source, the event is described as reported and the missing verification is stated. No unrecorded timestamps, target nodes or outcomes have been invented.
