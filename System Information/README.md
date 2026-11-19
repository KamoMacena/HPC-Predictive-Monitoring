# System Information

## Overview

This directory documents the computational environment used to conduct the research on **Predictive HPC Cluster Monitoring Using Machine Learning**. It provides a technical reference for the cluster infrastructure, software configuration, monitoring architecture, and telemetry collection procedures.

## Scope and Purpose

The documentation describes the four-node HPC environment, comprising one head node and three compute nodes, and explains how Prometheus and Node Exporter are used to collect system-level telemetry. It also identifies the monitoring capabilities and infrastructure limitations of the virtualised environment, including hardware-level signals that are not accessible to the guest operating systems.

This information establishes the technical context for the project's data collection, feature engineering, and model evaluation procedures. In particular, it identifies which monitoring signals are available for analysis and defines the boundaries within which real-cluster findings should be interpreted.

## Directory Contents

The directory contains the following documentation resources:

| File | Description |
|---|---|
| `Detailed_System_Information.ipynb` | A read-only inventory notebook that collects hardware, operating system, software, and service information from the head node and compute nodes. It also checks Prometheus target availability and exports the inventory results. |
| `HPC_Data_Collection_Methodology_v1.md` | Documents the telemetry collection methodology, including cluster topology, Prometheus configuration, collected metric families, historical data extraction procedures, the raw dataset schema, and known collection limitations. |

## Recommended Reading

The system inventory should be consulted before examining the project's datasets, feature engineering procedures, or model evaluation results. The inventory establishes the infrastructure configuration, while the collection methodology explains how monitoring data was obtained.

Together, these documents provide the necessary context for understanding the origin, availability, and limitations of the telemetry used throughout the research.

---

## 1. Cluster Configuration

The following configuration reflects the system inventory conducted on **13 November 2026 at 19:41 UTC**.

| Node | Role | vCPUs | Memory | Operating System / Kernel | IP Address |
|---|---|---:|---:|---|---|
| `headnode` | Management: Slurm controller, Prometheus, NFS server | 4 | 7.8 GiB | Ubuntu 22.04.5 LTS, 5.15.0-1095-kvm | 10.100.0.240 |
| `compute001` | Compute | 8 | 15.6 GiB | Ubuntu 22.04.5 LTS, 5.15.0-1095-kvm | 10.100.0.198 |
| `compute002` | Compute | 8 | 15.6 GiB | Ubuntu 22.04.5 LTS, 5.15.0-1095-kvm | 10.100.0.167 |
| `compute003` | Compute | 8 | 15.6 GiB | Ubuntu 22.04.5 LTS, 5.15.0-1095-kvm | 10.100.0.66 |

### 1.1 Shared Infrastructure Characteristics

All four nodes share the following infrastructure characteristics:

- Operate as KVM virtual machines hosted on AMD EPYC-Rome architecture (`x86_64`).
- Expose one thread per core and one NUMA node.
- Have no swap space configured.
- Communicate over the private network `10.100.0.0/24` using the Virtio network interface `enp3s0`.

### 1.2 Shared Storage

The compute nodes access `/home/ubuntu` and `/mnt/shared` through Network File System (NFS) version 4.2 mounts hosted by the head node.

### 1.3 Software Environment

The software configuration identified during the inventory is summarised below.

| Component | Head Node | Compute Nodes |
|---|---|---|
| Slurm | 21.08.5 (`slurmctld` running) | 21.08.5 (`slurmd` running) |
| Open MPI | 4.1.4 (`/home/ubuntu/opt/openmpi`) | 4.1.2 (system package) |
| GCC / GFortran | 11.4.0 | 11.4.0 |
| CMake / Python | 3.22.1 / 3.10.12 | 3.22.1 / 3.10.12 |
| Munge / Chrony | Running | Running |
| Prometheus | 3.15.0 (`127.0.0.1:9090`) | Not installed |
| Node Exporter | Port 9100 | Port 9100 |
| Containers, GPUs, RDMA/InfiniBand | None detected | None detected |

The three compute nodes have identical reported configurations, supporting the use of a shared compute-node model. The head node has a different resource allocation and operational role; consequently, it is treated separately or excluded from compute-node modelling.

## 2. Telemetry Collection Architecture

### 2.1 Monitoring Configuration

Prometheus runs on the head node and collects telemetry from Node Exporter instances deployed across all four nodes. The configured scrape interval is **15 seconds**.

The relevant Prometheus configuration is shown below:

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

### 2.2 Monitoring Target Availability

During the inventory conducted on 13 November 2026, all four Prometheus monitoring targets reported an `up` status. This confirms that the targets were reachable at the time of the inventory; it does not establish continuous availability throughout the historical collection period.

### 2.3 Historical Data Extraction

Historical telemetry was extracted through the Prometheus HTTP API using the `/api/v1/query_range` endpoint.

The extraction covered **18–31 October 2026** and produced a dataset containing:

- **49,616,574 observations**
- **27 metric families**
- Measurements covering CPU utilisation, system load, memory, disk I/O, network and TCP activity, filesystem capacity (including local and NFS filesystems), process information, and monitoring scrape health.

The detailed extraction windows, timestamp handling procedures, raw dataset schema, and collection limitations are documented in `HPC_Data_Collection_Methodology_v1.md`.

Further information about the resulting datasets and the procedures for rebuilding the engineered feature tables is available in `data/README.md`.

## 3. Monitoring Capabilities and Environmental Limitations

The virtualised environment determines which hardware and operating-system signals are accessible to the monitoring infrastructure. These constraints are important when interpreting the scope and validity of the model results.

| Signal | Availability | Implication |
|---|---|---|
| CPU utilisation, system load, memory, disk I/O, network, TCP, and filesystem metrics | Available through Node Exporter on all nodes | Provide the primary inputs for model feature engineering. |
| Pressure Stall Information (PSI): `/proc/pressure/cpu`, `/proc/pressure/memory`, and `/proc/pressure/io` | Available | Provides additional resource-pressure information displayed on the monitoring dashboard. |
| Time synchronisation through Chrony | Available; approximately 0.15 ms offset on the head node | Supports timestamp alignment across cluster nodes. |
| CPU temperature, fan speed, and power information (`/sys/class/hwmon`) | Not available; the directory is absent within the guest environments | Thermal and power-related faults cannot be directly detected using the available telemetry. |
| DIMM/ECC health and SMART disk information | Not exposed to the guest environments | Hardware degradation cannot be independently assessed using these signals. |
| CPU frequency and frequency governor information | Not exposed by the hypervisor | Frequency-related performance effects cannot be directly measured. |
| GPUs, InfiniBand/RDMA, and NVMe devices | None present | The infrastructure supports CPU-based workloads, Ethernet networking, and NFS storage; conclusions should remain within this scope. |
| Neighbouring virtual machines on the physical host | Not visible to the guest environments | External resource contention may contribute to unexplained performance variations or anomalous observations. |

These limitations establish the boundaries of the available monitoring data. Accordingly, the final report restricts its real-cluster findings to signals observable through the guest operating systems and does not make unsupported claims about physical hardware health.

## 4. System Inventory Observations

The inventory identified several configuration differences and service states that are relevant to monitoring and experimental interpretation. These observations do not necessarily indicate infrastructure faults.

### 4.1 Node Exporter Configuration Differences

The Node Exporter configurations differ between the head node and compute nodes:

- **Head node:** The monitoring endpoint responds with 49 collectors and 277 metric families. However, the `prometheus-node-exporter` systemd unit reports a failed state. The endpoint is being served by another process.
- **Compute nodes:** The nodes run a `node-exporter` systemd unit with 27 collectors and 344 metric families, including systemd unit-state metrics.

Because the collector configurations and exposed metric families are not identical, the feature engineering pipeline audits metric availability and collector coverage independently for each node rather than assuming uniform monitoring coverage.

### 4.2 Slurm Controller Service on Compute Nodes

The `slurmctld` service is enabled but reports a failed state on the compute nodes. This is consistent with the intended cluster architecture, in which the Slurm controller operates on the head node while compute nodes run `slurmd`.

Although this does not affect the intended controller configuration, disabling the unnecessary controller service on compute nodes would help maintain cleaner service-state monitoring.

### 4.3 MPI Version Differences

The head node uses Open MPI version 4.1.4, while the compute nodes use version 4.1.2 from the system package.

This difference should be documented when interpreting MPI benchmark results, as software-version inconsistencies may influence execution behaviour and performance comparisons.

### 4.4 Unmounted Storage Device

The inventory identified an attached 200 GB disk (`vdb`) on the head node that was not mounted at the time of inspection.

This is a configuration observation rather than evidence of a storage failure.

## 5. Executing the System Inventory Notebook

The `Detailed_System_Information.ipynb` notebook provides a repeatable, read-only procedure for collecting and comparing system information across the cluster.

### 5.1 Requirements

The notebook must be executed on the **head node** and requires:

- Python 3.10 or later.
- The `pandas` package for displaying and processing tabular inventory results.
- Standard Linux utilities, including `lscpu`, `lsblk`, `ip`, `findmnt`, `systemctl`, and `sinfo`.
- Passwordless SSH access from the head node to each compute node.
- SSH configured to use `BatchMode=yes` with the same account across the nodes.

### 5.2 Execution Procedure

1. Review the `CLUSTER_NODES`, `SSH_USER`, and `PROMETHEUS_URL` configuration values in the first code cell.
2. Execute all notebook cells.
3. Review the collected subsystem information and the final validation checklist before proceeding with feature engineering.

The notebook is designed to be read-only. It does not invoke `sudo`, install software, modify services, submit Slurm jobs, or access stored credentials.

### 5.3 Generated Outputs

The notebook writes its output files to `./system_information_output/`.

| Output File | Description |
|---|---|
| `system_information_<timestamp>.json` | Contains the complete inventory results, including command outputs and associated errors. |
| `system_information_summary_<timestamp>.csv` | Provides a comparative summary with one row per node. |
| `system_information_report_<timestamp>.md` | Provides a concise report of node reachability and inventory collection results. |

### 5.4 Data Privacy

The generated inventory files contain internal infrastructure information, including hostnames, IP addresses, and hardware identifiers.

These files should be reviewed and redacted before external distribution. They should not be included in public repository commits unless sensitive infrastructure details have been removed.

## 6. Application of the Inventory to the Research Methodology

The system inventory informed several methodological and implementation decisions documented in the final research report:

- **Node-specific modelling:** The head node is treated separately from the compute nodes because of its different resource allocation and operational responsibilities.
- **Network feature selection:** Network-related features are derived from the `enp3s0` interface to maintain consistency in the selected network telemetry.
- **Filesystem separation:** Local filesystem activity is distinguished from NFS activity to avoid treating shared-storage behaviour as local disk activity.
- **Collector coverage validation:** Metric availability and collector coverage are audited independently for each node.
- **Hardware-signal limitations:** Temperature, power, and hardware-health measurements are excluded from model inputs because these signals are not exposed within the virtualised environment.

The inventory establishes the monitoring capabilities and limitations of the experimental infrastructure. However, the presence or availability of a metric does not establish its predictive value. That must be evaluated using labelled historical observations and a suitable chronological evaluation methodology.
