# Sol Plaatje University HPC Predictive Monitoring Dashboard

## Overview

The **Sol Plaatje University HPC Predictive Monitoring Dashboard** is a web-based infrastructure monitoring, predictive analysis and operational support platform developed for the Sol Plaatje University High-Performance Computing (HPC) development cluster. The platform is designed to provide administrators and authorised team members with a consolidated environment for observing infrastructure performance, investigating operational conditions, analysing model outputs, managing incidents, monitoring Slurm workloads and accessing selected administrative functions.

The development cluster consists of four Linux nodes, comprising one head node and three compute nodes. The platform integrates Prometheus and Node Exporter for infrastructure monitoring, Slurm for workload and scheduler information, backend SSH integrations for selected diagnostics and operational access, V7 anomaly detection and LSTM V8 forecasting services, incident management, AI-assisted analysis, analytics, reporting and administrative functionality.

The dashboard is implemented using React on the frontend and FastAPI on the backend. SQLite provides application-level persistence, while Prometheus remains responsible for time-series monitoring data. The backend also integrates external AI providers and transactional email services where configured.

The platform is intended to complement existing HPC infrastructure and administration processes rather than replace Slurm, Linux, Prometheus, Node Exporter or human operational decision-making.

**Live dashboard:** https://spu-a-hpc-dashboard.duckdns.org/

**Repository:** https://github.com/PatDevWorks/HPC-Cluster-Monitoring-Dashboard

---

## Project Objectives

The dashboard was developed to improve the accessibility, organisation and interpretation of operational information across the SPU HPC development cluster. Its objectives include providing centralised infrastructure monitoring, cluster topology visibility, workload and scheduler context, node diagnostics, predictive-model integration, incident management, AI-assisted investigation, reporting and controlled administrative access.

The platform also provides mechanisms for managing dashboard users, monitoring integration health, maintaining application configuration, tracking operational activity and supporting structured investigation of infrastructure conditions. The implementation establishes a foundation for further research into predictive HPC infrastructure monitoring and intelligent operational support.

---

## Dashboard Modules and Functionality

### Dashboard Overview

The Overview module provides a consolidated view of cluster operational status and monitoring information. It serves as the primary entry point for administrators who need to understand the current condition of the cluster without navigating immediately into individual infrastructure or diagnostic modules.

The overview brings together relevant infrastructure and operational indicators, including node availability, cluster telemetry, active operational conditions, model-related status and other summary information available through the backend. The presentation of these indicators depends on the availability and freshness of the underlying monitoring and integration data.

The Overview module is intended to support initial assessment and help administrators identify areas requiring further investigation.

### Cluster Topology

The Cluster Topology module provides a visual representation of the monitored HPC infrastructure. It represents the cluster's node structure, including the head node and compute nodes, and presents relevant information associated with individual nodes.

The topology view supports infrastructure awareness by helping administrators identify the node associated with a particular observation, monitoring condition or operational incident. Node information is derived from configured cluster metadata and available live monitoring information.

The topology provides a visual operational representation rather than replacing Linux-level infrastructure inspection or physical infrastructure documentation.

### Live Telemetry and Monitoring

The Live Telemetry module provides access to current infrastructure measurements obtained through Prometheus and Node Exporter. The backend queries Prometheus and processes available observations before delivering the information to the frontend.

The monitoring functionality covers operating-system and infrastructure metrics supported by the current monitoring configuration, including CPU utilisation, CPU I/O wait, memory utilisation, swap utilisation, load averages, filesystem utilisation, disk activity, network traffic and network error information where available.

Prometheus is responsible for collecting and storing the time-series observations. Node Exporter exposes host-level metrics from the monitored Linux systems, while the dashboard backend provides the application-level integration through Prometheus queries.

The platform also monitors the availability of the Prometheus integration and the freshness of telemetry observations. When monitoring information is unavailable, stale or incomplete, the system should distinguish these conditions from verified healthy infrastructure observations.

Hardware-specific measurements such as CPU temperature, fan speed, power consumption and energy usage are not currently available as usable telemetry from the existing cluster hardware monitoring interfaces. These measurements are therefore not treated as verified monitoring data.

### Node Logs and Diagnostics

The Node Logs & Diagnostics module provides access to selected node-level diagnostic information through the backend's cluster access integration.

The diagnostics functionality supports the retrieval of relevant system information and log entries for investigation of infrastructure conditions. The backend provides mechanisms for retrieving selected log categories, filtering information and formatting diagnostic output for administrators.

The implementation includes functionality for retrieving node logs, formatting log entries, selecting log categories, filtering by relevant criteria and generating diagnostic bundles. Diagnostic bundle functionality supports the packaging of selected node information or cluster-level diagnostic information into downloadable ZIP files.

The module supports operational investigation by providing additional context beyond numerical monitoring observations. The retrieved information is intended to help administrators examine possible causes of infrastructure conditions while retaining responsibility for interpreting the evidence.

### Models Centre

The Models Centre provides a central interface for monitoring and inspecting the configured predictive-model integrations.

The current architecture integrates two principal model services: the V7 anomaly-detection service and the LSTM V8 temporal forecasting service. These integrations are managed independently by the backend and maintain their own configuration, connection status, observation information and model-related processing.

The V7 integration provides anomaly-related observations, including anomaly scores, thresholds, anomaly flags, classifications and associated model information where supplied by the service. The backend normalises model-related information and maintains the distinction between the model's source identifiers and the dashboard's node identifiers.

The LSTM V8 integration provides temporal forecasting and warning information. The integration is designed around short-horizon telemetry forecasting and warning components, including information associated with residual deviation, drift and warning scores where available from the model service. The integration's warning output should not be interpreted automatically as a verified probability of node failure.

The backend maintains integration status and cached observations for the configured model services. Model-related information can be inspected through the dashboard, including relevant observation histories, summaries and status information.

The Models Centre also incorporates model registry functionality and model-observation management. The model registry supports the organisation of model information such as model identity, version, model type, purpose, provider, monitored nodes, associated features and other model metadata where recorded.

The platform includes model observation retention and cleanup functionality, with administrator-selectable retention periods documented for the model-observation records. This functionality is intended to manage the application's stored model observation data and does not represent a general deletion of the monitoring database.

The current implementation should not be described as automatically retraining, validating, promoting or deploying models through a complete automated machine-learning lifecycle unless such functionality is independently verified in the deployed system.

### AI Assistant

The AI Assistant provides an interface for interacting with configured external language-model providers using dashboard-related context.

The backend supports explicit provider selection for supported integrations, including Google Gemini, OpenAI and Groq, subject to the relevant backend configuration and availability. Provider credentials and configuration are maintained on the backend rather than exposed directly to the frontend.

The AI Assistant includes conversation management functionality, including creating conversations, maintaining conversation titles, selecting providers, retrieving conversation history and managing conversations. Conversations are associated with their owners, supporting user-specific conversation organisation and access boundaries.

The AI interaction functionality supports the use of relevant dashboard context as evidence for generated responses. This may include monitoring information, operational observations, incident-related information or other contextual information available to the selected interaction.

The platform also provides AI-related investigation and analytics interaction functionality, enabling users to submit questions or investigation requests using selected context and time ranges where supported.

AI-generated responses are advisory outputs. They are not automatically equivalent to verified infrastructure observations, model predictions or authoritative root-cause determinations. The underlying monitoring and operational evidence should remain the basis for administrative decisions.

Provider selection is explicit. The application should report provider configuration or request failures rather than silently substituting another provider.

### Incident Management

The Incident Management module provides an operational environment for managing, reviewing and investigating detected infrastructure conditions.

The backend incorporates incident-related processing through its incident service and alert-processing functionality. Incident records include relevant information associated with the affected node, incident priority, status, fault classification, incident title, summary, supporting observations, timestamps and other incident-related information where recorded.

The incident functionality supports operational workflows including incident status management, acknowledgement, silencing and resolution where applicable. Incidents can retain relevant supporting evidence and information associated with their underlying monitoring or model signals.

The incident-management functionality also incorporates recommended diagnostic checks and investigation context associated with detected operational conditions. These checks are intended to guide administrators towards relevant investigation steps rather than execute arbitrary remediation automatically.

Incident processing distinguishes between different information sources, including infrastructure availability, telemetry-based conditions, V7 anomaly observations and LSTM V8 warning information. This distinction helps preserve the provenance of operational signals rather than presenting all observations as a single fabricated consensus.

The incident functionality also supports the management of operational conditions that require further investigation, including selected node availability conditions, stale monitoring information, resource-related conditions and model-related warnings.

Incident records and related operational information are maintained through the application persistence layer.

### Incident Priorities and Operational Alert Processing

The dashboard incorporates an operational alert-processing engine that evaluates infrastructure and configured model-related signals.

The alert-processing functionality includes policy-based evaluation of monitoring conditions, persistence-related requirements and incident state management. Alert policy settings are configurable through the application's configuration and settings mechanisms where supported.

The alert policy includes conditions relating to resource utilisation, memory pressure, filesystem utilisation, load, network errors, MPI-related node asymmetry, telemetry freshness and selected model warning integrations.

The system supports P1, P2 and P3 operational priority classifications. The classification of an incident is determined by the configured alert-processing logic and the evidence associated with the evaluated condition.

Alert processing incorporates persistence requirements intended to reduce the impact of transient observations on operational alert generation. It also supports incident lifecycle processing, including the automatic resolution of eligible conditions following configured healthy observations or other resolution logic.

The alert engine maintains incident-related information and operational records through the application database.

The dashboard should not be described as relying on a universal 30-minute webhook cooldown or a webhook-based notification architecture without verifying that those mechanisms correspond to the current implementation. The current notification workflow documented for the dashboard is based on P1 incident email notifications and associated delivery tracking.

### P1 Incident Email Notifications

The dashboard incorporates a transactional email notification workflow for P1 incidents.

The notification functionality is designed to send critical incident notifications to eligible active and verified administrator accounts, including the super administrator, subject to the configured notification policy and delivery workflow.

The email notification service integrates with Brevo as the transactional email provider. The backend is responsible for preparing the notification request, handling provider communication and maintaining relevant application-level delivery information.

The incident email functionality includes delivery-related tracking, duplicate prevention and retry-related processing where implemented by the notification workflow. The application maintains information associated with incident email delivery attempts and operational notification records.

P1 incidents are the priority level associated with the configured critical email notification workflow. P2 and P3 incidents remain available through the dashboard's incident-management functionality but do not automatically trigger this P1 email notification workflow.

The administrator-controlled notification configuration allows the notification mechanism to be managed within the dashboard's operational settings.

Successful acceptance of an email request by Brevo does not guarantee that the message reaches the recipient's inbox. Email delivery remains subject to the external provider, recipient configuration and email infrastructure.

### Workload Intelligence and Job Management

The Workload Intelligence module provides access to Slurm-related workload information and scheduler context.

The backend integrates with Slurm through its scheduler integration and configured cluster access mechanisms. It retrieves workload information and node-related scheduler state where available.

The workload functionality includes information associated with job identifiers, job names, users, partitions, workload states, job duration, time limits, node allocations, CPU allocation, memory requirements and other scheduler information where available from the underlying integration.

The backend supports the retrieval of active queue information and recent scheduler accounting information. The implementation distinguishes between active queue information and accounting records where applicable.

The workload interface includes job start-time information, with the Run date field representing the job start timestamp rather than the submission timestamp. Pending jobs may display Not started, while unavailable start-time information is represented appropriately.

The Job Management functionality also includes operational job-management mechanisms such as job submission and job cancellation where permitted and supported by the backend integration. Job submission functionality accepts a workload script through the backend request interface, while job cancellation includes associated operational request information and audit-related processing.

These operations remain subject to the underlying Slurm environment, backend permissions, validation and operational constraints.

The dashboard does not replace Slurm as the authoritative workload scheduler. Slurm remains responsible for scheduling, job execution, workload allocation and scheduler-level operational management.

### Operations Terminal

The Operations Terminal module provides controlled access to selected operational commands through the dashboard's backend.

The terminal functionality is implemented through the backend terminal integration and its configured command-execution mechanisms. The implementation incorporates terminal preset groups and operational command handling intended to restrict access to selected supported commands.

The terminal functionality is restricted to authorised administrators. The backend applies permission checks and operational command-handling controls rather than relying exclusively on frontend visibility.

The terminal integration also incorporates operational auditing. Terminal-related audit records can capture information associated with the user, node, command, execution outcome, blocked conditions and selected output information where recorded.

The Operations Terminal is intended to support selected administrative and diagnostic operations. It should not be described as unrestricted shell access or as a general-purpose command execution facility without verifying the actual permitted command implementation.

### System Configuration

The System Configuration module provides administrative functionality for managing supported application and operational configuration values.

The backend incorporates configuration-related mechanisms for managing monitoring integration settings, dashboard operational parameters, selected model integration flags, refresh-related settings, SSH-related configuration and other application settings where supported.

The configuration functionality includes integration settings associated with Prometheus and Grafana, monitoring refresh configuration, selected cluster access settings and model integration enablement.

The application also incorporates configurable alert policy settings, allowing supported operational thresholds and related policy values to be managed through application-level configuration mechanisms.

Configuration updates are subject to backend validation and access-control requirements. Sensitive credentials and backend-only configuration values should not be exposed through frontend responses.

The System Configuration module is intended to provide controlled administrative management of the dashboard's supported configuration rather than unrestricted modification of the underlying cluster configuration.

### User Management

The User Management module provides administrative functionality for managing dashboard accounts and access privileges.

The backend incorporates database-backed user management, account status management, role assignment and administrative account operations.

The documented role structure includes:

- `super_admin` – privileged administrative access, including user-management capabilities.
- `admin` – administrative access to supported operational and management functionality.
- `viewer` – restricted access to dashboard viewing functionality.

Role enforcement is implemented through backend permission dependencies and protected API routes. Frontend visibility restrictions supplement backend enforcement but are not the security boundary.

User Management includes account-related administrative functionality, including supported role changes, account activation or deactivation, profile-related functionality and other user-management operations where implemented.

The platform also incorporates authentication-related audit records, supporting the tracking of selected authentication and administrative events.

User Management is intended to provide controlled access to the dashboard and its operational modules.

### Model Evaluation

The Model Evaluation module provides model-related assessment functionality within the dashboard.

The backend incorporates evaluation-related processing through its evaluation service, model-related observations and associated analytics functionality.

The evaluation functionality supports the organisation and analysis of model-related information and evaluation results where available. The application incorporates model comparison processing and evaluation-related data structures intended to support the analysis of predictive-model behaviour.

The module provides a foundation for comparing configured model-related observations and evaluation information. The availability and interpretation of evaluation results depend on the data and evaluation information supplied to the underlying implementation.

The dashboard's model integrations should not be treated as having established cluster-specific predictive accuracy merely because model outputs are available through the interface. Formal evaluation using representative cluster data remains necessary to establish model effectiveness, warning performance and operational reliability.

### Performance Analytics

The Performance Analytics module provides analytical functionality for examining operational, monitoring and model-related information.

The backend incorporates analytics-related processing and data retrieval mechanisms for selected monitoring and operational datasets.

The analytics functionality supports the examination of information associated with infrastructure behaviour, monitoring observations, incident records, model observations and other relevant application data where available.

The platform also incorporates analytics-related AI interaction functionality, enabling selected questions to be submitted using dashboard context and defined analysis ranges where supported.

The analytics functionality is intended to support the interpretation of available monitoring and operational information. It does not automatically establish causal relationships between observed metrics, workload conditions, model warnings or incidents.

### Reports

The Reports module provides reporting functionality for presenting selected dashboard information in a structured format.

The backend incorporates report-related data preparation and export mechanisms through its reporting service.

The reporting functionality includes the generation of report data and supported export formats, including CSV and PDF export mechanisms. The application also incorporates AI-assisted reporting functionality through report-generation and report-persistence services where configured.

Report functionality supports the preparation of structured information associated with selected reporting types, operational data ranges, cluster observations and relevant dashboard information.

Generated reports may include selected operational information and AI-generated report content where configured. AI-generated report text should remain distinguishable from verified underlying operational data.

Reports are intended to support operational review, documentation, research and presentation of selected monitoring information.

### Experiments and Controlled Evaluation Records

The backend incorporates experiment-management functionality intended to support the recording and management of experiment-related information.

Experiment records can include experiment names, categories, affected nodes, fault types, labels, start and end timestamps, workload conditions, notes and other experiment-related information where recorded.

The application includes experiment creation, listing, updating and deletion mechanisms through its backend persistence and application interfaces.

These experiment-management capabilities provide a structured mechanism for recording experiment-related conditions and information. The presence of experiment-management functionality does not, by itself, establish that a complete automated fault-injection testing framework or automated model-evaluation pipeline has been implemented.

Any controlled fault-injection experiments should be conducted within an appropriately managed testing environment and documented according to the experimental conditions and actual observed results.

---

## System Architecture

The dashboard is organised around a frontend presentation layer, backend integration and processing layer, infrastructure monitoring layer, external intelligence integrations and application persistence layer.

### Logical Architecture

```mermaid
flowchart TD
    subgraph HPC["SPU HPC Development Cluster"]
        H["Head Node"]
        C1["Compute Node 001"]
        C2["Compute Node 002"]
        C3["Compute Node 003"]
        S["Slurm Scheduler"]
    end

    subgraph Monitoring["Infrastructure Monitoring"]
        NE["Node Exporter"]
        P["Prometheus"]
    end

    subgraph Backend["FastAPI Backend"]
        TC["Cluster Telemetry Connector"]
        FP["Rolling Feature Pipeline"]
        SL["Slurm Integration"]
        DG["Node Logs and Diagnostics"]
        IE["Incident and Alert Processing"]
        API["REST API and Authenticated WebSockets"]
        TM["Terminal and Operations Integration"]
        RE["Reporting and Evaluation Services"]
    end

    subgraph Intelligence["External Intelligence Integrations"]
        V7["V7 Anomaly Detection"]
        L8["LSTM V8 Forecasting"]
        LLM["Gemini / OpenAI / Groq"]
        MAIL["Brevo Transactional Email"]
    end

    DB[("SQLite Application Database")]
    UI["React Frontend"]

    H --> NE
    C1 --> NE
    C2 --> NE
    C3 --> NE

    NE --> P
    P --> TC
    TC --> FP
    FP --> IE

    S --> SL
    SL --> Backend

    HPC --> DG
    HPC --> TM

    FP --> V7
    FP --> L8

    IE --> DB
    RE --> DB
    TM --> DB

    API --> DB
    API --> UI

    IE --> MAIL
    UI --> LLM
    LLM --> Backend
```

The diagram represents the logical relationships between the infrastructure, monitoring services, backend processing, external integrations, application persistence and frontend presentation. It is not intended to imply that every component communicates directly with every other component or that every integration is continuously reachable.

### Infrastructure Layer

The infrastructure layer consists of the Linux-based HPC development cluster, including the head node and three compute nodes.

The infrastructure operates with Slurm for workload scheduling and management. Node Exporter exposes supported host-level monitoring information from the Linux systems.

The cluster remains the underlying execution and monitoring environment for the dashboard's infrastructure-related functionality.

### Monitoring Layer

Prometheus provides the time-series monitoring and query infrastructure.

Node Exporter exposes host-level metrics from the monitored nodes, while Prometheus periodically collects and stores available monitoring observations.

The dashboard backend retrieves monitoring information through Prometheus queries and processes the observations for presentation and operational analysis.

### Backend Integration Layer

The FastAPI backend serves as the principal integration layer between the infrastructure, monitoring services, scheduler-related functionality, diagnostic services, predictive-model integrations, application persistence and frontend.

The backend incorporates the following principal integration and processing components:

- Cluster telemetry connector.
- Prometheus query and monitoring integration.
- Rolling feature pipeline.
- Slurm scheduler integration.
- SSH and cluster-access integration.
- Node logs and diagnostics.
- Incident and alert-processing functionality.
- V7 model service integration.
- LSTM V8 model service integration.
- AI provider integration.
- Reporting and evaluation services.
- Terminal and operational integration.
- Authentication and access-control mechanisms.
- Application persistence and administrative configuration.

### Frontend Presentation Layer

The React frontend provides the user-facing interface for monitoring, investigation, operational management, analytics and administration.

The frontend communicates with the backend through REST endpoints and authenticated WebSocket connections where implemented.

The interface is organised into grouped navigation modules covering overview, infrastructure, intelligence, operations, analytics and administration.

The frontend also incorporates shared UI components, responsive navigation, theme-related functionality and other presentation components where implemented.

### Application Persistence Layer

SQLite provides application-level persistence for selected dashboard information.

The database supports application records associated with authentication, users, sessions, invitations, audit information, incidents, telemetry-history records, model observations, model registry information, experiments, AI conversations, reports, application settings and other operational records where implemented.

Prometheus remains the monitoring time-series infrastructure. SQLite does not replace Prometheus as the primary monitoring data collection and query system.

---

## End-to-End Data Pipeline

### Infrastructure Telemetry Collection

Node Exporter exposes supported host-level metrics from the Linux nodes.

Prometheus periodically scrapes the exporters and stores monitoring observations as time-series data.

The dashboard backend retrieves monitoring information through the Prometheus query interface. The backend processes and organises the observations before delivering the relevant information to the dashboard frontend.

### Telemetry Processing and Feature Engineering

The dashboard incorporates a rolling feature pipeline implemented within the backend.

The pipeline maintains node-level observation buffers and derives temporal and comparative features from available monitoring information.

The feature pipeline supports the calculation of rolling statistics, including mean values, standard deviations, trend slopes and deviations from historical observations where applicable.

The pipeline also incorporates cluster-contextual information, including core-normalised load and peer-comparison-related features intended to support analysis of node behaviour relative to other compute nodes.

The implementation incorporates MPI-related peer-comparison logic intended to support the identification of selected node asymmetry conditions.

The feature pipeline provides processed information to the backend's operational and model-related processing mechanisms.

Feature processing is distinct from automated model retraining. The presence of a rolling feature pipeline does not establish that a complete automated training, validation or deployment lifecycle is currently implemented.

### Scheduler and Diagnostic Integration

The backend integrates with Slurm to obtain workload and scheduler information where available.

Scheduler-related information provides context for infrastructure monitoring and operational investigation. The backend also incorporates SSH-related access mechanisms for selected node diagnostics, log retrieval and operational functionality.

This integration allows the dashboard to present selected infrastructure information alongside scheduler-related and diagnostic information.

### Predictive-Model Integration

The dashboard integrates the V7 anomaly-detection service and LSTM V8 forecasting service.

The backend manages the configured integrations independently, retrieves their available outputs, maintains model-related status information and incorporates selected model information into dashboard presentation and incident processing.

Model outputs are maintained as model-originated observations rather than treated as verified operational facts.

### Incident Processing

The backend evaluates configured infrastructure and model-related operational conditions.

The alert-processing functionality incorporates policy-related thresholds, persistence-related requirements and incident lifecycle processing.

Eligible conditions may contribute to incident creation, status management, operational logging and configured notification processing.

Incident processing preserves the distinction between telemetry-based observations, infrastructure availability conditions and model-originated warnings.

### Frontend Delivery

The backend provides monitoring, operational and application information through REST endpoints and authenticated WebSocket functionality.

The React frontend consumes the relevant data and presents it through the dashboard modules.

The frontend provides the operational interface for viewing infrastructure observations, model information, incidents, workloads, diagnostics, analytics and administrative functionality.

---

## Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Frontend | React | User interface and dashboard presentation |
| Frontend build tooling | Vite | Development server and frontend build tooling |
| Styling | Tailwind CSS | Utility-based styling and responsive UI presentation |
| Charts | Recharts | Telemetry and analytical chart presentation |
| Backend | FastAPI | Backend application API and integration layer |
| API validation | Pydantic | Request and data validation |
| ASGI server | Uvicorn | Backend application execution |
| Monitoring | Prometheus | Infrastructure metrics collection and time-series query |
| Host monitoring | Node Exporter | Linux host-level metric exposure |
| Scheduler | Slurm | HPC job scheduling and workload management |
| Cluster access | SSH | Selected remote diagnostics and operational access |
| Application database | SQLite | Application persistence and operational records |
| AI integrations | Gemini, OpenAI and configured Groq integration | AI-assisted interaction and analysis |
| Transactional email | Brevo | Application email delivery |
| Data processing | Python | Backend processing and integration logic |
| Reporting | CSV and PDF export functionality | Structured report export |
| Real-time delivery | WebSockets | Persistent dashboard update communication |
| Model integrations | V7 and LSTM V8 services | Anomaly detection and temporal forecasting |

The technologies listed represent the platform's documented and inspected architectural components. The availability of individual integrations and their operational state depend on the deployed configuration.

---

## Repository Layout

The following is a logical repository layout describing the principal application components. It should not be treated as a complete or exhaustive directory listing.

```text
HPC-Cluster-Monitoring-Dashboard/
│
├── dashboard/
│   ├── frontend/
│   │   ├── src/
│   │   │   ├── pages/
│   │   │   ├── components/
│   │   │   ├── contexts/
│   │   │   └── ...
│   │   ├── public/
│   │   └── ...
│   │
│   └── backend/
│       ├── app/
│       │   ├── main.py
│       │   ├── config.py
│       │   ├── database.py
│       │   ├── prometheus_service.py
│       │   ├── cluster_connector.py
│       │   ├── feature_pipeline.py
│       │   ├── alert_engine.py
│       │   ├── incident_service.py
│       │   ├── v7_service.py
│       │   ├── v7_client.py
│       │   ├── lstm_v8_service.py
│       │   ├── lstm_v8_client.py
│       │   ├── slurm_service.py
│       │   ├── ssh_bridge.py
│       │   ├── logs_diagnostics.py
│       │   ├── terminal_service.py
│       │   ├── auth_routes.py
│       │   ├── auth_dependencies.py
│       │   ├── auth_service.py
│       │   ├── email_service.py
│       │   ├── llm_service.py
│       │   ├── gemini_service.py
│       │   ├── gemini_intelligence_router.py
│       │   ├── model_registry_router.py
│       │   ├── evaluation_service.py
│       │   ├── reports_service.py
│       │   └── ...
│       │
│       ├── models/
│       └── ...
│
├── README.md
└── ...
```

The repository contains additional supporting modules, frontend components, application configuration, database-related functionality and integration code that are not individually represented in this logical layout.

---

## Backend Components

### `main.py`

The FastAPI application entry point.

It incorporates application initialisation, API route registration, application-level processing, integration orchestration, request handling, WebSocket functionality and other application-related mechanisms.

The application integrates several supporting services, including monitoring, scheduler functionality, model integrations, incident processing, authentication, diagnostics, reporting, AI functionality and application persistence.

### `config.py`

Provides backend configuration values and integration-related settings.

The configuration includes application metadata, authentication configuration, monitoring endpoints, cluster node metadata, model-service configuration, SSH configuration, alert policy settings and other application-level configuration values.

Sensitive configuration values are intended to remain backend-side.

### `database.py`

Provides SQLite application persistence and database-related functionality.

The database module incorporates application table initialisation, database-related operations, application settings, authentication records, incident-related records, model observations, telemetry history, reports, experiments, AI conversations, operational audit information and other application data where implemented.

The database module also incorporates database-related management mechanisms, including backup and selected runtime-record management functionality.

### `prometheus_service.py`

Provides monitoring-related integration functionality for querying Prometheus and retrieving monitoring observations.

The service supports monitoring query functionality, health-related checks and historical time-series retrieval where implemented.

### `cluster_connector.py`

Provides cluster telemetry integration and cluster-level data coordination.

The connector incorporates cluster monitoring functionality, selected scheduler-related integration, cluster state processing and support for configured operating modes.

The connector also incorporates explicit simulation and dataset-replay-related functionality where configured. These modes should remain distinguishable from live infrastructure monitoring.

### `feature_pipeline.py`

Implements the rolling feature pipeline for node-level telemetry observations.

The pipeline maintains causal per-node observation buffers and derives temporal statistics, trend-related features, normalised load and peer-comparison-related information where applicable.

The feature pipeline supports the preparation of monitoring information for operational and model-related processing.

### `alert_engine.py`

Implements operational alert-processing logic.

The alert engine evaluates configured monitoring and model-related conditions, incorporates persistence-related requirements and supports incident state processing.

The engine maintains information associated with evaluated conditions and incorporates incident-related persistence and operational logging functionality.

### `incident_service.py`

Provides incident-related API and service functionality.

The incident service supports incident-management operations and incident-related processing through the application backend.

### `v7_service.py` and `v7_client.py`

Provide the backend integration for the V7 anomaly-detection service.

The integration incorporates model-service communication, status-related processing, observation handling and normalisation of model-related information where supported.

### `lstm_v8_service.py` and `lstm_v8_client.py`

Provide the backend integration for the LSTM V8 forecasting service.

The integration incorporates model-service communication, cached state, model-related status processing, observation history and warning-related information where supported.

### `slurm_service.py`

Provides scheduler-related integration functionality.

The service incorporates Slurm workload-related operations and scheduler information retrieval, including selected job-management operations and scheduler-related data processing.

### `ssh_bridge.py`

Provides backend SSH-related integration functionality.

The module supports selected remote cluster operations and access-related processing. SSH configuration and access credentials remain backend-side.

### `logs_diagnostics.py`

Provides node and cluster diagnostic-related functionality.

The module incorporates log retrieval, log formatting, selected log processing and diagnostic bundle generation functionality.

### `terminal_service.py`

Provides the backend integration for selected operational terminal functionality.

The module incorporates operational command handling, terminal preset functionality and related access-processing mechanisms.

### `auth_routes.py`

Provides authentication-related API functionality.

The module incorporates account-related requests, authentication workflows, invitations, registration-related functionality, verification-related requests, profile-related operations and other authentication routes where implemented.

### `auth_dependencies.py`

Provides backend authentication and role-based access dependencies.

The module supports session-based user validation and role-related API access restrictions.

### `auth_service.py`

Provides authentication-related service functionality.

The module incorporates authentication processing, OTP-related functionality, session management, invitation processing and authentication audit-related operations where implemented.

### `email_service.py`

Provides transactional email integration through Brevo.

The module supports backend transactional email communication and delivery-related processing.

### `llm_service.py`

Provides backend integration and provider-dispatch functionality for supported AI providers.

The module incorporates provider configuration, request processing and provider-specific generation functionality.

### `gemini_service.py`

Provides Gemini-related AI functionality, including AI interaction and report-generation mechanisms where implemented.

### `gemini_intelligence_router.py`

Provides AI-related interaction and analytics functionality through the backend API.

### `model_registry_router.py`

Provides model registry-related API functionality.

The module supports the management and retrieval of model-related registry information and observation-related functionality where implemented.

### `evaluation_service.py`

Provides evaluation-related processing and model-comparison functionality.

The module supports evaluation-related analytical processing and model comparison functionality where implemented.

### `reports_service.py`

Provides reporting-related data preparation and export functionality.

The service incorporates report data preparation and supported export mechanisms, including CSV and PDF functionality.

---

## Application Persistence

SQLite provides application-level persistence for the dashboard.

The application database supports selected records associated with the following areas:

| Database area | Purpose |
|---|---|
| Authentication users | Registered dashboard accounts and role-related information |
| Authentication OTP records | One-time authentication and verification-related records |
| Authentication sessions | Session-related persistence |
| Authentication invitations | Invitation and registration-related information |
| Authentication audit records | Authentication and selected administrative event records |
| Application settings | Persisted application-level configuration |
| Incident episodes | Incident state and operational information |
| System logs | Application-level operational log records |
| Telemetry history | Selected stored monitoring and operational observations |
| Model observations | Stored model-related observation records |
| Model registry | Model metadata and registry information |
| Experiments | Experiment-related records |
| AI conversations | Conversation-related persistence |
| AI conversation metadata | Conversation ownership, provider and metadata information |
| AI reports | Persisted AI report-related records |
| Slurm submission records | Selected workload submission-related records |
| Slurm audit records | Selected scheduler-related operational audit information |
| Terminal audit records | Terminal-related operational audit information |
| Incident email delivery records | Notification delivery-related persistence where implemented |

The exact schema and operational behaviour depend on the deployed database version and implemented database migrations.

Prometheus remains the principal time-series monitoring infrastructure. SQLite is used for application-level persistence rather than replacing Prometheus.

---

## Authentication, Access Control and Security

The dashboard incorporates authentication-related functionality, database-backed user management, session-related processing and role-based access control.

The documented release authentication workflow describes passwordless OTP authentication. However, portions of the currently inspected source code retain password-related request fields and registration-related logic. The deployed authentication workflow and repository source therefore require further verification and alignment before the authentication implementation can be considered fully consistent across the release and repository.

The documented role structure includes `super_admin`, `admin` and `viewer`.

Role-based restrictions are implemented through backend permission dependencies and protected API functionality. The backend enforces access restrictions rather than relying exclusively on frontend visibility.

The platform incorporates invitation-related functionality, account registration-related processing, email verification-related mechanisms, session management, account status management and authentication audit-related processing where implemented.

The authentication and access-control mechanisms are intended to establish controlled access to the dashboard and its operational functionality.

The following security-related principles apply to the platform:

- Backend enforcement of role-based permissions.
- Backend-managed authentication and session-related functionality.
- Restricted administrative operations.
- Backend-only storage and handling of sensitive integration credentials.
- Controlled operational terminal functionality.
- Selected operational audit functionality.
- User-specific AI conversation access boundaries.
- Restricted access to administrative modules.
- Validation of supported operational requests.

Security functionality should be evaluated against the deployed release and actual backend implementation rather than relying exclusively on interface visibility or documentation.

---

## Operational Modes and Data Provenance

The cluster connector incorporates support for different data and operating modes, including live Prometheus-related monitoring, configured simulation functionality and dataset-replay-related functionality where implemented.

These operating modes must remain distinguishable in the dashboard and operational records.

Live monitoring observations should be interpreted as observations obtained from the configured live infrastructure monitoring integration.

Simulation-related information should be interpreted as simulated operational information rather than verified live cluster telemetry.

Dataset-replay-related information should be interpreted according to the dataset and replay configuration rather than automatically treated as current live infrastructure observations.

The platform should preserve the distinction between monitoring observations, model-originated outputs, simulation information, dataset-replay information and AI-generated advisory text.

The data provenance and freshness of operational information are important for the credibility of the dashboard and for responsible administrative decision-making.

---

## Deployment and Operational Considerations

The dashboard is deployed as a web-based application with a backend integration layer and a frontend presentation layer.

The deployment depends on the configured infrastructure monitoring service, backend application configuration, cluster access mechanisms, application persistence and any external integrations enabled for the deployed environment.

The backend requires appropriate configuration for monitoring connectivity, cluster access, authentication, application persistence and external service integrations where applicable.

The frontend and backend deployment configuration must remain consistent with the deployed application environment.

The application requires operational monitoring and maintenance of its own dependencies, including the backend service, frontend delivery, SQLite persistence, monitoring integrations, model-service integrations and external provider dependencies where enabled.

The current application persistence design uses SQLite. SQLite provides application-level persistence for the current deployment context but may require further evaluation as the platform expands to higher concurrency, multiple application instances or more demanding operational requirements.

The current deployment should not be described as containerised or as having a production Docker deployment unless that deployment has been verified independently.

---

## Current Limitations

The platform currently operates within the limitations of its available infrastructure, integrations and implementation stage.

The cluster does not currently expose usable `hwmon` sensor information for direct monitoring of CPU temperature, fan speed, power consumption or energy usage. These measurements cannot be presented as verified hardware monitoring information from the current cluster.

The deployed authentication workflow and repository source require further alignment and verification. Although the release documentation describes passwordless OTP authentication, portions of the source code retain password-related fields and registration-related functionality.

The predictive-model integrations provide model-related observations and warning information, but the availability of model outputs does not establish their predictive accuracy or operational reliability on the SPU cluster. Formal cluster-specific evaluation, benchmark results and warning-performance analysis remain necessary.

The AI Assistant integrates supported external providers and contextual information, but generated responses remain advisory. Further development is required to establish more comprehensive and reproducible cross-source operational investigation, evidence correlation and advanced root-cause analysis.

The application currently uses SQLite for application-level persistence. Its suitability for expanded concurrency, multiple instances and higher-demand operational deployments requires further evaluation.

The platform depends on configured monitoring, cluster access, model-service and external AI integrations. Their operational availability and performance remain dependent on the underlying services and infrastructure.

---

## Future Development and Recommendations

Future development should prioritise the establishment of a reproducible end-to-end machine-learning lifecycle using telemetry collected directly from the SPU HPC cluster.

This should include structured historical telemetry collection, data preparation, feature validation, automated or controlled model retraining, formal evaluation, model versioning, deployment controls and reproducible performance assessment.

Further model evaluation should establish appropriate performance metrics for the integrated models, including anomaly-detection performance, warning lead times, false-positive behaviour, prediction latency and other relevant evaluation measures.

The AI Assistant could be further developed to support more comprehensive evidence-grounded investigation across monitoring information, scheduler context, diagnostic information, incident records and model observations. This should preserve the distinction between verified observations, model outputs and AI-generated advisory content.

Infrastructure scaling should be evaluated as cluster usage and dashboard requirements expand. This may include migrating application-level persistence from SQLite to PostgreSQL where concurrency and operational requirements justify the transition, alongside formal backup, restoration, database maintenance and deployment-hardening procedures.

Further research should also consider controlled fault-injection experiments on the development cluster. These experiments could be used to evaluate incident detection, model warning behaviour, notification sensitivity, warning lead times and the operational effectiveness of the dashboard under representative and documented conditions.

The platform could also be extended through additional monitoring integrations, infrastructure-specific diagnostics, controlled operational automation, improved model lifecycle management and further resilience-related development where appropriate.

These enhancements should be developed and evaluated incrementally, with implementation evidence and measured results used to establish their effectiveness.

---

## Conclusion

The Sol Plaatje University HPC Predictive Monitoring Dashboard provides an integrated infrastructure monitoring and operational support platform for the university's four-node HPC development cluster.

Through its integration of Prometheus and Node Exporter monitoring, Slurm workload information, node diagnostics, predictive-model services, incident management, AI-assisted functionality, analytics, reporting and administrative functionality, the platform consolidates several operational components within a unified web-based environment.

The dashboard addresses the challenges associated with fragmented monitoring and the limited operational context provided by individual infrastructure observations. Its implementation provides administrators with a consolidated environment for monitoring infrastructure conditions, investigating operational events, reviewing workload information and interpreting model-related observations.

The platform also establishes a foundation for further research and development in intelligent HPC infrastructure management. Future development can focus on reproducible machine-learning lifecycle management, formal model evaluation, advanced evidence-grounded investigation, improved infrastructure resilience, controlled operational automation and further monitoring capabilities.

Overall, the project demonstrates the development of an integrated HPC monitoring and operational support platform while establishing a pathway towards more intelligent, predictive and data-driven cluster management. The dashboard is intended to complement existing HPC technologies and human administrators by providing a consolidated environment for monitoring, investigation and informed operational decision-making.

---

*Documentation revision: 19 November 2026.*

*This document reflects the documented current architecture and inspected repository components. Detailed route-by-route, frontend component-by-component and deployment verification remains subject to the complete source inspection and deployed-release validation.*
