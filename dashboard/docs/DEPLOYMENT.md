# Deployment Guide

This guide documents the deployment of the **Sol Plaatje University HPC Predictive Monitoring Dashboard** on the Dev Cloud HPC cluster's headnode.

Unlike a conventional cloud-hosted application, the dashboard was deployed directly within the HPC environment. This allowed the application to communicate with the cluster's Prometheus monitoring service, Slurm scheduler, compute nodes and supporting infrastructure.

The deployment uses **FastAPI, Uvicorn, Nginx, DuckDNS, systemd and sslh** to provide application hosting, HTTPS access, service management and integration with the cluster's existing SSH access.

## 1. Deployment Architecture

The dashboard is hosted on the HPC headnode rather than an external static website hosting platform.

### Hosting environment

- **Deployment host:** HPC cluster headnode.
- **Operating system:** Ubuntu 22.04.5 LTS.
- **Deployment user:** `ubuntu`.
- **Project directory:** `/home/ubuntu/HPC-Cluster-Monitoring-Dashboard/dashboard`.
- **Application backend:** FastAPI with Uvicorn.
- **Frontend:** React 18 and Vite production build.
- **Application database:** SQLite.
- **Process management:** systemd.
- **Web server and reverse proxy:** Nginx.
- **Domain and DNS:** DuckDNS.
- **Connection multiplexing:** sslh.
- **Email delivery integration:** Brevo.

### Application architecture

The deployed application follows this request flow:

```text
                  Dashboard Users
                         |
                         |
             https://spu-a-hpc-dashboard.duckdns.org
                         |
                         |
                  Public HTTPS :443
                         |
                         |
                       sslh
               (Connection Multiplexing)
                         |
                         |
                  Nginx HTTPS :8443
                  (Reverse Proxy)
                         |
                         |
                 FastAPI / Uvicorn
                    127.0.0.1:8000
                         |
              +----------+----------+
              |                     |
              |                     |
        React Frontend         Backend API
        frontend/dist          FastAPI Routes
              |                     |
              +----------+----------+
                         |
             +-----------+-----------+
             |           |           |
         Prometheus    Slurm/SSH   SQLite
             |
        HPC Cluster
             |
       +-----+------+------+
       |            |      |
    Headnode    Compute  Compute
                001      002
                           |
                       Compute
                         003
```

The frontend is built into `dashboard/frontend/dist`. FastAPI serves the compiled frontend and handles the API requests from the same application origin. Nginx provides the HTTPS reverse-proxy layer and forwards application traffic to FastAPI.

The dashboard is therefore hosted within the cluster environment, allowing it to access the infrastructure services required for monitoring and predictive analysis.

## 2. Hosting and Supporting Services

The deployment uses the following services:

| Service | Purpose |
|---|---|
| Ubuntu headnode | Hosts the dashboard application and its backend services |
| FastAPI | Provides the backend API and serves the built frontend |
| Uvicorn | Runs the FastAPI application |
| systemd | Manages the backend service and automatically restarts it when required |
| Nginx | Handles HTTPS requests and reverse-proxies traffic to FastAPI |
| DuckDNS | Provides the dashboard's domain name |
| sslh | Multiplexes incoming SSH and HTTPS connections on the public connection endpoint |
| SQLite | Stores application data, accounts and other persistent application information |
| Brevo | Provides email delivery for configured application notifications |

### Domain and external access

The dashboard uses the following DuckDNS hostname:

`https://spu-a-hpc-dashboard.duckdns.org`

DuckDNS provides the domain name used to access the dashboard without requiring users to remember the headnode's IP address.

The deployment also uses sslh to support SSH and HTTPS traffic through the shared public connection endpoint. This allows the dashboard's HTTPS traffic to be routed to Nginx while preserving SSH access to the headnode.

Nginx listens on the local HTTPS endpoint at `127.0.0.1:8443` and forwards application requests to the FastAPI backend at `127.0.0.1:8000`.

The Nginx configuration also supports the dashboard's live WebSocket endpoint at `/ws/live`.

## 3. Deployment Layout

The deployed project is located at:

```bash
/home/ubuntu/HPC-Cluster-Monitoring-Dashboard/dashboard
```

The application contains the following important directories:

```text
dashboard/
|
+-- backend/
|   +-- app/
|   +-- .venv/
|   +-- .env
|   +-- hpc_aiops.db
|
+-- frontend/
|   +-- src/
|   +-- dist/
|
+-- docs/
```

The backend runs inside its own Python virtual environment, keeping application dependencies separate from the system Python installation.

The production frontend is compiled into `frontend/dist`. FastAPI serves these built assets and provides the frontend's SPA fallback.

The SQLite database is stored in the backend directory:

```text
backend/hpc_aiops.db
```

Application environment variables and integration credentials are configured through:

```text
backend/.env
```

This file is not committed to the public GitHub repository.

## 4. Backend Service Configuration

The FastAPI backend is managed by systemd through the following service:

```text
spu-hpc-aiops.service
```

The service runs under the `ubuntu` account and uses the backend directory as its working directory.

The Uvicorn application is configured to listen locally:

```bash
.venv/bin/python -m uvicorn app.main:app \
    --host 127.0.0.1 \
    --port 8000 \
    --workers 1
```

Binding to `127.0.0.1` means the backend is not directly exposed through its application port. Nginx communicates with it locally and handles incoming dashboard traffic.

The systemd service is enabled to start automatically and is configured to restart if the application process fails.

Useful service-management commands:

```bash
sudo systemctl status spu-hpc-aiops.service --no-pager
```

View recent application logs:

```bash
sudo journalctl -u spu-hpc-aiops.service -n 100 --no-pager
```

Follow application logs:

```bash
sudo journalctl -u spu-hpc-aiops.service -f
```

Restart the backend:

```bash
sudo systemctl restart spu-hpc-aiops.service
```

## 5. Nginx Reverse Proxy Configuration

Nginx is used as the web server and reverse proxy in front of the FastAPI application.

The dashboard's Nginx configuration is located at:

```text
/etc/nginx/sites-available/hpc-dashboard
```

The enabled site is available through:

```text
/etc/nginx/sites-enabled/hpc-dashboard
```

The Nginx configuration provides:

- HTTPS handling for dashboard requests.
- Reverse proxying to the FastAPI application.
- Forwarding of normal HTTP requests.
- WebSocket support for `/ws/live`.
- Communication between the public dashboard endpoint and the locally running backend.

The deployed Nginx HTTPS listener uses:

```nginx
listen 127.0.0.1:8443 ssl;
server_name spu-a-hpc-dashboard.duckdns.org;
```

The application requests are forwarded to:

```text
http://127.0.0.1:8000
```

The Nginx configuration also references the TLS certificate and private key used for HTTPS.

Before applying changes, validate the configuration:

```bash
sudo nginx -t
```

Reload Nginx after successful validation:

```bash
sudo systemctl reload nginx
```

Check the Nginx service:

```bash
sudo systemctl status nginx --no-pager
```

## 6. DuckDNS and sslh Configuration

### DuckDNS

DuckDNS provides the hostname:

```text
spu-a-hpc-dashboard.duckdns.org
```

This hostname is used by the dashboard's HTTPS endpoint and its application configuration.

The backend environment configuration should use the dashboard's HTTPS address as its frontend base URL:

```dotenv
FRONTEND_BASE_URL=https://spu-a-hpc-dashboard.duckdns.org
```

### sslh

The deployment uses sslh to multiplex incoming connections, allowing SSH and HTTPS traffic to share the public connection endpoint.

The service identifies the incoming connection type and directs it to the appropriate local service.

For the dashboard, HTTPS traffic is forwarded to the Nginx HTTPS listener. SSH traffic continues to the SSH service.

This arrangement is particularly useful in the cluster environment, where SSH access is also required for administration and remote management.

## 7. Environment Variables and Integrations

The backend loads its configuration from:

```text
backend/.env
```

The environment file contains application configuration and the credentials required by enabled integrations.

Important configuration examples include:

```dotenv
AUTH_SECRET_KEY=<long-random-secret>
AUTH_COOKIE_SECURE=true
FRONTEND_BASE_URL=https://spu-a-hpc-dashboard.duckdns.org
PROMETHEUS_URL=http://<reachable-prometheus-host>:9090
```

The Prometheus URL must point to the Prometheus service reachable from the headnode. It should not be assumed to be `localhost` unless Prometheus is actually running on the same host.

Other optional integration settings include:

- SSH connection details for cluster access.
- Slurm integration configuration.
- Machine-learning model service settings.
- Gemini API configuration, where enabled.
- Brevo email-delivery configuration.

The Brevo integration is used for configured email communication and notifications. It is not responsible for hosting the dashboard itself.

Protect the environment file:

```bash
chmod 600 backend/.env
```

Never commit application secrets, private SSH keys, email credentials or authentication secrets to GitHub.

## 8. Initial Administrator and Authentication

The application supports authenticated access and role-based authorization.

The initial administrator account is created using the backend bootstrap utility:

```bash
cd backend
./.venv/bin/python bootstrap_admin.py
```

The administrator can then access the dashboard's user-management functionality according to the configured permissions.

Authentication and account-management functionality includes:

- User authentication.
- Email verification.
- Session management.
- Role-based access control.
- Administrator-managed user access.
- Audit-related account and administrative records.

Administrator credentials must be created and managed securely. Passwords and verification credentials should not be placed in source code or GitHub.

## 9. Production Deployment Verification

After deployment, the following checks should be performed.

### Backend verification

```bash
sudo systemctl status spu-hpc-aiops.service --no-pager
```

Check the API health endpoint locally:

```bash
curl http://127.0.0.1:8000/api/health
```

### Nginx verification

```bash
sudo nginx -t
sudo systemctl status nginx --no-pager
```

### HTTPS verification

Verify that the dashboard can be accessed through:

```text
https://spu-a-hpc-dashboard.duckdns.org
```

Check that HTTPS requests are successfully forwarded through sslh and Nginx to the FastAPI application.

### Application verification

The following functionality should be checked after deployment:

1. Dashboard frontend loads correctly.
2. User authentication and session management work.
3. Role-based access restrictions are enforced.
4. Live cluster telemetry is retrieved from Prometheus.
5. Cluster nodes and their monitoring information are displayed correctly.
6. Slurm and SSH integrations work where configured.
7. Machine-learning prediction services are reachable.
8. Live dashboard updates and WebSocket connections function correctly.
9. Email delivery works for the configured Brevo integration.
10. Application logs and incident information are accessible to authorized users.

The API health endpoint only verifies that the backend process responds. It does not independently prove that every external integration or cluster service is operational.

## 10. Monitoring, Maintenance and Data Protection

The dashboard is hosted on infrastructure shared with the HPC cluster. Its operation therefore depends on the availability of the headnode and the supporting services.

Important maintenance considerations include:

- Monitor the systemd backend service.
- Monitor Nginx and sslh availability.
- Review application logs for errors.
- Ensure sufficient headnode disk space.
- Maintain access controls for the application directory.
- Protect the SQLite database and environment configuration.
- Back up the application database and required model/configuration artefacts.
- Test database restoration procedures.
- Review dependencies and security updates.
- Verify Prometheus and cluster connectivity after infrastructure changes.

The application currently uses SQLite for persistent application data. Any future move to multiple application instances or substantially higher concurrent write activity should include a review of the database and background polling architecture.

## 11. Updating the Deployment

Updates should be performed using a reviewed version of the project repository.

A typical update process involves:

1. Back up the application database.
2. Obtain the reviewed project changes.
3. Update the application dependencies where necessary.
4. Rebuild the React frontend.
5. Apply any required backend configuration or database changes.
6. Restart the systemd backend service.
7. Validate Nginx and sslh availability.
8. Test dashboard authentication and live cluster integrations.

After an update, check the backend logs:

```bash
sudo journalctl -u spu-hpc-aiops.service -n 100 --no-pager
```

Verify that the dashboard is still accessible through its HTTPS hostname and that the live monitoring integrations are working.

Keep a known-good deployment version and a matching database backup to support recovery if an update introduces problems.

## 12. Deployment Limitations and Considerations

The deployed architecture provides a working cluster-hosted dashboard, but it should not automatically be considered a fully hardened, institution-wide production service.

The deployment depends on:

- The availability of the HPC headnode.
- The availability of the cluster monitoring services.
- Network access to the required infrastructure endpoints.
- Correct DNS and HTTPS configuration.
- The continued operation of systemd, Nginx and sslh.
- Proper management of authentication secrets and application data.

The dashboard also depends on the hardware telemetry actually exposed by the cluster. For example, where Linux hardware-monitoring interfaces are unavailable, CPU temperature, fan speed, power consumption and energy measurements cannot be collected directly.

Simulation and dataset-replay functionality must remain distinguishable from live cluster monitoring. Simulated or replayed results should not be presented as evidence of live infrastructure conditions.

Future deployment improvements may include formal institutional DNS, institution-managed TLS certificates, centralized backup procedures, security reviews and a documented operational support arrangement.

---

**Deployment summary**

The Predictive HPC Cluster Monitoring Dashboard was deployed directly on the Sol Plaatje University HPC cluster headnode using Ubuntu Linux. The React frontend was built for production and served by FastAPI, while Uvicorn ran the backend as a systemd-managed service. Nginx provided the reverse-proxy and HTTPS layer, DuckDNS supplied the dashboard hostname, and sslh supported shared SSH and HTTPS connectivity. SQLite provided application data persistence, while Brevo supported configured email delivery.

This deployment allowed the dashboard to operate within the HPC environment and communicate with the cluster's monitoring and management services rather than relying on an external static website hosting platform.
