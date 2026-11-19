# HPC V6 Isolation Forest API

A standalone FastAPI inference service for the corrected V6 Isolation Forest. It is designed to be called by the dashboard/backend maintained by another team member.

## What this service does

1. Receives one-minute aggregated observations for an individual compute node.
2. Maintains an independent in-memory rolling history per node.
3. Waits for 61 consecutive one-minute observations (the current observation plus the observation exactly 60 minutes earlier).
4. Recreates the V6 preprocessing steps and 17-feature order.
5. Calculates `anomaly_score = -model.score_samples(X)`.
6. Classifies an anomaly when `anomaly_score >= 0.6454224918723985` (or the threshold loaded from the supplied threshold artifact).

The service does **not** scrape Prometheus itself. The dashboard/collector should query Prometheus, aggregate metrics into one-minute rows, and send those rows here. This keeps Prometheus credentials and cluster access outside the inference service.

## 1. Add the trained artifacts

Copy only the corrected V6 files into `models/`:

- `isolation_forest_if_v6.joblib`
- `threshold_if_v6.joblib`

Do not use the older `isolation_forest.joblib` or `threshold.joblib` files if those are the LOF artifacts. The service checks the model's feature count and, when available, `feature_names_in_` order at startup.

For the Windows project folder described during setup, the copy commands are:

```powershell
New-Item -ItemType Directory -Force .\models | Out-Null
Copy-Item "C:\Users\Admin\Documents\chpc\capstone project\data\new note\api_service\isolation_forest_if_v6.joblib" .\models\
Copy-Item "C:\Users\Admin\Documents\chpc\capstone project\data\new note\api_service\threshold_if_v6.joblib" .\models\
```

Run these commands from the root of this API project. Adjust the source folder only if the artifacts have moved.

## 2. Run with Docker

Create a local `.env` file from `.env.example` and replace the example API key with a long random secret. Do not commit `.env` to source control.

```powershell
Copy-Item .env.example .env
# Edit .env and set API_KEY to a private random value.
docker compose up --build -d
```

Check the service:

```powershell
Invoke-RestMethod http://localhost:8100/health | Format-List
Invoke-RestMethod http://localhost:8100/ready | Format-List
Invoke-RestMethod http://localhost:8100/model/info | ConvertTo-Json -Depth 6
```

`/health` reports `degraded` if artifacts are absent. `/ready` returns HTTP 503 until the model has loaded successfully.

## 3. Run locally without Docker

Use Python 3.11, then:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:API_KEY = "replace-with-a-long-random-secret"
$env:MODEL_DIR = (Resolve-Path .\models).Path
uvicorn app.main:app --host 127.0.0.1 --port 8100
```

Interactive API documentation is at `http://localhost:8100/docs`.

## 4. Request format

`POST /observations` accepts one complete per-node, per-minute aggregate. All 17 raw training inputs are required. Timestamps must be timezone-aware and aligned to an exact minute. Use UTC (`Z`) consistently.

```json
{
  "node_id": "compute-01",
  "timestamp_utc": "2026-11-05T10:00:00Z",
  "metrics": {
    "cpu_utilisation_pct_mean": 65.2,
    "iowait_pct_mean": 2.4,
    "memory_used_pct_mean": 74.5,
    "memory_free_pct_mean": 25.5,
    "network_rx_mib_s_mean": 12.4,
    "network_tx_mib_s_mean": 4.2,
    "tcp_retrans_per_s_mean": 0.1,
    "disk_read_mib_s_mean": 3.7,
    "disk_write_mib_s_mean": 1.2,
    "disk_io_time_pct_sum_mean": 18.0,
    "disk_io_now_mean": 1.0,
    "node_load1_per_core_mean": 0.65,
    "node_load5_per_core_mean": 0.52,
    "node_load15_per_core_mean": 0.41,
    "node_procs_running_mean": 3.0,
    "node_procs_blocked_mean": 0.0,
    "root_filesystem_used_pct_mean": 71.3
  }
}
```

Rates must be in **MiB/s**, not bytes/s. Percentages are percentage points from 0 to 100. Convert Prometheus bytes-per-second values to MiB/s before sending. The `*_mean` values must represent the one-minute aggregation convention used by the V6 training dataset.

Send the API key in the header:

```text
X-API-Key: your-private-key
```

Example PowerShell request (save the JSON body in `$body`):

```powershell
$headers = @{ "X-API-Key" = $env:API_KEY }
Invoke-RestMethod -Method Post `
  -Uri "http://localhost:8100/observations" `
  -Headers $headers `
  -ContentType "application/json" `
  -Body ($body | ConvertTo-Json -Depth 8)
```

## 5. Response states

- `warming_up`: not enough continuous history; no score is produced.
- `scored`: score and classification are returned.
- `duplicate`: the node already supplied an observation for that exact minute; the duplicate is ignored.
- `model_unavailable`: the 61-row history exists but model artifacts are not loaded.

A scored response looks like:

```json
{
  "node_id": "compute-01",
  "timestamp_utc": "2026-11-05T10:00:00Z",
  "status": "scored",
  "history_count": 61,
  "required_observations": 61,
  "warmup_remaining": 0,
  "model_name": "IsolationForest-V6",
  "model_version": "v6",
  "anomaly_score": 0.71,
  "threshold": 0.6454224918723985,
  "is_anomaly": true,
  "classification": "anomaly",
  "feature_count": 17
}
```

The values in this example are illustrative, not a real model output. The score is **not a probability**. Higher values indicate more anomalous observations. `is_anomaly` is true when the score is greater than or equal to the saved threshold.

## 6. Historical warm-up / batch backfill

`POST /observations/batch` accepts up to 5,000 observations and sorts them by node ID and timestamp before processing. It is suitable for sending the last 61 one-minute rows per node from a trusted historical source, followed by live observations. Each node has an independent history.

```json
{
  "observations": [
    { "node_id": "compute-01", "timestamp_utc": "2026-11-05T09:00:00Z", "metrics": { "...": "all 17 metrics" } },
    { "node_id": "compute-01", "timestamp_utc": "2026-11-05T09:01:00Z", "metrics": { "...": "all 17 metrics" } }
  ]
}
```

The shortened objects above are documentation placeholders; each observation must contain the complete `metrics` object.

The service requires consecutive one-minute timestamps. If a minute is missing, that node's history is reset and warm-up starts again. Duplicate timestamps are ignored; out-of-order single observations return HTTP 409. It does not fill missing values with zero.

## 7. Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service and model load status |
| GET | `/ready` | Readiness check; HTTP 503 until artifacts load |
| GET | `/model/info` | Threshold, model version, exact 17 feature names and history requirements |
| POST | `/observations` | Ingest one node-minute and receive its prediction/warm-up state |
| POST | `/observations/batch` | Historical backfill or batch ingestion |
| GET | `/nodes/{node_id}/status` | History depth and latest prediction |
| POST | `/model/reload` | Reload model and threshold artifacts |

## 8. V6 preprocessing contract

The service mirrors the supplied V6 notebook pipeline:

1. Upper-clip `disk_io_time_pct_sum_mean` at 100, `disk_io_now_mean` at 50, and `disk_write_mib_s_mean` at 50.
2. Add the four non-zero flags for disk write, disk I/O now, I/O wait, and TCP retransmissions.
3. Calculate `memory_used_delta_1h` and `root_fs_used_delta_1h` against the observation exactly 60 minutes earlier for the same node.
4. Exclude the three per-core load features, blocked-process feature, raw root-filesystem percentage, and memory-free percentage.
5. Apply `log1p` to CPU utilisation, RX, TX, I/O wait, disk write, disk I/O time and TCP retransmissions.
6. Send the 17 features to the model in the exact saved `feature_names_in_` order.

A node must have 61 consecutive one-minute rows before the first score. On a service restart, in-memory history is lost. Until SQLite or another durable history store is added, either re-send 61 valid historical rows per node or wait for 61 live minutes. Do not synthesize the warm-up history.

## 9. Integration contract for the dashboard teammate

The dashboard collector should:

1. Poll Prometheus as it does now.
2. Aggregate the required raw metrics into one row per node per minute.
3. Convert disk/network rates from bytes/s to MiB/s (`bytes_per_second / 1048576`).
4. Query/provide TCP retransmissions (`node_netstat_Tcp_RetransSegs`) and `node_disk_io_now`; do not substitute zero if either metric is absent. The collector must only submit a row when all 17 raw inputs are valid.
5. POST each node-minute row to `/observations` (or backfill `/observations/batch`).
6. Treat `warming_up` as “no prediction yet”, not “normal”.
7. Use `is_anomaly` and the score/threshold fields for dashboard display and alerts.

The Prometheus metric names and aggregation semantics for TCP retransmissions and disk I/O now must be verified against the actual node-exporter targets and against the V6 dataset's data dictionary before live integration. The model service cannot infer unavailable inputs.

## 10. Important deployment limits

- Rolling history is in memory and is lost when the container restarts. SQLite persistence is intentionally not included yet.
- Run one API worker/replica for now. Multiple workers would each have separate histories and could score inconsistently unless sticky routing or shared history storage is introduced.
- Set a private `API_KEY` before using inference; the service rejects inference requests with HTTP 503 when no key is configured. Do not expose the service directly to the public internet. Put remote access behind HTTPS/reverse proxy or a private network/VPN.
- The model was trained with scikit-learn 1.5.1; the supplied environment pins that version. Confirm score parity against the training notebook using a known sample before production use.
- This service is an inference component, not the Prometheus collector or the dashboard. It does not yet write feature rows or predictions to SQLite.
