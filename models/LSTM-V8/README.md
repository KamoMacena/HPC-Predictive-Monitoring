# LSTM V8 live Prometheus pipeline

This is a separate collector for the LSTM V8 API. It does not replace the existing
Isolation Forest pipeline in `~/applications/hpc-monitoring`.

## Data path

1. Read raw Prometheus series for the four configured nodes.
2. Use `timestamp(metric)` to recover the actual scrape timestamp (rather than
   treating Prometheus range-query evaluation times as scrape times).
3. Calculate counter deltas/rates between actual consecutive scrapes.
4. Reconstruct the V6 15-second CPU, memory, network, disk, system and root-filesystem
   measurements.
5. Require four complete scrape observations in a UTC minute and calculate the
   one-minute means.
6. Send the 17-field `RawMetrics` payload to `/observations/batch`. The V8 service
   selects the trained eight features in its own fixed order.
7. On startup, use the API's per-node last timestamp to backfill the latest 60
   complete minutes when possible. The API still enforces its own 60 consecutive
   observations and resets history on a gap.

## Important configuration checks

The defaults are based on the inventory previously supplied:

- compute001: `10.100.0.198:9100`, 8 logical cores
- compute002: `10.100.0.167:9100`, 8 logical cores
- compute003: `10.100.0.66:9100`, 8 logical cores
- headnode: `127.0.0.1:9100`, 4 logical cores
- physical interface: `enp3s0` on all four nodes
- root filesystem: mountpoint `/`, filesystem `ext4`

Verify these values against the current `up` and node-exporter inventory before
running. Override them with JSON environment variables when needed:

```bash
LSTM_V8_INSTANCE_MAP='{"10.100.0.198:9100":"compute001", "10.100.0.167:9100":"compute002", "10.100.0.66:9100":"compute003", "127.0.0.1:9100":"headnode"}'
LSTM_V8_CORE_COUNTS='{"compute001":8,"compute002":8,"compute003":8,"headnode":4}'
LSTM_V8_INTERFACES='{"compute001":"enp3s0","compute002":"enp3s0","compute003":"enp3s0","headnode":"enp3s0"}'
```

The default API URL is `http://127.0.0.1:8000`. Check the actual port in
`systemctl cat lstm-v8-api` and set `LSTM_V8_API_URL` to match it.

## Install and test

Copy `lstm_v8_live_pipeline.py` to:

```text
/home/ubuntu/lstm-v8-api/live_prometheus_pipeline.py
```

Check that the Python environment used by the API has `requests`:

```bash
/home/ubuntu/v7-v8-env/bin/python -c 'import requests; print(requests.__version__)'
```

If that interpreter path is not the one used by the API service, use the Python
interpreter shown by `systemctl cat lstm-v8-api`. Install `requests` only into that
interpreter if it is missing.

Create `/etc/lstm-v8-live-pipeline.env` using the supplied
`lstm-v8-live-pipeline.env.example`. Set the existing API key locally; do not paste
it into chat or place it in source code. Set `LSTM_V8_API_URL` to the actual API
port. Restrict the environment file permissions:

```bash
sudo chown root:root /etc/lstm-v8-live-pipeline.env
sudo chmod 600 /etc/lstm-v8-live-pipeline.env
```

Run a non-writing dry run first:

```bash
cd ~/lstm-v8-api
set -a
source /etc/lstm-v8-live-pipeline.env
set +a
/home/ubuntu/v7-v8-env/bin/python live_prometheus_pipeline.py --once --dry-run
```

A dry run checks API readiness, queries Prometheus, builds the one-minute payloads,
and prints a sample payload without posting observations. Review the per-node
counts and skipped-minute reasons. Do not proceed if a node is missing, if a large
number of minutes are incomplete, or if the interface mapping is wrong.

Only after the dry run is correct, send one backfill/catch-up batch:

```bash
/home/ubuntu/v7-v8-env/bin/python live_prometheus_pipeline.py --once
```

The first complete 60-minute history should produce a forecast. If the API has no
prior observations, the collector attempts to submit the latest 60 completed
minutes. If Prometheus does not retain that much history, the API warms up from the
available continuous observations.

## Optional systemd service

The supplied `lstm-v8-live-pipeline.service` assumes:

- the script is at `/home/ubuntu/lstm-v8-api/live_prometheus_pipeline.py`;
- the Python interpreter is `/home/ubuntu/v7-v8-env/bin/python`;
- the environment file is `/etc/lstm-v8-live-pipeline.env`.

Verify those paths first, then install and start:

```bash
sudo install -m 644 lstm-v8-live-pipeline.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now lstm-v8-live-pipeline.service
sudo systemctl status lstm-v8-live-pipeline.service
journalctl -u lstm-v8-live-pipeline.service -f
```

## Safety and compatibility notes

- The script does not retrain or modify any model bundle, scaler, threshold or API
  source file.
- It selects the eight V8 model features in the same order as `EXPECTED_FEATURES`.
- It also sends the additional fields required by the current Pydantic `RawMetrics`
  schema.
- It sums disk-device counter rates as the V6 notebook does, and uses the selected
  physical network interface rather than summing virtual interfaces.
- It does not fill missing live telemetry with zero or future observations. A
  minute is withheld unless it has four complete 15-second rows. This is a
  fail-closed live policy; during healthy complete telemetry, the means reproduce
  the notebook's one-minute aggregation. A missing minute causes the V8 API's
  existing history-gap logic to reset that node's lookback.
- The script has been syntax-checked and its aggregation functions have passed a
  synthetic four-node test. It has **not** yet been tested against your live
  Prometheus server or live API; perform the dry run before enabling the service.
