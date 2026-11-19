from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import numpy as np
from fastapi.testclient import TestClient

# Test-only key. This is NOT the production API key.
TEST_API_KEY = "temporary-local-test-key"

os.environ["LSTM_V8_API_KEY"] = TEST_API_KEY

from app.main import app, service


def make_metrics(model):
    means = dict(zip(model.features, model.scaler.mean_))

    return {
        "cpu_utilisation_pct_mean": float(
            np.clip(means["cpu_utilisation_pct_mean"], 0, 100)
        ),
        "iowait_pct_mean": float(
            np.clip(means["iowait_pct_mean"], 0, 100)
        ),
        "memory_used_pct_mean": float(
            np.clip(means["memory_used_pct_mean"], 0, 100)
        ),
        "memory_free_pct_mean": 50.0,
        "network_rx_mib_s_mean": max(
            0.0, float(means["network_rx_mib_s_mean"])
        ),
        "network_tx_mib_s_mean": max(
            0.0, float(means["network_tx_mib_s_mean"])
        ),
        "tcp_retrans_per_s_mean": 0.0,
        "disk_read_mib_s_mean": max(
            0.0, float(means["disk_read_mib_s_mean"])
        ),
        "disk_write_mib_s_mean": max(
            0.0, float(means["disk_write_mib_s_mean"])
        ),
        "disk_io_time_pct_sum_mean": 0.0,
        "disk_io_now_mean": 0.0,
        "node_load1_per_core_mean": max(
            0.0, float(means["node_load1_per_core_mean"])
        ),
        "node_load5_per_core_mean": 0.2,
        "node_load15_per_core_mean": 0.2,
        "node_procs_running_mean": 1.0,
        "node_procs_blocked_mean": 0.0,
        "root_filesystem_used_pct_mean": 50.0,
    }


def make_observation(node_id, timestamp, metrics):
    return {
        "node_id": node_id,
        "timestamp_utc": timestamp.isoformat(),
        "metrics": metrics,
    }


def run_tests():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    headers = {"X-API-Key": TEST_API_KEY}

    with TestClient(app) as client:
        print("===== HEALTH AND READINESS =====")

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["loaded"] is True
        print("Health endpoint: PASS")

        ready = client.get("/ready")
        assert ready.status_code == 200
        print("Readiness endpoint: PASS")

        info = client.get("/model/info")
        assert info.status_code == 200
        assert info.json()["forecast_horizons_minutes"] == [1, 15, 30, 60]
        print("Model information endpoint: PASS")

        print("\n===== API AUTHENTICATION =====")

        unauthenticated = client.post(
            "/observations",
            json={
                "node_id": "compute001",
                "timestamp_utc": start.isoformat(),
                "metrics": make_metrics(service.models["compute001"]),
            },
        )
        assert unauthenticated.status_code == 401
        print("Missing API key rejected: PASS")

        bad_key = client.get(
            "/nodes/compute001/status",
            headers={"X-API-Key": "incorrect-test-key"},
        )
        assert bad_key.status_code == 401
        print("Incorrect API key rejected: PASS")

        print("\n===== BATCH INFERENCE: FOUR NODES =====")

        observations = []

        for node_id in sorted(service.models):
            metrics = make_metrics(service.models[node_id])

            for minute in range(61):
                timestamp = start + timedelta(minutes=minute)

                observations.append(
                    make_observation(node_id, timestamp, metrics)
                )

        response = client.post(
            "/observations/batch",
            headers=headers,
            json={"observations": observations},
        )

        assert response.status_code == 200, response.text

        results = response.json()["results"]
        assert len(results) == 244

        for node_id in sorted(service.models):
            node_results = [
                result for result in results
                if result["node_id"] == node_id
            ]

            assert len(node_results) == 61

            assert node_results[58]["status"] == "warming_up"
            assert node_results[59]["status"] == "forecast_ready"
            assert len(node_results[59]["forecast"]) == 4
            assert node_results[59]["warning"] is None

            final_result = node_results[60]

            assert final_result["warning"] is not None
            assert np.isfinite(
                final_result["warning"]["warning_score"]
            )

            print(
                f"{node_id}: "
                f"warm-up PASS, forecasts PASS, warning score PASS"
            )

        print("\n===== NODE STATUS ENDPOINT =====")

        for node_id in sorted(service.models):
            status_response = client.get(
                f"/nodes/{node_id}/status",
                headers=headers,
            )

            assert status_response.status_code == 200
            assert status_response.json()["history_count"] == 60

        print("All four node status endpoints: PASS")

        print("\n===== DUPLICATE HANDLING =====")

        duplicate_observation = make_observation(
            "compute001",
            start + timedelta(minutes=60),
            make_metrics(service.models["compute001"]),
        )

        duplicate_response = client.post(
            "/observations",
            headers=headers,
            json=duplicate_observation,
        )

        assert duplicate_response.status_code == 200
        assert duplicate_response.json()["status"] == "duplicate"

        print("Duplicate timestamp detection: PASS")

        print("\n===== TIMESTAMP GAP HANDLING =====")

        gap_observation = make_observation(
            "compute001",
            start + timedelta(minutes=62),
            make_metrics(service.models["compute001"]),
        )

        gap_response = client.post(
            "/observations",
            headers=headers,
            json=gap_observation,
        )

        assert gap_response.status_code == 200

        gap_result = gap_response.json()

        assert gap_result["history_reset"] is True
        assert gap_result["history_count"] == 1
        assert gap_result["status"] == "warming_up"
        assert gap_result["warning"] is None

        print("History reset after missing minute: PASS")

        print("\n===== INVALID INPUT HANDLING =====")

        invalid_timestamp = make_observation(
            "compute002",
            datetime(2026, 1, 1),
            make_metrics(service.models["compute002"]),
        )

        invalid_response = client.post(
            "/observations",
            headers=headers,
            json=invalid_timestamp,
        )

        assert invalid_response.status_code == 422
        print("Timezone validation: PASS")

        unknown_node = make_observation(
            "unknown-node",
            start,
            make_metrics(service.models["compute001"]),
        )

        unknown_response = client.post(
            "/observations",
            headers=headers,
            json=unknown_node,
        )

        assert unknown_response.status_code == 409
        print("Unknown node rejection: PASS")

    print("\n" + "=" * 60)
    print("ALL LSTM V8 API SMOKE TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
