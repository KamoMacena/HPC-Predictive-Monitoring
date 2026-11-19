from datetime import datetime, timedelta, timezone

import numpy as np

from app.model_service import V6ModelService
from app.preprocessing import MODEL_FEATURES
from app.schemas import Observation


class FakeIsolationForest:
    feature_names_in_ = np.array(MODEL_FEATURES, dtype=object)
    n_features_in_ = len(MODEL_FEATURES)

    def score_samples(self, frame):
        assert list(frame.columns) == MODEL_FEATURES
        assert frame.shape == (1, 17)
        return np.array([-0.70])


def observation(ts: datetime) -> Observation:
    metrics = {
        "cpu_utilisation_pct_mean": 50.0,
        "iowait_pct_mean": 2.0,
        "memory_used_pct_mean": 70.0,
        "memory_free_pct_mean": 30.0,
        "network_rx_mib_s_mean": 8.0,
        "network_tx_mib_s_mean": 4.0,
        "tcp_retrans_per_s_mean": 1.0,
        "disk_read_mib_s_mean": 3.0,
        "disk_write_mib_s_mean": 1.0,
        "disk_io_time_pct_sum_mean": 20.0,
        "disk_io_now_mean": 1.0,
        "node_load1_per_core_mean": 0.5,
        "node_load5_per_core_mean": 0.4,
        "node_load15_per_core_mean": 0.3,
        "node_procs_running_mean": 2.0,
        "node_procs_blocked_mean": 0.0,
        "root_filesystem_used_pct_mean": 75.0,
    }
    return Observation(node_id="compute-01", timestamp_utc=ts, metrics=metrics)


def test_scores_after_61_contiguous_minute_rows():
    service = V6ModelService()
    service.model = FakeIsolationForest()
    service.threshold = 0.6454224918723985
    start = datetime(2026, 11, 5, 9, 0, tzinfo=timezone.utc)

    results = [service.ingest(observation(start + timedelta(minutes=i))) for i in range(61)]

    assert results[0]["status"] == "warming_up"
    assert results[59]["status"] == "warming_up"
    assert results[60]["status"] == "scored"
    assert results[60]["is_anomaly"] is True
    assert results[60]["anomaly_score"] == 0.70
    assert results[60]["feature_count"] == 17


def test_missing_minute_resets_node_history():
    service = V6ModelService()
    start = datetime(2026, 11, 5, 9, 0, tzinfo=timezone.utc)

    service.ingest(observation(start))
    result = service.ingest(observation(start + timedelta(minutes=2)))

    assert result["status"] == "warming_up"
    assert result["history_count"] == 1
    assert "history reset" in result["message"].lower()
