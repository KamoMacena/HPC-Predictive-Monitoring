from app.preprocessing import MODEL_FEATURES, build_v6_features


def sample_metrics():
    return {
        "cpu_utilisation_pct_mean": 50.0,
        "iowait_pct_mean": 2.0,
        "memory_used_pct_mean": 70.0,
        "memory_free_pct_mean": 30.0,
        "network_rx_mib_s_mean": 8.0,
        "network_tx_mib_s_mean": 4.0,
        "tcp_retrans_per_s_mean": 1.0,
        "disk_read_mib_s_mean": 3.0,
        "disk_write_mib_s_mean": 60.0,
        "disk_io_time_pct_sum_mean": 120.0,
        "disk_io_now_mean": 80.0,
        "node_load1_per_core_mean": 0.5,
        "node_load5_per_core_mean": 0.4,
        "node_load15_per_core_mean": 0.3,
        "node_procs_running_mean": 2.0,
        "node_procs_blocked_mean": 0.0,
        "root_filesystem_used_pct_mean": 75.0,
    }


def test_v6_preprocessing_feature_order_and_caps():
    current = sample_metrics()
    previous = sample_metrics()
    previous["memory_used_pct_mean"] = 65.0
    previous["root_filesystem_used_pct_mean"] = 70.0

    result = build_v6_features(current, previous)

    assert list(result) == MODEL_FEATURES
    assert result["memory_used_delta_1h"] == 5.0
    assert result["root_fs_used_delta_1h"] == 5.0
    assert result["disk_io_now_mean"] == 50.0
    assert result["is_nonzero_disk_write_mib_s_mean"] == 1.0
    assert result["is_nonzero_disk_io_now_mean"] == 1.0
