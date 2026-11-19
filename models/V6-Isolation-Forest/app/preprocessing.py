from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


# This order is taken from the saved V6 model's feature_names_in_.
MODEL_FEATURES = [
    "cpu_utilisation_pct_mean",
    "iowait_pct_mean",
    "memory_used_pct_mean",
    "network_rx_mib_s_mean",
    "network_tx_mib_s_mean",
    "tcp_retrans_per_s_mean",
    "disk_read_mib_s_mean",
    "disk_write_mib_s_mean",
    "disk_io_time_pct_sum_mean",
    "disk_io_now_mean",
    "node_procs_running_mean",
    "is_nonzero_disk_write_mib_s_mean",
    "is_nonzero_disk_io_now_mean",
    "is_nonzero_iowait_pct_mean",
    "is_nonzero_tcp_retrans_per_s_mean",
    "memory_used_delta_1h",
    "root_fs_used_delta_1h",
]

LOG1P_FEATURES = {
    "cpu_utilisation_pct_mean",
    "network_rx_mib_s_mean",
    "network_tx_mib_s_mean",
    "iowait_pct_mean",
    "disk_write_mib_s_mean",
    "disk_io_time_pct_sum_mean",
    "tcp_retrans_per_s_mean",
}


def build_v6_features(
    current_metrics: Mapping[str, Any],
    metrics_60_minutes_earlier: Mapping[str, Any],
) -> dict[str, float]:
    """Reproduce the V6 notebook transformations for one node/minute.

    The caller must ensure that the lag observation is exactly 60 minutes
    earlier and that the intervening 60 one-minute observations are complete.
    Missing history must never be imputed as zero.
    """
    raw = {key: float(value) for key, value in current_metrics.items()}
    lag = {key: float(value) for key, value in metrics_60_minutes_earlier.items()}

    # Match V6's upper clipping before indicator creation and log transforms.
    raw["disk_io_time_pct_sum_mean"] = min(raw["disk_io_time_pct_sum_mean"], 100.0)
    raw["disk_io_now_mean"] = min(raw["disk_io_now_mean"], 50.0)
    raw["disk_write_mib_s_mean"] = min(raw["disk_write_mib_s_mean"], 50.0)

    features: dict[str, float] = {
        "cpu_utilisation_pct_mean": raw["cpu_utilisation_pct_mean"],
        "iowait_pct_mean": raw["iowait_pct_mean"],
        "memory_used_pct_mean": raw["memory_used_pct_mean"],
        "network_rx_mib_s_mean": raw["network_rx_mib_s_mean"],
        "network_tx_mib_s_mean": raw["network_tx_mib_s_mean"],
        "tcp_retrans_per_s_mean": raw["tcp_retrans_per_s_mean"],
        "disk_read_mib_s_mean": raw["disk_read_mib_s_mean"],
        "disk_write_mib_s_mean": raw["disk_write_mib_s_mean"],
        "disk_io_time_pct_sum_mean": raw["disk_io_time_pct_sum_mean"],
        "disk_io_now_mean": raw["disk_io_now_mean"],
        "node_procs_running_mean": raw["node_procs_running_mean"],
        "is_nonzero_disk_write_mib_s_mean": float(raw["disk_write_mib_s_mean"] > 0),
        "is_nonzero_disk_io_now_mean": float(raw["disk_io_now_mean"] > 0),
        "is_nonzero_iowait_pct_mean": float(raw["iowait_pct_mean"] > 0),
        "is_nonzero_tcp_retrans_per_s_mean": float(raw["tcp_retrans_per_s_mean"] > 0),
        "memory_used_delta_1h": (
            raw["memory_used_pct_mean"] - lag["memory_used_pct_mean"]
        ),
        "root_fs_used_delta_1h": (
            raw["root_filesystem_used_pct_mean"]
            - lag["root_filesystem_used_pct_mean"]
        ),
    }

    for name in LOG1P_FEATURES:
        value = features[name]
        if value < 0:
            raise ValueError(f"{name} must be non-negative before log1p")
        features[name] = math.log1p(value)

    # Build in the exact training/model column order and fail on non-finite data.
    ordered = {name: float(features[name]) for name in MODEL_FEATURES}
    bad = [name for name, value in ordered.items() if not math.isfinite(value)]
    if bad:
        raise ValueError(f"Non-finite engineered feature values: {', '.join(bad)}")
    return ordered
