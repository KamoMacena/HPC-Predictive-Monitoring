#!/usr/bin/env python3
"""Standalone V7 live feature builder. Does not call the V7 scoring API.

Fetches Prometheus samples with source timestamps, reconstructs a 15-second
per-node timeline (including missing scrape slots), aggregates to UTC minutes,
then builds the exact 28-column V7 feature matrix for offline validation.

Run from /home/ubuntu/v7-iforest-api using the V7 virtual environment.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

LOG = logging.getLogger("v7-feature-builder")

PROM_URL = os.getenv("V7_PROMETHEUS_URL", "http://127.0.0.1:9090").rstrip("/")
PROM_TIMEOUT = float(os.getenv("V7_PROMETHEUS_TIMEOUT", "30"))
STEP_SECONDS = 15
MAX_COUNTER_GAP_SECONDS = 20.0
ALIGN_TOLERANCE_SECONDS = 0.25
MIB = 1024.0 ** 2

NODE_BY_INSTANCE = {
    "10.100.0.198:9100": "compute001",
    "10.100.0.167:9100": "compute002",
    "10.100.0.66:9100": "compute003",
    "127.0.0.1:9100": "headnode",
}
INSTANCE_BY_NODE = {v: k for k, v in NODE_BY_INSTANCE.items()}
CORE_COUNTS = {"compute001": 8, "compute002": 8, "compute003": 8, "headnode": 4}
NETWORK_DEVICE_BY_NODE = {n: "enp3s0" for n in NODE_BY_INSTANCE.values()}

# These are the stable baselines produced by the V7 notebook's two 95% rules.
# Low-presence collectors (compute002/003: dmmultipath, selinux, systemd) are
# deliberately not in the active baseline. Always-zero collectors are absent.
ACTIVE_COLLECTORS = {
    "compute001": [
        "arp", "bcache", "btrfs", "cpu", "cpufreq", "diskstats", "dmi",
        "dmmultipath", "edac", "entropy", "filefd", "filesystem", "loadavg",
        "meminfo", "netclass", "netdev", "netstat", "nfs", "os",
        "powersupplyclass", "pressure", "schedstat", "selinux", "sockstat",
        "softnet", "stat", "textfile", "thermal_zone", "time", "timex",
        "udp_queues", "uname", "vmstat", "xfs",
    ],
    "compute002": [
        "arp", "bcache", "btrfs", "cpu", "cpufreq", "diskstats", "dmi",
        "edac", "entropy", "filefd", "filesystem", "loadavg", "meminfo",
        "netclass", "netdev", "netstat", "nfs", "os", "powersupplyclass",
        "pressure", "schedstat", "sockstat", "softnet", "stat", "textfile",
        "thermal_zone", "time", "timex", "udp_queues", "uname", "vmstat", "xfs",
    ],
    "compute003": [
        "arp", "bcache", "btrfs", "cpu", "cpufreq", "diskstats", "dmi",
        "edac", "entropy", "filefd", "filesystem", "loadavg", "meminfo",
        "netclass", "netdev", "netstat", "nfs", "os", "powersupplyclass",
        "pressure", "schedstat", "sockstat", "softnet", "stat", "textfile",
        "thermal_zone", "time", "timex", "udp_queues", "uname", "vmstat", "xfs",
    ],
    "headnode": [
        "arp", "bcache", "btrfs", "cpu", "cpufreq", "diskstats", "dmi",
        "dmmultipath", "edac", "entropy", "filefd", "filesystem", "loadavg",
        "meminfo", "netclass", "netdev", "netstat", "os", "powersupplyclass",
        "pressure", "schedstat", "selinux", "sockstat", "softnet", "stat",
        "textfile", "thermal_zone", "time", "timex", "udp_queues", "uname",
        "vmstat", "xfs",
    ],
}

FEATURE_COLUMNS = [
    "cpu_utilisation_pct_mean", "iowait_pct_mean", "memory_used_pct_mean",
    "network_rx_mib_s_mean", "network_tx_mib_s_mean", "tcp_retrans_per_s_mean",
    "disk_read_mib_s_mean", "disk_write_mib_s_mean", "disk_io_time_pct_sum_mean",
    "disk_io_now_mean", "node_procs_running_mean",
    "is_nonzero_disk_write_mib_s_mean", "is_nonzero_disk_io_now_mean",
    "is_nonzero_iowait_pct_mean", "is_nonzero_tcp_retrans_per_s_mean",
    "memory_used_delta_1h", "root_fs_used_delta_1h",
    "node_down_in_minute", "scrape_shortfall_in_minute",
    "collector_shortfall_pct_mean", "failed_active_collectors_max",
    "scrape_duration_seconds_max", "cpu_utilisation_pct_mean_peer_diff",
    "node_load1_per_core_mean_peer_diff", "disk_write_mib_s_mean_peer_diff",
    "scrape_duration_seconds_max_peer_diff", "node_load1_per_core_mean_zscore_15m",
    "scrape_duration_seconds_max_zscore_15m",
]

LOG_FEATURES = [
    "cpu_utilisation_pct_mean", "network_rx_mib_s_mean", "network_tx_mib_s_mean",
    "iowait_pct_mean", "disk_write_mib_s_mean", "disk_io_time_pct_sum_mean",
    "tcp_retrans_per_s_mean",
]

# Metric names follow the V7 feature-engineering notebook. The explicit NIC is
# enp3s0 on all four currently monitored nodes; change only after re-inventory.
METRIC_SELECTORS = {
    "up": 'up',
    "cpu": 'node_cpu_seconds_total',
    "mem_total": 'node_memory_MemTotal_bytes',
    "mem_available": 'node_memory_MemAvailable_bytes',
    "net_rx": 'node_network_receive_bytes_total',
    "net_tx": 'node_network_transmit_bytes_total',
    "net_rx_err": 'node_network_receive_errs_total',
    "net_tx_err": 'node_network_transmit_errs_total',
    "net_rx_drop": 'node_network_receive_drop_total',
    "net_tx_drop": 'node_network_transmit_drop_total',
    "tcp_retrans": 'node_netstat_Tcp_RetransSegs',
    "disk_read": 'node_disk_read_bytes_total',
    "disk_write": 'node_disk_written_bytes_total',
    "disk_io_time": 'node_disk_io_time_seconds_total',
    "disk_io_now": 'node_disk_io_now',
    "procs_running": 'node_procs_running',
    "load1": 'node_load1',
    "root_fs_avail": 'node_filesystem_avail_bytes',
    "root_fs_size": 'node_filesystem_size_bytes',
    "scrape_duration": 'scrape_duration_seconds',
    "collector_success": 'node_scrape_collector_success',
}

NETWORK_KEYS = ["net_rx", "net_tx", "net_rx_err", "net_tx_err", "net_rx_drop", "net_tx_drop", "tcp_retrans"]
DISK_KEYS = ["disk_read", "disk_write", "disk_io_time"]
CPU_MODES = {"idle", "iowait", "irq", "nice", "softirq", "steal", "system", "user"}
BUSY_MODES = {"irq", "nice", "softirq", "steal", "system", "user"}

@dataclass
class Sample:
    node: str
    key: str
    labels: dict[str, str]
    source_ts: float
    value: float


def prom_query_range(session: requests.Session, expression: str, start: float, end: float, step: int) -> dict[str, Any]:
    url = f"{PROM_URL}/api/v1/query_range"
    response = session.get(url, params={
        "query": expression, "start": start, "end": end, "step": step
    }, timeout=PROM_TIMEOUT)
    if not response.ok:
        raise RuntimeError(
            f"Prometheus HTTP {response.status_code} for query {expression!r}: "
            f"{response.text[:2000]}"
        )
    payload = response.json()
    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus query failed: {payload}")
    return payload["data"]


def labels_key(labels: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((str(k), str(v)) for k, v in labels.items() if k != "__name__"))


def fetch_metric_samples(session: requests.Session, key: str, metric: str,
                         start: float, end: float, step: int) -> list[Sample]:
    """Fetch values and source timestamps; deduplicate repeated lookback samples."""
    # Apply only explicit dimensions for the telemetry used by the V7 notebook.
    instance_regex = "|".join(x.replace(".", "[.]") for x in NODE_BY_INSTANCE)
    filters = [f'instance=~"{instance_regex}"']
    if key.startswith("net_") and key != "tcp_retrans":
        filters.append('device=~"enp3s0"')
    if key.startswith("root_fs_"):
        filters += ['mountpoint="/"', 'fstype="ext4"']
    selector = metric + "{" + ",".join(filters) + "}"

    values_data = prom_query_range(session, selector, start, end, step)
    times_data = prom_query_range(session, f"timestamp({selector})", start, end, step)

    # Match value and timestamp matrices by exact label set and evaluation time.
    times_by_series: dict[tuple[tuple[str, str], ...], dict[float, float]] = {}
    for series in times_data.get("result", []):
        k = labels_key(series.get("metric", {}))
        times_by_series[k] = {
            round(float(eval_ts), 3): float(v)
            for eval_ts, v in series.get("values", [])
            if v not in ("NaN", "+Inf", "-Inf") and math.isfinite(float(v))
        }

    out: dict[tuple[str, tuple[tuple[str, str], ...], float], Sample] = {}
    for series in values_data.get("result", []):
        labels = {str(k): str(v) for k, v in series.get("metric", {}).items()}
        instance = labels.get("instance")
        node = NODE_BY_INSTANCE.get(instance or "")
        if node is None:
            continue
        skey = labels_key(labels)
        timestamp_lookup = times_by_series.get(skey, {})
        for eval_ts, raw_value in series.get("values", []):
            eval_key = round(float(eval_ts), 3)
            source_ts = timestamp_lookup.get(eval_key)
            if source_ts is None or raw_value in ("NaN", "+Inf", "-Inf"):
                continue
            try:
                value = float(raw_value)
                source_ts = float(source_ts)
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(value) and math.isfinite(source_ts)):
                continue
            # Keep source timestamps, not the range-query evaluation timestamp.
            skey_full = (node, skey, round(source_ts, 3))
            out[skey_full] = Sample(node, key, labels, source_ts, value)

    return list(out.values())


def fetch_all(session: requests.Session, start: float, end: float, step: int) -> dict[str, list[Sample]]:
    data: dict[str, list[Sample]] = {}
    for key, metric in METRIC_SELECTORS.items():
        LOG.info("Fetching %-18s %s", key, metric)
        data[key] = fetch_metric_samples(session, key, metric, start, end, step)
        LOG.info("  retrieved %d distinct source samples", len(data[key]))
    return data


def nearest_sample(samples: list[Sample], ts: float, tolerance: float = ALIGN_TOLERANCE_SECONDS) -> Sample | None:
    if not samples:
        return None
    best = min(samples, key=lambda x: abs(x.source_ts - ts))
    return best if abs(best.source_ts - ts) <= tolerance else None


def samples_for_node(data: dict[str, list[Sample]], key: str, node: str) -> list[Sample]:
    return [x for x in data.get(key, []) if x.node == node]


def build_series_rates(samples: list[Sample]) -> dict[tuple[tuple[str, str], ...], dict[float, tuple[float, float, bool]]]:
    """Map full label set -> source timestamp -> (rate, interval, valid)."""
    grouped: dict[tuple[tuple[str, str], ...], list[Sample]] = defaultdict(list)
    for s in samples:
        grouped[labels_key(s.labels)].append(s)
    result = {}
    for labelset, rows in grouped.items():
        rows.sort(key=lambda x: x.source_ts)
        per_ts: dict[float, tuple[float, float, bool]] = {}
        for prev, cur in zip(rows, rows[1:]):
            dt = cur.source_ts - prev.source_ts
            delta = cur.value - prev.value
            valid = (dt > 0 and dt <= MAX_COUNTER_GAP_SECONDS and delta >= 0)
            rate = delta / dt if valid else float("nan")
            per_ts[round(cur.source_ts, 3)] = (rate, dt, valid)
        result[labelset] = per_ts
    return result


def rates_at(rate_map, ts: float) -> list[tuple[float, float, bool]]:
    found = []
    for per_ts in rate_map.values():
        value = per_ts.get(round(ts, 3))
        if value is not None:
            found.append(value)
    return found


def series_value_map(samples: list[Sample]) -> dict[tuple[tuple[str, str], ...], dict[float, float]]:
    result: dict[tuple[tuple[str, str], ...], dict[float, float]] = defaultdict(dict)
    for s in samples:
        result[labels_key(s.labels)][round(s.source_ts, 3)] = s.value
    return result


def gauge_values_at(samples: list[Sample], ts: float, filter_fn=None) -> list[float]:
    values = []
    for s in samples:
        if filter_fn is not None and not filter_fn(s.labels):
            continue
        if abs(s.source_ts - ts) <= ALIGN_TOLERANCE_SECONDS:
            values.append(s.value)
    return values


def get_one_gauge(data, key, node, ts):
    vals = gauge_values_at(samples_for_node(data, key, node), ts)
    return max(vals) if vals else np.nan


def get_series_at_timestamp(samples: list[Sample], ts: float) -> dict[tuple[tuple[str, str], ...], Sample]:
    out = {}
    for s in samples:
        if abs(s.source_ts - ts) <= ALIGN_TOLERANCE_SECONDS:
            out[labels_key(s.labels)] = s
    return out


def cpu_sample(data, node, ts, rate_maps):
    rows = []
    for labelset, per_ts in rate_maps["cpu"][node].items():
        item = per_ts.get(round(ts, 3))
        if item is None:
            continue
        labels = dict(labelset)
        rows.append((labels.get("cpu"), labels.get("mode"), *item))
    cores = CORE_COUNTS[node]
    expected_keys = {(str(c), mode) for c in range(cores) for mode in CPU_MODES}
    found_keys = {(str(cpu), mode) for cpu, mode, _, _, _ in rows}
    if found_keys != expected_keys or len(rows) != len(expected_keys):
        return np.nan, np.nan
    if not all(valid for _, _, _, _, valid in rows):
        return np.nan, np.nan
    intervals = [dt for _, _, _, dt, _ in rows]
    if max(intervals) - min(intervals) > ALIGN_TOLERANCE_SECONDS:
        return np.nan, np.nan
    total = sum(rate * dt for _, _, rate, dt, _ in rows)
    idle = sum(rate * dt for _, mode, rate, dt, _ in rows if mode == "idle")
    iowait = sum(rate * dt for _, mode, rate, dt, _ in rows if mode == "iowait")
    if total <= 0:
        return np.nan, np.nan
    return 100.0 * (1.0 - idle / total), 100.0 * iowait / total


def counter_family_rate(data, key, node, ts, rate_maps, expected_labelsets=None):
    """Sum counter rates only when every expected series is present and valid."""
    node_map = rate_maps[key].get(node, {})
    expected = expected_labelsets if expected_labelsets is not None else set(node_map)
    if not expected:
        return np.nan
    values, intervals = [], []
    for labelset in expected:
        sample = node_map.get(labelset, {}).get(round(ts, 3))
        if sample is None:
            return np.nan
        rate, dt, valid = sample
        if not valid:
            return np.nan
        values.append(rate)
        intervals.append(dt)
    if not values or max(intervals) > MAX_COUNTER_GAP_SECONDS:
        return np.nan
    return float(sum(values))


def make_rate_maps(data):
    maps = {}
    for key in ["cpu", *NETWORK_KEYS, *DISK_KEYS]:
        maps[key] = {}
        for node in NODE_BY_INSTANCE.values():
            maps[key][node] = build_series_rates(samples_for_node(data, key, node))
    return maps


def expected_series_by_node(rate_maps, key):
    return {node: set(rate_maps[key].get(node, {}).keys()) for node in NODE_BY_INSTANCE.values()}


def collector_health(data, node: str, ts: float, node_up: float) -> tuple[float, float]:
    """Return (coverage_pct, failed_count); health is null when unusable."""
    if not np.isfinite(node_up) or node_up != 1:
        return np.nan, np.nan
    expected = ACTIVE_COLLECTORS[node]
    observed = get_series_at_timestamp(samples_for_node(data, "collector_success", node), ts)
    values = []
    for name in expected:
        match = None
        for labelset, sample in observed.items():
            if dict(labelset).get("collector") == name:
                match = sample.value
                break
        if match is not None:
            values.append((name, match))
    coverage = 100.0 * len(values) / len(expected)
    # The notebook keeps coverage as a metric, but gates failed-count reporting
    # unless at least 95% of the stable baseline is observed in this scrape.
    if coverage < 95.0:
        return coverage, np.nan
    failures = sum(1 for _, value in values if value == 0)
    return coverage, float(failures)


def build_15s_rows(data: dict[str, list[Sample]], start: float, end: float) -> pd.DataFrame:
    """Reconstruct the fixed scrape grid; absent up samples become explicit gaps."""
    up_by_node = {n: samples_for_node(data, "up", n) for n in NODE_BY_INSTANCE.values()}
    rows = []
    for node, up_samples in up_by_node.items():
        if not up_samples:
            LOG.warning("No up samples returned for %s in the requested range", node)
            phase = start % STEP_SECONDS
        else:
            # Prometheus scrape cadence has a stable per-target phase. Use the
            # first real up sample to reconstruct missing 15-second slots.
            phase = up_samples[0].source_ts % STEP_SECONDS
        first = math.ceil((start - phase) / STEP_SECONDS) * STEP_SECONDS + phase
        grid = np.arange(first, end + 0.001, STEP_SECONDS, dtype=float)
        node_metrics = {k: samples_for_node(data, k, node) for k in data}

        # Precompute counter rate series once per node/key.
        rate_maps = {}
        for key in ["cpu", *NETWORK_KEYS, *DISK_KEYS]:
            rate_maps[key] = build_series_rates(node_metrics[key])

        # Dynamic disk lifecycle: a disk counter series is expected only after
        # it has enough history to yield its first delta.
        # Training defines each disk series as expected only from its first
        # delta timestamp onward (devices may appear after monitoring starts).
        disk_first_delta = {
            key: {
                labelset: min(per_ts) if per_ts else float("inf")
                for labelset, per_ts in rate_maps[key].items()
            }
            for key in DISK_KEYS
        }

        for ts in grid:
            up_sample = nearest_sample(node_metrics["up"], ts)
            node_up = up_sample.value if up_sample else np.nan
            cpu_util, iowait = cpu_sample(data, node, ts, {"cpu": {node: rate_maps["cpu"]}})

            # Network is valid only if all selected-interface and TCP counter
            # series are present, valid, reset-free and within the gap bound.
            net_rates = {}
            network_good = True
            for key in NETWORK_KEYS:
                rate = counter_family_rate(data, key, node, ts, {key: {node: rate_maps[key]}}, set(rate_maps[key]))
                if not np.isfinite(rate):
                    network_good = False
                net_rates[key] = rate
            rx_mib = net_rates["net_rx"] / MIB if network_good else np.nan
            tx_mib = net_rates["net_tx"] / MIB if network_good else np.nan
            tcp_rate = net_rates["tcp_retrans"] if network_good else np.nan

            # Disk counter family: all series seen in the window must be valid.
            disk_rates = {}
            disk_good = True
            for key in DISK_KEYS:
                expected_now = {
                    labelset for labelset, first_ts in disk_first_delta[key].items()
                    if first_ts <= round(ts, 3)
                }
                rate = counter_family_rate(
                    data, key, node, ts, {key: {node: rate_maps[key]}}, expected_now
                )
                if not np.isfinite(rate):
                    disk_good = False
                disk_rates[key] = rate

            total_bytes = get_one_gauge(data, "mem_total", node, ts)
            avail_bytes = get_one_gauge(data, "mem_available", node, ts)
            memory_used = (
                100.0 * (total_bytes - avail_bytes) / total_bytes
                if np.isfinite(total_bytes) and total_bytes > 0 and np.isfinite(avail_bytes)
                and 0 <= avail_bytes <= total_bytes else np.nan
            )
            root_avail = gauge_values_at(node_metrics["root_fs_avail"], ts)
            root_size = gauge_values_at(node_metrics["root_fs_size"], ts)
            root_used = np.nan
            if root_avail and root_size:
                avail, size = min(root_avail), max(root_size)
                if size > 0 and 0 <= avail <= size:
                    root_used = 100.0 * (size - avail) / size

            disk_io_now_values = gauge_values_at(node_metrics["disk_io_now"], ts)
            disk_io_now = float(sum(disk_io_now_values)) if disk_io_now_values else np.nan
            disk_read = disk_rates["disk_read"] / MIB if disk_good else np.nan
            disk_write = disk_rates["disk_write"] / MIB if disk_good else np.nan
            disk_io_time_pct = 100.0 * disk_rates["disk_io_time"] if disk_good else np.nan

            load1 = get_one_gauge(data, "load1", node, ts)
            procs_running = get_one_gauge(data, "procs_running", node, ts)
            scrape_duration = get_one_gauge(data, "scrape_duration", node, ts)
            load1_per_core = load1 / CORE_COUNTS[node] if np.isfinite(load1) else np.nan
            coverage_pct, failed_collectors = collector_health(data, node, ts, node_up)

            rows.append({
                "node_id": node,
                "timestamp": pd.to_datetime(ts, unit="s", utc=True),
                "scrape_observed": bool(up_sample is not None),
                "node_up": node_up,
                "cpu_utilisation_pct": cpu_util,
                "iowait_pct": iowait,
                "memory_used_pct": memory_used,
                "network_rx_mib_s": rx_mib,
                "network_tx_mib_s": tx_mib,
                "tcp_retrans_per_s": tcp_rate,
                "disk_read_mib_s": disk_read,
                "disk_write_mib_s": disk_write,
                "disk_io_time_pct_sum": disk_io_time_pct,
                "disk_io_now": disk_io_now,
                "node_procs_running": procs_running,
                "node_load1_per_core": load1_per_core,
                "root_filesystem_used_pct": root_used,
                "scrape_duration_seconds": scrape_duration,
                "collector_coverage_pct": coverage_pct,
                "failed_active_collectors": failed_collectors,
            })
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("No 15-second timeline rows were reconstructed")
    return frame.sort_values(["node_id", "timestamp"]).reset_index(drop=True)


def minute_aggregate(df15: pd.DataFrame, start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> pd.DataFrame:
    work = df15.copy()
    work["minute_utc"] = work["timestamp"].dt.floor("min")
    resource_cols = [
        "cpu_utilisation_pct", "iowait_pct", "memory_used_pct", "network_rx_mib_s",
        "network_tx_mib_s", "tcp_retrans_per_s", "disk_read_mib_s", "disk_write_mib_s",
        "disk_io_time_pct_sum", "disk_io_now", "node_procs_running",
        "node_load1_per_core", "root_filesystem_used_pct", "scrape_duration_seconds",
        "collector_coverage_pct", "failed_active_collectors",
    ]
    grouped = work.groupby(["node_id", "minute_utc"], sort=True)
    means = grouped[resource_cols].mean().add_suffix("_mean").reset_index()
    maxima = grouped[["scrape_duration_seconds", "failed_active_collectors"]].max().add_suffix("_max").reset_index()
    counts = grouped.agg(
        scrape_rows_in_minute=("scrape_observed", "sum"),
        node_up_min=("node_up", "min"),
    ).reset_index()
    minute = means.merge(maxima, on=["node_id", "minute_utc"], how="left")
    minute = minute.merge(counts, on=["node_id", "minute_utc"], how="left")

    # Explicitly insert completely missing minutes. These are not dropped.
    all_minutes = pd.date_range(start_utc.floor("min"), end_utc.floor("min"), freq="1min", tz="UTC")
    full_index = pd.MultiIndex.from_product(
        [list(NODE_BY_INSTANCE.values()), all_minutes], names=["node_id", "minute_utc"]
    )
    minute = minute.set_index(["node_id", "minute_utc"]).reindex(full_index).reset_index()
    minute["scrape_rows_in_minute"] = minute["scrape_rows_in_minute"].fillna(0).astype(int)
    minute["node_up_min"] = minute["node_up_min"].fillna(0.0)

    # Model's observability definitions, including all-down / no-scrape minutes.
    minute["node_down_in_minute"] = (minute["node_up_min"].fillna(0) < 1).astype(int)
    minute["scrape_shortfall_in_minute"] = (4 - minute["scrape_rows_in_minute"].fillna(0)).clip(lower=0)
    minute["collector_shortfall_pct_mean"] = 100.0 - minute["collector_coverage_pct_mean"].fillna(100.0)
    minute["failed_active_collectors_max"] = minute["failed_active_collectors_max"].fillna(
        minute["failed_active_collectors_mean"] if "failed_active_collectors_mean" in minute else 0.0
    ).fillna(0.0)
    return minute.sort_values(["node_id", "minute_utc"]).reset_index(drop=True)


def build_model_features(minute: pd.DataFrame, medians: dict[str, float] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Causal one-minute transformation matching V7's 28-column training schema."""
    df = minute.sort_values(["node_id", "minute_utc"]).copy()

    # Training used per-node ffill/bfill/0. Live operation cannot use future
    # bfill, so we use past-only ffill and zero only for initial unseeded values.
    raw_fields = [
        "cpu_utilisation_pct_mean", "iowait_pct_mean", "memory_used_pct_mean",
        "network_rx_mib_s_mean", "network_tx_mib_s_mean", "tcp_retrans_per_s_mean",
        "disk_read_mib_s_mean", "disk_write_mib_s_mean", "disk_io_time_pct_sum_mean",
        "disk_io_now_mean", "node_procs_running_mean", "node_load1_per_core_mean",
        "root_filesystem_used_pct_mean", "scrape_duration_seconds_max",
    ]
    for col in raw_fields:
        if col not in df:
            df[col] = np.nan
        df[col] = df.groupby("node_id", sort=False)[col].ffill().fillna(0.0)

    # Exact V7 clipping and flags: flags must be calculated before log1p.
    df["disk_io_time_pct_sum_mean"] = df["disk_io_time_pct_sum_mean"].clip(upper=100.0)
    df["disk_io_now_mean"] = df["disk_io_now_mean"].clip(upper=50.0)
    df["disk_write_mib_s_mean"] = df["disk_write_mib_s_mean"].clip(upper=50.0)
    for col in ["disk_write_mib_s_mean", "disk_io_now_mean", "iowait_pct_mean", "tcp_retrans_per_s_mean"]:
        df[f"is_nonzero_{col}"] = (df[col] > 0).astype(np.int8)

    df["memory_used_delta_1h"] = df.groupby("node_id", sort=False)["memory_used_pct_mean"].diff(60).fillna(0.0)
    df["root_fs_used_delta_1h"] = df.groupby("node_id", sort=False)["root_filesystem_used_pct_mean"].diff(60).fillna(0.0)

    # Match the V7 training dataset: peer medians include all four nodes
    # at the same minute, including the headnode.
    for col in [
        "cpu_utilisation_pct_mean", "node_load1_per_core_mean",
        "disk_write_mib_s_mean", "scrape_duration_seconds_max",
    ]:
        peer_median = df.groupby("minute_utc")[col].transform("median")
        df[f"{col}_peer_diff"] = (df[col] - peer_median).abs()

    for col in ["node_load1_per_core_mean", "scrape_duration_seconds_max"]:
        grouped = df.groupby("node_id", sort=False)[col]
        rolling_mean = grouped.transform(lambda s: s.rolling(15, min_periods=1).mean())
        rolling_std = grouped.transform(lambda s: s.rolling(15, min_periods=2).std().fillna(0.0))
        df[f"{col}_zscore_15m"] = ((df[col] - rolling_mean) / (rolling_std + 1e-4)).clip(-15.0, 15.0)

    df[LOG_FEATURES] = np.log1p(df[LOG_FEATURES].clip(lower=0.0))

    # Keep model medians only as a final safety net, after causal features exist.
    pre_impute = df[FEATURE_COLUMNS].copy()
    missing_before_fallback = pre_impute.isna().sum().astype(int).to_dict()
    nonfinite_before_fallback = {
        col: int((~np.isfinite(pd.to_numeric(pre_impute[col], errors="coerce").to_numpy(dtype=float))).sum())
        for col in FEATURE_COLUMNS
    }
    df.attrs["missing_before_fallback"] = missing_before_fallback
    df.attrs["nonfinite_before_fallback"] = nonfinite_before_fallback
    if medians:
        for col in FEATURE_COLUMNS:
            pre_impute[col] = pd.to_numeric(pre_impute[col], errors="coerce")
            pre_impute[col] = pre_impute[col].replace([np.inf, -np.inf], np.nan)
            if pre_impute[col].isna().any():
                pre_impute[col] = pre_impute[col].fillna(float(medians[col]))
    else:
        pre_impute = pre_impute.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return df, pre_impute[FEATURE_COLUMNS].copy()


def load_bundle_medians(bundle_path: Path) -> dict[str, float] | None:
    if not bundle_path.exists():
        LOG.warning("Model bundle not found at %s; final fallback will be zero only for preview", bundle_path)
        return None
    import joblib
    bundle = joblib.load(bundle_path)
    order = list(bundle.get("feature_columns", []))
    if order and order != FEATURE_COLUMNS:
        raise RuntimeError("Feature order in joblib bundle does not match the 28-column V7 schema")
    values = bundle.get("imputation_medians")
    if values is None:
        LOG.warning("Bundle does not expose imputation_medians; preview fallback is zero")
        return None
    if hasattr(values, "to_dict"):
        values = values.to_dict()
    return {c: float(values[c]) for c in FEATURE_COLUMNS}



def score_model_input(
    model_out: pd.DataFrame,
    api_url: str,
    api_key: str,
    timeout: float,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    """Submit the current model-input observations to the V7 API."""

    endpoint = f"{api_url.rstrip('/')}/score/batch"
    observations = []
    response = None

    try:
        for row in model_out.to_dict(orient="records"):
            timestamp = pd.Timestamp(row["minute_utc"])

            if timestamp.tzinfo is None:
                raise ValueError("A model observation has a timezone-naive timestamp")

            timestamp = timestamp.tz_convert("UTC")

            if timestamp.second != 0 or timestamp.microsecond != 0:
                raise ValueError(
                    f"Timestamp is not minute-aligned: {timestamp}"
                )

            features = {
                name: float(row[name])
                for name in FEATURE_COLUMNS
            }

            if not np.isfinite(list(features.values())).all():
                raise ValueError(
                    f"Non-finite feature value for node {row['node_id']}"
                )

            observations.append({
                "node_id": str(row["node_id"]),
                "timestamp_utc": timestamp.isoformat(),
                "features": features,
            })

        if not observations:
            raise ValueError("No observations are available for scoring")

        if len(observations) > 1000:
            raise ValueError(
                "Batch exceeds the API limit of 1000 observations"
            )

        response = requests.post(
            endpoint,
            headers={"X-API-Key": api_key},
            json={"observations": observations},
            timeout=timeout,
        )
        response.raise_for_status()

        body = response.json()

        if not isinstance(body, dict):
            raise ValueError("API response is not a JSON object")

        results = body.get("results")

        if not isinstance(results, list):
            raise ValueError("API response does not contain a results list")

        if body.get("count") != len(observations):
            raise ValueError(
                f"API returned count={body.get('count')}; "
                f"expected {len(observations)}"
            )

        if len(results) != len(observations):
            raise ValueError(
                f"API returned {len(results)} results; "
                f"expected {len(observations)}"
            )

        if not all(isinstance(item, dict) for item in results):
            raise ValueError("API returned an invalid result record")

        return pd.DataFrame(results), [], {
            "success": True,
            "endpoint": endpoint,
            "requested_observations": len(observations),
            "returned_observations": len(results),
            "http_status": response.status_code,
        }

    except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
        status = response.status_code if response is not None else None

        if response is not None:
            detail = response.text.strip()[:1500] or str(exc)
        else:
            detail = str(exc)[:1500]

        error = {
            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            "stage": "api_batch_scoring",
            "http_status": status,
            "error_type": type(exc).__name__,
            "error": detail,
        }

        return pd.DataFrame(), [error], {
            "success": False,
            "endpoint": endpoint,
            "requested_observations": len(observations),
            "returned_observations": 0,
            "http_status": status,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lookback-minutes", type=int, default=75)
    parser.add_argument("--output-minutes", type=int, default=15)
    parser.add_argument("--output-dir", default="/home/ubuntu/v7-iforest-api/logs")
    parser.add_argument("--bundle", default="/home/ubuntu/v6-model-api/models/v7/hpc_isolation_forest_v7_per_node_thresholds.joblib")
    parser.add_argument("--step", type=int, default=15, choices=[15])
    parser.add_argument(
        "--score-live",
        action="store_true",
        help="Submit the generated V7 observations to the experimental scoring API",
    )
    parser.add_argument(
        "--api-url",
        default=os.getenv("V7_API_URL", "http://127.0.0.1:8101").rstrip("/"),
    )
    parser.add_argument("--api-timeout", type=float, default=30.0)
    args = parser.parse_args()

    if args.api_timeout <= 0:
        parser.error("--api-timeout must be greater than zero")

    api_key = os.getenv("V7_API_KEY", "").strip()
    if args.score_live and not api_key:
        parser.error(
            "--score-live requires V7_API_KEY in the environment"
        )

    if args.output_minutes < 1:
        parser.error("--output-minutes must be at least 1")
    if args.lookback_minutes < 60 + args.output_minutes:
        parser.error("--lookback-minutes must provide at least 60 minutes of history plus the requested output window")
    if sorted(len(v) for v in ACTIVE_COLLECTORS.values()) != [32, 32, 33, 34]:
        raise RuntimeError("Collector baseline counts do not match the verified V7 inventories")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    now = datetime.now(timezone.utc).timestamp()
    # Fetch through now so a scrape with a small timestamp offset is not lost.
    # The current partial minute is excluded from the one-minute output below.
    end_minute = math.floor(now / 60) * 60
    latest_complete_minute = end_minute - 60
    end = now
    # Reserve 60 previous minutes for diff(60), then 15 complete output
    # minutes. Include one additional 15-second pre-roll sample for counters.
    start = math.floor(
        (latest_complete_minute - (args.lookback_minutes - 1) * 60 - 15) / 15
    ) * 15
    LOG.info("Prometheus: %s", PROM_URL)
    LOG.info("UTC range: %s to %s", datetime.fromtimestamp(start, timezone.utc), datetime.fromtimestamp(end, timezone.utc))

    with requests.Session() as session:
        data = fetch_all(session, start, end, args.step)

    df15 = build_15s_rows(data, start, end)
    start_utc = pd.to_datetime(start, unit="s", utc=True)
    end_utc = pd.to_datetime(latest_complete_minute, unit="s", utc=True)
    minute = minute_aggregate(df15, start_utc, end_utc)
    medians = load_bundle_medians(Path(args.bundle))
    engineered, matrix = build_model_features(minute, medians)
    imputation_audit = {
        "missing_before_fallback": engineered.attrs.get("missing_before_fallback", {}),
        "nonfinite_before_fallback": engineered.attrs.get("nonfinite_before_fallback", {}),
        "final_fallback": "bundle_imputation_medians" if medians else "zero_preview_fallback",
    }

    # Exclude the first 60 minutes from output; they seed one-hour deltas.
    latest_minute = minute["minute_utc"].max()
    first_output_minute = latest_minute - pd.Timedelta(minutes=args.output_minutes - 1)
    keep = engineered["minute_utc"].between(first_output_minute, latest_minute)
    engineered_out = engineered.loc[keep].copy()
    matrix_out = matrix.loc[keep].copy()
    minute_out = minute.loc[keep].copy()
    preview_missing_before_fallback = {
        col: int(engineered_out[col].isna().sum()) for col in FEATURE_COLUMNS
    }
    preview_minute_quality = minute_out.groupby("node_id").agg(
        output_minutes=("minute_utc", "size"),
        minimum_scrapes=("scrape_rows_in_minute", "min"),
        maximum_scrapes=("scrape_rows_in_minute", "max"),
        node_down_minutes=("node_down_in_minute", "sum"),
        minutes_with_scrape_shortfall=("scrape_shortfall_in_minute", lambda s: int((s > 0).sum())),
    ).reset_index()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    scrape_path = output / "v7_scrape_timeline_15s.csv"
    minute_path = output / "v7_minute_features_diagnostic.csv"
    model_path = output / "v7_model_input_preview.csv"
    audit_path = output / "v7_feature_builder_audit.json"

    df15.to_csv(scrape_path, index=False)
    minute.to_csv(minute_path, index=False)
    model_out = pd.concat([
        engineered_out[["node_id", "minute_utc"]].reset_index(drop=True),
        matrix_out.reset_index(drop=True),
    ], axis=1)
    model_out.to_csv(model_path, index=False)

    # Experimental live scoring is opt-in. Preview mode never calls the API.
    scoring_audit = {
        "enabled": False,
        "status": "disabled",
        "attempted_observations": 0,
        "scored_observations": 0,
        "error_count": 0,
    }
    scoring_failed = False

    if args.score_live:
        score_path = output / "v7_live_scores.csv"
        score_error_path = output / "v7_scoring_errors.csv"

        score_results, score_errors, scoring_meta = score_model_input(
            model_out=model_out,
            api_url=args.api_url,
            api_key=api_key,
            timeout=args.api_timeout,
        )

        score_columns = [
            "node_id", "timestamp_utc", "status", "model_version",
            "anomaly_score", "threshold", "is_anomaly",
            "classification", "feature_count",
        ]
        error_columns = [
            "recorded_at_utc", "stage", "http_status",
            "error_type", "error",
        ]

        score_results = score_results.reindex(columns=score_columns)
        score_results.to_csv(score_path, index=False)

        pd.DataFrame(
            score_errors, columns=error_columns
        ).to_csv(score_error_path, index=False)

        scoring_failed = not scoring_meta["success"]

        scoring_audit = {
            "enabled": True,
            "status": "failed" if scoring_failed else "success",
            **scoring_meta,
            "scored_observations": int(len(score_results)),
            "error_count": int(len(score_errors)),
            "anomaly_count": (
                int(score_results["is_anomaly"].sum())
                if not score_results.empty else 0
            ),
            "normal_count": (
                int((~score_results["is_anomaly"].astype(bool)).sum())
                if not score_results.empty else 0
            ),
            "score_file": str(score_path),
            "error_file": str(score_error_path),
        }

    audit = {
        "mode": (
            "experimental_live_scoring"
            if args.score_live
            else "feature_preview_only_no_scoring"
        ),
        "scoring": scoring_audit,
        "prometheus_url": PROM_URL,
        "lookback_minutes": args.lookback_minutes,
        "output_minutes": args.output_minutes,
        "step_seconds": args.step,
        "range_start_utc": start_utc.isoformat(),
        "range_end_utc": end_utc.isoformat(),
        "scrape_rows_15s": int(len(df15)),
        "minute_rows_all_nodes": int(len(minute)),
        "preview_rows": int(len(model_out)),
        "feature_count": len(FEATURE_COLUMNS),
        "feature_order": FEATURE_COLUMNS,
        "collector_baseline_counts": {k: len(v) for k, v in ACTIVE_COLLECTORS.items()},
        "feature_imputation_audit": imputation_audit,
        "preview_missing_before_fallback": preview_missing_before_fallback,
        "minute_quality_by_node_output_window": preview_minute_quality.to_dict(orient="records"),
        "scrape_observed_by_node": df15.groupby("node_id")["scrape_observed"].sum().astype(int).to_dict(),
        "missing_model_values_after_fallback": int(model_out[FEATURE_COLUMNS].isna().sum().sum()),
        "nonfinite_model_values_after_fallback": int((~np.isfinite(model_out[FEATURE_COLUMNS].to_numpy(dtype=float))).sum()),
        "output_files": {
            "scrape_timeline": str(scrape_path),
            "minute_diagnostics": str(minute_path),
            "model_preview": str(model_path),
            **({
                "live_scores": str(output / "v7_live_scores.csv"),
                "scoring_errors": str(output / "v7_scoring_errors.csv"),
            } if args.score_live else {}),
        },
    }
    audit_path.write_text(json.dumps(audit, indent=2, default=str) + "\n", encoding="utf-8")

    LOG.info("Wrote scrape timeline: %s", scrape_path)
    LOG.info("Wrote minute diagnostics: %s", minute_path)
    LOG.info("Wrote 28-feature preview: %s", model_path)
    LOG.info("Wrote audit: %s", audit_path)

    if args.score_live:
        LOG.info(
            "V7 experimental scoring: %d scored, %d errors",
            scoring_audit["scored_observations"],
            scoring_audit["error_count"],
        )
        LOG.info("V7 score output: %s", output / "v7_live_scores.csv")
        if scoring_failed:
            LOG.error(
                "Experimental scoring failed. See %s",
                output / "v7_scoring_errors.csv",
            )
    else:
        LOG.info("V7 API was NOT called (preview-only mode).")

    LOG.info("No V6/V8 services or files were modified.")
    print(json.dumps(audit, indent=2, default=str))
    return 2 if scoring_failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        LOG.exception("V7 feature-builder failed")
        raise
