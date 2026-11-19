#!/usr/bin/env python3
"""Live Prometheus -> V6-compatible one-minute features -> LSTM V8 API.

The collector reconstructs raw scrape observations from Prometheus range queries,
converts cumulative counters to per-scrape rates, aggregates four 15-second
observations into one UTC minute, and posts the RawMetrics contract expected by
~/lstm-v8-api/app/schemas.py.

It deliberately fails closed: an incomplete minute is not submitted. The LSTM
API then retains its own consecutive-minute history and resets it on a gap.

Required environment:
  LSTM_V8_API_KEY       API key configured on the LSTM V8 service

Optional environment:
  PROMETHEUS_URL        default http://127.0.0.1:9090
  LSTM_V8_API_URL       default http://127.0.0.1:8000
  LSTM_V8_INSTANCE_MAP JSON mapping Prometheus instance -> node_id
  LSTM_V8_CORE_COUNTS   JSON mapping node_id -> logical core count
  LSTM_V8_INTERFACES    JSON mapping node_id -> physical network interface
  LSTM_V8_LOOKBACK_MINUTES  default 60 (startup backfill)
  LSTM_V8_RANGE_STEP_SECONDS default 5
  LSTM_V8_POLL_SECONDS  default 5
  LSTM_V8_HTTP_TIMEOUT  default 60

Run a single catch-up pass:
  python live_prometheus_pipeline.py --once

Run continuously:
  python live_prometheus_pipeline.py
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

LOGGER = logging.getLogger("lstm_v8_live_pipeline")

PROMETHEUS_URL = os.getenv("PROMETHEUS_URL", "http://127.0.0.1:9090").rstrip("/")
API_URL = os.getenv("LSTM_V8_API_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.getenv("LSTM_V8_API_KEY", "")
HTTP_TIMEOUT = float(os.getenv("LSTM_V8_HTTP_TIMEOUT", "60"))
POLL_SECONDS = float(os.getenv("LSTM_V8_POLL_SECONDS", "5"))
RANGE_STEP_SECONDS = int(os.getenv("LSTM_V8_RANGE_STEP_SECONDS", "5"))
LOOKBACK_MINUTES = int(os.getenv("LSTM_V8_LOOKBACK_MINUTES", "60"))
EXPECTED_SCRAPES_PER_MINUTE = 4
LONG_GAP_SECONDS = 20.0
INTERVAL_ALIGNMENT_TOLERANCE_SECONDS = 0.25
CPU_MODES = {"idle", "iowait", "irq", "nice", "softirq", "steal", "system", "user"}
BUSY_CPU_MODES = {"irq", "nice", "softirq", "steal", "system", "user"}

DEFAULT_INSTANCE_MAP = {
    "10.100.0.198:9100": "compute001",
    "10.100.0.167:9100": "compute002",
    "10.100.0.66:9100": "compute003",
    "127.0.0.1:9100": "headnode",
}
DEFAULT_CORE_COUNTS = {
    "compute001": 8,
    "compute002": 8,
    "compute003": 8,
    "headnode": 4,
}
DEFAULT_INTERFACES = {node: "enp3s0" for node in DEFAULT_CORE_COUNTS}


def _json_env(name: str, default: dict[str, Any]) -> dict[str, Any]:
    raw = os.getenv(name)
    if not raw:
        return dict(default)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{name} must contain valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"{name} must contain a JSON object")
    return value


INSTANCE_TO_NODE = {
    str(k): str(v)
    for k, v in _json_env("LSTM_V8_INSTANCE_MAP", DEFAULT_INSTANCE_MAP).items()
}
CORE_COUNTS = {
    str(k): int(v)
    for k, v in _json_env("LSTM_V8_CORE_COUNTS", DEFAULT_CORE_COUNTS).items()
}
NETWORK_INTERFACES = {
    str(k): str(v)
    for k, v in _json_env("LSTM_V8_INTERFACES", DEFAULT_INTERFACES).items()
}
NODES = sorted(set(INSTANCE_TO_NODE.values()))

# This is the exact feature order read by the trained V8 bundles. The API
# accepts a wider RawMetrics payload, but model_service.py selects these eight.
LSTM_V8_FEATURES = [
    "cpu_utilisation_pct_mean",
    "memory_used_pct_mean",
    "network_rx_mib_s_mean",
    "network_tx_mib_s_mean",
    "disk_read_mib_s_mean",
    "disk_write_mib_s_mean",
    "node_load1_per_core_mean",
    "iowait_pct_mean",
]

# RawMetrics in app/schemas.py requires all of these fields, even though the
# LSTM itself consumes only LSTM_V8_FEATURES above.
API_METRIC_FIELDS = [
    "cpu_utilisation_pct_mean",
    "iowait_pct_mean",
    "memory_used_pct_mean",
    "memory_free_pct_mean",
    "network_rx_mib_s_mean",
    "network_tx_mib_s_mean",
    "tcp_retrans_per_s_mean",
    "disk_read_mib_s_mean",
    "disk_write_mib_s_mean",
    "disk_io_time_pct_sum_mean",
    "disk_io_now_mean",
    "node_load1_per_core_mean",
    "node_load5_per_core_mean",
    "node_load15_per_core_mean",
    "node_procs_running_mean",
    "node_procs_blocked_mean",
    "root_filesystem_used_pct_mean",
]

# source_metric key -> Prometheus selector. Network interface selectors are
# constructed per node below so that the physical NIC is selected explicitly.
BASE_SELECTORS = {
    "cpu_seconds": "node_cpu_seconds_total",
    "mem_total": "node_memory_MemTotal_bytes",
    "mem_available": "node_memory_MemAvailable_bytes",
    "mem_free": "node_memory_MemFree_bytes",
    "network_rx_errors": "node_network_receive_errs_total",
    "network_tx_errors": "node_network_transmit_errs_total",
    "network_rx_drops": "node_network_receive_drop_total",
    "network_tx_drops": "node_network_transmit_drop_total",
    "tcp_retrans": "node_netstat_Tcp_RetransSegs",
    "disk_read": "node_disk_read_bytes_total",
    "disk_write": "node_disk_written_bytes_total",
    "disk_io_time": "node_disk_io_time_seconds_total",
    "disk_io_now": "node_disk_io_now",
    "load1": "node_load1",
    "load5": "node_load5",
    "load15": "node_load15",
    "procs_running": "node_procs_running",
    "procs_blocked": "node_procs_blocked",
    "scrape_duration": "scrape_duration_seconds",
    "up": "up",
    "root_fs_available": 'node_filesystem_avail_bytes{mountpoint="/",fstype="ext4"}',
    "root_fs_size": 'node_filesystem_size_bytes{mountpoint="/",fstype="ext4"}',
}
COUNTER_METRICS = {
    "cpu_seconds",
    "network_rx_bytes",
    "network_tx_bytes",
    "network_rx_errors",
    "network_tx_errors",
    "network_rx_drops",
    "network_tx_drops",
    "tcp_retrans",
    "disk_read",
    "disk_write",
    "disk_io_time",
}
NETWORK_COUNTER_METRICS = {
    "network_rx_bytes",
    "network_tx_bytes",
    "network_rx_errors",
    "network_tx_errors",
    "network_rx_drops",
    "network_tx_drops",
    "tcp_retrans",
}
DISK_COUNTER_METRICS = {"disk_read", "disk_write", "disk_io_time"}


class PipelineError(RuntimeError):
    pass


def _promql_string(value: str) -> str:
    return json.dumps(value)


def _instance_matcher() -> str:
    escaped = [re.escape(instance) for instance in INSTANCE_TO_NODE]
    return "^(?:" + "|".join(escaped) + ")$"


def _network_selector(metric: str) -> str:
    parts = []
    for instance, node in INSTANCE_TO_NODE.items():
        interface = NETWORK_INTERFACES.get(node)
        if not interface:
            raise PipelineError(f"No physical network interface configured for {node}")
        parts.append(
            f'{metric}{{instance={_promql_string(instance)},device={_promql_string(interface)}}}'
        )
    return "(" + " or ".join(parts) + ")"


def build_union_expression() -> str:
    """Return a single labelled vector containing all required raw metrics."""
    instance_re = _promql_string(_instance_matcher())
    selectors: dict[str, str] = {}

    for key, metric in BASE_SELECTORS.items():
        if "{" in metric:
            metric_name, label_block = metric.split("{", 1)
            existing_labels = label_block.rsplit("}", 1)[0]
            selectors[key] = (
                f"{metric_name}{{{existing_labels},instance=~{instance_re}}}"
            )
        else:
            selectors[key] = f"{metric}{{instance=~{instance_re}}}"

    network_metrics = {
        "network_rx_bytes": "node_network_receive_bytes_total",
        "network_tx_bytes": "node_network_transmit_bytes_total",
        "network_rx_errors": "node_network_receive_errs_total",
        "network_tx_errors": "node_network_transmit_errs_total",
        "network_rx_drops": "node_network_receive_drop_total",
        "network_tx_drops": "node_network_transmit_drop_total",
    }
    for key, metric in network_metrics.items():
        selectors[key] = _network_selector(metric)

    selectors["tcp_retrans"] = (
        f'node_netstat_Tcp_RetransSegs{{instance=~{instance_re}}}'
    )

    labelled = []
    for key, selector in selectors.items():
        # source_metric prevents PromQL 'or' from collapsing different metric
        # names that otherwise have identical label sets (e.g. memory gauges).
        labelled.append(
            f'label_replace(({selector}), "source_metric", {_promql_string(key)}, "__name__", ".*")'
        )
    return " or ".join(f"({item})" for item in labelled)


def _label_signature(labels: dict[str, str]) -> tuple[tuple[str, str], ...]:
    # timestamp() may remove __name__; exclude it on both sides of the join.
    return tuple(sorted((str(k), str(v)) for k, v in labels.items() if k != "__name__"))


def _matrix_series(result: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return result if isinstance(result, list) else []


def fetch_prometheus_samples(start: datetime, end: datetime) -> list[dict[str, Any]]:
    """Fetch raw values plus their actual scrape timestamps over a range.

    query_range's outer timestamps are evaluation timestamps. timestamp(vector)
    supplies the underlying Prometheus sample timestamp; joining on it lets us
    deduplicate repeated lookback samples and calculate true scrape intervals.
    """
    if end <= start:
        return []
    if RANGE_STEP_SECONDS <= 0:
        raise PipelineError("LSTM_V8_RANGE_STEP_SECONDS must be positive")

    union = build_union_expression()
    start_epoch = start.timestamp()
    end_epoch = end.timestamp()
    params = {
        "start": f"{start_epoch:.3f}",
        "end": f"{end_epoch:.3f}",
        "step": f"{RANGE_STEP_SECONDS}s",
    }

    session = requests.Session()
    try:
        value_response = session.get(
            f"{PROMETHEUS_URL}/api/v1/query_range",
            params={**params, "query": union},
            timeout=HTTP_TIMEOUT,
        )
        value_response.raise_for_status()
        value_body = value_response.json()
        if value_body.get("status") != "success":
            raise PipelineError(f"Prometheus value query failed: {value_body}")

        timestamp_response = session.get(
            f"{PROMETHEUS_URL}/api/v1/query_range",
            params={**params, "query": f"timestamp(({union}))"},
            timeout=HTTP_TIMEOUT,
        )
        timestamp_response.raise_for_status()
        timestamp_body = timestamp_response.json()
        if timestamp_body.get("status") != "success":
            raise PipelineError(f"Prometheus timestamp query failed: {timestamp_body}")
    finally:
        session.close()

    timestamp_lookup: dict[tuple[tuple[tuple[str, str], ...], float], float] = {}
    timestamp_results = _matrix_series(
        timestamp_body.get("data", {}).get("result", [])
    )
    for series in timestamp_results:
        signature = _label_signature(series.get("metric", {}))
        for eval_timestamp, sample_timestamp in series.get("values", []):
            timestamp_lookup[(signature, round(float(eval_timestamp), 6))] = float(sample_timestamp)

    instance_to_node = INSTANCE_TO_NODE
    output: dict[tuple[Any, ...], dict[str, Any]] = {}
    value_results = _matrix_series(value_body.get("data", {}).get("result", []))
    unmatched_timestamps = 0

    for series in value_results:
        labels = {str(k): str(v) for k, v in series.get("metric", {}).items()}
        metric_key = labels.get("source_metric")
        instance = labels.get("instance")
        node = instance_to_node.get(instance or "")
        if not metric_key or not node:
            continue

        series_labels = tuple(sorted(
            (k, v) for k, v in labels.items()
            if k not in {"__name__", "source_metric", "instance"}
        ))
        signature = _label_signature(labels)

        for eval_timestamp, raw_value in series.get("values", []):
            eval_key = round(float(eval_timestamp), 6)
            sample_timestamp = timestamp_lookup.get((signature, eval_key))
            if sample_timestamp is None:
                unmatched_timestamps += 1
                continue
            value = float(raw_value)
            if not math.isfinite(value):
                continue
            sample_key = (
                node, metric_key, series_labels, round(sample_timestamp, 3)
            )
            output[sample_key] = {
                "node": node,
                "metric": metric_key,
                "labels": dict(series_labels),
                "series": series_labels,
                "timestamp": float(sample_timestamp),
                "value": value,
            }

    if unmatched_timestamps:
        LOGGER.warning(
            "%d Prometheus value samples had no matching sample timestamp; ignored",
            unmatched_timestamps,
        )

    records = list(output.values())
    LOGGER.info(
        "Fetched %d unique scrape samples across %d nodes (range %s to %s)",
        len(records), len(NODES), start.isoformat(), end.isoformat(),
    )
    return records


def _series_records(
    records: list[dict[str, Any]], node: str, metric: str
) -> dict[tuple[tuple[str, str], ...], list[dict[str, Any]]]:
    grouped: dict[tuple[tuple[str, str], ...], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        if row["node"] == node and row["metric"] == metric:
            grouped[row["series"]].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda r: r["timestamp"])
    return grouped


def _nearest_anchor(timestamp: float, anchors: list[float]) -> float | None:
    if not anchors:
        return None
    best = min(anchors, key=lambda anchor: abs(anchor - timestamp))
    if abs(best - timestamp) <= INTERVAL_ALIGNMENT_TOLERANCE_SECONDS:
        return best
    return None


def _counter_rates(
    records: list[dict[str, Any]],
    node: str,
    metric: str,
    minute_start: float,
    minute_end: float,
    anchors: list[float],
) -> dict[float, list[dict[str, Any]]]:
    """Compute per-series counter deltas/rates, preserving reset/gap evidence."""
    result: dict[float, list[dict[str, Any]]] = defaultdict(list)
    grouped = _series_records(records, node, metric)
    for series, rows in grouped.items():
        for previous, current in zip(rows, rows[1:]):
            current_ts = float(current["timestamp"])
            if not (minute_start <= current_ts < minute_end):
                continue
            anchor = _nearest_anchor(current_ts, anchors)
            if anchor is None:
                continue
            dt = current_ts - float(previous["timestamp"])
            delta = float(current["value"]) - float(previous["value"])
            rate = delta / dt if dt > 0 else math.nan
            result[anchor].append({
                "series": series,
                "interval": dt,
                "delta": delta,
                "rate": rate,
            })
    return result


def _gauge_values(
    records: list[dict[str, Any]],
    node: str,
    metric: str,
    anchors: list[float],
) -> dict[float, list[tuple[tuple[tuple[str, str], ...], float]]]:
    result: dict[float, list[tuple[tuple[tuple[str, str], ...], float]]] = defaultdict(list)
    for row in records:
        if row["node"] != node or row["metric"] != metric:
            continue
        anchor = _nearest_anchor(float(row["timestamp"]), anchors)
        if anchor is not None:
            result[anchor].append((row["series"], float(row["value"])))
    return result


def _single_gauge(
    values: dict[float, list[tuple[tuple[tuple[str, str], ...], float]]],
    timestamp: float,
) -> float | None:
    candidates = values.get(timestamp, [])
    if not candidates:
        return None
    # The V6 SQL used MAX(value) when pivoting node-level gauges.
    return max(value for _, value in candidates)


def _sum_gauge(
    values: dict[float, list[tuple[tuple[tuple[str, str], ...], float]]],
    timestamp: float,
) -> float | None:
    candidates = values.get(timestamp, [])
    if not candidates:
        return None
    # Matches the V6 disk_io_now aggregation across devices.
    return sum(value for _, value in candidates)


def _cpu_features_at(
    rates: list[dict[str, Any]], expected_cores: int
) -> tuple[float, float] | None:
    expected_series = expected_cores * len(CPU_MODES)
    if len(rates) != expected_series:
        return None

    resets = [row for row in rates if row["delta"] < 0]
    invalid_intervals = [row for row in rates if row["interval"] <= 0]
    valid = [row for row in rates if row["interval"] > 0 and row["delta"] >= 0]
    if resets or invalid_intervals or len(valid) != expected_series:
        return None

    intervals = [row["interval"] for row in valid]
    if max(intervals) - min(intervals) > INTERVAL_ALIGNMENT_TOLERANCE_SECONDS:
        return None
    if max(intervals) > LONG_GAP_SECONDS:
        return None

    cores: set[int] = set()
    modes: set[str] = set()
    idle_delta = 0.0
    iowait_delta = 0.0
    total_delta = 0.0

    for row in valid:
        labels = dict(row["series"])
        try:
            core = int(labels["cpu"])
            mode = labels["mode"]
        except (KeyError, ValueError):
            return None
        cores.add(core)
        modes.add(mode)
        total_delta += row["delta"]
        if mode == "idle":
            idle_delta += row["delta"]
        elif mode == "iowait":
            iowait_delta += row["delta"]

    if cores != set(range(expected_cores)) or modes != CPU_MODES:
        return None
    if total_delta <= 0:
        return None

    cpu_utilisation = 100.0 * (1.0 - idle_delta / total_delta)
    iowait_pct = 100.0 * iowait_delta / total_delta
    if not (0.0 <= cpu_utilisation <= 100.0 and 0.0 <= iowait_pct <= 100.0):
        return None
    return cpu_utilisation, iowait_pct


def _network_features_at(
    rates_by_metric: dict[str, dict[float, list[dict[str, Any]]]],
    expected_series: dict[str, set[tuple[tuple[str, str], ...]]],
    timestamp: float,
) -> tuple[float, float, float] | None:
    all_expected = sum(len(items) for items in expected_series.values())
    observed = 0
    valid_count = 0
    all_intervals: list[float] = []
    reset_count = 0
    invalid_count = 0

    for metric, series_set in expected_series.items():
        rows = rates_by_metric.get(metric, {}).get(timestamp, [])
        observed += len(rows)
        valid_count += sum(
            1 for row in rows if row["interval"] > 0 and row["delta"] >= 0
        )
        reset_count += sum(1 for row in rows if row["delta"] < 0)
        invalid_count += sum(1 for row in rows if row["interval"] <= 0)
        all_intervals.extend(
            row["interval"] for row in rows if row["interval"] > 0
        )
        # Each metric/label series must contribute exactly one delta at this scrape.
        if len({row["series"] for row in rows}) != len(rows):
            return None
        if len(rows) != len(series_set):
            return None

    if reset_count or invalid_count or observed != all_expected or valid_count != all_expected:
        return None
    if not all_intervals or max(all_intervals) > LONG_GAP_SECONDS:
        return None

    def sum_rate(metric: str) -> float | None:
        rows = rates_by_metric.get(metric, {}).get(timestamp, [])
        if not rows:
            return None
        return sum(row["rate"] for row in rows)

    rx = sum_rate("network_rx_bytes")
    tx = sum_rate("network_tx_bytes")
    retrans = sum_rate("tcp_retrans")
    if rx is None or tx is None or retrans is None:
        return None
    return rx / 1048576.0, tx / 1048576.0, retrans


def _disk_features_at(
    rates_by_metric: dict[str, dict[float, list[dict[str, Any]]]],
    first_delta_time: dict[str, dict[tuple[tuple[str, str], ...], float]],
    timestamp: float,
    io_now_values: dict[float, list[tuple[tuple[tuple[str, str], ...], float]]],
) -> tuple[float, float, float, float] | None:
    expected = sum(
        1
        for metric, series_times in first_delta_time.items()
        for first_time in series_times.values()
        if first_time <= timestamp
    )
    observed_rows: list[dict[str, Any]] = []
    for metric in DISK_COUNTER_METRICS:
        observed_rows.extend(rates_by_metric.get(metric, {}).get(timestamp, []))

    valid_count = sum(
        1 for row in observed_rows if row["interval"] > 0 and row["delta"] >= 0
    )
    reset_count = sum(1 for row in observed_rows if row["delta"] < 0)
    invalid_count = sum(1 for row in observed_rows if row["interval"] <= 0)

    if reset_count or invalid_count or len(observed_rows) != expected or valid_count != expected:
        return None
    intervals = [row["interval"] for row in observed_rows if row["interval"] > 0]
    if intervals and max(intervals) > LONG_GAP_SECONDS:
        return None
    if expected == 0:
        return None

    def total_rate(metric: str) -> float | None:
        rows = rates_by_metric.get(metric, {}).get(timestamp, [])
        if not rows:
            return None
        return sum(row["rate"] for row in rows)

    read_rate = total_rate("disk_read")
    write_rate = total_rate("disk_write")
    io_time_rate = total_rate("disk_io_time")
    io_now = _sum_gauge(io_now_values, timestamp)
    if read_rate is None or write_rate is None or io_time_rate is None or io_now is None:
        return None
    return (
        read_rate / 1048576.0,
        write_rate / 1048576.0,
        100.0 * io_time_rate,
        io_now,
    )


def _root_fs_used_pct_at(
    available_values: dict[float, list[tuple[tuple[tuple[str, str], ...], float]]],
    size_values: dict[float, list[tuple[tuple[tuple[str, str], ...], float]]],
    timestamp: float,
) -> float | None:
    available = {series: value for series, value in available_values.get(timestamp, [])}
    sizes = {series: value for series, value in size_values.get(timestamp, [])}
    percentages = []
    for series in available.keys() & sizes.keys():
        avail = available[series]
        size = sizes[series]
        if size > 0 and 0 <= avail <= size:
            percentages.append(100.0 * avail / size)
    if not percentages:
        return None
    # Matches V6 root_fs aggregation: MAX(100 - available_pct).
    return max(100.0 - value for value in percentages)


def build_minute_observations(
    records: list[dict[str, Any]],
    start: datetime,
    end: datetime,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Recreate valid 15-second features and aggregate complete UTC minutes."""
    start_epoch = start.timestamp()
    end_epoch = end.timestamp()
    observations: list[dict[str, Any]] = []
    skipped: dict[str, int] = defaultdict(int)

    for node in NODES:
        cores = CORE_COUNTS.get(node)
        if not cores or cores <= 0:
            raise PipelineError(f"Invalid logical core count for {node}: {cores}")

        load1_records = _series_records(records, node, "load1")
        anchor_set = {
            round(float(row["timestamp"]), 3)
            for rows in load1_records.values()
            for row in rows
            if start_epoch <= float(row["timestamp"]) < end_epoch
        }
        anchors = sorted(anchor_set)
        if not anchors:
            skipped[f"{node}:no_load1_samples"] += int((end - start).total_seconds() // 60)
            continue

        # Build counter rates for each family; a previous scrape just before
        # start is included by the range query to calculate the first delta.
        counter_metrics = (
            {"cpu_seconds"}
            | NETWORK_COUNTER_METRICS
            | DISK_COUNTER_METRICS
        )
        rates_by_metric: dict[str, dict[float, list[dict[str, Any]]]] = {}
        for metric in counter_metrics:
            raw_rates = _counter_rates(
                records, node, metric, start_epoch, end_epoch, anchors
            )
            rates_by_metric[metric] = {
                anchor: rows for anchor, rows in raw_rates.items()
            }

        # Build network series inventory from the selected physical NIC plus
        # the host TCP retransmission counter, mirroring the V6 counter family.
        expected_network_series: dict[str, set[tuple[tuple[str, str], ...]]] = {}
        for metric in NETWORK_COUNTER_METRICS:
            expected_network_series[metric] = set(
                _series_records(records, node, metric).keys()
            )

        # Disk expected-series lifecycle mirrors the V6 series_lifecycle CTE.
        first_delta_time: dict[str, dict[tuple[tuple[str, str], ...], float]] = {}
        for metric in DISK_COUNTER_METRICS:
            first_delta_time[metric] = {}
            metric_rates = rates_by_metric.get(metric, {})
            for anchor, rows in metric_rates.items():
                for row in rows:
                    series = row["series"]
                    current = first_delta_time[metric].get(series)
                    if current is None or anchor < current:
                        first_delta_time[metric][series] = anchor

        gauges = {
            metric: _gauge_values(records, node, metric, anchors)
            for metric in (
                "mem_total", "mem_available", "mem_free",
                "load1", "load5", "load15", "procs_running",
                "procs_blocked", "scrape_duration", "up",
                "disk_io_now", "root_fs_available", "root_fs_size",
            )
        }

        scrape_rows: dict[float, dict[str, float]] = {}
        for anchor in anchors:
            cpu_rates = rates_by_metric.get("cpu_seconds", {}).get(anchor, [])
            cpu = _cpu_features_at(cpu_rates, cores)
            if cpu is None:
                skipped[f"{node}:cpu_quality"] += 1
                continue

            network = _network_features_at(
                rates_by_metric, expected_network_series, anchor
            )
            if network is None:
                skipped[f"{node}:network_quality"] += 1
                continue

            disk = _disk_features_at(
                rates_by_metric, first_delta_time, anchor, gauges["disk_io_now"]
            )
            if disk is None:
                skipped[f"{node}:disk_quality"] += 1
                continue

            mem_total = _single_gauge(gauges["mem_total"], anchor)
            mem_available = _single_gauge(gauges["mem_available"], anchor)
            mem_free = _single_gauge(gauges["mem_free"], anchor)
            load1 = _single_gauge(gauges["load1"], anchor)
            load5 = _single_gauge(gauges["load5"], anchor)
            load15 = _single_gauge(gauges["load15"], anchor)
            procs_running = _single_gauge(gauges["procs_running"], anchor)
            procs_blocked = _single_gauge(gauges["procs_blocked"], anchor)
            scrape_duration = _single_gauge(gauges["scrape_duration"], anchor)
            node_up = _single_gauge(gauges["up"], anchor)
            root_used = _root_fs_used_pct_at(
                gauges["root_fs_available"], gauges["root_fs_size"], anchor
            )

            required_gauges = [
                mem_total, mem_available, mem_free, load1, load5, load15,
                procs_running, procs_blocked, scrape_duration, node_up, root_used,
            ]
            if any(value is None or not math.isfinite(float(value)) for value in required_gauges):
                skipped[f"{node}:missing_gauge"] += 1
                continue
            if node_up != 1.0:
                skipped[f"{node}:node_not_up"] += 1
                continue
            if mem_total <= 0 or not (0 <= mem_available <= mem_total) or not (0 <= mem_free <= mem_total):
                skipped[f"{node}:invalid_memory"] += 1
                continue
            if not (0 <= root_used <= 100):
                skipped[f"{node}:invalid_root_filesystem"] += 1
                continue

            memory_used_pct = 100.0 * (mem_total - mem_available) / mem_total
            memory_free_pct = 100.0 * mem_free / mem_total
            rx_mib_s, tx_mib_s, tcp_retrans_per_s = network
            disk_read_mib_s, disk_write_mib_s, disk_io_pct, disk_io_now = disk

            row = {
                "cpu_utilisation_pct": cpu[0],
                "iowait_pct": cpu[1],
                "memory_used_pct": memory_used_pct,
                "memory_free_pct": memory_free_pct,
                "network_rx_mib_s": rx_mib_s,
                "network_tx_mib_s": tx_mib_s,
                "tcp_retrans_per_s": tcp_retrans_per_s,
                "disk_read_mib_s": disk_read_mib_s,
                "disk_write_mib_s": disk_write_mib_s,
                "disk_io_time_pct_sum": disk_io_pct,
                "disk_io_now": disk_io_now,
                "node_load1_per_core": load1 / cores,
                "node_load5_per_core": load5 / cores,
                "node_load15_per_core": load15 / cores,
                "node_procs_running": procs_running,
                "node_procs_blocked": procs_blocked,
                "root_filesystem_used_pct": root_used,
                "scrape_duration_seconds": scrape_duration,
            }
            if not all(math.isfinite(float(value)) for value in row.values()):
                skipped[f"{node}:non_finite_feature"] += 1
                continue
            nonnegative_values = [
                value for key, value in row.items()
                if key != "root_filesystem_used_pct"
            ]
            if any(value < 0 for value in nonnegative_values):
                # CPU and memory percentages were range-checked above; the
                # remaining counters/gauges must not be negative.
                skipped[f"{node}:negative_feature"] += 1
                continue
            if not (0 <= row["cpu_utilisation_pct"] <= 100 and 0 <= row["iowait_pct"] <= 100
                    and 0 <= row["memory_used_pct"] <= 100 and 0 <= row["memory_free_pct"] <= 100):
                skipped[f"{node}:percentage_range"] += 1
                continue
            scrape_rows[anchor] = row

        # Each row in hpc_features_1min_v6 is the mean of the available
        # per-scrape features in that UTC minute. For live inference we require
        # all four expected scrapes, avoiding silent/imputed values.
        minute_groups: dict[datetime, list[dict[str, float]]] = defaultdict(list)
        for anchor, row in scrape_rows.items():
            sample_time = datetime.fromtimestamp(anchor, tz=timezone.utc)
            minute_start = sample_time.replace(second=0, microsecond=0)
            minute_groups[minute_start].append(row)

        minute = start
        while minute < end:
            rows = minute_groups.get(minute, [])
            if len(rows) != EXPECTED_SCRAPES_PER_MINUTE:
                skipped[f"{node}:minute_incomplete"] += 1
                minute += timedelta(minutes=1)
                continue

            means = {
                key: statistics.fmean(row[key] for row in rows)
                for key in rows[0]
            }
            metrics = {
                "cpu_utilisation_pct_mean": means["cpu_utilisation_pct"],
                "iowait_pct_mean": means["iowait_pct"],
                "memory_used_pct_mean": means["memory_used_pct"],
                "memory_free_pct_mean": means["memory_free_pct"],
                "network_rx_mib_s_mean": means["network_rx_mib_s"],
                "network_tx_mib_s_mean": means["network_tx_mib_s"],
                "tcp_retrans_per_s_mean": means["tcp_retrans_per_s"],
                "disk_read_mib_s_mean": means["disk_read_mib_s"],
                "disk_write_mib_s_mean": means["disk_write_mib_s"],
                "disk_io_time_pct_sum_mean": means["disk_io_time_pct_sum"],
                "disk_io_now_mean": means["disk_io_now"],
                "node_load1_per_core_mean": means["node_load1_per_core"],
                "node_load5_per_core_mean": means["node_load5_per_core"],
                "node_load15_per_core_mean": means["node_load15_per_core"],
                "node_procs_running_mean": means["node_procs_running"],
                "node_procs_blocked_mean": means["node_procs_blocked"],
                "root_filesystem_used_pct_mean": means["root_filesystem_used_pct"],
            }
            if set(metrics) != set(API_METRIC_FIELDS):
                raise PipelineError("Internal API payload does not match RawMetrics fields")
            if not all(math.isfinite(float(value)) for value in metrics.values()):
                skipped[f"{node}:minute_non_finite"] += 1
                minute += timedelta(minutes=1)
                continue

            observations.append({
                "node_id": node,
                "timestamp_utc": minute.isoformat(),
                "metrics": metrics,
            })
            minute += timedelta(minutes=1)

    observations.sort(key=lambda item: (item["node_id"], item["timestamp_utc"]))
    return observations, dict(skipped)


def _api_headers() -> dict[str, str]:
    if not API_KEY:
        raise PipelineError("LSTM_V8_API_KEY is not set; refusing to send observations")
    return {"X-API-Key": API_KEY}


def api_get(path: str) -> dict[str, Any]:
    response = requests.get(
        f"{API_URL}{path}",
        headers=_api_headers(),
        timeout=HTTP_TIMEOUT,
    )
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, dict):
        raise PipelineError(f"Unexpected API response from {path}")
    return body


def get_api_node_statuses() -> dict[str, dict[str, Any]]:
    ready = requests.get(f"{API_URL}/ready", timeout=HTTP_TIMEOUT)
    ready.raise_for_status()
    ready_body = ready.json()
    if not ready_body.get("loaded"):
        raise PipelineError(f"LSTM V8 API is not ready: {ready_body}")

    result = {}
    for node in NODES:
        result[node] = api_get(f"/nodes/{node}/status")
    return result


def post_observations(observations: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not observations:
        return None
    response = requests.post(
        f"{API_URL}/observations/batch",
        headers=_api_headers(),
        json={"observations": observations},
        timeout=HTTP_TIMEOUT,
    )
    if not response.ok:
        detail = response.text[:2000]
        raise PipelineError(
            f"LSTM V8 API rejected observation batch ({response.status_code}): {detail}"
        )
    body = response.json()
    if not isinstance(body, dict):
        raise PipelineError("Unexpected batch response from LSTM V8 API")
    return body


def _parse_api_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise PipelineError("API returned a timestamp without timezone information")
    parsed = parsed.astimezone(timezone.utc)
    if parsed.second or parsed.microsecond:
        raise PipelineError(f"API timestamp is not minute-aligned: {value}")
    return parsed


def run_once(dry_run: bool = False) -> dict[str, Any]:
    """Catch up each node from its API cursor, or backfill 60 minutes on startup."""
    statuses = get_api_node_statuses()
    now_minute = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    range_end = now_minute  # latest fully completed minute boundary
    oldest_allowed = range_end - timedelta(minutes=LOOKBACK_MINUTES)

    start_by_node: dict[str, datetime] = {}
    for node, status in statuses.items():
        last_timestamp = _parse_api_timestamp(status.get("last_timestamp_utc"))
        next_timestamp = (
            last_timestamp + timedelta(minutes=1)
            if last_timestamp is not None
            else oldest_allowed
        )
        # If the collector/API was offline for a long period, only replay the
        # latest lookback window. The API detects the gap and resets its history.
        start_by_node[node] = max(next_timestamp, oldest_allowed)

    pending_nodes = {
        node: start for node, start in start_by_node.items()
        if start < range_end
    }
    if not pending_nodes:
        return {"sent": 0, "skipped": {}, "message": "No completed minute is waiting for ingestion."}

    range_start = min(pending_nodes.values())

    # Fetch one extra interval before the ingestion boundary.
    # This supplies the previous counter sample needed to calculate
    # the first in-window rate. Pre-roll data is not submitted.
    fetch_start = range_start - timedelta(seconds=RANGE_STEP_SECONDS)
    records = fetch_prometheus_samples(fetch_start, range_end)

    # Keep the original ingestion boundary: only requested minutes
    # are converted into observations.
    observations, skipped = build_minute_observations(
        records, range_start, range_end
    )

    observations = [
        item for item in observations
        if datetime.fromisoformat(item["timestamp_utc"]) >= start_by_node[item["node_id"]]
    ]
    if not observations:
        return {
            "sent": 0,
            "skipped": skipped,
            "message": "No complete four-scrape minute was available; nothing was sent.",
        }

    # Batch order is node_id then timestamp; the API independently sorts the
    # same way and keeps histories isolated per node.
    if dry_run:
        per_node: dict[str, int] = defaultdict(int)
        for item in observations:
            per_node[item["node_id"]] += 1
        LOGGER.info(
            "DRY RUN: would submit %d observations; per-node=%s; skipped=%s",
            len(observations), dict(per_node), skipped,
        )
        LOGGER.info("DRY RUN sample payload (first observation): %s", observations[0])
        return {
            "sent": 0,
            "would_send": len(observations),
            "per_node": dict(per_node),
            "skipped": skipped,
            "message": "Dry run completed; no observations were sent.",
        }

    batch_result = post_observations(observations)
    results = batch_result.get("results", [])
    status_counts: dict[str, int] = defaultdict(int)
    warning_records = []

    for item in results:
        status_counts[str(item.get("status", "unknown"))] += 1

        warning = item.get("warning")
        if isinstance(warning, dict) and warning.get("status") == "scored":
            warning_records.append({
                "node_id": item.get("node_id"),
                "observation_timestamp_utc": item.get("timestamp_utc"),
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                "warning": warning,
            })

    warning_path = os.getenv(
        "LSTM_V8_WARNING_LOG",
        "/home/ubuntu/lstm-v8-api/logs/lstm_v8_warning_scores.jsonl",
    )

    if warning_records:
        os.makedirs(os.path.dirname(warning_path), exist_ok=True)

        with open(warning_path, "a", encoding="utf-8") as warning_file:
            for record in warning_records:
                warning_file.write(
                    json.dumps(record, sort_keys=True, allow_nan=False) + "\n"
                )

        threshold_crossings = sum(
            bool(record["warning"].get("is_warning"))
            for record in warning_records
        )

        LOGGER.info(
            "Recorded %d warning evaluations; threshold crossings=%d; file=%s",
            len(warning_records), threshold_crossings, warning_path,
        )

    LOGGER.info(
        "Submitted %d observations to LSTM V8 API; response statuses=%s; skipped=%s",
        len(observations), dict(status_counts), skipped,
    )
    return {
        "sent": len(observations),
        "status_counts": dict(status_counts),
        "skipped": skipped,
        "message": "Observation batch submitted.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--once", action="store_true",
        help="Perform one catch-up pass and exit instead of running continuously.",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Build and validate payloads without posting them to the API.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if set(NODES) != {"compute001", "compute002", "compute003", "headnode"}:
        LOGGER.warning("Configured nodes differ from the four trained nodes: %s", NODES)
    missing_config = set(NODES) - set(CORE_COUNTS)
    if missing_config:
        raise PipelineError(f"Missing core counts for nodes: {sorted(missing_config)}")
    if RANGE_STEP_SECONDS < 1 or RANGE_STEP_SECONDS > 15:
        raise PipelineError("Use a range step between 1 and 15 seconds")

    LOGGER.info("Prometheus URL: %s", PROMETHEUS_URL)
    LOGGER.info("LSTM V8 API URL: %s", API_URL)
    LOGGER.info("Configured nodes: %s", NODES)
    LOGGER.info("Network interfaces: %s", NETWORK_INTERFACES)
    LOGGER.info("Logical core counts: %s", CORE_COUNTS)
    LOGGER.info("Feature contract: %s", LSTM_V8_FEATURES)

    if args.once:
        result = run_once(dry_run=args.dry_run)
        LOGGER.info("One-shot result: %s", result)
        return 0

    LOGGER.info("Starting continuous collector; polling every %.1f seconds", POLL_SECONDS)
    while True:
        try:
            result = run_once(dry_run=args.dry_run)
            if result.get("sent", 0) == 0:
                LOGGER.info("%s", result.get("message", "No observations sent."))
        except requests.RequestException as exc:
            LOGGER.exception("HTTP error in live collection cycle: %s", exc)
        except PipelineError as exc:
            LOGGER.exception("Pipeline validation error: %s", exc)
        except Exception:
            LOGGER.exception("Unexpected live collection failure")
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        LOGGER.info("Collector interrupted by user")
        raise SystemExit(130)
