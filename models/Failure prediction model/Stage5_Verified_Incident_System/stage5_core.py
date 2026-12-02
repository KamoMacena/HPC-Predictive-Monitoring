"""Shared Stage 5 primitives for the HPC incident library.

This module is used by the batch notebook and the optional live capture API.
It deliberately does not classify every alert as a confirmed incident.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
import gzip
import io
import json
import re
import tarfile
import subprocess
import shutil
import tempfile
import sys

import numpy as np
import pandas as pd

PROJECT_YEAR = 2026
NODE_NAMES = {"headnode", "compute001", "compute002", "compute003"}
PROTECTED_SERVICES = (
    "nfs-ganesha", "slurmctld", "slurmdbd", "mysqld", "mysql.service",
    "prometheus", "grafana", "beegfs-mgmtd", "beegfs-meta", "beegfs-storage",
    "beegfs-client", "beegfs-helperd",
)

PREFERRED_FEATURES = [
    "cpu_busy_pct", "cpu_user_pct", "cpu_system_pct", "cpu_iowait_pct", "cpu_steal_pct", "cpu_irq_pct",
    "load1", "load5", "load15", "load1_per_cpu", "load_not_explained_by_cpu",
    "procs_running", "procs_blocked_max", "mem_available_pct", "mem_available_min_pct", "mem_free_pct",
    "swap_used_pct", "disk_read_mb_s", "disk_write_mb_s", "disk_busy_pct", "disk_io_in_progress",
    "root_used_pct", "net_rx_mb_s", "net_tx_mb_s", "net_errors_per_s", "net_drops_per_s",
    "tcp_retrans_per_s", "scrape_seconds_max", "collectors_failing", "shared_mounts_missing",
    "shared_mounts_reporting", "slurm_cpus_allocated", "slurm_jobs_running", "cluster_nodes_busy",
    "slurm_job_count_cluster", "score", "health_index", "health_trend_per_10min",
]

LOG_PATTERNS = [
    ("kernel_panic", re.compile(r"kernel panic|not syncing:|panic - not syncing", re.I)),
    ("oom_kill", re.compile(r"out of memory: killed process|oom-kill:|memory cgroup out of memory|killed process .*total-vm", re.I)),
    ("nfs_unresponsive", re.compile(r"nfs: server .* not responding|stale file handle|nfs.*rpc.*timed out", re.I)),
    ("nfs_recovered", re.compile(r"nfs: server .*\bOK\b", re.I)),
    ("nfs_service_failure", re.compile(r"nfs-ganesha(?:-lock)?\.service:.*(?:failed|exited)|ganesha\.nfsd.*(?:NFS EXIT|failed to start)", re.I)),
    ("filesystem_full", re.compile(r"no space left on device|\bENOSPC\b|remounting filesystem read-only", re.I)),
    ("storage_io_error", re.compile(r"I/O error|Buffer I/O error|blk_update_request|EXT4-fs error|XFS.*(?:error|corrupt)|beegfs.*(?:error|fail|timeout)", re.I)),
    ("hung_task", re.compile(r"blocked for more than \d+ seconds|hung task|task .* blocked", re.I)),
    ("kernel_oops", re.compile(r"\bBUG:|\bOops:|general protection fault|unable to handle kernel", re.I)),
    ("segfault", re.compile(r"segfault at|segmentation fault|core dumped", re.I)),
    ("systemd_service_failure", re.compile(r"(?:\.service: )?(?:Main process exited|Failed with result|Failed to start|entered failed state)", re.I)),
    ("slurm_communication", re.compile(r"unable to contact slurm controller|slurm_msg_sendto|communication connection failure|socket timed out|zero bytes were transmitted", re.I)),
    ("slurm_daemon_error", re.compile(r"(?:slurmd|slurmctld|slurmdbd).*?error:", re.I)),
    ("node_state_change", re.compile(r"node .* (?:down|not responding|unexpectedly rebooted)|reboot: system boot|Linux version", re.I)),
    ("ganesha_service_event", re.compile(r"NFS SERVER INITIALIZED|NFS EXIT: stopping NFS service|NFS Server Now", re.I)),
 ]

_FAST_CLASSIFY_HINTS = (
    "kernel panic", "not syncing", "oom", "out of memory", "killed process", "memory cgroup",
    "nfs", "stale file handle", "rpc", "no space left", "enospc", "read-only", "i/o error",
    "buffer i/o", "ext4-fs", "xfs", "beegfs", "blocked for more than", "hung task", "bug:",
    "oops:", "general protection fault", "unable to handle kernel", "segfault", "segmentation fault",
    "core dumped", "main process exited", "failed with result", "failed to start", "entered failed state",
    "slurm", "communication connection failure", "socket timed out", "zero bytes were transmitted",
    "node ", "reboot: system boot", "linux version", "nfs server initialized", "nfs exit", "nfs server now",
)


def utc_timestamp(value: Any) -> pd.Timestamp:
    """Parse a value as a timezone-aware UTC pandas Timestamp."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    try:
        return pd.to_datetime(value, utc=True, errors="coerce")
    except Exception:
        return pd.NaT


def datetime_series_to_ns(values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return UTC timestamps as int64 nanoseconds plus a validity mask.

    Pandas can preserve the input datetime resolution (for example,
    ``datetime64[us, UTC]``). Calling ``astype("int64")`` on such a Series
    produces microseconds, not nanoseconds. KNN compares these values with
    ``Timestamp.value`` (nanoseconds), so the resolution must be canonical.
    """
    parsed = pd.to_datetime(values, utc=True, errors="coerce")
    if not isinstance(parsed, pd.Series):
        parsed = pd.Series(parsed)

    valid = parsed.notna().to_numpy(dtype=bool)

    # Series.dt.as_unit is available in modern Pandas. Keep the astype fallback
    # for environments where that accessor is not available.
    try:
        parsed_ns = parsed.dt.as_unit("ns")
    except AttributeError:
        parsed_ns = parsed.astype("datetime64[ns, UTC]")

    values_ns = parsed_ns.astype("int64").to_numpy(dtype=np.int64, copy=True)
    return values_ns, valid


def clean_node(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    node = str(value).strip().lower().split(".")[0]
    return node or None


def node_role(node: Any) -> str:
    node = clean_node(node) or "unknown"
    if node == "headnode":
        return "headnode"
    if node.startswith("compute"):
        return "compute"
    return "unknown"


def split_nodes(value: Any) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    raw = str(value).strip()
    if not raw or raw.lower() in {"nan", "none", "none assigned"}:
        return []
    out: list[str] = []
    # First split comma-delimited host groups but preserve Slurm bracket notation.
    for token in re.findall(r"[^,\[]+(?:\[[^\]]*\])?", raw):
        token = token.strip()
        m = re.fullmatch(r"([A-Za-z0-9_-]+)\[([^\]]+)\]", token)
        if not m:
            n = clean_node(token)
            if n:
                out.append(n)
            continue
        prefix, body = m.groups()
        for item in body.split(","):
            item = item.strip()
            if "-" in item:
                lo, hi = item.split("-", 1)
                try:
                    width = max(len(lo), len(hi))
                    out.extend(f"{prefix}{i:0{width}d}" for i in range(int(lo), int(hi) + 1))
                except ValueError:
                    pass
            elif item.isdigit():
                out.append(f"{prefix}{item.zfill(len(item))}")
    # Handle plain comma-separated values not consumed correctly by the expression.
    if not out and "," in raw and "[" not in raw:
        out = [clean_node(x) for x in raw.split(",") if clean_node(x)]
    return list(dict.fromkeys(x for x in out if x))


def classify_message(message: Any, unit: Any = "", source_type: Any = "") -> str | None:
    msg = str(message or "")
    src = str(source_type or "").lower()
    stage0_map = {
        "out_of_memory_kill": "oom_kill", "shared_drive_lost": "nfs_unresponsive",
        "shared_drive_server_failed": "nfs_service_failure", "service_failed": "systemd_service_failure",
        "disk_full": "filesystem_full", "storage_error": "storage_io_error",
        "hung_task": "hung_task", "crash": "segfault", "slurm_comm_error": "slurm_communication",
        "slurm_error": "slurm_daemon_error",
    }
    if src in stage0_map:
        return stage0_map[src]
    low = msg.lower()
    low_unit = str(unit or "").lower()
    if not any(hint in low or hint in low_unit for hint in _FAST_CLASSIFY_HINTS):
        return None
    for label, rx in LOG_PATTERNS:
        if rx.search(msg) or (unit and rx.search(str(unit))):
            return label
    return None


def _journal_message(value: Any) -> str:
    if isinstance(value, list):
        try:
            return bytes(value).decode("utf-8", "replace")
        except Exception:
            return str(value)
    return str(value or "")


def parse_compute_journals(raw_logs_dir: str | Path) -> pd.DataFrame:
    """Extract only structured kernel/OOM details not retained by Stage 0.

    Stage 0 already parses the compute journals into log_events.parquet, including
    shared-drive and Slurm communication messages. Re-reading every such message
    here would duplicate tens of thousands of rows. This supplementary parser
    therefore keeps OOM victim/cgroup fields and high-impact kernel/storage events,
    plus critical records inside protected cluster-service cgroups.
    """
    root = Path(raw_logs_dir)
    records = []
    hints = (b"oom", b"out of memory", b"killed process", b"memory cgroup", b"panic",
             b"not syncing", b"oops", b"general protection fault", b"segfault",
             b"i/o error", b"buffer i/o", b"ext4-fs error", b"xfs", b"beegfs")
    high_priority = (b'"priority": "0"', b'"priority": "1"', b'"priority": "2"', b'"priority": "3"')
    keep_classes = {"oom_kill", "kernel_panic", "kernel_oops", "segfault", "storage_io_error"}
    for path in sorted(root.glob("*_journal.jsonl.gz")):
        node = clean_node(path.name.replace("_journal.jsonl.gz", ""))
        with gzip.open(path, "rb") as fh:
            for raw_line in fh:
                lower = raw_line.lower()
                if not any(token in lower for token in hints) and not any(p in lower for p in high_priority):
                    continue
                try:
                    rec = json.loads(raw_line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                us = rec.get("__REALTIME_TIMESTAMP")
                ts = pd.to_datetime(pd.to_numeric(us, errors="coerce"), unit="us", utc=True, errors="coerce")
                msg = _journal_message(rec.get("MESSAGE"))
                unit = rec.get("_SYSTEMD_UNIT") or ""
                program = rec.get("SYSLOG_IDENTIFIER") or rec.get("_COMM") or ""
                priority = pd.to_numeric(rec.get("PRIORITY"), errors="coerce")
                event_class = classify_message(msg, unit)
                unit_or_cgroup = f"{unit} {rec.get('_SYSTEMD_CGROUP') or ''}".lower()
                protected = any(token in unit_or_cgroup for token in PROTECTED_SERVICES)
                if event_class not in keep_classes:
                    if protected and pd.notna(priority) and priority <= 3:
                        event_class = "protected_service_error"
                    else:
                        continue
                records.append({
                    "timestamp_utc": ts, "node_id": node, "program": str(program), "unit": str(unit),
                    "priority": priority, "message": msg[:1200],
                    "source": "raw_journald", "event_class": event_class,
                    "cgroup": str(rec.get("_SYSTEMD_CGROUP") or ""),
                    "slice": str(rec.get("_SYSTEMD_SLICE") or ""), "process": str(rec.get("_COMM") or ""),
                    "pid": str(rec.get("_PID") or ""), "uid": str(rec.get("_UID") or ""),
                })
    out = pd.DataFrame(records)
    if not out.empty:
        out["_minute"] = pd.to_datetime(out.timestamp_utc, utc=True).dt.floor("min")
        out = out.drop_duplicates(["node_id", "_minute", "unit", "event_class", "message"], keep="first").drop(columns="_minute")
    return out


_SYSLOG_RE = re.compile(r"^(?P<mon>[A-Z][a-z]{2})\s+(?P<day>\d{1,2}) (?P<clock>\d\d:\d\d:\d\d) (?P<host>\S+) (?P<program>[^:\[\s]+)(?:\[\d+\])?: (?P<message>.*)$")
_ISO_SYSLOG_RE = re.compile(r"^(?P<iso>\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:?\d\d)?) (?P<host>\S+) (?P<program>[^:\[\s]+)(?:\[\d+\])?: (?P<message>.*)$")
_GANESHA_RE = re.compile(r"^(?P<date>\d{2}/\d{2}/\d{4}) (?P<clock>\d\d:\d\d:\d\d) : epoch .*?: (?P<host>\S+) : (?P<program>[^ ]+) .*?:(?P<message>.*)$")
_SLURM_RE = re.compile(r"^\[(?P<iso>[^\]]+)\]\s+(?P<message>.*)$")
_MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def _timestamp_from_syslog(line: str, year: int = PROJECT_YEAR) -> tuple[pd.Timestamp, str, str, str] | None:
    m = _SYSLOG_RE.match(line)
    if m:
        g = m.groupdict()
        try:
            ts = pd.Timestamp(year=year, month=_MONTHS[g["mon"]], day=int(g["day"]),
                              hour=int(g["clock"][:2]), minute=int(g["clock"][3:5]), second=int(g["clock"][6:8]), tz="UTC")
        except ValueError:
            return None
        return ts, g["host"], g["program"], g["message"]
    m = _ISO_SYSLOG_RE.match(line)
    if m:
        g = m.groupdict()
        return utc_timestamp(g["iso"]), g["host"], g["program"], g["message"]
    return None


def parse_headnode_varlog_tgz(tgz_path: str | Path, year: int = PROJECT_YEAR,
                              include_syslog: bool = False) -> pd.DataFrame:
    """Parse headnode kernel and Ganesha evidence from the supplied archive.

    Stage 0 already parsed headnode syslog into log_events.parquet. By default this
    function therefore reads only kern.log* (the additional kernel detail) and the
    separate Ganesha logs, avoiding a second pass over the 224 MB syslog. Set
    include_syslog=True only when no Stage 0 log table is available.

    The system `tar` utility is used when present because it streams the large .tgz
    considerably faster than Python's gzip/tarfile path on Windows and Linux.
    """
    path = Path(tgz_path)
    if not path.exists():
        return pd.DataFrame()
    records = []
    with_tar = shutil.which("tar")
    if with_tar:
        listing = subprocess.run([with_tar, "-tzf", str(path)], capture_output=True, text=True, check=True)
        names = [x.strip() for x in listing.stdout.splitlines() if x.strip()]
        members = [n for n in names if ("/kern.log" in n or "/ganesha/ganesha.log" in n
                                        or (include_syslog and "/syslog" in n))]
        def open_member(member_name):
            return subprocess.Popen([with_tar, "-xOzf", str(path), member_name], stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL)
        member_streams = ((name, open_member(name)) for name in members)
    else:
        # Portable fallback for systems without tar. May take longer for large bundles.
        tf = tarfile.open(path, "r:gz")
        members = [m for m in tf.getmembers() if m.isfile() and
                   ("/kern.log" in m.name or "/ganesha/ganesha.log" in m.name
                    or (include_syslog and "/syslog" in m.name))]
        member_streams = ((m.name, tf.extractfile(m)) for m in members)
        tf = tf  # keep archive object alive until streams are consumed

    for member_name, proc_or_stream in member_streams:
        if proc_or_stream is None:
            continue
        proc = proc_or_stream if hasattr(proc_or_stream, "wait") else None
        base_stream = proc.stdout if proc is not None else proc_or_stream
        stream = gzip.GzipFile(fileobj=base_stream) if member_name.endswith(".gz") else base_stream
        try:
            for raw in stream:
                lower = raw.lower()
                if "/ganesha/" not in member_name and not any(token in lower for token in (
                    b"error", b"failed", b"failure", b"critical", b"crit", b"warning", b"warn",
                    b"oom", b"killed", b"panic", b"blocked", b"not responding", b"timed out",
                    b"i/o error", b"no space left", b"read-only", b"ext4-fs", b"xfs", b"beegfs",
                    b"nfs", b"slurm", b"segfault", b"oops", b"general protection fault",
                )):
                    continue
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if "/ganesha/" in member_name:
                    gm = _GANESHA_RE.match(line)
                    if not gm:
                        continue
                    g = gm.groupdict()
                    ts = utc_timestamp(pd.to_datetime(g["date"] + " " + g["clock"], format="%d/%m/%Y %H:%M:%S", errors="coerce"))
                    ganesha_message = (g["program"] + ": " + g["message"]).strip()
                    if not (classify_message(ganesha_message, "nfs-ganesha.service") or re.search(r":(?:WARN|CRIT|MAJ|FATAL|ERROR)\s*:", line, re.I)):
                        continue
                    records.append({"timestamp_utc": ts, "node_id": "headnode", "program": "ganesha.nfsd",
                                    "unit": "nfs-ganesha.service", "priority": np.nan,
                                    "message": ganesha_message[:1200], "source": "headnode_ganesha_log",
                                    "event_class": classify_message(ganesha_message, "nfs-ganesha.service"),
                                    "cgroup": "/system.slice/nfs-ganesha.service", "slice": "system.slice",
                                    "process": "ganesha.nfsd", "pid": "", "uid": ""})
                else:
                    parsed = _timestamp_from_syslog(line, year=year)
                    if not parsed:
                        continue
                    ts, host, program, message = parsed
                    if clean_node(host) != "headnode":
                        continue
                    unit = "nfs-ganesha.service" if "ganesha" in program.lower() else ("kernel" if program.lower() == "kernel" else program)
                    if classify_message(message, unit) is None and not re.search(r"\b(?:error|failed|failure|critical|crit|warning|warn|oom|killed)\b", message, re.I):
                        continue
                    records.append({"timestamp_utc": ts, "node_id": "headnode", "program": program, "unit": unit,
                                    "priority": np.nan, "message": message[:1200], "source": "headnode_varlog",
                                    "event_class": classify_message(message, unit),
                                    "cgroup": "", "slice": "", "process": program, "pid": "", "uid": ""})
        finally:
            if stream is not base_stream:
                stream.close()
            if proc is not None:
                if proc.stdout:
                    proc.stdout.close()
                proc.wait()
            else:
                base_stream.close()
    if not with_tar:
        tf.close()
    return pd.DataFrame(records)


def parse_slurm_daemon_logs(extra_dir: str | Path) -> pd.DataFrame:
    """Read Stage 0's controller/daemon text logs as correlated operational context."""
    root = Path(extra_dir)
    records = []
    paths = [root / "slurmctld_headnode.log"] + [root / f"slurmd_{n}.log" for n in ("compute001", "compute002", "compute003")]
    for path in paths:
        if not path.exists():
            continue
        node = "headnode" if path.name.startswith("slurmctld") else path.stem.replace("slurmd_", "")
        with open(path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                lower = line.lower()
                if not any(token in lower for token in ("error", "failed", "failure", "critical", "warning",
                                                         "down", "drain", "timeout", "unreachable", "not responding",
                                                         "communication", "unable to contact", "zero bytes", "oom", "out of memory")):
                    continue
                m = _SLURM_RE.match(line.strip())
                if not m:
                    continue
                message = m.group("message")
                if classify_message(message, "slurmctld.service" if node == "headnode" else "slurmd.service") is None and not re.search(r"\b(?:error|failed|failure|critical|down|drain|timeout|unreachable)\b", message, re.I):
                    continue
                records.append({"timestamp_utc": utc_timestamp(m.group("iso")), "node_id": node,
                                "program": "slurmctld" if node == "headnode" else "slurmd",
                                "unit": "slurmctld.service" if node == "headnode" else "slurmd.service",
                                "priority": np.nan, "message": message[:1200], "source": "slurm_daemon_log",
                                "event_class": classify_message(message, "slurmctld.service" if node == "headnode" else "slurmd.service"),
                                "cgroup": "", "slice": "", "process": "slurmctld" if node == "headnode" else "slurmd",
                                "pid": "", "uid": ""})
    out = pd.DataFrame(records)
    if not out.empty:
        out["_minute"] = pd.to_datetime(out.timestamp_utc, utc=True).dt.floor("min")
        out = out.drop_duplicates(["node_id", "_minute", "unit", "event_class", "message"], keep="first").drop(columns="_minute")
    return out


def normalise_stage0_logs(df: pd.DataFrame | None) -> pd.DataFrame:
    cols = ["timestamp_utc", "node_id", "program", "unit", "priority", "message", "source", "cgroup", "slice", "process", "pid", "uid", "source_event_type", "event_class"]
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)
    x = df.copy()
    tcol = next((c for c in ["timestamp_utc", "timestamp", "time", "__REALTIME_TIMESTAMP"] if c in x.columns), None)
    ncol = next((c for c in ["node_id", "node", "hostname", "host"] if c in x.columns), None)
    if tcol is None or ncol is None:
        return pd.DataFrame(columns=cols)
    if tcol == "__REALTIME_TIMESTAMP":
        x["timestamp_utc"] = pd.to_datetime(pd.to_numeric(x[tcol], errors="coerce"), unit="us", utc=True, errors="coerce")
    else:
        x["timestamp_utc"] = pd.to_datetime(x[tcol], utc=True, errors="coerce")
    x["node_id"] = x[ncol].map(clean_node)
    x["message"] = x.get("message", x.get("MESSAGE", pd.Series("", index=x.index))).map(_journal_message)
    x["program"] = x.get("program", x.get("SYSLOG_IDENTIFIER", x.get("process", "")))
    x["unit"] = x.get("unit", x.get("_SYSTEMD_UNIT", ""))
    x["priority"] = pd.to_numeric(x.get("priority", x.get("PRIORITY", np.nan)), errors="coerce")
    x["source"] = x.get("source", "stage0_log_events")
    for c in ("cgroup", "slice", "process", "pid", "uid"):
        if c not in x:
            source = {"cgroup": "_SYSTEMD_CGROUP", "slice": "_SYSTEMD_SLICE", "process": "_COMM", "pid": "_PID", "uid": "_UID"}.get(c, c)
            x[c] = x[source] if source in x.columns else ""
    x["source_event_type"] = x.get("event_type", "")
    if "event_class" not in x.columns:
        x["event_class"] = [classify_message(m, u, st) for m, u, st in zip(x.message, x.unit, x.source_event_type)]
    else:
        missing_class = x.event_class.isna() | x.event_class.astype(str).eq("")
        if missing_class.any():
            x.loc[missing_class, "event_class"] = [classify_message(m, u, st) for m, u, st in zip(
                x.loc[missing_class, "message"], x.loc[missing_class, "unit"], x.loc[missing_class, "source_event_type"])]
    return x[cols].dropna(subset=["timestamp_utc", "node_id"]).copy()


def load_all_log_sources(base_dir: str | Path, curated_logs: pd.DataFrame | None = None,
                         include_compute_enrichment: bool = False) -> pd.DataFrame:
    """Combine Stage 0 logs with missing raw headnode and Slurm detail.

    Stage 0 already parses all three compute journald exports and the headnode
    syslog into ``log_events.parquet``. Re-reading those complete compute journals
    in the standard path duplicates tens of thousands of rows and caused a chained
    archive-reader stall in the analysis environment. Therefore the normal Stage 5
    path requires Stage 0's curated log table, then supplements it with only the
    headnode kernel/Ganesha archive and Slurm daemon logs.

    ``include_compute_enrichment=True`` is an optional, slower pass that adds raw
    compute journald cgroup/PID fields for critical kernel events. It is not needed
    for the base pipeline because Stage 0 already retains the event text and node.
    Each raw source is parsed in a short-lived worker process to isolate tar/gzip
    readers and pandas allocations.
    """
    if curated_logs is None or curated_logs.empty:
        raise ValueError("Stage 5 requires Stage 0 curated/log_events.parquet; it supplies compute journals and headnode syslog.")
    base = Path(base_dir)
    raw = base / "raw"
    worker = Path(__file__).with_name("stage5_log_worker.py")
    if not worker.exists():
        raise FileNotFoundError(f"Missing Stage 5 log worker: {worker}")
    sources = ["headnode", "slurm"]
    if include_compute_enrichment:
        sources.append("compute")
    with tempfile.TemporaryDirectory(prefix="stage5_log_chunks_") as tmp_name:
        tmp = Path(tmp_name)
        chunk_paths = []
        for source in sources:
            chunk = tmp / f"{source}.pkl"
            cmd = [sys.executable, str(worker), source, str(raw), str(chunk)]
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            if run.returncode != 0 or not chunk.exists():
                detail = (run.stderr or run.stdout or "no worker output")[-4000:]
                raise RuntimeError(f"Stage 5 {source} log worker failed (exit {run.returncode}): {detail}")
            chunk_paths.append(chunk)
        curated = normalise_stage0_logs(curated_logs)
        if not curated.empty:
            chunk = tmp / "curated_stage0.pkl"
            curated.to_pickle(chunk)
            chunk_paths.append(chunk)
        del curated
        parts = [pd.read_pickle(path) for path in chunk_paths]
    if not parts:
        return pd.DataFrame(columns=["timestamp_utc", "node_id", "program", "unit", "priority", "message", "source", "cgroup", "slice", "process", "pid", "uid", "source_event_type", "event_class"])
    all_logs = pd.concat(parts, ignore_index=True, sort=False)
    del parts
    all_logs["message"] = all_logs.message.fillna("").astype(str).str.slice(0, 1200)
    all_logs["_second"] = all_logs.timestamp_utc.dt.floor("s")
    all_logs = all_logs.drop_duplicates(["node_id", "_second", "message"], keep="first").drop(columns="_second")
    return all_logs.sort_values(["timestamp_utc", "node_id"]).reset_index(drop=True)



def event_family(event_class: Any) -> str:
    x = str(event_class or "unclassified").strip().lower()
    if "nfs" in x or "shared_drive" in x or "ganesha" in x:
        return "shared_storage"
    if "oom" in x or "memory" in x:
        return "memory_pressure"
    if "disk" in x or "filesystem" in x or "storage" in x:
        return "storage_io"
    if "slurm" in x or "communication" in x or "node_state" in x:
        return "cluster_control_or_communication"
    if "kernel" in x or "segfault" in x or "crash" in x or "hung" in x:
        return "kernel_or_process_failure"
    return re.sub(r"[^a-z0-9]+", "_", x).strip("_") or "unclassified"


def _extract_oom_fields(message: str) -> dict[str, str]:
    patterns = {
        "victim_process": r"(?:Killed process \d+ \(([^)]+)\)|task=([^,\s]+))",
        "pid": r"(?:Killed process |pid=)(\d+)",
        "task_memcg": r"task_memcg=([^,\s]+)",
        "cpuset": r"cpuset=([^,\s]+)",
        "job_id": r"(?:job[_-]?|JobId=)(\d+)",
    }
    out = {}
    for key, rx in patterns.items():
        m = re.search(rx, message, re.I)
        if m:
            out[key] = next((g for g in m.groups() if g), m.group(0))
    return out


def expand_slurm_nodelist(value: Any) -> list[str]:
    return split_nodes(value)


def normalise_jobs(jobs: pd.DataFrame | None) -> pd.DataFrame:
    cols = ["job_id", "name", "node_id", "start_utc", "end_utc", "state", "kind", "source", "is_test", "exit_code", "workdir"]
    if jobs is None or jobs.empty:
        return pd.DataFrame(columns=cols)
    x = jobs.copy()
    def col(*names):
        return next((n for n in names if n in x.columns), None)
    idc, namec, nodesc = col("job_id", "JobIDRaw"), col("name", "job_name", "JobName"), col("nodes", "NodeList", "node_list", "node_id")
    startc, endc = col("start_utc", "Start"), col("end_utc", "End")
    if not all([idc, nodesc, startc]):
        raise ValueError(f"Unexpected Stage 0 jobs schema: {list(x.columns)}")
    rows=[]
    for _, r in x.iterrows():
        nodes = split_nodes(r[nodesc])
        if not nodes:
            continue
        st, en = utc_timestamp(r[startc]), utc_timestamp(r[endc]) if endc and pd.notna(r[endc]) else pd.NaT
        kind = str(r.get("kind", "slurm"))
        raw_is_test = r.get("is_test", False)
        if isinstance(raw_is_test, str):
            is_test = raw_is_test.strip().lower() in {"1", "true", "yes", "y"}
        else:
            is_test = bool(raw_is_test) if pd.notna(raw_is_test) else False
        if kind in {"stress_test", "injected", "test"}:
            is_test = True
        for node in nodes:
            rows.append({"job_id": str(r[idc]), "name": str(r.get(namec, "")) if namec else "",
                         "node_id": node, "start_utc": st, "end_utc": en,
                         "state": str(r.get("state", "")), "kind": kind,
                         "source": str(r.get("source", "")), "is_test": is_test,
                         "exit_code": str(r.get("exit_code", "")), "workdir": str(r.get("workdir", ""))})
    return pd.DataFrame(rows, columns=cols).dropna(subset=["start_utc"])


def correlate_logs_with_jobs(log_episodes: pd.DataFrame, jobs: pd.DataFrame | None, pad_minutes: int = 5) -> pd.DataFrame:
    jobdf = normalise_jobs(jobs)
    if log_episodes is None or log_episodes.empty:
        return pd.DataFrame()
    rows=[]
    pad=pd.Timedelta(minutes=pad_minutes)
    for _, e in log_episodes.iterrows():
        node=e.node_id; start=utc_timestamp(e.start_utc); end=utc_timestamp(e.end_utc)
        end = start if pd.isna(end) else end
        msgs = str(e.get("messages", ""))
        fields = _extract_oom_fields(msgs)
        job_id_hint = fields.get("job_id")
        on_node=jobdf[jobdf.node_id.eq(node)] if not jobdf.empty else jobdf
        overlapping=on_node[(on_node.start_utc <= end + pad) &
                             (on_node.end_utc.fillna(on_node.start_utc + pd.Timedelta(hours=6)) >= start - pad)] if not on_node.empty else on_node
        exact = overlapping[overlapping.job_id.astype(str).eq(str(job_id_hint))] if job_id_hint and not overlapping.empty else pd.DataFrame()
        test_rows = overlapping[overlapping.is_test] if not overlapping.empty else pd.DataFrame()
        if not exact.empty:
            relation="explicit_job_id"
            suggested="controlled_fault" if bool(exact.iloc[0].is_test) else "workload"
        elif not test_rows.empty:
            relation="overlapping_controlled_test"
            suggested="controlled_fault"
        elif not overlapping.empty:
            relation="overlapping_job_context_only"
            suggested="workload_or_unknown"
        else:
            relation="no_overlapping_job"
            suggested="infrastructure_or_unknown"
        rows.append({"event_id":e.get("event_id"),"node_id":node,"start_utc":start,"end_utc":end,
                     "job_relation":relation,"suggested_scope":suggested,
                     "matched_job_ids":";".join(sorted(set(overlapping.job_id.astype(str)))) if not overlapping.empty else "",
                     "matched_job_names":";".join(sorted(set(overlapping.name.astype(str)))) if not overlapping.empty else "",
                     "overlapping_job_count":int(len(overlapping)),"controlled_test_overlap":bool(len(test_rows)),
                     "explicit_job_id":job_id_hint or "","victim_process":fields.get("victim_process", ""),
                     "task_memcg":fields.get("task_memcg", ""),"cpuset":fields.get("cpuset", "")})
    return pd.DataFrame(rows)


def build_log_episodes(logs: pd.DataFrame, gap_minutes: int = 15) -> pd.DataFrame:
    if logs is None or logs.empty:
        return pd.DataFrame()
    x=logs.copy()
    if "event_class" not in x:
        x["event_class"]=[classify_message(m,u,t) for m,u,t in zip(x.get("message", ""),x.get("unit", ""),x.get("source_event_type", ""))]
    x=x.dropna(subset=["event_class","timestamp_utc","node_id"]).sort_values(["node_id","event_class","timestamp_utc"])
    # Keep OOM victims in protected service cgroups separate from user/session/Slurm
    # victims. Otherwise unrelated OOMs minutes apart could be merged and mislabelled.
    protected_victims = {"ganesha.nfsd", "mysqld", "slurmctld", "slurmdbd", "prometheus", "grafana",
                         "beegfs-mgmtd", "beegfs-meta", "beegfs-storage", "beegfs-client", "beegfs-helperd"}
    def _oom_bucket(row):
        text=(str(row.get("message", "")) + " " + str(row.get("cgroup", ""))).lower()
        fields=_extract_oom_fields(str(row.get("message", "")))
        victim=str(fields.get("victim_process", "")).lower()
        if any(token in text for token in PROTECTED_SERVICES) or victim in protected_victims:
            return "protected_service_cgroup"
        if victim:
            return "oom_victim_" + re.sub(r"[^a-z0-9_.-]+", "_", victim)
        if re.search(r"user\.slice|session-\d+\.scope|job[_-]?\d+|slurmstepd|job\.slice", text, re.I):
            return "user_or_slurm_cgroup"
        return "unattributed_cgroup"
    x["_episode_bucket"] = "default"
    oom_mask = x.event_class.eq("oom_kill")
    oom_rows = x.loc[oom_mask]
    if not oom_rows.empty:
        x.loc[oom_mask, "_episode_bucket"] = [_oom_bucket(r) for _, r in oom_rows.iterrows()]
    records=[]
    for (node, cls, bucket), grp in x.groupby(["node_id","event_class","_episode_bucket"]):
        grp=grp.copy()
        grp["episode_no"]=(grp.timestamp_utc.diff().gt(pd.Timedelta(minutes=gap_minutes))).cumsum()
        for _, ep in grp.groupby("episode_no"):
            messages=ep.message.astype(str).tolist()
            units=sorted(set(str(v) for v in ep.unit if str(v) and str(v)!="nan"))
            cgroups=sorted(set(str(v) for v in ep.cgroup if str(v) and str(v)!="nan")) if "cgroup" in ep else []
            processes=sorted(set(str(v) for v in ep.process if str(v) and str(v)!="nan")) if "process" in ep else []
            text=" | ".join(messages[:12])
            oom=_extract_oom_fields(text) if cls=="oom_kill" else {}
            protected=any(token in (" ".join(units+cgroups+processes+messages)).lower() for token in PROTECTED_SERVICES)
            workload_hint=bool(re.search(r"slurm|job[_ -]?\d+|step[_ -]?\d+|user\.slice|session-\d+\.scope|job\.slice", " ".join(cgroups+messages), re.I))
            # These are suggestions only. No raw log episode is admitted without review.
            if cls in {"kernel_panic","kernel_oops"}:
                suggested="infrastructure"
                rationale="kernel-level failure signature; operator confirmation still required"
            elif cls=="oom_kill" and protected:
                suggested="infrastructure"
                rationale="OOM evidence names a protected cluster service/cgroup"
            elif cls=="oom_kill" and workload_hint:
                suggested="workload"
                rationale="OOM evidence includes user/session/Slurm cgroup hints"
            elif cls=="oom_kill":
                suggested="workload_or_unknown"
                rationale="OOM victim/cgroup is not sufficient to attribute infrastructure impact"
            elif cls in {"nfs_unresponsive","nfs_service_failure","filesystem_full","storage_io_error","slurm_communication","node_state_change"}:
                suggested="infrastructure_or_unknown"
                rationale="cluster/storage service signature; verify scope and impact"
            else:
                suggested="unknown"
                rationale="log signature alone does not establish root cause"
            first,last=ep.timestamp_utc.min(),ep.timestamp_utc.max()
            slug=re.sub(r"[^A-Za-z0-9]+","-",f"{node}-{cls}-{bucket}-{first:%Y%m%dT%H%M%S}Z").strip("-")
            records.append({"event_id":f"LOG-{slug}","node_id":node,"node_role":node_role(node),"event_class":cls,
                            "event_family":event_family(cls),"start_utc":first,"end_utc":last,"log_count":len(ep),
                            "units":";".join(units),"cgroups":";".join(cgroups),"processes":";".join(processes),
                            "victim_process":oom.get("victim_process", ""),"task_memcg":oom.get("task_memcg", ""),
                            "suggested_scope":suggested,"suggestion_rationale":rationale,
                            "verification_status":"pending","scope":"unknown","source":"raw_systemd_kernel_slurm_logs",
                            "messages":text[:4000]})
    return pd.DataFrame(records).sort_values(["start_utc","node_id"]).reset_index(drop=True)


def correlate_log_episodes_with_register(episodes: pd.DataFrame, register: pd.DataFrame, pad_minutes: int = 30) -> tuple[pd.DataFrame,pd.DataFrame]:
    if episodes is None or episodes.empty:
        return pd.DataFrame(), pd.DataFrame()
    known=register.copy() if register is not None else pd.DataFrame()
    matches=[]; unmatched=[]
    pad=pd.Timedelta(minutes=pad_minutes)
    for _, e in episodes.iterrows():
        subset=known[known.node_id.eq(e.node_id)] if not known.empty else known
        if not subset.empty:
            end=e.end_utc if pd.notna(e.end_utc) else e.start_utc
            subset=subset[(subset.start_utc <= end+pad) & (subset.end_utc.fillna(subset.start_utc) >= e.start_utc-pad)]
        if not subset.empty:
            best=subset.assign(_delta=(subset.start_utc-e.start_utc).abs().dt.total_seconds()).sort_values("_delta").iloc[0]
            matches.append({"log_event_id":e.event_id,"incident_id":best.incident_id,"node_id":e.node_id,
                            "log_event_class":e.event_class,"incident_type":best.event_class,
                            "log_start_utc":e.start_utc,"incident_start_utc":best.start_utc,
                            "delta_minutes":round((e.start_utc-best.start_utc).total_seconds()/60,1),
                            "log_count":e.log_count})
        else:
            unmatched.append(e.to_dict())
    return pd.DataFrame(matches), pd.DataFrame(unmatched)


def normalise_incident_register(events: pd.DataFrame | None) -> pd.DataFrame:
    cols=["incident_id","node_id","node_role","event_class","event_family","start_utc","end_utc",
          "verification_status","scope","source","cause","evidence","verification_time_utc","in_readings"]
    if events is None or events.empty:
        return pd.DataFrame(columns=cols)
    x=events.copy()
    rows=[]
    for i,r in x.iterrows():
        kind=str(r.get("kind", "")).strip().lower()
        event_class=str(r.get("type", r.get("event_class", kind or "unclassified"))).strip().lower()
        nodes=split_nodes(r.get("nodes", r.get("node_id", r.get("node", ""))))
        if not nodes: continue
        if pd.notna(r.get("scope", np.nan)) and str(r.get("scope", "")).strip(): scope=str(r.scope).strip().lower()
        else: scope={"real":"infrastructure","injected":"controlled_fault","maintenance":"maintenance","workload":"workload"}.get(kind,"unknown")
        if pd.notna(r.get("verification_status", np.nan)) and str(r.get("verification_status", "")).strip(): status=str(r.verification_status).strip().lower()
        else: status={"real":"confirmed","injected":"confirmed_test","maintenance":"confirmed","workload":"confirmed"}.get(kind,"pending")
        start=utc_timestamp(r.get("start_utc", r.get("start")))
        end=utc_timestamp(r.get("end_utc", r.get("end")))
        vtime=utc_timestamp(r.get("verification_time_utc"))
        for node in nodes:
            rows.append({"incident_id":str(r.get("incident_id",r.get("event_id",f"EVENT-{i+1:05d}"))),"node_id":node,
                         "node_role":node_role(node),"event_class":event_class,"event_family":event_family(event_class),
                         "start_utc":start,"end_utc":end,"verification_status":status,"scope":scope,
                         "source":str(r.get("source","stage0_incidents")),"cause":str(r.get("cause",event_class.replace("_"," "))),
                         "evidence":str(r.get("notes",r.get("evidence",""))),"verification_time_utc":vtime,
                         "in_readings":bool(r.get("in_readings",True)) if pd.notna(r.get("in_readings",True)) else True})
    out=pd.DataFrame(rows,columns=cols)
    return out.dropna(subset=["start_utc"]).drop_duplicates(["incident_id","node_id"],keep="last")


def _slope(series: pd.Series, times: pd.Series) -> float:
    vals=pd.to_numeric(series,errors="coerce")
    t=pd.to_datetime(times,utc=True,errors="coerce")
    good=vals.notna() & t.notna()
    if int(good.sum())<3: return float("nan")
    x=(t[good]-t[good].min()).dt.total_seconds().to_numpy()/60.0
    if np.ptp(x)<=0: return float("nan")
    return float(np.polyfit(x,vals[good].to_numpy(dtype=float),1)[0])


def window_signature(window: pd.DataFrame, features: list[str], prefix: str) -> dict[str,float]:
    """Summary signature: robust levels, high-tail and trend for the requested window."""
    result={}
    if window is None or window.empty:
        for f in features:
            for stat in ("median","p95","min","max","slope"):
                result[f"{prefix}__{f}__{stat}"]=float("nan")
        return result
    for feature in features:
        if feature not in window:
            vals=pd.Series(dtype=float)
        else:
            vals=pd.to_numeric(window[feature],errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
        key=f"{prefix}__{feature}"
        if vals.empty:
            stats={"median":np.nan,"p95":np.nan,"min":np.nan,"max":np.nan,"slope":np.nan}
        else:
            stats={"median":float(vals.median()),"p95":float(vals.quantile(.95)),"min":float(vals.min()),
                   "max":float(vals.max()),"slope":_slope(window.loc[vals.index,feature],window.loc[vals.index,"timestamp_utc"])}
        for stat,value in stats.items(): result[f"{key}__{stat}"]=value
    return result


def build_event_signature(
    telemetry: pd.DataFrame,
    node: str,
    anchor_utc: Any,
    features: list[str],
    pre_minutes: int = 180,
    post_minutes: int = 30,
    min_pre_rows: int = 60,
    min_post_rows: int = 10,
    include_context: bool = True
) -> dict[str, Any]:
    anchor=utc_timestamp(anchor_utc)
    w=telemetry[telemetry.node_id.eq(clean_node(node)) &
                telemetry.timestamp_utc.between(anchor-pd.Timedelta(minutes=pre_minutes),anchor+pd.Timedelta(minutes=post_minutes),inclusive="left")].copy()
    present_col="telemetry_present_norm" if "telemetry_present_norm" in w else "telemetry_present"
    if present_col in w:
        w=w[w[present_col].fillna(False).astype(bool)]
    pre=w[(w.timestamp_utc>=anchor-pd.Timedelta(minutes=pre_minutes)) & (w.timestamp_utc<anchor)]
    post=w[(w.timestamp_utc>=anchor) & (w.timestamp_utc<anchor+pd.Timedelta(minutes=post_minutes))]
    pre_sig=window_signature(pre,features,"pre")
    post_sig=window_signature(post,features,"post")
    deltas={}
    for f in features:
        a=pd.to_numeric(pre[f],errors="coerce").median() if f in pre else np.nan
        b=pd.to_numeric(post[f],errors="coerce").median() if f in post else np.nan
        deltas[f"change__{f}__post_minus_pre"]=float(b-a) if pd.notna(a) and pd.notna(b) else float("nan")
    full={**pre_sig,**post_sig,**deltas}
    post_sufficient = bool(len(post) >= min_post_rows)
    # A full-window fingerprint requires all expected minute slots; a partial post-window
    # is preserved in the evidence, but is not compared with complete historical windows.
    post_complete = bool(len(post) >= post_minutes)
    context_window = None

    if include_context:
        context_window = w.assign(
            relative_minute=(
                (w.timestamp_utc - anchor).dt.total_seconds() / 60
            )
        ).to_dict("records")
    return {
    "anchor_utc": anchor.isoformat(),
    "pre_signature": pre_sig,
    "post_signature": post_sig,
    "full_signature": full,
    "pre_rows": int(len(pre)),
    "post_rows": int(len(post)),
    "pre_complete": bool(len(pre) >= min_pre_rows),
    "post_sufficient": post_sufficient,
    "post_complete": post_complete,
    "window_rows": int(len(w)),
    "context_window": context_window
}


def _robust_distance(query: dict[str,Any], candidate: dict[str,Any], scale: dict[str,float]) -> float:
    diffs=[]
    for key, med_scale in scale.items():
        a=pd.to_numeric(pd.Series([query.get(key)]),errors="coerce").iloc[0]
        b=pd.to_numeric(pd.Series([candidate.get(key)]),errors="coerce").iloc[0]
        if pd.notna(a) and pd.notna(b): diffs.append(((float(a)-float(b))/med_scale)**2)
    if not diffs: return float("inf")
    return float(np.sqrt(np.mean(diffs)))

def prepare_knn_library(library: pd.DataFrame | None) -> dict[str, Any]:
    """Prepare verified historical fingerprints for repeated KNN retrieval.

    The prepared representation stores parsed signatures and numeric matrices
    once. It also normalises availability timestamps to int64 nanoseconds so
    temporal filtering is resolution-independent across Pandas versions.

    Only explicitly verified infrastructure and controlled-fault records are
    admitted. Workload, maintenance, unknown, pending and false-positive rows
    are deliberately excluded from the matching library.
    """
    input_rows = 0 if library is None else int(len(library))
    original_columns = set() if library is None else set(library.columns)

    if library is None or library.empty:
        return {
            "_stage5_prepared_knn": True,
            "empty": True,
            "columns": original_columns,
            "groups": {},
            "input_rows": input_rows,
            "admitted_rows": 0,
            "excluded_rows": input_rows,
        }

    required = {
        "available_utc", "node_role", "scope", "incident_id",
        "verification_status",
    }
    missing = required - set(library.columns)
    if missing:
        raise ValueError(
            "Fingerprint library is missing required columns: "
            f"{sorted(missing)}. Verification status is required to prevent "
            "unverified candidates from entering KNN retrieval."
        )

    x = library.copy()
    for col in ("node_role", "scope", "verification_status"):
        x[col] = x[col].fillna("").astype(str).str.strip().str.lower()
    x["incident_id"] = x["incident_id"].fillna("").astype(str).str.strip()

    # Scope-specific verification rules. Auto-verified is allowed only when
    # the upstream admission process has explicitly assigned that status.
    verified_by_scope = {
        "infrastructure": {
            "confirmed", "auto_verified", "confirmed_infrastructure"
        },
        "controlled_fault": {
            "confirmed_test", "auto_verified", "confirmed_controlled_test"
        },
    }
    status_allowed = pd.Series(False, index=x.index, dtype=bool)
    for admitted_scope, allowed_statuses in verified_by_scope.items():
        scope_mask = x["scope"].eq(admitted_scope)
        status_allowed.loc[scope_mask] = x.loc[
            scope_mask, "verification_status"
        ].isin(allowed_statuses)

    admitted_mask = (
        x["node_role"].isin({"headnode", "compute"})
        & x["incident_id"].ne("")
        & status_allowed
    )
    x = x.loc[admitted_mask].copy()
    admitted_rows = int(len(x))

    if x.empty:
        return {
            "_stage5_prepared_knn": True,
            "empty": True,
            "columns": original_columns,
            "groups": {},
            "input_rows": input_rows,
            "admitted_rows": 0,
            "excluded_rows": input_rows,
        }

    x["available_utc"] = pd.to_datetime(
        x["available_utc"], utc=True, errors="coerce"
    )

    groups: dict[tuple[str, str, str], dict[str, Any]] = {}

    for (role, scope), part in x.groupby(
        ["node_role", "scope"], dropna=False, sort=False
    ):
        part = (
            part.sort_values(
                "available_utc", kind="mergesort", na_position="last"
            )
            .reset_index(drop=True)
        )

        for signature_mode, signature_col in (
            ("pre", "pre_signature_json"),
            ("full", "full_signature_json"),
        ):
            if signature_col not in part.columns:
                continue

            subset = (
                part.loc[part[signature_col].notna()]
                .reset_index(drop=True)
            )
            if subset.empty:
                continue

            # Parse signatures once. Invalid JSON is represented as an empty
            # signature and will naturally fail the shared-feature minimum.
            signatures: list[dict[str, Any]] = []
            for value in subset[signature_col]:
                try:
                    obj = json.loads(value) if isinstance(value, str) else dict(value)
                    signatures.append(obj if isinstance(obj, dict) else {})
                except (TypeError, ValueError, json.JSONDecodeError):
                    signatures.append({})

            all_keys: set[str] = set()
            for signature in signatures:
                all_keys.update(str(key) for key in signature.keys())
            keys = sorted(all_keys, key=str)
            key_index = {key: index for index, key in enumerate(keys)}

            n_rows = len(signatures)
            n_features = len(keys)
            values = np.full((n_rows, n_features), np.nan, dtype=np.float64)
            present = np.zeros((n_rows, n_features), dtype=bool)

            for row_index, signature in enumerate(signatures):
                for raw_key, raw_value in signature.items():
                    key = str(raw_key)
                    col_index = key_index.get(key)
                    if col_index is None:
                        continue
                    present[row_index, col_index] = True
                    number = pd.to_numeric(raw_value, errors="coerce")
                    if pd.notna(number):
                        number = float(number)
                        if np.isfinite(number):
                            values[row_index, col_index] = number

            available_ns, available_valid = datetime_series_to_ns(
                subset["available_utc"]
            )

            groups[(str(role), str(scope), signature_mode)] = {
                "frame": subset,
                "keys": keys,
                "values": values,
                "present": present,
                "incident_ids": subset["incident_id"].astype(str).to_numpy(),
                "available_ns": available_ns,
                "available_valid": available_valid,
                "threshold_cache": {},
            }

    return {
        "_stage5_prepared_knn": True,
        "empty": admitted_rows == 0,
        "columns": set(x.columns),
        "groups": groups,
        "input_rows": input_rows,
        "admitted_rows": admitted_rows,
        "excluded_rows": input_rows - admitted_rows,
    }

def retrieve_knn(
    query_signature: dict[str, Any],
    library: pd.DataFrame | dict,
    *,
    node_role_filter: str,
    scope_filter: str,
    query_time: Any,
    mode: str = "pre",
    top_k: int = 3,
    min_events_for_threshold: int = 5,
) -> dict[str, Any]:
    """Optimised, time-aware robust KNN over verified historical fingerprints.

    ``library`` may be the source DataFrame or a prepared result from
    :func:`prepare_knn_library`. Prepared libraries reuse parsed signatures,
    numeric arrays and leave-one-incident-out threshold calculations.
    """
    if mode not in {"pre", "full"}:
        raise ValueError("mode must be 'pre' or 'full'")
    if not isinstance(query_signature, dict):
        raise TypeError("query_signature must be a dictionary")
    try:
        top_k = int(top_k)
        min_events_for_threshold = max(2, int(min_events_for_threshold))
    except (TypeError, ValueError) as exc:
        raise ValueError("top_k and min_events_for_threshold must be integers") from exc
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    # Prepare once when a raw DataFrame is supplied; otherwise reuse caller cache.
    if isinstance(library, dict) and library.get("_stage5_prepared_knn") is True:
        prepared = library
    else:
        prepared = prepare_knn_library(library)

    empty_result = {
        "status": "empty_library",
        "matches": [],
        "eligible_incidents": 0,
        "shared_features": 0,
        "threshold": None,
        "mode": mode,
    }
    if prepared.get("empty", True):
        return empty_result

    qt = utc_timestamp(query_time)
    if pd.isna(qt):
        return {**empty_result, "status": "invalid_query_time"}

    signature_col = "pre_signature_json" if mode == "pre" else "full_signature_json"
    if signature_col not in prepared.get("columns", set()):
        return {**empty_result, "status": "missing_signature"}

    group = prepared.get("groups", {}).get(
        (str(node_role_filter).strip().lower(), str(scope_filter).strip().lower(), mode)
    )
    if group is None:
        return {**empty_result, "status": "no_prior_incidents"}

    # Canonicalise the query to nanoseconds. Timestamp.value is an int64 count
    # of nanoseconds even when the original timestamp came from microseconds.
    try:
        qt_ns = int(qt.as_unit("ns").value)
    except AttributeError:
        qt_ns = int(qt.value)

    available_ns = np.asarray(group["available_ns"], dtype=np.int64)
    available_valid = np.asarray(group["available_valid"], dtype=bool)
    if len(available_ns) != len(available_valid):
        raise RuntimeError("Prepared KNN availability arrays have inconsistent lengths")

    # Historical records are usable only once available_utc has passed. The
    # notebook/API set available_utc to max(end_utc + 30m, verification time).
    eligible_mask = available_valid & (available_ns <= qt_ns)
    eligible_idx = np.flatnonzero(eligible_mask)
    if eligible_idx.size == 0:
        return {**empty_result, "status": "no_prior_incidents"}

    incident_ids = group["incident_ids"][eligible_idx]
    unique_events = len(set(incident_ids.tolist()))

    # Determine dimensions shared by every eligible fingerprint and the query.
    query: dict[str, float] = {}
    for key, value in query_signature.items():
        numeric = pd.to_numeric(value, errors="coerce")
        query[str(key)] = float(numeric) if pd.notna(numeric) and np.isfinite(float(numeric)) else np.nan
    query_keys = set(query)

    common_features = group["present"][eligible_idx].all(axis=0)
    scale_columns: list[int] = []
    scales_list: list[float] = []
    feature_names: list[str] = []

    for column_index, key in enumerate(group["keys"]):
        if not common_features[column_index] or key not in query_keys:
            continue
        query_value = query[key]
        if not np.isfinite(query_value):
            continue

        feature_values = group["values"][eligible_idx, column_index]
        feature_values = feature_values[np.isfinite(feature_values)]
        if feature_values.size < 2:
            continue

        iqr = float(np.quantile(feature_values, 0.75) - np.quantile(feature_values, 0.25))
        if not np.isfinite(iqr) or iqr <= 1e-9:
            iqr = float(np.std(feature_values, ddof=0))
        if not np.isfinite(iqr) or iqr <= 1e-9:
            continue

        scale_columns.append(column_index)
        scales_list.append(iqr)
        feature_names.append(key)

    if len(scale_columns) < 5:
        return {
            "status": "insufficient_shared_features",
            "matches": [],
            "eligible_incidents": int(unique_events),
            "shared_features": len(scale_columns),
            "threshold": None,
            "mode": mode,
        }

    scale_columns_array = np.asarray(scale_columns, dtype=np.int64)
    scales = np.asarray(scales_list, dtype=np.float64)
    historical_values = group["values"][eligible_idx][:, scale_columns_array]

    medians = np.nanmedian(historical_values, axis=0)
    query_values = np.asarray([query[key] for key in feature_names], dtype=np.float64)
    query_filled = np.where(np.isfinite(query_values), query_values, medians)
    historical_filled = np.where(
        np.isfinite(historical_values), historical_values, medians[None, :]
    )

    # Vectorised query-to-historical robust RMS distances.
    normalised_difference = (historical_filled - query_filled[None, :]) / scales[None, :]
    distances = np.sqrt(np.mean(normalised_difference ** 2, axis=1))

    # Leave-one-incident-out calibration. Comparisons against another node row
    # from the same multi-node incident are excluded to avoid self-matching.
    threshold: float | None = None
    if unique_events >= min_events_for_threshold:
        cache_key = (
            eligible_idx.tobytes(),
            tuple(scale_columns),
            scales.tobytes(),
            min_events_for_threshold,
        )
        threshold_cache = group["threshold_cache"]
        if cache_key in threshold_cache:
            threshold = threshold_cache[cache_key]
        else:
            raw = historical_values / scales[None, :]
            valid = np.isfinite(raw)
            z = np.where(valid, raw, 0.0)
            mask = valid.astype(np.float64)
            z_squared = z ** 2

            row_count = len(z)
            nearest = np.full(row_count, np.inf, dtype=np.float64)
            block_size = 128

            for block_start in range(0, row_count, block_size):
                block_end = min(block_start + block_size, row_count)
                z_block = z[block_start:block_end]
                mask_block = mask[block_start:block_end]

                pair_sum = (
                    (z_block ** 2) @ mask.T
                    + mask_block @ z_squared.T
                    - 2.0 * (z_block @ z.T)
                )
                pair_count = mask_block @ mask.T
                pair_sum = np.maximum(pair_sum, 0.0)
                mean_squared = np.full_like(pair_sum, np.inf)
                np.divide(
                    pair_sum,
                    pair_count,
                    out=mean_squared,
                    where=pair_count > 0,
                )
                pair_distances = np.sqrt(mean_squared)

                same_incident = (
                    incident_ids[block_start:block_end, None]
                    == incident_ids[None, :]
                )
                pair_distances[same_incident] = np.inf
                nearest[block_start:block_end] = np.min(pair_distances, axis=1)

            loo_distances = nearest[np.isfinite(nearest)]
            if loo_distances.size >= min_events_for_threshold:
                threshold = float(np.quantile(loo_distances, 0.95))
            threshold_cache[cache_key] = threshold

    # Return at most one neighbour per incident, even if the event affected
    # several compute nodes and therefore has multiple node-level fingerprints.
    order = np.argsort(distances, kind="mergesort")
    selected: list[int] = []
    seen_incidents: set[str] = set()
    for local_index in order:
        incident_id = str(incident_ids[local_index])
        if incident_id in seen_incidents:
            continue
        seen_incidents.add(incident_id)
        selected.append(int(local_index))
        if len(selected) >= top_k:
            break

    if not selected:
        return {
            "status": "no_comparable_incidents",
            "matches": [],
            "eligible_incidents": int(unique_events),
            "shared_features": len(scale_columns),
            "threshold": threshold,
            "mode": mode,
        }

    best_distance = float(distances[selected[0]])
    if threshold is None:
        status = "provisional_nearest_neighbours"
    elif best_distance > threshold:
        status = "no_close_match"
    else:
        status = "matched"

    matches: list[dict[str, Any]] = []
    for local_index in selected:
        row_index = int(eligible_idx[local_index])
        row = group["frame"].iloc[row_index]
        matches.append({
            "incident_id": str(row.get("incident_id", "")),
            "matched_node": str(row.get("node_id", "")),
            "node_role": str(row.get("node_role", "")),
            "event_class": str(row.get("event_class", "")),
            "event_family": str(row.get("event_family", "")),
            "scope": str(row.get("scope", "")),
            "cause": str(row.get("cause", "")),
            "verification_status": str(row.get("verification_status", "")),
            "distance": float(distances[local_index]),
            "available_utc": str(row.get("available_utc", "")),
            "source": str(row.get("source", "")),
        })

    return {
        "status": status,
        "matches": matches,
        "eligible_incidents": int(unique_events),
        "shared_features": len(scale_columns),
        "best_distance": best_distance,
        "threshold": threshold,
        "mode": mode,
    }

def groq_explanation_package(alert: dict[str,Any], infrastructure_matches: dict[str,Any],
                             controlled_matches: dict[str,Any], log_evidence: list[dict[str,Any]] | None=None,
                             job_evidence: list[dict[str,Any]] | None=None) -> dict[str,Any]:
    """Structured facts for the dashboard backend to send to Groq; no API key is used here."""
    return {
        "schema_version":"stage5.groq_context.v1",
        "instructions":("Explain the alert using only supplied facts. Historical similarity is supporting context, not proof. "
                        "Keep infrastructure failures separate from controlled tests and user workload failures. "
                        "If evidence is ambiguous, state that and use low confidence. Do not invent a root cause."),
        "alert":alert,
        "historical_matches":{"infrastructure":infrastructure_matches,"controlled_tests":controlled_matches},
        "log_evidence":log_evidence or [],"job_evidence":job_evidence or [],
        "safety_note":"Do not treat a nearest neighbour as a confirmed cause; cite the event ID and observed evidence.",
    }
