"""
hpc_live_core.py - shared pieces for the live failure monitor (Stage 8).

- Builds per-minute readings from raw Prometheus samples with the SAME query and arithmetic as notebook 01.
- Scores them with the saved Stage 1 models, the Stage 2 rules, the Stage 4 projections and the Stage 7 forecast.
- Decides: only "FAILURE LIKELY" when a failure forecaster is high AND independent evidence agrees.

Nothing here talks to the cluster except fetch_raw() (Prometheus HTTP API) and slurm_running() (squeue over SSH).
"""
import json, re, subprocess, urllib.parse, urllib.request
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- constants (must match notebooks 01-07)
NODES = ["headnode", "compute001", "compute002", "compute003"]
COMPUTE = NODES[1:]
NODE_BY_INSTANCE = {"127.0.0.1:9100": "headnode", "10.100.0.198:9100": "compute001",
                    "10.100.0.167:9100": "compute002", "10.100.0.66:9100": "compute003"}
METRICS = [
    "node_cpu_seconds_total", "node_disk_io_now", "node_disk_io_time_seconds_total",
    "node_disk_read_bytes_total", "node_disk_written_bytes_total", "node_filesystem_avail_bytes",
    "node_filesystem_size_bytes", "node_load1", "node_load15", "node_load5",
    "node_memory_MemAvailable_bytes", "node_memory_MemFree_bytes", "node_memory_MemTotal_bytes",
    "node_memory_SwapFree_bytes", "node_memory_SwapTotal_bytes", "node_netstat_Tcp_RetransSegs",
    "node_network_receive_bytes_total", "node_network_receive_drop_total",
    "node_network_receive_errs_total", "node_network_transmit_bytes_total",
    "node_network_transmit_drop_total", "node_network_transmit_errs_total", "node_procs_blocked",
    "node_procs_running", "node_scrape_collector_success", "scrape_duration_seconds", "up",
]
MAIN_NIC, MAIN_DISK = "enp3s0", "vda"
AFTER_JOB_MIN = 15

# Notebook 01, section 2 - copied unchanged, except that it reads a registered table instead of parquet files.
FEATURE_SQL = """
WITH src AS (
  SELECT timestamp AS t, to_timestamp(timestamp) AS ts, node_id, metric, labels, value FROM raw_live
), sel AS (
  SELECT t, ts, node_id, metric, value,
    CASE
      WHEN metric = 'node_cpu_seconds_total' THEN regexp_extract(labels, 'cpu=([^|]+)', 1) || '/' || regexp_extract(labels, 'mode=([^|]+)', 1)
      WHEN metric LIKE 'node_disk_%' OR metric LIKE 'node_network_%' THEN regexp_extract(labels, 'device=([^|]+)', 1)
      WHEN metric LIKE 'node_filesystem_%' THEN regexp_extract(labels, 'mountpoint=([^|]+)', 1) || '|' || regexp_extract(labels, 'fstype=([^|]+)', 1)
      WHEN metric = 'node_scrape_collector_success' THEN regexp_extract(labels, 'collector=([^|]+)', 1)
      ELSE '' END AS series
  FROM src
), keep AS (
  SELECT * FROM sel
  WHERE (metric NOT LIKE 'node_disk_%' OR series = '{disk}')
    AND (metric NOT LIKE 'node_network_%' OR series = '{nic}')
    AND (metric NOT LIKE 'node_filesystem_%' OR series = '/|ext4' OR series LIKE '%|nfs4')
), mm AS (
  SELECT node_id, metric, series, time_bucket(INTERVAL '1 minute', ts) AS minute,
         arg_max(value, t) AS v_last, max(t) AS t_last, avg(value) AS v_avg, max(value) AS v_max, min(value) AS v_min, count(*) AS n
  FROM keep GROUP BY ALL
), lagged AS (
  SELECT *, lag(v_last) OVER w AS pv, lag(t_last) OVER w AS pt
  FROM mm WINDOW w AS (PARTITION BY node_id, metric, series ORDER BY minute)
), rate AS (
  SELECT *, CASE WHEN pv IS NOT NULL AND v_last >= pv AND t_last - pt BETWEEN 1 AND 600 THEN (v_last - pv) / (t_last - pt) END AS r
  FROM lagged
), agg AS (
  SELECT node_id, minute,
    sum(r) FILTER (WHERE metric = 'node_cpu_seconds_total') AS cpu_all,
    sum(r) FILTER (WHERE metric = 'node_cpu_seconds_total' AND series LIKE '%/idle') AS cpu_idle,
    sum(r) FILTER (WHERE metric = 'node_cpu_seconds_total' AND series LIKE '%/user') AS cpu_user,
    sum(r) FILTER (WHERE metric = 'node_cpu_seconds_total' AND series LIKE '%/nice') AS cpu_nice,
    sum(r) FILTER (WHERE metric = 'node_cpu_seconds_total' AND series LIKE '%/system') AS cpu_system,
    sum(r) FILTER (WHERE metric = 'node_cpu_seconds_total' AND series LIKE '%/iowait') AS cpu_iowait,
    sum(r) FILTER (WHERE metric = 'node_cpu_seconds_total' AND series LIKE '%/steal') AS cpu_steal,
    sum(r) FILTER (WHERE metric = 'node_cpu_seconds_total' AND (series LIKE '%/irq' OR series LIKE '%/softirq')) AS cpu_irq,
    count(DISTINCT split_part(series, '/', 1)) FILTER (WHERE metric = 'node_cpu_seconds_total') AS cpu_count,
    avg(v_avg) FILTER (WHERE metric = 'node_load1') AS load1,
    avg(v_avg) FILTER (WHERE metric = 'node_load5') AS load5,
    avg(v_avg) FILTER (WHERE metric = 'node_load15') AS load15,
    avg(v_avg) FILTER (WHERE metric = 'node_procs_running') AS procs_running,
    max(v_max) FILTER (WHERE metric = 'node_procs_blocked') AS procs_blocked_max,
    avg(v_avg) FILTER (WHERE metric = 'node_memory_MemTotal_bytes') AS mem_total,
    avg(v_avg) FILTER (WHERE metric = 'node_memory_MemAvailable_bytes') AS mem_avail,
    min(v_min) FILTER (WHERE metric = 'node_memory_MemAvailable_bytes') AS mem_avail_min,
    avg(v_avg) FILTER (WHERE metric = 'node_memory_MemFree_bytes') AS mem_free,
    avg(v_avg) FILTER (WHERE metric = 'node_memory_SwapTotal_bytes') AS swap_total,
    avg(v_avg) FILTER (WHERE metric = 'node_memory_SwapFree_bytes') AS swap_free,
    sum(r) FILTER (WHERE metric = 'node_disk_read_bytes_total') AS disk_read_bps,
    sum(r) FILTER (WHERE metric = 'node_disk_written_bytes_total') AS disk_write_bps,
    sum(r) FILTER (WHERE metric = 'node_disk_io_time_seconds_total') AS disk_busy_frac,
    avg(v_avg) FILTER (WHERE metric = 'node_disk_io_now') AS disk_io_in_progress,
    avg(v_avg) FILTER (WHERE metric = 'node_filesystem_size_bytes' AND series = '/|ext4') AS root_size,
    avg(v_avg) FILTER (WHERE metric = 'node_filesystem_avail_bytes' AND series = '/|ext4') AS root_avail,
    count(DISTINCT series) FILTER (WHERE metric = 'node_filesystem_size_bytes' AND series LIKE '%|nfs4') AS shared_mounts_reporting,
    sum(r) FILTER (WHERE metric = 'node_network_receive_bytes_total') AS net_rx_bps,
    sum(r) FILTER (WHERE metric = 'node_network_transmit_bytes_total') AS net_tx_bps,
    sum(r) FILTER (WHERE metric IN ('node_network_receive_errs_total', 'node_network_transmit_errs_total')) AS net_errs_ps,
    sum(r) FILTER (WHERE metric IN ('node_network_receive_drop_total', 'node_network_transmit_drop_total')) AS net_drops_ps,
    sum(r) FILTER (WHERE metric = 'node_netstat_Tcp_RetransSegs') AS tcp_retrans_ps,
    max(v_max) FILTER (WHERE metric = 'scrape_duration_seconds') AS scrape_seconds_max,
    min(v_min) FILTER (WHERE metric = 'up') AS up_min,
    max(n) FILTER (WHERE metric = 'up') AS samples,
    count(DISTINCT series) FILTER (WHERE metric = 'node_scrape_collector_success' AND v_min = 0) AS collectors_failing
  FROM rate GROUP BY node_id, minute
)
SELECT * FROM agg ORDER BY node_id, minute
""".replace("{disk}", MAIN_DISK).replace("{nic}", MAIN_NIC)


def minutes_from_raw(raw):
    """Raw samples (timestamp, node_id, metric, labels, value) -> one row per node per minute (notebook 01 build_day)."""
    if raw is None or raw.empty:
        return pd.DataFrame()
    con = duckdb.connect()
    con.register("raw_live", raw[["timestamp", "node_id", "metric", "labels", "value"]])
    d = con.execute(FEATURE_SQL).df()
    con.close()
    if d.empty:
        return d
    d["minute"] = pd.to_datetime(d["minute"], utc=True).dt.tz_localize(None)
    pct = lambda a, b: 100 * a / b.where(b > 0)
    out = pd.DataFrame({"node_id": d.node_id, "timestamp_utc": d.minute})
    out["cpu_count"] = d.cpu_count
    out["cpu_busy_pct"] = 100 - pct(d.cpu_idle, d.cpu_all)
    for k in ["user", "nice", "system", "iowait", "steal", "irq"]:
        out[f"cpu_{k}_pct"] = pct(d[f"cpu_{k}"], d.cpu_all)
    out["load1"], out["load5"], out["load15"] = d.load1, d.load5, d.load15
    out["load1_per_cpu"] = d.load1 / d.cpu_count.where(d.cpu_count > 0)
    out["procs_running"], out["procs_blocked_max"] = d.procs_running, d.procs_blocked_max
    out["mem_available_pct"] = pct(d.mem_avail, d.mem_total)
    out["mem_available_min_pct"] = pct(d.mem_avail_min, d.mem_total)
    out["mem_free_pct"] = pct(d.mem_free, d.mem_total)
    out["mem_total_gb"] = d.mem_total / 1e9
    out["swap_used_pct"] = np.where(d.swap_total.isna(), np.nan, np.where(d.swap_total > 0, pct(d.swap_total - d.swap_free, d.swap_total), 0.0))
    out["disk_read_mb_s"], out["disk_write_mb_s"] = d.disk_read_bps / 1e6, d.disk_write_bps / 1e6
    out["disk_busy_pct"] = (100 * d.disk_busy_frac).clip(upper=100)
    out["disk_io_in_progress"] = d.disk_io_in_progress
    out["root_used_pct"] = 100 - pct(d.root_avail, d.root_size)
    out["root_free_gb"] = d.root_avail / 1e9
    out["shared_mounts_reporting"] = d.shared_mounts_reporting
    out["net_rx_mb_s"], out["net_tx_mb_s"] = d.net_rx_bps / 1e6, d.net_tx_bps / 1e6
    out["net_errors_per_s"], out["net_drops_per_s"], out["tcp_retrans_per_s"] = d.net_errs_ps, d.net_drops_ps, d.tcp_retrans_ps
    out["scrape_seconds_max"], out["up_min"], out["samples"] = d.scrape_seconds_max, d.up_min, d.samples
    out["collectors_failing"] = d.collectors_failing
    return out


# ---------------------------------------------------------------- talking to the cluster
def fetch_raw(url, end_utc, minutes, timeout=60):
    """Raw samples for all METRICS in (end - minutes, end], in ONE request (light on the headnode)."""
    names = "|".join(METRICS)
    query = f'{{__name__=~"{names}",job="node-exporter"}}[{int(minutes)}m]'
    end_epoch = (pd.Timestamp(end_utc) - pd.Timestamp("1970-01-01")).total_seconds()
    params = urllib.parse.urlencode({"query": query, "time": f"{end_epoch:.3f}"})
    with urllib.request.urlopen(f"{url}/api/v1/query?{params}", timeout=timeout) as r:
        body = json.load(r)
    if body.get("status") != "success":
        raise RuntimeError(body.get("error", body))
    ts, nodes, metrics, labels, values = [], [], [], [], []
    for series in body["data"]["result"]:
        lab = series["metric"]
        metric = lab.get("__name__", "")
        lab_text = "|".join(f"{k}={lab[k]}" for k in sorted(lab))
        node = NODE_BY_INSTANCE.get(lab.get("instance", ""), lab.get("instance", "unknown"))
        for t, v in series.get("values", []):
            ts.append(float(t)); nodes.append(node); metrics.append(metric); labels.append(lab_text); values.append(float(v))
    return pd.DataFrame({"timestamp": ts, "node_id": nodes, "metric": metrics, "labels": labels, "value": values})


def expand_nodes(nodelist):
    s = str(nodelist).strip()
    if not s or s in ("None", "None assigned", "nan", "(null)"):
        return []
    out = []
    for part in re.findall(r"[^,\[]+(?:\[[^\]]*\])?", s):
        m = re.match(r"^(\w+?)\[(.+)\]$", part)
        if not m:
            out.append(part); continue
        prefix, body = m.groups()
        for piece in body.split(","):
            a, _, b = piece.partition("-")
            out += [f"{prefix}{i:0{len(a)}d}" for i in range(int(a), int(b or a) + 1)]
    return out


def slurm_running(ssh_target, timeout=20):
    """Running Slurm jobs per compute node via `squeue` over SSH. Returns ({node: (jobs, cpus)}, ok)."""
    if not ssh_target:
        return {}, False
    if ssh_target == "local":                       # running on the cluster itself: call squeue directly
        cmd = ["squeue", "-h", "-t", "R", "-o", "%i|%C|%N"]
    else:
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_target, "squeue -h -t R -o '%i|%C|%N'"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if out.returncode != 0:
            return {}, False
    except Exception:
        return {}, False
    per = {n: [0, 0.0] for n in COMPUTE}
    for line in out.stdout.strip().splitlines():
        parts = line.strip().split("|")
        if len(parts) != 3:
            continue
        nodes = [n for n in expand_nodes(parts[2]) if n in per]
        if not nodes:
            continue
        cpus = float(parts[1] or 0) / len(nodes)
        for n in nodes:
            per[n][0] += 1; per[n][1] += cpus
    return {n: tuple(v) for n, v in per.items()}, True


# ---------------------------------------------------------------- loading what the notebooks saved
def load_artifacts(curated):
    curated = Path(curated)
    s1 = curated / "stage1"
    cfg = json.load(open(s1 / "detector_config.json"))
    models = {(m, a): joblib.load(s1 / f"iforest_{m}_{a}.joblib") for m in ["headnode", "compute"] for a in ["idle", "busy"]}
    rules = json.load(open(curated / "stage2" / "rules_config.json"))["rules"]
    fc_path = curated / "stage7" / "forecast_model.joblib"
    forecast = joblib.load(fc_path) if fc_path.exists() else None
    bands = health_bands(curated, cfg)
    return {"cfg": cfg, "models": models, "rules": rules, "forecast": forecast, "bands": bands}


def health_bands(curated, cfg):
    """Health index bands (median, 95th, 99th of the smoothed score on the alert-line days), as in Stage 1. Cached."""
    cache = Path(curated) / "stage8" / "health_bands.json"
    if cache.exists():
        return json.load(open(cache))
    sm = pd.read_parquet(Path(curated) / "stage1" / "scores_minute.parquet",
                         columns=["node_id", "timestamp_utc", "model", "detector_state", "split", "telemetry_present", "limited_history",
                                  "score", "incident_id", "pre_incident_id", "test_id", "known_issue"]).sort_values(["node_id", "timestamp_utc"])
    sm["smooth"] = np.nan
    for n, g in sm.groupby("node_id"):
        sm.loc[g.index, "smooth"] = g.score.ewm(halflife=f"{cfg['health']['ema_halflife_min']}min", times=g.timestamp_utc).mean().where(g.telemetry_present)
    c = sm[sm.split.eq("calib") & sm.incident_id.isna() & sm.pre_incident_id.isna() & sm.test_id.isna() & ~sm.known_issue & ~sm.limited_history & sm.smooth.notna()]
    fallback = {"unknown": "run_outside_slurm", "run_outside_slurm": "slurm_job", "slurm_job": "after_job", "after_job": "idle"}
    out = {}
    for model in ["headnode", "compute"]:
        out[model] = {}
        for st, line in cfg["alert_lines"][model]["lines"].items():
            s2, v = st, c.loc[c.model.eq(model) & c.detector_state.eq(st), "smooth"]
            while len(v) < 200 and s2 in fallback:
                s2 = fallback[s2]; v = c.loc[c.model.eq(model) & c.detector_state.eq(s2), "smooth"]
            med, p95, p99 = v.quantile([0.5, 0.95, 0.99]).values
            p95 = min(p95, line - 1e-6); p99 = min(max(p99, p95 + 1e-6), line - 1e-7); med = min(med, p95 - 1e-6)
            out[model][st] = [float(med), float(p95), float(p99), float(line)]
    cache.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(cache, "w"), indent=1)
    return out


# ---------------------------------------------------------------- derived columns (notebooks 01, 02, 03, 05, 07)
def full_grid(minutes_df, start, end, slurm_hist=None):
    """Every node x every minute in [start, end], with readings where present, and workload columns."""
    mins = pd.date_range(start, end, freq="min")
    grid = pd.DataFrame([(n, t) for n in NODES for t in mins], columns=["node_id", "timestamp_utc"])
    nm = grid.merge(minutes_df, on=["node_id", "timestamp_utc"], how="left") if len(minutes_df) else grid
    nm["telemetry_present"] = nm.get("samples", pd.Series(np.nan, index=nm.index)).fillna(0) > 0
    for c in ["slurm_jobs_running", "slurm_cpus_allocated", "stress_tests_running"]:
        nm[c] = 0.0
    if slurm_hist is not None and len(slurm_hist):
        sh = slurm_hist.drop_duplicates(["node_id", "timestamp_utc"], keep="last").copy()
        sh["timestamp_utc"] = pd.to_datetime(sh["timestamp_utc"]).astype("datetime64[ns]")     # same type as the grid
        sh[["slurm_jobs_running", "slurm_cpus_allocated"]] = sh[["slurm_jobs_running", "slurm_cpus_allocated"]].astype(float)
        nm["timestamp_utc"] = nm["timestamp_utc"].astype("datetime64[ns]")
        nm = nm.drop(columns=["slurm_jobs_running", "slurm_cpus_allocated"]).merge(sh, on=["node_id", "timestamp_utc"], how="left")
        nm[["slurm_jobs_running", "slurm_cpus_allocated"]] = nm[["slurm_jobs_running", "slurm_cpus_allocated"]].fillna(0)
    return nm.sort_values(["node_id", "timestamp_utc"]).reset_index(drop=True)


def derive(nm, slurm_ok):
    nm = nm.sort_values(["node_id", "timestamp_utc"]).reset_index(drop=True)
    g = nm.groupby("node_id", sort=False)
    # workload (notebook 01 section 6). Without Slurm, a busy compute node (CPU 20%+) counts as 'unknown' activity.
    if slurm_ok:
        ws = np.where(nm.slurm_jobs_running > 0, "slurm_job", "idle")
    else:
        ws = np.where(nm.cpu_busy_pct.fillna(0) >= 20, "unknown", "idle")
    nm["workload_state"] = np.where(nm.node_id.eq("headnode"), "idle", ws)
    rank = {"idle": 0, "unknown": 1, "run_outside_slurm": 2, "slurm_job": 3}
    cc = nm[nm.node_id.isin(COMPUTE)].assign(rank=lambda d: d.workload_state.map(rank))
    cl = cc.groupby("timestamp_utc").agg(slurm_job_count_cluster=("slurm_jobs_running", "sum"), cluster_rank=("rank", "max"),
                                         cluster_nodes_busy=("rank", lambda v: int((v > 0).sum())))
    nm = nm.merge(cl, left_on="timestamp_utc", right_index=True, how="left")
    inv = {v: k for k, v in rank.items()}
    h = nm.node_id.eq("headnode")
    nm.loc[h, "workload_state"] = nm.loc[h, "cluster_rank"].map(inv).fillna("idle")
    nm = nm.drop(columns="cluster_rank")
    nm["cluster_nodes_busy"] = nm.cluster_nodes_busy.fillna(0)
    g = nm.groupby("node_id", sort=False)
    # minutes since the last gap
    run_id = (~nm.telemetry_present).astype(int).groupby(nm.node_id).cumsum()
    nm["minutes_since_gap"] = nm.groupby([nm.node_id, run_id]).cumcount()
    nm.loc[~nm.telemetry_present, "minutes_since_gap"] = 0
    # Stage 1 (notebook 02)
    nm["load_not_explained_by_cpu"] = (nm.load1 - nm.cpu_count * nm.cpu_busy_pct / 100).clip(lower=0)
    mounts = nm.shared_mounts_reporting.where(nm.telemetry_present)
    nm["shared_mounts_missing"] = (mounts.groupby(nm.node_id).transform(lambda s: s.rolling(60, min_periods=1).max()) - mounts).clip(lower=0)
    for c in ["root_used_pct", "mem_available_pct", "mem_available_min_pct", "mem_free_pct"]:
        nm[f"{c}_change_60m"] = nm[c] - g[c].shift(60)
    nm["limited_history"] = nm.minutes_since_gap < 60
    busy = nm.workload_state.ne("idle").astype(int)
    recent = busy.groupby(nm.node_id).transform(lambda x: x.rolling(AFTER_JOB_MIN + 1, min_periods=1).max())
    nm["detector_state"] = nm.workload_state.where(~(nm.workload_state.eq("idle") & recent.eq(1)), "after_job")
    nm["activity"] = np.where(nm.detector_state.eq("idle"), "idle", "busy")
    nm["model"] = np.where(nm.node_id.eq("headnode"), "headnode", "compute")
    # Stage 2 (notebook 03)
    nm["mem_change_60m"] = nm.mem_available_pct_change_60m
    nm["mem_drop_60m"] = -nm.mem_change_60m
    nm["root_change_60m"] = nm.root_used_pct_change_60m
    nm["others_reporting"] = nm.groupby("timestamp_utc").telemetry_present.transform("sum") - nm.telemetry_present.astype(int) > 0
    return nm


def roll_fit_last(y):
    """Slope per minute and steadiness (R²) of a straight line through y (all values must be present)."""
    y = np.asarray(y, dtype=float)
    if len(y) < 3 or np.isnan(y).any():
        return np.nan, np.nan
    t = np.arange(len(y), dtype=float)
    vt, vy = t.var(), y.var()
    cov = ((t - t.mean()) * (y - y.mean())).mean()
    slope = cov / vt
    r2 = (cov ** 2 / (vt * vy)) if vy > 1e-9 else 0.0
    return slope, min(max(r2, 0.0), 1.0)


def rolling_fit(series, w):
    t = pd.Series(np.arange(len(series)), index=series.index, dtype=float)
    my, mt = series.rolling(w, min_periods=w).mean(), t.rolling(w, min_periods=w).mean()
    cov = (t * series).rolling(w, min_periods=w).mean() - mt * my
    vt = (t * t).rolling(w, min_periods=w).mean() - mt ** 2
    vy = (series * series).rolling(w, min_periods=w).mean() - my ** 2
    return cov / vt, (cov ** 2 / (vt * vy)).where(vy > 1e-9, 0).clip(0, 1)


# ---------------------------------------------------------------- scoring
def score_stage1(nm, art, cache):
    """Isolation Forest score, alert line, flag and health index (Stage 1). Scores are cached per node-minute."""
    cfg = art["cfg"]
    nm["score"] = np.nan
    key = list(zip(nm.node_id, nm.timestamp_utc))
    known = np.array([k in cache for k in key])
    if known.any():
        nm.loc[known, "score"] = [cache[k] for k, kn in zip(key, known) if kn]
    todo = ~known & nm.telemetry_present.values & (nm.timestamp_utc < nm.timestamp_utc.max()).values  # last minute may still be filling
    for (model, act), mdl in art["models"].items():
        m = todo & (nm.model.values == model) & (nm.activity.values == act)
        if m.any():
            X = nm.loc[m, cfg["features"][model]].astype(float).fillna(0).values
            s = -mdl.score_samples(X)
            nm.loc[m, "score"] = s
            for k, v in zip(np.array(key, dtype=object)[m], s):
                cache[tuple(k)] = float(v)
    lines = cfg["alert_lines"]
    nm["line"] = [lines[m]["lines"].get(st, lines[m]["lines"]["idle"]) for m, st in zip(nm.model, nm.detector_state)]
    nm["flag"] = nm.score > nm.line
    hl = cfg["health"]["ema_halflife_min"]
    nm["score_smooth"] = np.nan
    for n, gg in nm.groupby("node_id"):
        nm.loc[gg.index, "score_smooth"] = gg.score.ewm(halflife=f"{hl}min", times=gg.timestamp_utc).mean().where(gg.telemetry_present)
    b = art["bands"]
    nm["health_index"] = [np.interp(s, b[m].get(st, b[m]["idle"]), [100, 70, 40, 0]) if pd.notna(s) else np.nan
                          for s, m, st in zip(nm.score_smooth, nm.model, nm.detector_state)]
    # model alert active: 3+ flagged of the last 5 minutes (episodes need 3 flagged minutes, gaps up to 2)
    nm["model_flag"] = nm.groupby("node_id").flag.transform(lambda s: s.astype(float).rolling(5, min_periods=1).sum() >= 3)
    return nm


def rule_conditions(d):
    present = d.telemetry_present
    c = pd.DataFrame(index=d.index)
    c["stuck_waiting"] = present & (d.load_not_explained_by_cpu >= 2) & (d.cpu_busy_pct < 20)
    c["shared_drive_missing"] = present & (d.shared_mounts_missing >= 1) & d.node_id.isin(COMPUTE)
    c["slow_to_answer"] = present & (d.scrape_seconds_max >= 5)
    c["not_reporting"] = ~present & d.others_reporting
    c["memory_low"] = present & (d.mem_available_min_pct < 10)
    c["memory_falling_fast"] = present & (d.mem_change_60m <= -20) & (d.mem_available_pct < 40)
    c["disk_filling_fast"] = present & (d.root_change_60m >= 5)
    c["disk_nearly_full"] = present & (d.root_used_pct >= 90)
    c["memory_thrashing"] = present & (d.disk_read_mb_s >= 20) & (d.cpu_iowait_pct >= 2) & (d.mem_available_min_pct < 20) & d.node_id.isin(COMPUTE)
    return c.fillna(False).astype(bool)


def held(cond, node_ids, min_minutes, gap=2):
    """True where the condition has held for min_minutes (allowing gaps up to `gap`) and is still on (within the gap)."""
    out = pd.Series(False, index=cond.index)
    for n in pd.unique(node_ids):
        idx = cond.index[node_ids == n]
        c = cond.loc[idx].values
        cnt, last_on, run = 0, -10 ** 9, 0
        res = np.zeros(len(c), dtype=bool)
        for i, v in enumerate(c):
            if v:
                run = run + 1 if i - last_on <= gap + 1 else 1
                last_on = i
            elif i - last_on > gap:
                run = 0
            res[i] = run >= min_minutes and i - last_on <= gap
        out.loc[idx] = res
    return out


PROJ = {"disk_full_within_6h": ("disk", 6.0), "disk_full_within_1h": ("disk", 1.0), "memory_out_within_30m": ("memory", 0.5)}


def score_rules_and_projections(nm, art):
    C = rule_conditions(nm)
    for r, spec in art["rules"].items():
        if r in C:
            nm[f"rule_{r}"] = held(C[r], nm.node_id.values, spec["min_minutes"]).values
    # projections (Stage 4): straight lines through the last 60 min (disk) and 15 min (memory), steadiness 0.8
    nm["disk_slope"], nm["disk_steady"], nm["mem_slope"], nm["mem_steady"] = np.nan, np.nan, np.nan, np.nan
    for n, gg in nm.groupby("node_id"):
        s, r = rolling_fit(gg.root_used_pct.astype(float), 60); nm.loc[gg.index, "disk_slope"], nm.loc[gg.index, "disk_steady"] = s, r
        s, r = rolling_fit(gg.mem_available_pct.astype(float), 15); nm.loc[gg.index, "mem_slope"], nm.loc[gg.index, "mem_steady"] = s, r
    nm["disk_left_h"] = np.where(nm.disk_slope > 0, (100 - nm.root_used_pct) / (nm.disk_slope * 60), np.inf)
    nm["mem_left_h"] = np.where(nm.mem_slope < 0, (nm.mem_available_pct - 5).clip(lower=0) / (-nm.mem_slope) / 60, np.inf)
    p = nm.telemetry_present
    nm["proj_disk_full_within_6h"] = held(p & (nm.disk_left_h <= 6) & (nm.disk_steady >= 0.8), nm.node_id.values, 3, 5).values
    nm["proj_disk_full_within_1h"] = held(p & (nm.disk_left_h <= 1) & (nm.disk_steady >= 0.8), nm.node_id.values, 3, 5).values
    nm["proj_memory_out_within_30m"] = held(p & (nm.mem_available_pct > 5) & (nm.mem_left_h <= 0.5) & (nm.mem_steady >= 0.8), nm.node_id.values, 3, 5).values
    return nm


FAM = {"memory_low": "memory", "memory_falling_fast": "memory", "memory_thrashing": "memory", "memory_out_within_30m": "memory",
       "disk_filling_fast": "disk", "disk_nearly_full": "disk", "disk_full_within_6h": "disk", "disk_full_within_1h": "disk",
       "shared_drive_missing": "shared_drive", "stuck_waiting": "shared_drive", "slow_to_answer": "slow", "not_reporting": "slow"}


def score_forecast(nm, art):
    """Stage 7 risk, with the same inputs as notebook 07."""
    fc = art["forecast"]
    nm["risk"], nm["risk_high"], nm["risk_elevated"] = 0.0, np.inf, np.inf
    if fc is None:
        return nm
    g = nm.groupby("node_id", sort=False)
    f = pd.DataFrame(index=nm.index)
    f["mem_available"] = nm.mem_available_pct
    f["mem_lowest_now"] = nm.mem_available_min_pct
    f["mem_lowest_30m"] = g.mem_available_min_pct.transform(lambda s: s.rolling(30, min_periods=5).min())
    for w in [10, 30, 60]:
        f[f"mem_change_{w}m"] = nm.mem_available_pct - g.mem_available_pct.shift(w)
    f["swap_used"] = nm.swap_used_pct
    f["swap_change_30m"] = nm.swap_used_pct - g.swap_used_pct.shift(30)
    f["disk_used"] = nm.root_used_pct
    f["disk_change_60m"] = nm.root_used_pct - g.root_used_pct.shift(60)
    f["disk_change_180m"] = nm.root_used_pct - g.root_used_pct.shift(180)
    f["load_waiting_per_cpu"] = ((nm.load1 - nm.cpu_count * nm.cpu_busy_pct / 100).clip(lower=0) / nm.cpu_count)
    f["cpu_busy"] = nm.cpu_busy_pct
    f["iowait"] = nm.cpu_iowait_pct
    f["blocked"] = nm.procs_blocked_max
    f["slow_to_report_10m"] = g.scrape_seconds_max.transform(lambda s: s.rolling(10, min_periods=1).max())
    f["not_reporting_10m"] = 1 - g.telemetry_present.transform(lambda s: s.astype(float).rolling(10, min_periods=1).mean())
    f["mounts"] = nm.shared_mounts_reporting
    f["mounts_drop_30m"] = (g.shared_mounts_reporting.transform(lambda s: s.rolling(30, min_periods=1).max()) - nm.shared_mounts_reporting).clip(lower=0)
    f["tcp_retrans"] = nm.tcp_retrans_per_s
    f["job_or_test_running"] = (nm.workload_state.isin(["slurm_job", "run_outside_slurm"]) | (nm.stress_tests_running > 0)).astype(float)
    f["model_score_vs_line"] = nm.score - nm.line
    f["health"] = nm.health_index
    f["health_change_30m"] = nm.health_index - g.health_index.shift(30)
    f["is_headnode"] = (nm.node_id == "headnode").astype(float)
    for fam in ["memory", "disk", "shared_drive", "slow"]:
        cols = [f"rule_{r}" for r, v in FAM.items() if v == fam and f"rule_{r}" in nm] + [f"proj_{r}" for r, v in FAM.items() if v == fam and f"proj_{r}" in nm]
        on = nm[cols].any(axis=1).astype(float) if cols else pd.Series(0.0, index=nm.index)
        f[f"rule_{fam}_30m"] = on.groupby(nm.node_id).transform(lambda s: s.rolling(31, min_periods=1).max())
    hn = {"mem_lowest_30m": "hn_mem_lowest_30m", "mem_change_30m": "hn_mem_change_30m", "swap_used": "hn_swap_used",
          "slow_to_report_10m": "hn_slow_to_report_10m", "load_waiting_per_cpu": "hn_load_waiting_per_cpu", "rule_memory_30m": "hn_rule_memory_30m"}
    is_hn = nm.node_id.eq("headnode").values
    hctx = f.loc[is_hn, list(hn)].rename(columns=hn).set_index(nm.timestamp_utc[is_hn].values)
    hctx = hctx[~hctx.index.duplicated()]
    f = f.join(pd.DataFrame(hctx.reindex(nm.timestamp_utc.values).values, columns=hctx.columns, index=f.index))
    for name, m in fc["models"].items():
        on = nm.node_id.isin(m["nodes"]).values
        X = f.loc[on, m["features"]].astype(float).fillna(m["median"])
        nm.loc[on, "risk"] = m["model"].predict_proba(m["scaler"].transform(X))[:, 1]
        nm.loc[on, "risk_high"], nm.loc[on, "risk_elevated"] = m["high"], m["elevated"]
        contrib = m["scaler"].transform(X) * m["model"].coef_[0]
        top = np.argsort(-contrib, axis=1)[:, :3]
        nm.loc[on, "risk_reasons"] = ["; ".join(fc["names"].get(m["features"][j], m["features"][j]) for j in row if contrib[i, j] > 0)
                                      for i, row in enumerate(top)]
    nm["forecast_high"] = held(nm.risk > nm.risk_high, nm.node_id.values, 3, 5).values
    nm["forecast_elevated"] = nm.risk > nm.risk_elevated
    return nm


# ---------------------------------------------------------------- the decision
EVIDENCE = {
    # forecaster: (what it means, the independent evidence that must agree)
    "headnode memory / shared drive (learned)": ("forecast_high", ["model_flag", "rule_memory_low", "rule_memory_falling_fast", "rule_stuck_waiting",
                                                                  "rule_shared_drive_missing", "rule_slow_to_answer", "rule_not_reporting"]),
    "memory running out": ("proj_memory_out_within_30m", ["rule_memory_low", "rule_memory_falling_fast", "rule_memory_thrashing", "model_flag"]),
    "root disk full within the hour": ("proj_disk_full_within_1h", ["rule_disk_filling_fast", "rule_disk_nearly_full", "model_flag"]),
}
ELEVATED_SIGNS = ["forecast_elevated", "proj_disk_full_within_6h", "rule_memory_low", "rule_memory_falling_fast", "rule_disk_filling_fast",
                  "rule_disk_nearly_full", "rule_shared_drive_missing", "rule_stuck_waiting", "rule_not_reporting", "rule_memory_thrashing"]


def decide(row):
    """Level for one node-minute: FAILURE LIKELY (notify) / HIGH / ELEVATED / LOW, with the reasons."""
    likely, high = [], []
    for what, (forecaster, evidence) in EVIDENCE.items():
        if bool(row.get(forecaster, False)):
            agree = [e for e in evidence if bool(row.get(e, False))]
            (likely if agree else high).append((what, agree))
    if likely:
        return "FAILURE LIKELY", likely
    if high:
        return "HIGH", high
    signs = [s for s in ELEVATED_SIGNS if bool(row.get(s, False))]
    if signs:
        return "ELEVATED", [("signs", signs)]
    return "LOW", []


def time_left_text(row):
    t = []
    dl, ml = row.get("disk_left_h", np.inf), row.get("mem_left_h", np.inf)
    if pd.notna(dl) and np.isfinite(dl) and dl <= 24 and row.get("disk_steady", 0) >= 0.8:
        t.append(f"root disk full in ~{dl * 60:.0f} min" if dl < 1 else f"root disk full in ~{dl:.1f} h")
    if pd.notna(ml) and np.isfinite(ml) and ml <= 2 and row.get("mem_steady", 0) >= 0.8:
        t.append(f"memory down to 5% in ~{ml * 60:.0f} min")
    return "; ".join(t)


# ================================================================ chance of failure (shown only when high)
import math

def trend_chance(y, limit, horizon_min, rising=True):
    """Chance that a straight-line trend through y reaches `limit` within horizon_min, allowing for how well the line fits.
    It is a real probability *if the trend carries on*; clean-ups and jobs ending break that assumption."""
    y = np.asarray(y, dtype=float)
    if len(y) < 10 or np.isnan(y).any():
        return np.nan
    # a sudden jump (10+ points in one minute: a job grabbing memory, a big file copied) is a step, not a trend:
    # only the readings after the last jump count, and at least 10 minutes of them are needed
    jumps = np.where(np.abs(np.diff(y)) >= 10)[0]
    if len(jumps):
        y = y[jumps[-1] + 1:]
        if len(y) < 10:
            return 0.0
    t = np.arange(len(y), dtype=float); tb = t.mean(); sxx = ((t - tb) ** 2).sum()
    b = ((t - tb) * (y - y.mean())).sum() / sxx
    res = y - (y.mean() + b * (t - tb))
    se = math.sqrt(max((res ** 2).sum() / (len(y) - 2), 1e-12) / sxx)
    if rising:
        need = (limit - y[-1]) / horizon_min
        z = (need - b) / se
    else:
        need = (limit - y[-1]) / horizon_min          # negative: the fall needed per minute
        z = (b - need) / se
    return min(0.99, 0.5 * math.erfc(z / math.sqrt(2)))   # never 100%: a trend can always stop


def chances_now(nm, art, log_signs, slurm_mem):
    """For the latest minute of each node: a list of predictions (what, chance, horizon, evidence)."""
    out = {}
    last = nm.timestamp_utc.max()
    tr = (art["forecast"] or {}).get("track_record", {})
    for node, g in nm.groupby("node_id"):
        g = g.sort_values("timestamp_utc")
        r = g.iloc[-1]
        preds = []
        if not r.telemetry_present:
            out[node] = preds
            continue
        # 1. root disk full within 6 h: the lower of the 60- and 180-minute trends (must agree)
        p = np.nanmin([trend_chance(g.root_used_pct.values[-w:], 100, 360, True) for w in (60, 180)])
        if pd.notna(p) and p > 0:
            ev = [e for e in ["rule_disk_filling_fast", "rule_disk_nearly_full", "proj_disk_full_within_6h", "model_flag"] if bool(r.get(e, False))]
            ev += [f"log: {s}" for s in log_signs.get(node, []) if "disk" in s]
            preds.append(("root disk full", p, "6 h", ev, time_left_text(r)))
        # 2. memory down to 5% within 30 min: the lower of the 15- and 30-minute trends
        p = np.nanmin([trend_chance(g.mem_available_pct.values[-w:], 5, 30, False) for w in (15, 30)])
        if pd.notna(p) and p > 0 and r.mem_available_pct > 5:
            ev = [e for e in ["rule_memory_low", "rule_memory_falling_fast", "rule_memory_thrashing", "model_flag"] if bool(r.get(e, False))]
            ev += [f"log: {s}" for s in log_signs.get(node, []) if "memory" in s]
            if node in slurm_mem and slurm_mem[node] >= 90:
                ev.append(f"Slurm jobs here asked for {slurm_mem[node]:.0f}% of the node's memory")
            preds.append(("memory runs out", p, "30 min", ev, time_left_text(r)))
        # 3. learned model (headnode memory / shared drive): chance = its track record when it fired before
        if bool(r.get("forecast_high", False)):
            m = "headnode" if node == "headnode" else "compute"
            k, n = tr.get(m, {}).get("followed", 0), tr.get(m, {}).get("warnings", 0)
            p = (k + 1) / (n + 2)                       # past record, smoothed so 0 of 0 is 50%, not 0% or 100%
            ev = [e for e in EVIDENCE["headnode memory / shared drive (learned)"][1] if bool(r.get(e, False))]
            ev += [f"log: {s}" for s in log_signs.get(node, [])]
            what = "headnode memory failure (shared drive at risk)" if node == "headnode" else "shared drive lost"
            preds.append((what, p, "30 min", ev, f"past record: {k} of {n} warnings were followed by a failure"))
        out[node] = preds
    return out


# ---------------------------------------------------------------- live logs (systemd + kernel), read over SSH
LOG_SIGNS = [
    ("memory: process killed for lack of memory", r"Out of memory|oom-kill|Killed process|invoked oom-killer"),
    ("shared drive: server not responding", r"nfs: server .* not responding"),
    ("shared drive: server process failed", r"nfs-ganesha\.service.*(failed|Killed|exited|code=)"),
    ("disk: no space left", r"No space left on device"),
    ("hung: task blocked for minutes", r"blocked for more than \d+ seconds"),
    ("disk: I/O error", r"I/O error|EXT4-fs error"),
]
LOG_HOSTS = {"headnode": "10.100.0.240", "compute001": "compute001", "compute002": "compute002", "compute003": "compute003"}


def read_log_signs(minutes=3, local_node=None, timeout=15):
    """Clear failure signs in each node's journal over the last few minutes. Returns {node: [sign, ...]}, {node: ok}."""
    signs, ok = {}, {}
    cmd_tail = f"journalctl --since '-{minutes} min' --no-pager -o cat -q 2>/dev/null | tail -n 3000"
    for node, host in LOG_HOSTS.items():
        cmd = ["bash", "-lc", cmd_tail] if node == local_node else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, cmd_tail]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            ok[node] = out.returncode == 0
            text = out.stdout
        except Exception:
            ok[node], text = False, ""
        signs[node] = [name for name, pat in LOG_SIGNS if re.search(pat, text)]
    return signs, ok


def slurm_memory_share(ssh_target, timeout=20):
    """Share of each compute node's memory that running Slurm jobs asked for (only jobs that set --mem)."""
    if not ssh_target:
        return {}
    q = "squeue -h -t R -o '%N|%m' ; sinfo -h -N -o '%N|%m'"
    cmd = ["bash", "-lc", q] if ssh_target == "local" else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", ssh_target, q]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip().splitlines()
    except Exception:
        return {}
    def mb(v):
        v = str(v).strip().upper()
        m = re.match(r"^([\d.]+)([KMGT]?)", v)
        if not m:
            return 0.0
        return float(m.group(1)) * {"": 1, "K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 ** 2}[m.group(2)]
    total, asked = {}, {n: 0.0 for n in COMPUTE}
    rows = [l.split("|") for l in out if "|" in l]
    for nodes, mem in rows:
        if nodes in COMPUTE and mem.strip().isdigit() and nodes not in total and float(mem) > 1000:
            total[nodes] = float(mem)                    # sinfo line: node | memory MB
    for nodes, mem in rows:
        for n in expand_nodes(nodes):
            if n in asked and not (nodes in total and mem.strip().isdigit() and float(mem) == total[nodes]):
                asked[n] += mb(mem)
    return {n: 100 * asked[n] / total[n] for n in COMPUTE if total.get(n)}


# ---------------------------------------------------------------- Groq: a plain-language explanation, only for sent predictions
GROQ_URL = "https://api.groq.com/openai/v1"
GROQ_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "llama-3.3-70b-versatile", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
GROQ_SYSTEM = ("You help the administrator of a small 4-node HPC cluster (headnode with 4 CPUs and 7.8 GB RAM that also serves the shared "
               "drive with nfs-ganesha from its root disk; compute001-003 with 8 CPUs and 15 GB each; Slurm 21.08). "
               "You get one failure prediction with its evidence. Reply in plain language, no jargon, at most 5 short lines: "
               "1) what is likely happening, 2) why the evidence points there, 3) the first 2 commands to run to check or fix it. "
               "Do not invent numbers that are not in the prediction. If the evidence is weak, say so.")
_groq_model = {"name": None}


def groq_explain(prediction_text, timeout=25):
    """Ask Groq to explain a prediction. Returns text, or '' when no key, no internet or any error (never blocks the monitor)."""
    import os
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        return ""
    hdr = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "hpc-failure-monitor/1.0"}
    try:
        if _groq_model["name"] is None:
            req = urllib.request.Request(f"{GROQ_URL}/models", headers=hdr)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                have = {m["id"] for m in json.load(r).get("data", [])}
            _groq_model["name"] = next((m for m in GROQ_MODELS if m in have), None) or (sorted(have)[0] if have else "")
        body = json.dumps({"model": _groq_model["name"], "temperature": 0.2, "max_tokens": 400,
                           "messages": [{"role": "system", "content": GROQ_SYSTEM}, {"role": "user", "content": prediction_text}]}).encode()
        req = urllib.request.Request(f"{GROQ_URL}/chat/completions", data=body, headers=hdr)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            msg = json.load(r)["choices"][0]["message"]["content"]
        msg = re.sub(r"<think>.*?</think>", "", msg, flags=re.S).strip()
        return f"[Groq {_groq_model['name']}] " + msg
    except Exception as e:
        return f"(Groq explanation unavailable: {type(e).__name__})"
