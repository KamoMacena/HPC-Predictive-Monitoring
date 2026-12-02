"""
live_monitor.py - Stage 8: live failure monitoring for the 4-node cluster.

It stays quiet unless a failure is likely: a failure forecaster is high AND independent evidence agrees.
Everything else is only written to the log.

Commands (run from the folder that holds this file and hpc_live_core.py):

  python live_monitor.py run                      live, every minute, through the SSH tunnel on localhost:9090
  python live_monitor.py replay --start "2026-11-21 18:00" --end "2026-11-21 22:30"
                                                  feed a past period through the same code (no cluster needed)
  python live_monitor.py confirm --node compute002 --start "2026-12-03 14:05" --type memory_exhaustion --note "slow leak test"
                                                  record a failure (also ones the monitor missed); Stage 7 learns from it
  python live_monitor.py review --id W0003 --verdict right      say whether a warning was right or wrong
  python live_monitor.py summary                  counts per day, for the write-up

Settings come from environment variables (or the defaults below):
  HPC_DATA_BASE   the data folder with curated\\ (default: C:\\Users\\Admin\\Documents\\chpc\\capstone project\\data)
  PROM_URL        Prometheus address (default http://localhost:9090, i.e. through the tunnel)
  GROQ_API_KEY    optional: a Groq key (gsk_...) so each sent prediction gets a plain-language explanation. Never put it in this file.
  SLURM_SSH       e.g. user@headnode - used for `squeue` once a minute; "local" when running on the cluster itself.
                  Leave empty to skip Slurm (less accurate).
"""
import argparse, os, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hpc_live_core as core

BASE = Path(os.environ.get("HPC_DATA_BASE", r"C:\Users\Admin\Documents\chpc\capstone project\data"))
CURATED = BASE / "curated"
LIVE = CURATED / "stage8"
PROM_URL = os.environ.get("PROM_URL", "http://localhost:9090")
SLURM_SSH = os.environ.get("SLURM_SSH", "")
WINDOW_MIN = 240           # minutes of history kept for the trends (Stage 7 looks back 180 min)
WARMUP_MIN = 210           # history fetched at start-up, in 30-minute pieces
RAW_KEEP_MIN = 12          # raw samples kept between cycles (enough to compute per-minute rates)
NOTIFY_COOLDOWN_MIN = 60   # one notification per node and cause per hour
LOCAL_TZ_OFFSET_H = 2      # Africa/Johannesburg is UTC+2 (no daylight saving)
SHOW_CHANCE = float(os.environ.get("SHOW_CHANCE", "0.85"))   # a prediction is shown and sent only at this chance or above
READ_LOGS = os.environ.get("READ_LOGS", "yes") == "yes"       # read systemd/kernel logs from the nodes over SSH
LOCAL_NODE = os.environ.get("LOCAL_NODE", "")
BLIND_MIN = 3              # minutes with no readings from any node before "monitor blind" is sent
HEADROOM_PCT = float(os.environ.get("HEADROOM_PCT", "90"))   # headnode root disk at or above this = low headroom (sent at most every 12 h)                 # e.g. compute003 when running on compute003
LOG_COLS = ["timestamp_utc", "node_id", "telemetry_present", "workload_state", "cpu_busy_pct", "mem_available_pct", "mem_available_min_pct",
            "root_used_pct", "swap_used_pct", "load1", "scrape_seconds_max", "score", "line", "flag", "health_index", "risk",
            "risk_high", "disk_left_h", "mem_left_h", "level", "why"]


def utcnow():
    return pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)


def notify(text):
    print("\a" + "!" * 78 + "\n" + text + "\n" + "!" * 78, flush=True)
    try:                                              # Windows pop-up sound; harmless elsewhere
        import winsound
        winsound.MessageBeep(winsound.MB_ICONHAND)
    except Exception:
        pass
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if tok and chat:                                  # optional phone notification
        try:
            import urllib.parse, urllib.request
            data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
            urllib.request.urlopen(f"https://api.telegram.org/bot{tok}/sendMessage", data=data, timeout=10)
        except Exception as e:
            print("  (Telegram failed:", e, ")")


class Monitor:
    def __init__(self, fetch, slurm, mode):
        self.fetch, self.slurm, self.mode = fetch, slurm, mode
        self.art = core.load_artifacts(CURATED)
        self.raw = pd.DataFrame()
        self.minutes = pd.DataFrame()
        self.slurm_hist = pd.DataFrame(columns=["node_id", "timestamp_utc", "slurm_jobs_running", "slurm_cpus_allocated"])
        self.slurm_ok = False
        self.cache = {}
        self.last_notified = {}
        self.preds = {}
        self.blind = 0
        LIVE.mkdir(parents=True, exist_ok=True)
        self.warn_path = LIVE / ("warnings.csv" if mode == "live" else "replay_warnings.csv")
        self.log_path = LIVE / ("minute_log.csv" if mode == "live" else "replay_minute_log.csv")
        if mode == "replay":
            for p in [self.warn_path, self.log_path]:
                p.unlink(missing_ok=True)
        fc = self.art["forecast"]
        print(f"loaded: Stage 1 models, {len(self.art['rules'])} rules, "
              f"{'Stage 7 forecast trained on ' + ', '.join(fc['trained_on']) if fc else 'NO Stage 7 forecast (run notebook 07)'}")

    def add_minutes(self, raw, now_min, first):
        if raw.empty:
            return
        m = core.minutes_from_raw(raw)
        if m.empty:
            return
        start = pd.to_datetime(raw.timestamp.min(), unit="s").ceil("min") + pd.Timedelta(minutes=1)   # first minute has no rates yet
        m = m[(m.timestamp_utc >= start) & (m.timestamp_utc < now_min)]
        self.minutes = pd.concat([self.minutes, m]).drop_duplicates(["node_id", "timestamp_utc"], keep="last") if len(self.minutes) else m
        self.minutes = self.minutes[self.minutes.timestamp_utc >= now_min - pd.Timedelta(minutes=WINDOW_MIN)]

    def warmup(self, now_min):
        print(f"warming up: fetching the last {WARMUP_MIN} minutes in 30-minute pieces ...", flush=True)
        parts = []
        for k in range(WARMUP_MIN // 30, 0, -1):
            end = now_min - pd.Timedelta(minutes=30 * (k - 1))
            try:
                parts.append(self.fetch(end, 32))
            except Exception as e:
                print("  warm-up piece failed:", e)
        raw = pd.concat(parts) if parts else pd.DataFrame()
        if len(raw):
            raw = raw.drop_duplicates(["timestamp", "labels", "node_id"])
            self.add_minutes(raw, now_min, True)
            lo = (now_min - pd.Timestamp("1970-01-01")).total_seconds() - RAW_KEEP_MIN * 60
            self.raw = raw[raw.timestamp >= lo]
        print(f"  {len(self.minutes)} node-minutes of history", flush=True)

    def cycle(self, now):
        now_min = now.floor("min")
        try:
            new = self.fetch(now, 5)
        except Exception as e:
            print(f"{now_min:%H:%M} UTC  could not reach Prometheus: {e}", flush=True)
            new = pd.DataFrame()
        if len(new):
            self.raw = pd.concat([self.raw, new]).drop_duplicates(["timestamp", "labels", "node_id"]) if len(self.raw) else new
            lo = (now_min - pd.Timestamp("1970-01-01")).total_seconds() - RAW_KEEP_MIN * 60
            self.raw = self.raw[self.raw.timestamp >= lo]
            self.add_minutes(self.raw, now_min, False)
        per, ok = self.slurm(now_min)
        self.slurm_ok = ok
        if ok:
            rows = [{"node_id": n, "timestamp_utc": now_min - pd.Timedelta(minutes=1), "slurm_jobs_running": v[0], "slurm_cpus_allocated": v[1]}
                    for n, v in per.items()]
            self.slurm_hist = pd.concat([self.slurm_hist, pd.DataFrame(rows)], ignore_index=True)
            self.slurm_hist = self.slurm_hist[self.slurm_hist.timestamp_utc >= now_min - pd.Timedelta(minutes=WINDOW_MIN)]
        last = now_min - pd.Timedelta(minutes=1)
        nm = core.full_grid(self.minutes, now_min - pd.Timedelta(minutes=WINDOW_MIN), last, self.slurm_hist if ok else None)
        if "cpu_busy_pct" not in nm:
            print(f"{now_min:%H:%M} UTC  no readings yet", flush=True)
            return None
        nm = core.derive(nm, ok)
        nm = core.score_stage1(nm, self.art, self.cache)
        nm = core.score_rules_and_projections(nm, self.art)
        nm = core.score_forecast(nm, self.art)
        if self.mode == "live" and READ_LOGS:
            log_signs, log_ok = core.read_log_signs(3, LOCAL_NODE or None)
            self.record_log_failures(log_signs, last)
        else:
            log_signs, log_ok = {}, {}
        slurm_mem = core.slurm_memory_share(SLURM_SSH) if self.mode == "live" else {}
        self.preds = core.chances_now(nm, self.art, log_signs, slurm_mem)
        cur = nm[nm.timestamp_utc.eq(last)].copy()
        levels = [core.decide(r) for r in cur.to_dict("records")]
        cur["level"] = [l for l, _ in levels]
        cur["why"] = [" | ".join(f"{w}: {', '.join(a) if a else 'no other evidence yet'}" for w, a in reasons) for _, reasons in levels]
        self.report(cur, levels)
        return cur

    def _cool(self, k, t, minutes):
        if k in self.last_notified and t - self.last_notified[k] < pd.Timedelta(minutes=minutes):
            return False
        self.last_notified[k] = t
        return True

    def _send(self, t, node, what, p, horizon, detail, r, percent=True):
        local = t + pd.Timedelta(hours=LOCAL_TZ_OFFSET_H)
        n_prev = len(pd.read_csv(self.warn_path)) if self.warn_path.exists() else 0
        wid = f"W{n_prev + 1:04d}"
        head = "FAILURE PREDICTED" if percent else "RISK"
        text = f"[{wid}] {head} on {node} at {t:%d %b %H:%M} UTC ({local:%H:%M} local)\n  {what}\n  {detail}"
        notify(text)
        pd.DataFrame([{"warning_id": wid, "node_id": node, "time_utc": t, "prediction": what, "chance": p, "within": horizon,
                       "detail": detail, "evidence": "", "mem_available_pct": r.get("mem_available_pct"), "root_used_pct": r.get("root_used_pct"),
                       "explanation": ""}]).to_csv(self.warn_path, mode="a", header=not self.warn_path.exists(), index=False)

    def record_log_failures(self, log_signs, t):
        """A clear failure sign in the logs is written to detected_failures.csv, ready for you to confirm."""
        path = LIVE / "detected_failures.csv"
        rows = []
        for node, signs in log_signs.items():
            for sg in signs:
                k = (node, sg)
                if k in self.last_notified and t - self.last_notified[k] < pd.Timedelta(minutes=NOTIFY_COOLDOWN_MIN):
                    continue
                self.last_notified[k] = t
                rows.append({"node_id": node, "time_utc": t, "sign": sg})
                print(f"  LOG on {node}: {sg} (recorded in detected_failures.csv; confirm it if it was a failure)", flush=True)
        if rows:
            pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)

    def report(self, cur, levels):
        t = cur.timestamp_utc.iloc[0]
        local = t + pd.Timedelta(hours=LOCAL_TZ_OFFSET_H)
        parts = []
        for r in cur.itertuples():
            if not r.telemetry_present:
                parts.append(f"{r.node_id}: NO READINGS")
                continue
            top = [p for p in self.preds.get(r.node_id, []) if p[1] >= SHOW_CHANCE and p[3]]
            state = ("PREDICTED " + ", ".join(f"{p[1]:.0%} {p[0]} <{p[2]}" for p in top)) if top else "ok"
            parts.append(f"{r.node_id}: {state} (mem {r.mem_available_pct:.0f}% disk {r.root_used_pct:.0f}%)")
        print(f"{t:%d %b %H:%M} UTC ({local:%H:%M} local)  " + " | ".join(parts), flush=True)
        # the monitor itself going blind is a failure sign: Prometheus (on the headnode) has stopped, or the headnode is down
        self.blind = self.blind + 1 if not cur.telemetry_present.any() else 0
        if self.blind == BLIND_MIN and self._cool(("all", "blind"), t, NOTIFY_COOLDOWN_MIN):
            self._send(t, "all nodes", "monitor blind: no readings from any node", 1.0, "",
                       f"no readings from any node for {BLIND_MIN} min: Prometheus or the headnode has stopped "
                       "(check: df -h / and free -h on the headnode; systemctl status prometheus)", {}, percent=False)
        # headnode root disk with little headroom: it also holds Prometheus and the shared drive, so one burst of writing fills it
        hn = cur[cur.node_id.eq("headnode") & cur.telemetry_present]
        if len(hn) and float(hn.root_used_pct.iloc[0]) >= HEADROOM_PCT and self._cool(("headnode", "headroom"), t, 12 * 60):
            r0 = hn.iloc[0].to_dict()
            self._send(t, "headnode", "low headroom: headnode root disk", None, "",
                       f"root disk {r0['root_used_pct']:.0f}% used. It holds Prometheus and the shared drive; a single burst "
                       "(Prometheus compaction, a large copy, logs) can fill it with no trend to warn first. Free space to below 80%.", r0, percent=False)
        cur = cur.copy()
        cur["predictions"] = [" | ".join(f"{p[0]} {p[1]:.0%} within {p[2]}" for p in self.preds.get(n, []) if p[1] >= 0.5) for n in cur.node_id]
        cur[[c for c in LOG_COLS + ["predictions"] if c in cur]].to_csv(self.log_path, mode="a", header=not self.log_path.exists(), index=False)
        for r in cur.to_dict("records"):
            for what, p, horizon, ev, extra in self.preds.get(r["node_id"], []):
                if p < SHOW_CHANCE or not ev:          # shown only when the chance is high AND other evidence agrees
                    continue
                k = (r["node_id"], what)
                if k in self.last_notified and t - self.last_notified[k] < pd.Timedelta(minutes=NOTIFY_COOLDOWN_MIN):
                    continue
                self.last_notified[k] = t
                n_prev = len(pd.read_csv(self.warn_path)) if self.warn_path.exists() else 0
                wid = f"W{n_prev + 1:04d}"
                text = (f"[{wid}] FAILURE PREDICTED on {r['node_id']} at {t:%d %b %H:%M} UTC ({local:%H:%M} local)\n"
                        f"  {p:.0%} chance: {what} within {horizon}{' (if the current trend carries on)' if what in ('root disk full', 'memory runs out') else ''}\n"
                        f"  {extra}\n"
                        f"  other evidence: {', '.join(ev) if ev else 'none yet'}\n"
                        f"  now: memory {r['mem_available_pct']:.0f}% available (lowest {r['mem_available_min_pct']:.0f}%), root disk {r['root_used_pct']:.0f}%\n"
                        f"  If this turns into a failure, record it:  python live_monitor.py confirm --node {r['node_id']} --start \"{local:%Y-%m-%d %H:%M}\" --type ...")
                why = core.groq_explain(text) if self.mode == "live" or os.environ.get("GROQ_IN_REPLAY") == "yes" else ""
                notify(text + (f"\n  explanation: {why}" if why else ""))
                pd.DataFrame([{"warning_id": wid, "node_id": r["node_id"], "time_utc": t, "prediction": what, "chance": round(p, 3), "within": horizon,
                               "detail": extra, "evidence": ", ".join(ev), "mem_available_pct": r["mem_available_pct"],
                               "root_used_pct": r["root_used_pct"], "explanation": why}]).to_csv(self.warn_path, mode="a", header=not self.warn_path.exists(), index=False)


# ---------------------------------------------------------------- commands
def cmd_run(a):
    fetch = lambda end, minutes: core.fetch_raw(PROM_URL, end, minutes)
    slurm = lambda now: core.slurm_running(SLURM_SSH)
    print(f"Prometheus: {PROM_URL} | Slurm via: {SLURM_SSH or 'not set (busy CPU counts as activity)'} | logs: {LIVE}")
    mon = Monitor(fetch, slurm, "live")
    mon.warmup(utcnow().floor("min"))
    while True:
        t0 = time.time()
        try:
            mon.cycle(utcnow())
        except KeyboardInterrupt:
            raise
        except Exception as e:                                   # keep running whatever happens in one cycle
            print("cycle failed:", repr(e), flush=True)
        time.sleep(max(5, 60 - (time.time() - t0)))


def cmd_replay(a):
    raw_dir = Path(a.raw_dir) if a.raw_dir else BASE / "raw" / "telemetry" / "nov"
    start, end = pd.Timestamp(a.start), pd.Timestamp(a.end)
    days = pd.date_range((start - pd.Timedelta(minutes=WARMUP_MIN + 30)).floor("D"), end.floor("D"), freq="D")
    files = [raw_dir / f"raw_hpc_{d:%Y%m%d}.parquet" for d in days]
    files = [f for f in files if f.exists()]
    if not files:
        sys.exit(f"no raw files for that period in {raw_dir}")
    lo = (start - pd.Timedelta(minutes=WARMUP_MIN + 30) - pd.Timestamp("1970-01-01")).total_seconds()
    hi = (end - pd.Timestamp("1970-01-01")).total_seconds()
    raw = pd.concat([pd.read_parquet(f, filters=[("timestamp", ">=", lo), ("timestamp", "<", hi)]) for f in files], ignore_index=True)
    raw = raw.sort_values("timestamp").reset_index(drop=True)
    ts = raw.timestamp.values
    print(f"replaying {start} to {end} UTC from {len(files)} file(s), {len(raw):,} samples")

    def fetch(end_t, minutes):
        e = (pd.Timestamp(end_t) - pd.Timestamp("1970-01-01")).total_seconds()
        i, j = np.searchsorted(ts, e - minutes * 60, "right"), np.searchsorted(ts, e, "right")
        return raw.iloc[i:j]

    nmh = pd.read_parquet(CURATED / "node_minute.parquet", columns=["node_id", "timestamp_utc", "slurm_jobs_running", "slurm_cpus_allocated"])
    nmh = nmh[nmh.timestamp_utc.between(start - pd.Timedelta(minutes=WINDOW_MIN + 30), end)].set_index(["timestamp_utc", "node_id"])

    def slurm(now):
        t = now - pd.Timedelta(minutes=1)
        try:
            s = nmh.loc[t]
            return {n: (float(s.loc[n, "slurm_jobs_running"]), float(s.loc[n, "slurm_cpus_allocated"])) for n in core.COMPUTE if n in s.index}, True
        except KeyError:
            return {}, False

    mon = Monitor(fetch, slurm, "replay")
    # in a replay, Slurm history for the warm-up comes from the curated data too
    sh = nmh.reset_index()
    mon.slurm_hist = sh[sh.node_id.isin(core.COMPUTE) & (sh.timestamp_utc < start)][["node_id", "timestamp_utc", "slurm_jobs_running", "slurm_cpus_allocated"]]
    mon.warmup(start)
    t = start
    while t <= end:
        mon.cycle(t + pd.Timedelta(seconds=10))
        t += pd.Timedelta(minutes=a.step)
    print(f"\nreplay log: {mon.log_path}\nreplay warnings: {mon.warn_path if mon.warn_path.exists() else 'none'}")


def to_utc(text, tz):
    ts = pd.Timestamp(text)
    return ts - pd.Timedelta(hours=LOCAL_TZ_OFFSET_H) if tz == "local" else ts


def cmd_confirm(a):
    path = CURATED / "stage7" / "confirmed_failures.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    start = to_utc(a.start, a.tz)
    end = to_utc(a.end, a.tz) if a.end else start + pd.Timedelta(minutes=30)
    n = len(pd.read_csv(path)) if path.exists() else 0
    row = {"incident_id": f"CONF-{n + 1:03d}", "node_id": a.node, "type": a.type, "start_utc": start, "end_utc": end,
           "note": a.note or "", "confirmed_utc": utcnow().floor("s")}
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
    print(f"recorded {row['incident_id']}: {a.type} on {a.node} from {start} to {end} UTC -> {path}")
    print("To learn from it: export the days it covers (export_prometheus.py), then re-run notebooks 01-07.")


def cmd_review(a):
    path = LIVE / "warnings_review.csv"
    pd.DataFrame([{"warning_id": a.id, "verdict": a.verdict, "note": a.note or "", "reviewed_utc": utcnow().floor("s")}]).to_csv(
        path, mode="a", header=not path.exists(), index=False)
    print(f"{a.id}: {a.verdict} -> {path}")
    if a.verdict == "right":
        print("If a failure really followed, also record it with:  python live_monitor.py confirm --node ... --start ... --type ...")


def cmd_summary(a):
    log = LIVE / ("replay_minute_log.csv" if a.replay else "minute_log.csv")
    if not log.exists():
        sys.exit(f"no log yet: {log}")
    d = pd.read_csv(log)
    d["timestamp_utc"] = pd.to_datetime(d.timestamp_utc, format="mixed", errors="coerce")
    d["day"] = d.timestamp_utc.dt.date
    print("minutes at each level, per day and node:")
    print(pd.crosstab([d.day, d.node_id], d.level).to_string())
    w = LIVE / ("replay_warnings.csv" if a.replay else "warnings.csv")
    if w.exists():
        ww = pd.read_csv(w)
        rv = LIVE / "warnings_review.csv"
        if rv.exists() and not a.replay:
            ww = ww.merge(pd.read_csv(rv).drop_duplicates("warning_id", keep="last")[["warning_id", "verdict"]], on="warning_id", how="left")
        node_days = d.groupby(["node_id", "day"]).ngroups
        print(f"\nwarnings: {len(ww)} over {node_days} node-days ({len(ww) / max(1, node_days):.2f} per node per day)")
        print(ww.to_string(index=False))
    else:
        print("\nno warnings sent")


def main():
    ap = argparse.ArgumentParser(description="Stage 8 live failure monitor")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run")
    r = sub.add_parser("replay"); r.add_argument("--start", required=True); r.add_argument("--end", required=True)
    r.add_argument("--raw-dir", default=None); r.add_argument("--step", type=int, default=1)
    c = sub.add_parser("confirm"); c.add_argument("--node", required=True, choices=core.NODES); c.add_argument("--start", required=True)
    c.add_argument("--end"); c.add_argument("--type", required=True, choices=["headnode_memory", "shared_drive_lost", "disk_full", "memory_exhaustion", "other"])
    c.add_argument("--note"); c.add_argument("--tz", choices=["local", "utc"], default="local", help="time zone of --start/--end (default: local SA time)")
    v = sub.add_parser("review"); v.add_argument("--id", required=True); v.add_argument("--verdict", required=True, choices=["right", "wrong"]); v.add_argument("--note")
    s = sub.add_parser("summary"); s.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "replay": cmd_replay, "confirm": cmd_confirm, "review": cmd_review, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
