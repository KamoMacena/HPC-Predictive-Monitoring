"""Replay the held-out real-cluster test period through the dashboard's SmartAlertEngine (unmodified code).

Only I/O is patched: a temporary SQLite DB, a captured webhook sender, and a replay clock so the cooldown
uses telemetry time instead of wall-clock time.
"""
from pathlib import Path as _P
HERE = _P(__file__).resolve().parent
REPO = HERE.parent
FEAT = REPO / 'models' / 'V7 model 1' / 'feature_engineering_duckdb_v6'

import sys, json, tempfile, threading
from pathlib import Path
from datetime import datetime, timezone
import numpy as np, pandas as pd

sys.path.insert(0, str(REPO / 'dashboard' / 'backend'))
from app import database, alert_engine, config  # noqa: E402

OUT = HERE / 'outputs'
df = pd.read_parquet(OUT / 'real_flags.parquet')
df['minute_utc'] = pd.to_datetime(df.minute_utc, utc=True)
test = df[df.split == 'test'].sort_values(['minute_utc', 'node_id'])
NODE = {'compute001': 'compute-01', 'compute002': 'compute-02', 'compute003': 'compute-03'}


class ReplayClock:
    now_value = datetime(2026, 1, 1, tzinfo=timezone.utc)

    @classmethod
    def now(cls, tz=None):
        return cls.now_value


class SyncThread:
    def __init__(self, target=None, daemon=None):
        self.t = target

    def start(self):
        self.t()


def run(cooldown, ml=True):
    tmp = tempfile.TemporaryDirectory()
    database.DB_PATH = Path(tmp.name) / 'replay.db'
    database.init_db()
    sent = []
    alert_engine.ALERT_WEBHOOK_URL = 'https://example.invalid/hook'
    alert_engine.requests.post = lambda url, json=None, timeout=None: sent.append(json)
    alert_engine.threading.Thread = SyncThread

    class DT(datetime):
        @classmethod
        def now(cls, tz=None):
            return ReplayClock.now_value
    alert_engine.datetime = DT
    pol = dict(config.ALERT_POLICY); pol['cooldown_minutes'] = cooldown
    alert_engine.get_app_settings = lambda: {'alert_policy': pol}
    eng = alert_engine.SmartAlertEngine()
    evid_minutes = 0; confirmed = 0
    for _, r in test.iterrows():
        ts = r.minute_utc.to_pydatetime(); ReplayClock.now_value = ts
        sample = dict(node_id=NODE[r.node_id], ip=r.node_id, up=int(r.r_node_up_min if pd.notna(r.r_node_up_min) else 1),
                      planned_maintenance=0, slurm_state='ALLOCATED' if r.is_benchmark_active else 'IDLE',
                      cpu_utilization_percent=r.r_cpu_utilisation_pct_mean, cpu_iowait_percent=r.r_iowait_pct_mean,
                      memory_used_percent=r.r_memory_used_pct_mean, root_used_percent=r.r_root_filesystem_used_pct_mean,
                      scratch_used_percent=(100 - r.r_nfs_min_available_pct_mean) if pd.notna(r.r_nfs_min_available_pct_mean) else None,
                      normalized_load1=r.r_node_load1_per_core_mean,
                      network_errors_per_second=(r.r_rx_errors_per_s_mean or 0) + (r.r_tx_errors_per_s_mean or 0))
        v7 = dict(is_anomaly=bool(r.ifwa_flag), anomaly_score=float(r.ifwa_score) if pd.notna(r.ifwa_score) else None, threshold=0.6392) if ml else None
        ls = dict(is_warning=bool(r.lstm_flag), warning_score=float(r.lstm_score) if pd.notna(r.lstm_score) else None, warning_threshold=3.307) if ml else None
        res = eng.evaluate(sample, ts.strftime('%Y-%m-%dT%H:%M:%SZ'), 'replay', v7_result=v7, lstm_result=ls)
        evid_minutes += bool(res['evidence']); confirmed += bool(res['alert_active'])
    conn = database.get_conn()
    eps = pd.read_sql_query('SELECT node_id, priority, fault_class, alert_source, start_utc, last_seen_utc, alert_points FROM alert_episodes', conn)
    conn.close()
    days = test.minute_utc.nunique() / 1440
    return dict(cooldown_min=cooldown, ml_signals=ml, minutes_with_evidence=evid_minutes, persistence_confirmed_minutes=confirmed,
                episodes=len(eps), episodes_per_day=round(len(eps) / days, 1), webhooks_sent=len(sent),
                webhooks_per_day=round(len(sent) / days, 1),
                episodes_by_source=eps.alert_source.value_counts().to_dict(),
                mean_points_per_episode=round(float(eps.alert_points.mean()), 1) if len(eps) else 0), eps


results = []
for cd, ml in [(0, True), (30, True), (60, True), (30, False)]:
    r, eps = run(cd, ml); results.append(r); print(r)
    if cd == 30 and ml:
        eps.to_csv(OUT / 'replay_episodes_cd30.csv', index=False)
json.dump(results, open(OUT / 'replay_results.json', 'w'), indent=1, default=str)
