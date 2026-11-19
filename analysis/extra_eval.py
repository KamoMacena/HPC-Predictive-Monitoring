"""Extra evidence for the consolidated report:
1. Precision / recall / F1 / PR-AUC / ROC-AUC per detector on identical test minutes (positive = registered event minute).
2. Alert-burden stages per detector: raw flagged minutes -> persistence-confirmed minutes -> episodes -> notifications (cooldown).
3. Legitimate workloads that resemble anomalies: per-application flag rates and resource profile.
"""
from pathlib import Path as _P
HERE = _P(__file__).resolve().parent
REPO = HERE.parent
FEAT = REPO / 'models' / 'V7 model 1' / 'feature_engineering_duckdb_v6'

import json
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, roc_auc_score

A = HERE / 'outputs'
D = FEAT
df = pd.read_parquet(A / 'real_flags.parquet'); df['minute_utc'] = pd.to_datetime(df.minute_utc, utc=True)
RESTART = pd.Timestamp('2026-10-31 10:03', tz='UTC')
S = json.load(open(A / 'real_summary.json'))
DET = [('Static thresholds', 'rules_flag', None), ('Isolation Forest V6', 'if6_flag', 'if6_score'),
       ('Isolation Forest V7 (per-node)', 'v7_flag', 'v7_score'), ('Isolation Forest (workload-aware)', 'ifwa_flag', 'ifwa_score'),
       ('LSTM residual detector (workload-aware)', 'lstm_flag', 'lstm_score')]

out = {}
# ---------- 1. classification metrics on the test partition ----------
rows = []
for scope, mask in [('test (all)', df.split == 'test'), ('test, excluding post-restart regime', (df.split == 'test') & (df.context != 'post_restart_regime'))]:
    t = df[mask]
    y = (t.context == 'registered_event').astype(int)
    for name, f, sc in DET:
        yp = t[f].fillna(0).astype(int)
        r = dict(scope=scope, detector=name, positives=int(y.sum()), n=int(len(t)),
                 precision=round(precision_score(y, yp, zero_division=0), 3), recall=round(recall_score(y, yp), 3),
                 f1=round(f1_score(y, yp), 3))
        if sc:
            s = t[sc]
            if sc == 'v7_score':
                s = t.v7_score - t.v7_th  # per-node threshold -> margin
            ok = s.notna()
            r['pr_auc'] = round(average_precision_score(y[ok], s[ok]), 3)
            r['roc_auc'] = round(roc_auc_score(y[ok], s[ok]), 3)
        else:
            r['pr_auc'] = None; r['roc_auc'] = None
        r['prevalence'] = round(float(y.mean()), 4)
        rows.append(r)
cls = pd.DataFrame(rows); print(cls.to_string()); cls.to_csv(A / 'real_classification.csv', index=False)


# ---------- 2. alert burden stages ----------
def stages(d, flag, k=2, cooldown=30):
    raw = conf = eps = notes = 0
    for node, g in d.groupby('node_id'):
        g = g.sort_values('minute_utc'); f = g[flag].fillna(0).astype(int).values; t = g.minute_utc.values
        run = 0; last = None; in_ep = False
        raw += f.sum()
        for i in range(len(g)):
            contig = i > 0 and (t[i] - t[i - 1]) == np.timedelta64(60, 's')
            run = (run + 1 if contig else 1) if f[i] else 0
            if run >= k:
                conf += 1
                if run == k:
                    eps += 1
                    ts = pd.Timestamp(t[i])
                    if last is None or (ts - last) >= pd.Timedelta(minutes=cooldown):
                        notes += 1; last = ts
    return raw, conf, eps, notes


typ = df[(df.split == 'test') & (df.minute_utc < RESTART)]
days = typ.minute_utc.nunique() / 1440
nodehours = days * 24 * 3
brows = []
for name, f, _ in DET:
    raw, conf, eps, notes = stages(typ, f)
    brows.append(dict(detector=name, raw_flagged_min_per_day=round(raw / days, 1), confirmed_min_per_day=round(conf / days, 1),
                      episodes_per_day=round(eps / days, 1), notifications_per_day=round(notes / days, 1),
                      notifications_per_node_hour=round(notes / nodehours, 3),
                      persistence_reduction_pct=round(100 * (1 - conf / raw), 1) if raw else None,
                      grouping_cooldown_reduction_pct=round(100 * (1 - notes / max(conf, 1)), 1)))
bur = pd.DataFrame(brows); print(bur.to_string()); bur.to_csv(A / 'real_burden_stages.csv', index=False)

# ---------- 3. workloads that resemble anomalies ----------
B = pd.read_parquet(D / 'benchmark_execution_markers_v6.parquet')
B = B[B.node_id.isin(['compute001', 'compute002', 'compute003'])]
for c in ['effective_start_time', 'effective_end_time']:
    B[c] = pd.to_datetime(B[c], utc=True)
H = pd.read_parquet(D / 'hpc_features_1min_v6.parquet', columns=['node_id', 'minute_utc', 'cpu_utilisation_pct_mean', 'memory_used_pct_mean',
                                                                  'network_rx_mib_s_mean', 'disk_write_mib_s_mean', 'node_load1_per_core_mean'])
H['minute_utc'] = pd.to_datetime(H.minute_utc, utc=True)
recs = []
for _, b in B.iterrows():
    if pd.isna(b.effective_start_time) or pd.isna(b.effective_end_time):
        continue
    m = df[(df.node_id == b.node_id) & (df.minute_utc >= b.effective_start_time.floor('min')) & (df.minute_utc <= b.effective_end_time)]
    if len(m) == 0:
        continue
    m = m.merge(H, on=['node_id', 'minute_utc'])
    m = m.assign(application=b.application, job=b.job_id)
    recs.append(m)
W = pd.concat(recs).drop_duplicates(['node_id', 'minute_utc', 'application'])
app = W.groupby('application').agg(job_node_runs=('job', lambda s: s.astype(str).nunique()), minutes=('minute_utc', 'size'),
                                   cpu=('cpu_utilisation_pct_mean', 'mean'), mem=('memory_used_pct_mean', 'mean'),
                                   net_rx=('network_rx_mib_s_mean', 'mean'), load=('node_load1_per_core_mean', 'mean'),
                                   rules=('rules_flag', 'mean'), if6=('if6_flag', 'mean'), v7=('v7_flag', 'mean'),
                                   ifwa=('ifwa_flag', 'mean'), lstm=('lstm_flag', 'mean')).reset_index()
for c in ['rules', 'if6', 'v7', 'ifwa', 'lstm']:
    app[c] = (100 * app[c]).round(1)
for c in ['cpu', 'mem', 'net_rx', 'load']:
    app[c] = app[c].round(2)
print(app.to_string()); app.to_csv(A / 'real_workload_examples.csv', index=False)
# where in a run do flags occur: first 5 minutes vs rest
W = W.sort_values(['node_id', 'application', 'minute_utc'])
W['minute_in_run'] = W.groupby(['node_id', 'application', 'job']).cumcount()
ph = W.assign(phase=np.where(W.minute_in_run < 5, 'first 5 min', 'after 5 min')).groupby('phase')[['ifwa_flag', 'lstm_flag', 'rules_flag']].mean().mul(100).round(1)
print(ph); ph.to_csv(A / 'real_workload_phase.csv')
