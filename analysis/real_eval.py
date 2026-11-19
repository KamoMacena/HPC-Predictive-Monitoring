"""Real-cluster evaluation: static thresholds vs Isolation Forest vs LSTM on identical test minutes.

Outputs JSON tables + per-minute flags used by figures and the alert-engine replay.
"""
from pathlib import Path as _P
HERE = _P(__file__).resolve().parent
REPO = HERE.parent
FEAT = REPO / 'models' / 'V7 model 1' / 'feature_engineering_duckdb_v6'

import json, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
import torch, torch.nn as nn

D = FEAT
OUT = HERE / 'outputs'; OUT.mkdir(parents=True, exist_ok=True)
SEED = 42; np.random.seed(SEED); torch.manual_seed(SEED)

F17 = ['cpu_utilisation_pct_mean', 'iowait_pct_mean', 'memory_used_pct_mean', 'network_rx_mib_s_mean',
       'network_tx_mib_s_mean', 'tcp_retrans_per_s_mean', 'disk_read_mib_s_mean', 'disk_write_mib_s_mean',
       'disk_io_time_pct_sum_mean', 'disk_io_now_mean', 'node_procs_running_mean',
       'is_nonzero_disk_write_mib_s_mean', 'is_nonzero_disk_io_now_mean', 'is_nonzero_iowait_pct_mean',
       'is_nonzero_tcp_retrans_per_s_mean', 'memory_used_delta_1h', 'root_fs_used_delta_1h']
LOG = ['cpu_utilisation_pct_mean', 'iowait_pct_mean', 'network_rx_mib_s_mean', 'network_tx_mib_s_mean',
       'tcp_retrans_per_s_mean']

# ---------------- data ----------------
X = pd.read_parquet(D / 'model_input_1min_v6.parquet')
L = pd.read_parquet(D / 'labels_1min_v6.parquet')
H = pd.read_parquet(D / 'hpc_features_1min_v6.parquet',
                    columns=['node_id', 'minute_utc', 'cpu_utilisation_pct_mean', 'iowait_pct_mean', 'memory_used_pct_mean',
                             'root_filesystem_used_pct_mean', 'nfs_min_available_pct_mean', 'node_load1_per_core_mean',
                             'rx_errors_per_s_mean', 'tx_errors_per_s_mean', 'node_up_min'])
H = H.rename(columns={c: 'r_' + c for c in H.columns if c not in ('node_id', 'minute_utc')})
V7 = pd.read_parquet(HERE / 'inputs' / 'v7_repro_scored.parquet')[['node_id', 'minute_utc', 'score', 'th', 'flag', 'gflag']]
V7 = V7.rename(columns={'score': 'v7_score', 'th': 'v7_th', 'flag': 'v7_flag', 'gflag': 'v7_gflag'})
df = X.merge(L.drop(columns=[c for c in L.columns if c in X.columns and c not in ('node_id', 'minute_utc')]),
             on=['node_id', 'minute_utc']).merge(H, on=['node_id', 'minute_utc']).merge(V7, on=['node_id', 'minute_utc'])
df = df[df.node_id != 'headnode'].sort_values(['node_id', 'minute_utc']).reset_index(drop=True)
df['minute_utc'] = pd.to_datetime(df['minute_utc'], utc=True)
T1, T2 = pd.Timestamp('2026-10-27 19:12', tz='UTC'), pd.Timestamp('2026-10-29 21:36', tz='UTC')
df['split'] = np.where(df.minute_utc < T1, 'train', np.where(df.minute_utc < T2, 'validation', 'test'))
event = df.operational_event_window.astype(bool)
work = (df.is_benchmark_active.astype(bool) | df.is_unlabelled_stress_burst.astype(bool)) & ~event
RESTART = pd.Timestamp('2026-10-31 10:03', tz='UTC')
df['context'] = np.where(event, 'registered_event', np.where(work, 'healthy_workload', np.where(df.minute_utc >= RESTART, 'post_restart_regime', 'normal_idle')))
print(df.groupby(['split', 'context']).size().unstack(fill_value=0))


def prep17(d):
    m = d[F17].astype(float).copy()
    m['disk_io_time_pct_sum_mean'] = m['disk_io_time_pct_sum_mean'].clip(upper=100)
    m['disk_io_now_mean'] = m['disk_io_now_mean'].clip(upper=50)
    m['disk_write_mib_s_mean'] = np.log1p(m['disk_write_mib_s_mean'].clip(upper=50))
    m['disk_io_time_pct_sum_mean'] = np.log1p(m['disk_io_time_pct_sum_mean'])
    for c in LOG: m[c] = np.log1p(m[c].clip(lower=0))
    return m


M = prep17(df)
ok = M.notna().all(1)

# ---------------- 1. static thresholds (dashboard ALERT_POLICY) ----------------
P = dict(cpu=95.0, iowait=35.0, mem=88.0, root=90.0, scratch=90.0, load=1.25, neterr=1.0)
r = {
    'cpu_saturation': df.r_cpu_utilisation_pct_mean >= P['cpu'],
    'high_iowait': df.r_iowait_pct_mean >= P['iowait'],
    'memory_pressure': df.r_memory_used_pct_mean >= P['mem'],
    'root_fs_high': df.r_root_filesystem_used_pct_mean >= P['root'],
    'scratch_pool_critical': (100 - df.r_nfs_min_available_pct_mean) >= P['scratch'],
    'high_load_average': df.r_node_load1_per_core_mean >= P['load'],
    'network_packet_errors': (df.r_rx_errors_per_s_mean.fillna(0) + df.r_tx_errors_per_s_mean.fillna(0)) >= P['neterr'],
    'node_offline': df.r_node_up_min.fillna(1) < 1,
}
R = pd.DataFrame(r).fillna(False)
df['rules_flag'] = R.any(axis=1).astype(int)
df['rules_reason'] = R.apply(lambda row: ','.join([k for k, v in row.items() if v]), axis=1)

# ---------------- 2. Isolation Forest V6 as reported (17 features, all training rows, q99) ----------------
tr = (df.split == 'train') & ok
t0 = time.time()
if6 = IsolationForest(n_estimators=300, max_samples='auto', contamination='auto', max_features=1.0,
                      bootstrap=False, random_state=SEED, n_jobs=-1).fit(M[tr])
df['if6_score'] = np.nan
df.loc[ok, 'if6_score'] = -if6.score_samples(M[ok])
if6_th = float(np.quantile(df.loc[tr, 'if6_score'], 0.99))
df['if6_flag'] = (df.if6_score >= if6_th).astype(int)
print('IF-V6 threshold', if6_th, 'fit s', round(time.time() - t0, 2))

# ---------------- 3. Workload-aware baseline (train+validation, healthy workloads kept as normal) ----------------
fit_wa = df.split.isin(['train', 'validation']) & ok & (df.context != 'registered_event')
ifwa = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1).fit(M[fit_wa])
df['ifwa_score'] = np.nan
df.loc[ok, 'ifwa_score'] = -ifwa.score_samples(M[ok])
ifwa_th = float(np.quantile(df.loc[fit_wa, 'ifwa_score'], 0.99))
df['ifwa_flag'] = (df.ifwa_score >= ifwa_th).astype(int)

# ---------------- 4. LSTM forecaster (same workload-aware baseline) ----------------
LB = 30
sc = RobustScaler().fit(M[fit_wa])
Z = pd.DataFrame(sc.transform(M.fillna(M[fit_wa].median())), columns=F17, index=df.index).clip(-20, 20)
Z['__ok'] = ok.values


class Forecaster(nn.Module):
    def __init__(s, d, h=48):
        super().__init__(); s.l = nn.LSTM(d, h, batch_first=True); s.o = nn.Linear(h, d); nn.init.zeros_(s.o.weight); nn.init.zeros_(s.o.bias)

    def forward(s, x):
        h, _ = s.l(x); return x[:, -1, :] + s.o(h[:, -1, :])


seq_idx = []
for node, g in df.groupby('node_id'):
    idx = g.index.values
    t = g.minute_utc.values.astype('datetime64[m]').astype('int64')
    contiguous = np.r_[False, np.diff(t) == 1]
    run = np.zeros(len(idx), int)
    for i in range(1, len(idx)):
        run[i] = run[i - 1] + 1 if contiguous[i] else 0
    for i in range(LB, len(idx)):
        if run[i] >= LB:
            seq_idx.append((idx[i - LB:i], idx[i]))
arrZ = Z[F17].values.astype(np.float32)
tgt = np.array([j for _, j in seq_idx]); win = np.stack([w for w, _ in seq_idx])
fitmask = fit_wa.values[tgt]
Xtr = torch.tensor(arrZ[win[fitmask]]); Ytr = torch.tensor(arrZ[tgt[fitmask]])
net = Forecaster(len(F17)); opt = torch.optim.AdamW(net.parameters(), 5e-4); lossf = nn.HuberLoss()
t0 = time.time()
for ep in range(10):
    perm = torch.randperm(len(Xtr)); tot = 0
    for b in range(0, len(Xtr), 512):
        ii = perm[b:b + 512]; opt.zero_grad(); l = lossf(net(Xtr[ii]), Ytr[ii]); l.backward(); opt.step(); tot += l.item() * len(ii)
    print('lstm epoch', ep, round(tot / len(Xtr), 4))
lstm_fit_s = round(time.time() - t0, 1)
net.eval()
with torch.no_grad():
    pred = np.concatenate([net(torch.tensor(arrZ[win[b:b + 4096]])).numpy() for b in range(0, len(win), 4096)])
res = pred - arrZ[tgt]
res_sd = res[fitmask].std(0) + 1e-6
sc_l = np.sqrt(np.mean((res / res_sd) ** 2, axis=1))
df['lstm_score'] = np.nan; df.loc[tgt, 'lstm_score'] = sc_l
lstm_th = float(np.quantile(sc_l[fitmask], 0.99))
df['lstm_flag'] = (df.lstm_score >= lstm_th).astype(int)
# per-feature forecast skill vs persistence on test
te = (df.split.values[tgt] == 'test')
pers = arrZ[win[:, -1]] if False else np.stack([arrZ[w[-1]] for w in win])
mae_l = np.abs(res[te]).mean(0); mae_p = np.abs(pers[te] - arrZ[tgt[te]]).mean(0)
skill = {f: round(float(1 - a / b), 3) if b > 0 else None for f, a, b in zip(F17, mae_l, mae_p)}

# ---------------- alert pipeline: persistence k + per-node 30-min cooldown ----------------

def notifications(d, col, k=2, cooldown=30):
    out = []
    for node, g in d.groupby('node_id'):
        g = g.sort_values('minute_utc'); f = g[col].fillna(0).astype(int).values
        t = g.minute_utc.values; ctx = g.context.values
        streak = 0; last = None
        for i in range(len(g)):
            contiguous = i > 0 and (t[i] - t[i - 1]) == np.timedelta64(60, 's')
            streak = streak + 1 if (f[i] and (contiguous or streak == 0)) else (1 if f[i] else 0)
            if streak >= k:
                ts = pd.Timestamp(t[i]).tz_localize('UTC') if pd.Timestamp(t[i]).tzinfo is None else pd.Timestamp(t[i])
                if last is None or (ts - last) >= pd.Timedelta(minutes=cooldown):
                    out.append(dict(node_id=node, time=ts, context=ctx[i])); last = ts
                elif cooldown == 0 and streak == k:
                    out.append(dict(node_id=node, time=ts, context=ctx[i]))
    return pd.DataFrame(out, columns=['node_id', 'time', 'context'])


# Workload-aware notification gate: during an active Slurm benchmark job an ML flag is shown on the dashboard
# but only notified if a static threshold or availability rule also fires.
for c in ['if6_flag', 'v7_flag', 'ifwa_flag', 'lstm_flag']:
    df[c.replace('_flag', '_gated')] = np.where(df.is_benchmark_active.astype(bool), df[c].fillna(0).astype(int) & df.rules_flag, df[c].fillna(0).astype(int))
DET = {'Static thresholds (dashboard policy)': 'rules_flag', 'Isolation Forest V6 (report model)': 'if6_flag',
       'Isolation Forest V7 (per-node thresholds, dashboard)': 'v7_flag',
       'Isolation Forest, workload-aware baseline': 'ifwa_flag', 'LSTM forecaster, workload-aware baseline': 'lstm_flag',
       'Isolation Forest workload-aware + Slurm gate': 'ifwa_gated', 'LSTM workload-aware + Slurm gate': 'lstm_gated'}
test = df[df.split == 'test']
days = test.minute_utc.nunique() / 1440
typ = test[test.minute_utc < RESTART]; typ_days = typ.minute_utc.nunique() / 1440
post = test[test.minute_utc >= RESTART]; post_days = post.minute_utc.nunique() / 1440
rows = []
for name, col in DET.items():
    f = test[col].fillna(0).astype(int)
    n = notifications(test, col, k=2, cooldown=30)
    n1 = notifications(test, col, k=1, cooldown=0)
    rows.append(dict(detector=name,
                     flag_rate_idle_pct=round(100 * f[test.context == 'normal_idle'].mean(), 2),
                     flag_rate_workload_pct=round(100 * f[test.context == 'healthy_workload'].mean(), 2),
                     flag_rate_event_pct=round(100 * f[test.context == 'registered_event'].mean(), 1) if (test.context == 'registered_event').any() else None,
                     raw_flagged_minutes_per_day=round(f.sum() / days, 1),
                     alerts_per_day_no_grouping=round(len(n1) / days, 1),
                     notifications_per_day=round(len(n) / days, 1),
                     notifications_in_workloads_per_day=round((n.context == 'healthy_workload').sum() / days, 1),
                     notifications_idle_per_day=round((n.context == 'normal_idle').sum() / days, 1),
                     notifications_event=int((n.context == 'registered_event').sum()),
                     typical_day_notifications=round(len(notifications(typ, col)) / typ_days, 1),
                     typical_day_in_workloads=round((notifications(typ, col).context == 'healthy_workload').sum() / typ_days, 1),
                     post_restart_notifications_per_day=round(len(notifications(post, col)) / post_days, 1),
                     flag_rate_post_restart_pct=round(100 * f[test.context == 'post_restart_regime'].mean(), 1)))
comp = pd.DataFrame(rows)
print(comp.to_string())

# ---------------- event-level detection over all registered events ----------------
ev = pd.read_csv(D / 'events.csv', parse_dates=['start_utc', 'end_utc', 'recovery_start_utc'])
evrows = []
for _, e in ev.iterrows():
    node = e.node_id; s = pd.Timestamp(e.start_utc).tz_localize('UTC')
    g = df[df.node_id == node]
    lo, hi = s - pd.Timedelta(hours=3), s + pd.Timedelta(minutes=30)
    w = g[(g.minute_utc >= lo) & (g.minute_utc <= hi)]
    rec = dict(event_id=e.event_id, node=node, event_class=e.event_class, start_utc=str(s)[:19],
               split=g[g.minute_utc >= s.floor('min')].split.iloc[0])
    for name, col in DET.items():
        n = notifications(w, col, k=2, cooldown=30)
        hits = n[(n.time >= s.floor('min') - pd.Timedelta(hours=3)) & (n.time <= s + pd.Timedelta(minutes=30))]
        if len(hits):
            first = hits.time.min()
            rec[col] = round((first - s).total_seconds() / 60, 1)
        else:
            rec[col] = None
    evrows.append(rec)
evt = pd.DataFrame(evrows)
print(evt.to_string())

summary = dict(typ_days=round(typ_days,2), post_days=round(post_days,2), test_days=round(days, 2), test_rows=int(len(test)), if6_threshold=if6_th, ifwa_threshold=ifwa_th,
               lstm_threshold=lstm_th, lstm_fit_seconds=lstm_fit_s, lstm_skill_vs_persistence_test=skill,
               if6_flag_rate={s: round(100 * df[(df.split == s) & ok].if6_flag.mean(), 2) for s in ['train', 'validation', 'test']},
               context_counts=df.groupby(['split', 'context']).size().unstack(fill_value=0).to_dict(),
               rules_reasons_test=test[test.rules_flag == 1].rules_reason.value_counts().to_dict(),
               policy=P)
json.dump(summary, open(OUT / 'real_summary.json', 'w'), indent=1, default=str)
comp.to_csv(OUT / 'real_comparison_test.csv', index=False)
evt.to_csv(OUT / 'real_event_detection.csv', index=False)
df[['node_id', 'minute_utc', 'split', 'context', 'event_id', 'rules_flag', 'rules_reason', 'if6_score', 'if6_flag', 'v7_score', 'v7_th',
    'v7_flag', 'ifwa_score', 'ifwa_flag', 'lstm_score', 'lstm_flag', 'ifwa_gated', 'lstm_gated', 'r_cpu_utilisation_pct_mean', 'r_iowait_pct_mean',
    'r_memory_used_pct_mean', 'r_root_filesystem_used_pct_mean', 'r_nfs_min_available_pct_mean', 'r_node_load1_per_core_mean',
    'r_rx_errors_per_s_mean', 'r_tx_errors_per_s_mean', 'r_node_up_min', 'is_benchmark_active']].to_parquet(OUT / 'real_flags.parquet')
print(json.dumps(summary, indent=1, default=str)[:3000])
