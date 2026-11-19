from pathlib import Path as _P
HERE = _P(__file__).resolve().parent
REPO = HERE.parent
FEAT = REPO / 'models' / 'V7 model 1' / 'feature_engineering_duckdb_v6'
import json
import numpy as np, pandas as pd
from pathlib import Path
OUT = HERE / 'outputs'
df = pd.read_parquet(OUT / 'real_flags.parquet')
df['minute_utc'] = pd.to_datetime(df.minute_utc, utc=True)
RESTART = pd.Timestamp('2026-10-31 10:03', tz='UTC')
L = pd.read_parquet(FEAT / 'labels_1min_v6.parquet')
L['minute_utc'] = pd.to_datetime(L.minute_utc, utc=True)
win = L[L.operational_event_window == 1].groupby(['event_id', 'node_id']).minute_utc.agg(['min', 'max']).reset_index()
ev = pd.read_csv(FEAT / 'events.csv')
ev['start'] = pd.to_datetime(ev.start_utc).dt.tz_localize('UTC')
win = win.merge(ev[['event_id', 'start', 'event_class']], on='event_id')

fit = df.split.isin(['train', 'validation']) & (df.context != 'registered_event')


def streak_starts(g, flag, k):
    """Return minutes at which a k-minute persistent alert is confirmed, plus streak start time."""
    f = g[flag].values.astype(bool); t = g.minute_utc.values
    out = []; run = 0; st = None
    for i in range(len(g)):
        contig = i > 0 and (t[i] - t[i - 1]) == np.timedelta64(60, 's')
        if f[i]:
            if run == 0 or not contig:
                run = 1; st = t[i]
            else:
                run += 1
            if run == k:
                out.append((pd.Timestamp(t[i]).tz_localize('UTC'), pd.Timestamp(st).tz_localize('UTC')))
        else:
            run = 0
    return out


def notify(d, flag, k, cooldown=30):
    n = []
    for node, g in d.groupby('node_id'):
        last = None
        for conf, st in streak_starts(g.sort_values('minute_utc'), flag, k):
            if last is None or conf - last >= pd.Timedelta(minutes=cooldown):
                n.append((node, conf, st)); last = conf
    return pd.DataFrame(n, columns=['node_id', 'confirmed', 'streak_start'])


typ = df[(df.split == 'test') & (df.minute_utc < RESTART)]
typ_days = typ.minute_utc.nunique() / 1440
rows = []
for model, score in [('Isolation Forest (workload-aware)', 'ifwa_score'), ('LSTM forecaster (workload-aware)', 'lstm_score')]:
    for q in [0.99, 0.995, 0.999]:
        th = float(np.nanquantile(df.loc[fit, score], q))
        df['_f'] = (df[score] >= th).astype(int)
        df['_g'] = np.where(df.is_benchmark_active.astype(bool), df._f & df.rules_flag, df._f)
        for k in [2, 3, 5]:
            typ = df[(df.split == 'test') & (df.minute_utc < RESTART)]
            n = notify(typ, '_g', k)
            det = []; leads = []
            for _, w in win.iterrows():
                g = df[df.node_id == w.node_id]
                lo, hi = w['min'] - pd.Timedelta(minutes=30), w['max'] + pd.Timedelta(minutes=15)
                ss = [s for c, s in streak_starts(g[(g.minute_utc >= lo - pd.Timedelta(hours=2)) & (g.minute_utc <= hi)].sort_values('minute_utc'), '_g', k)
                      if lo <= s <= hi]
                det.append(bool(ss))
                if ss: leads.append((min(ss) - w.start).total_seconds() / 60)
            rows.append(dict(model=model, quantile=q, threshold=round(th, 4), k=k,
                             typical_day_notifications=round(len(n) / typ_days, 1),
                             events_detected=f"{sum(det)}/{len(det)}",
                             median_first_alert_vs_start_min=round(float(np.median(leads)), 1) if leads else None))
sw = pd.DataFrame(rows)
print(sw.to_string())
sw.to_csv(OUT / 'real_sweep.csv', index=False)

# Static thresholds sweep row for reference
for k in [2, 3, 5]:
    typ = df[(df.split == 'test') & (df.minute_utc < RESTART)]
    n = notify(typ, 'rules_flag', k)
    print('rules k', k, round(len(n) / typ_days, 1))
