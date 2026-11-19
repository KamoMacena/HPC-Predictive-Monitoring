from pathlib import Path as _P
HERE = _P(__file__).resolve().parent
REPO = HERE.parent
FEAT = REPO / 'models' / 'V7 model 1' / 'feature_engineering_duckdb_v6'
import json
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = HERE / 'figures'; OUT.mkdir(parents=True, exist_ok=True)
A = HERE / 'outputs'
INK, INK2, MUTED, GRID = "#14213D", "#3F4756", "#6B7280", "#E3E1DA"
RULE_C, IF_C, LSTM_C, OTHER, CRIT, WARN = "#C27C00", "#A3123A", "#1F5FA8", "#A7A9AE", "#C62828", "#E07A1F"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.facecolor": "white", "figure.facecolor": "white",
                     "axes.edgecolor": "#B9BCC2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "axes.titlelocation": "left", "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False})


def save(f, n): f.savefig(OUT / n); plt.close(f); print('wrote', n)


df = pd.read_parquet(A / 'real_flags.parquet'); df['minute_utc'] = pd.to_datetime(df.minute_utc, utc=True)
comp = pd.read_csv(A / 'real_comparison_test.csv')
sw = pd.read_csv(A / 'real_sweep.csv')
rp = json.load(open(A / 'replay_results.json'))
S = json.load(open(A / 'real_summary.json'))

# ---- R1: three-model comparison on identical test minutes ----
sel = {'Static thresholds (dashboard policy)': ('Static thresholds', RULE_C),
       'Isolation Forest, workload-aware baseline': ('Isolation Forest', IF_C),
       'LSTM forecaster, workload-aware baseline': ('LSTM forecaster', LSTM_C)}
c = comp[comp.detector.isin(sel)].set_index('detector').loc[list(sel)]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={'wspace': 0.45})
names = [sel[d][0] for d in c.index]; cols = [sel[d][1] for d in c.index]; y = np.arange(3)[::-1]
for ax, col, title, fmt in [(axs[0], 'flag_rate_event_pct', '(a) Registered-event minutes flagged (%)', '{:.1f}'),
                            (axs[1], 'flag_rate_workload_pct', '(b) Healthy-workload minutes flagged (%)', '{:.1f}'),
                            (axs[2], 'typical_day_notifications', '(c) Notifications per typical day', '{:.1f}')]:
    v = c[col].values
    ax.barh(y, v, color=cols, height=0.6); ax.set_yticks(y, names); ax.set_title(title, fontsize=10)
    for yi, vv in zip(y, v): ax.text(vv + max(v) * 0.02, yi, fmt.format(vv), va='center', fontsize=9.5)
    ax.set_xlim(0, max(v) * 1.25); ax.grid(axis='y', visible=False)
fig.suptitle('Real cluster: three detectors on identical held-out test minutes (29 Oct 21:36 – 31 Oct 23:59 UTC)', x=0.01, ha='left', fontweight='bold', fontsize=11, color=INK)
save(fig, 'f1_real_three_model.png')

# ---- R2: operating-point sweep ----
fig, ax = plt.subplots(figsize=(8.2, 4.2))
for model, colr, mk in [('Isolation Forest (workload-aware)', IF_C, 'o'), ('LSTM forecaster (workload-aware)', LSTM_C, 's')]:
    s = sw[sw.model == model]
    det = s.events_detected.str.split('/').str[0].astype(int)
    ax.scatter(s.typical_day_notifications, det, color=colr, marker=mk, s=60, label=model.replace(' (workload-aware)', ''), zorder=3)
    for _, r in s.iterrows():
        ax.annotate(f"q{r["quantile"]*100:g}, k={r.k}", (r.typical_day_notifications, int(r.events_detected.split('/')[0])),
                    textcoords='offset points', xytext=(5, 4), fontsize=7.5, color=INK2)
ax.scatter([2.0], [0], color=RULE_C, marker='D', s=60, label='Static thresholds', zorder=3)
ax.set_xlabel('notifications per typical day (3 compute nodes, 30-min cooldown, Slurm-benchmark gate)')
ax.set_ylabel('registered events detected (of 7)'); ax.set_ylim(-0.5, 7.6); ax.legend(loc='lower right')
ax.set_title('Operating points: alert volume vs. events detected (q = threshold quantile, k = persistence minutes)')
save(fig, 'f2_operating_points.png')

# ---- R3: real-cluster warning example (stress test, compute002) ----
ev_start = pd.Timestamp('2026-10-21 19:23:58', tz='UTC'); ev_end = pd.Timestamp('2026-10-21 19:46:28', tz='UTC')
g = df[(df.node_id == 'compute002') & (df.minute_utc >= ev_start - pd.Timedelta(minutes=60)) & (df.minute_utc <= ev_end + pd.Timedelta(minutes=40))]
fig, axs = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True, gridspec_kw={'hspace': 0.15})
axs[0].plot(g.minute_utc, g.r_cpu_utilisation_pct_mean, color=WARN, label='CPU utilisation % (1-min mean)')
axs[0].plot(g.minute_utc, g.r_memory_used_pct_mean, color=INK2, lw=1.4, label='memory used %')
axs[0].axhline(95, color=RULE_C, ls='--', lw=1); axs[0].text(g.minute_utc.iloc[0], 96, 'static CPU threshold 95 %', color=RULE_C, fontsize=8, va='bottom')
axs[0].set_ylabel('%'); axs[0].legend(loc='center left', fontsize=8.5); axs[0].set_ylim(0, 110)
th_if = S['ifwa_threshold']; th_l = S['lstm_threshold']
axs[1].plot(g.minute_utc, g.ifwa_score, color=IF_C); axs[1].axhline(th_if, color=IF_C, ls='--', lw=1); axs[1].set_ylabel('IF score')
axs[2].plot(g.minute_utc, g.lstm_score, color=LSTM_C); axs[2].axhline(th_l, color=LSTM_C, ls='--', lw=1); axs[2].set_ylabel('LSTM score'); axs[2].set_yscale('log')
first_if = g[(g.ifwa_flag == 1) & (g.minute_utc >= ev_start - pd.Timedelta(minutes=30))].minute_utc.min()
first_l = g[(g.lstm_flag == 1) & (g.minute_utc >= ev_start - pd.Timedelta(minutes=30))].minute_utc.min()
for ax in axs:
    ax.axvspan(ev_start, ev_end, color='#F6D58E', alpha=0.35, lw=0)
    ax.axvline(first_if, color=IF_C, ls=':', lw=1.6); ax.axvline(first_l, color=LSTM_C, ls=':', lw=1.6)
txt = (f"Event (registered): stress test on compute002\nstart {ev_start:%H:%M:%S}, end {ev_end:%H:%M:%S} UTC\n"
       f"IF first flag: {first_if:%H:%M}  ({(first_if-ev_start).total_seconds()/60:+.1f} min)\n"
       f"LSTM first flag: {first_l:%H:%M}  ({(first_l-ev_start).total_seconds()/60:+.1f} min)\n"
       f"Static rules: no alert (1-min CPU mean stayed below 95 %)")
axs[1].text(0.01, 0.95, txt, transform=axs[1].transAxes, va='top', fontsize=8.3, bbox=dict(fc='white', ec='#B9BCC2', boxstyle='round,pad=0.4'))
axs[2].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M')); axs[2].set_xlabel('21 October 2026 (UTC) · shaded = registered event window')
axs[0].set_title('Real-cluster example: detection at onset, not hours ahead')
save(fig, 'f3_real_event_timeline.png')
json.dump({'first_if': str(first_if), 'first_lstm': str(first_l)}, open(A / 'f3_meta.json', 'w'))

# ---- R4: alert funnel from the dashboard engine replay ----
r30 = [r for r in rp if r['cooldown_min'] == 30 and r['ml_signals']][0]
r0 = [r for r in rp if r['cooldown_min'] == 0][0]; r60 = [r for r in rp if r['cooldown_min'] == 60][0]
stages = ['minutes with\nany evidence', 'confirmed by\n2-min persistence', 'episodes (grouped by\nnode + event type)',
          'notifications\nno cooldown', 'notifications\n30-min cooldown', 'notifications\n60-min cooldown']
vals = [r30['minutes_with_evidence'], r30['persistence_confirmed_minutes'], r30['episodes'], r0['webhooks_sent'], r30['webhooks_sent'], r60['webhooks_sent']]
fig, ax = plt.subplots(figsize=(10, 3.8))
colors = [OTHER, OTHER, '#7C8DB5', CRIT, LSTM_C, LSTM_C]
ax.bar(range(6), vals, color=colors, width=0.62)
for i, v in enumerate(vals): ax.text(i, v + 12, str(v), ha='center', fontsize=10, fontweight='bold')
ax.set_xticks(range(6), stages, fontsize=8.5); ax.set_ylabel('count over the 2.1-day test period'); ax.grid(axis='x', visible=False)
ax.set_title('How model scores become operator notifications: dashboard alert engine replay (3 compute nodes)')
save(fig, 'f4_alert_funnel.png')

# ---- R5: decision flow ----
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.set_xlim(0, 110); ax.set_ylim(0, 46); ax.axis('off')


def box(x, y, w, h, t, b, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.2', fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h - 1.8, t, ha='center', va='top', fontsize=9, fontweight='bold', color=INK)
    ax.text(x + w / 2, y + h - 5.2, b, ha='center', va='top', fontsize=7.6, color=INK2, linespacing=1.35)


def arr(p, q): ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=11, lw=1.2, color='#374151'))


box(1, 26, 18, 18, '1. Telemetry', 'Prometheus scrape (15 s)\nup / staleness check\n> 120 s old → STALE\nup = 0 → P1 node offline', '#ECFEFF', '#0E7490')
box(23, 34, 22, 11, '2a. Static thresholds', 'CPU ≥ 95 %, iowait ≥ 35 %\nmem ≥ 88 % (P2) / 95 % (P1)\nroot, /scratch ≥ 90 %, load ≥ 1.25×', '#FFF7ED', RULE_C)
box(23, 19, 22, 13, '2b. Isolation Forest', 'score = −score_samples(x)\nflag if score ≥ node threshold\n(q99 of normal training)', '#FDF2F4', IF_C)
box(23, 3, 22, 14, '2c. LSTM forecaster', 'forecast next minute from\nlast 30 min; score = RMS of\nstandardised residuals ≥ q99', '#EFF6FF', LSTM_C)
box(50, 15, 18, 22, '3. Evidence', 'each signal kept separate\n(source, metric, value,\nthreshold, summary)\nP1 > P2; telemetry\nlisted before model flags', '#F3F4F6', '#6B7280')
box(72, 15, 17, 22, '4. Persistence', '2 consecutive minutes\nwith evidence →\nconfirmed alert\nSlurm DRAIN/MAINT →\nsuppressed', '#F3F4F6', '#6B7280')
box(93, 26, 16, 18, '5a. Episode', 'grouped by node +\nevent type; points\nadded while active;\nauto-resolve after 3\nhealthy minutes', '#ECFDF5', '#047857')
box(93, 3, 16, 20, '5b. Notification', 'new episode only;\n≤ 1 per node per\n30 min (cooldown);\nP1 → email; node,\ntime, reason, check', '#ECFDF5', '#047857')
arr((19, 38), (23, 39)); arr((19, 33), (23, 26)); arr((19, 29), (23, 10))
arr((45, 39), (50, 30)); arr((45, 26), (50, 26)); arr((45, 10), (50, 21))
arr((68, 26), (72, 26)); arr((89, 30), (93, 34)); arr((89, 22), (93, 15))
ax.set_title('Decision process: from a telemetry sample to an operator alert (implemented in dashboard/backend/app/alert_engine.py)', fontsize=10.5)
save(fig, 'f5_decision_flow.png')

# ---- R6: IF score distribution by context (report section 8.3) ----
fig, ax = plt.subplots(figsize=(9, 3.8))
bins = np.linspace(0.35, 0.85, 80)
for ctx, colr, lab in [('normal_idle', OTHER, 'normal / idle'), ('healthy_workload', WARN, 'healthy workloads (benchmarks, bursts)'),
                       ('registered_event', CRIT, 'registered events'), ('post_restart_regime', LSTM_C, 'after 31 Oct exporter restarts')]:
    v = df.loc[df.context == ctx, 'if6_score'].dropna()
    ax.hist(v, bins=bins, density=True, histtype='step', lw=1.8, color=colr, label=f"{lab} (n={len(v):,})")
ax.axvline(S['if6_threshold'], color=INK, ls='--', lw=1.2); ax.text(S['if6_threshold'] + 0.003, ax.get_ylim()[1] * 0.45, f"threshold {S['if6_threshold']:.4f}", fontsize=8.5)
ax.set_xlabel('Isolation Forest V6 anomaly score (higher = more unusual)'); ax.set_ylabel('density'); ax.legend(fontsize=8.5, loc='upper left', bbox_to_anchor=(0.12, 1.0))
ax.set_title('Isolation Forest V6 score distribution by operating context (all compute-node minutes)')
save(fig, 'f6_if_score_distribution.png')
