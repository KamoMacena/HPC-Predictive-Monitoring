# Analysis: real-cluster evaluation behind the final report

These scripts produce the real-cluster results in `reports/Research_Report.md`: the three-model comparison, the false-alarm analysis, the early-warning table and the alert-engine replay. They read the V6 feature tables in `models/V7 model 1/feature_engineering_duckdb_v6/` and write to `analysis/outputs/`.

## Run order

Run each script from any directory:

| Step | Script | Produces | Report section |
| --- | --- | --- | --- |
| 0 (optional) | `repro_v7.py` | `inputs/v7_repro_scored.parquet`: Isolation Forest V7 scores and per-node thresholds (shipped, so this step can be skipped) | 7.1 |
| 1 | `real_eval.py` | Identical test set; Isolation Forest V6, workload-aware Isolation Forest, LSTM residual detector, static policy; `real_flags.parquet`, `real_comparison_test.csv`, `real_summary.json` | 6.3, 7.5, 7.6 |
| 2 | `sweep.py`, `consensus.py` | Threshold and persistence operating points | 7.6.3 |
| 3 | `events_final.py` | First-alert offset per registered event | 7.7 |
| 4 | `extra_eval.py` | Precision, recall, F1, PR-AUC, ROC-AUC; alert-burden stages; per-application workload analysis | 7.5, 7.6 |
| 5 | `replay_engine.py` | Replay of the test period through the dashboard's `SmartAlertEngine`; notification counts with and without cooldown | 8.6 |
| 6 | `figs_final.py` | Figures in `analysis/figures/` | Chapters 7–8 |

## Requirements

Python 3.10+ with `pandas`, `pyarrow`, `numpy`, `scikit-learn`, `torch` (CPU build), `matplotlib`, plus the dashboard backend requirements for step 5:

```bash
pip install -r ../dashboard/backend/requirements.txt pandas pyarrow scikit-learn torch matplotlib
```

All random seeds are fixed at 42. Running `real_eval.py` from a clean checkout reproduces `outputs/real_comparison_test.csv` exactly. The `outputs/` folder holds the results quoted in the report.
