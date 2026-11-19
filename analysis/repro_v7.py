from pathlib import Path as _P
HERE = _P(__file__).resolve().parent
REPO = HERE.parent
FEAT = REPO / 'models' / 'V7 model 1' / 'feature_engineering_duckdb_v6'
import numpy as np, pandas as pd, json, sklearn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score
D=str(FEAT)+'/'
tel=pd.read_parquet(D+'model_input_1min_v6.parquet'); lab=pd.read_parquet(D+'labels_1min_v6.parquet')
for f in (tel,lab): f['minute_utc']=pd.to_datetime(f.minute_utc,utc=True)
TC=tel.columns.tolist()
df=tel.merge(lab,on=['node_id','minute_utc'],how='inner',validate='one_to_one',suffixes=('','_label')).sort_values(['minute_utc','node_id']).reset_index(drop=True)
ut=np.array(sorted(df.minute_utc.unique())); n=len(ut); te_=int(n*.7); ve=int(n*.85)
tr=df[df.minute_utc<=ut[te_-1]]; va=df[(df.minute_utc>ut[te_-1])&(df.minute_utc<=ut[ve-1])]; te=df[df.minute_utc>ut[ve-1]]
NF={'node_id','minute_utc','event_id','event_class','event_phase','operational_event_observed','operational_event_window','is_any_anomaly','is_anomaly','is_failure','is_benchmark_active','is_unlabelled_stress_burst','planned_maintenance','node_available','temperature_sensor_missing','failure_within_1h','failure_within_6h','minute_overlap_fraction','exclude_from_normal_train','split'}
feats=[c for c in TC if c not in NF and pd.api.types.is_numeric_dtype(df[c])]
med=tr[feats].median().fillna(0)
mk=lambda p:p[feats].replace([np.inf,-np.inf],np.nan).fillna(med).astype(float)
clean=~tr.exclude_from_normal_train.fillna(True).astype(bool)
for c in ['operational_event_window','is_any_anomaly','is_benchmark_active','is_unlabelled_stress_burst']: clean&=tr[c].fillna(0).astype(int).eq(0)
m=IsolationForest(n_estimators=300,max_samples='auto',contamination='auto',max_features=1.0,bootstrap=False,random_state=42,n_jobs=-1).fit(mk(tr)[clean])
s=lambda p:-m.score_samples(mk(p))
df['score']=np.nan
for p in (tr,va,te): df.loc[p.index,'score']=s(p)
df['split']=np.where(df.index.isin(tr.index),'train',np.where(df.index.isin(va.index),'validation','test'))
th={}
for nd in sorted(df.node_id.unique()):
    th[nd]=float(np.quantile(df.loc[tr.index][(tr.node_id==nd)&clean].score if False else df.loc[tr.index[(tr.node_id==nd).values & clean.values],'score'],0.99))
gth=float(np.quantile(df.loc[tr.index[clean.values],'score'],0.99))
df['th']=df.node_id.map(th); df['flag']=(df.score>=df.th).astype(int); df['gflag']=(df.score>=gth).astype(int)
print('sklearn',sklearn.__version__,'features',len(feats),'clean',int(clean.sum()))
print('thresholds',th,'global',gth)
T=df[df.split=='test']
print('test flags',T.flag.sum(),T.groupby('node_id').flag.sum().to_dict(),'global',T.gflag.sum())
for t in ['operational_event_window','is_any_anomaly','is_benchmark_active']:
    y=T[t].astype(int); print(t,y.sum(),'AP',round(average_precision_score(y,T.score),4),'P',round(precision_score(y,T.flag),4),'R',round(recall_score(y,T.flag),4),'F1',round(f1_score(y,T.flag),4),'| global P/R',round(precision_score(y,T.gflag),4),round(recall_score(y,T.gflag),4))
(HERE/'inputs').mkdir(exist_ok=True); df.to_parquet(HERE/'inputs'/'v7_repro_scored.parquet')
json.dump(dict(features=feats,thresholds=th,global_threshold=gth,clean=int(clean.sum()),splits={k:[str(v.minute_utc.min()),str(v.minute_utc.max()),len(v)] for k,v in [('train',tr),('validation',va),('test',te)]}),open(HERE/'inputs'/'v7_repro.json','w'),indent=1)
