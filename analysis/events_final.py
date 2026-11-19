exec(open(__import__('pathlib').Path(__file__).resolve().parent / 'sweep.py').read().split("typ = df[(df.split == 'test') & (df.minute_utc < RESTART)]\ntyp_days")[0])
rows=[]
for _,w in win.sort_values('start').iterrows():
    g=df[df.node_id==w.node_id].sort_values('minute_utc'); lo,hi=w['min']-pd.Timedelta(minutes=30), w['max']+pd.Timedelta(minutes=15)
    rec=dict(event=w.event_id,node=w.node_id,cls=w.event_class,start=str(w.start)[:19],win=f"{w['min']:%H:%M}-{w['max']:%H:%M}")
    for col in ['rules_flag','if6_flag','v7_flag','ifwa_flag','lstm_flag']:
        ss=[s for c,s in streak_starts(g[(g.minute_utc>=lo-pd.Timedelta(hours=2))&(g.minute_utc<=hi)],col,2) if lo<=s<=hi]
        rec[col]=round((min(ss)-w.start).total_seconds()/60,1) if ss else None
    rows.append(rec)
e=pd.DataFrame(rows); print(e.to_string()); e.to_csv(OUT/'real_event_detection_final.csv',index=False)
print(e[['rules_flag','if6_flag','v7_flag','ifwa_flag','lstm_flag']].notna().sum())
