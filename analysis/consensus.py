exec(open(__import__('pathlib').Path(__file__).resolve().parent / 'sweep.py').read().split("typ = df[(df.split == 'test') & (df.minute_utc < RESTART)]\ntyp_days")[0])
typ_days = df[(df.split=='test')&(df.minute_utc<RESTART)].minute_utc.nunique()/1440
rows=[]
for qi in [0.99,0.995]:
  for ql in [0.99,0.995]:
    ti=float(np.nanquantile(df.loc[fit,'ifwa_score'],qi)); tl=float(np.nanquantile(df.loc[fit,'lstm_score'],ql))
    a=((df.ifwa_score>=ti)&(df.lstm_score>=tl)).astype(int)
    df['_g']=np.where(df.is_benchmark_active.astype(bool), a & df.rules_flag, a) | (df.r_node_up_min.fillna(1)<1).astype(int)
    for k in [2,3]:
      typ=df[(df.split=='test')&(df.minute_utc<RESTART)]
      n=notify(typ,'_g',k); det=[];leads=[]
      for _,w in win.iterrows():
        g=df[df.node_id==w.node_id]; lo,hi=w['min']-pd.Timedelta(minutes=30), w['max']+pd.Timedelta(minutes=15)
        ss=[s for c,s in streak_starts(g[(g.minute_utc>=lo-pd.Timedelta(hours=2))&(g.minute_utc<=hi)].sort_values('minute_utc'),'_g',k) if lo<=s<=hi]
        det.append(bool(ss));
        if ss: leads.append((min(ss)-w.start).total_seconds()/60)
      post=df[(df.split=='test')&(df.minute_utc>=RESTART)]
      rows.append(dict(if_q=qi,lstm_q=ql,k=k,typical_day=round(len(n)/typ_days,1),events=f"{sum(det)}/{len(det)}",
        post_restart_per_day=round(len(notify(post,'_g',k))/(post.minute_utc.nunique()/1440),1),
        workload_flag_pct=round(100*df.loc[(df.split=='test')&(df.context=='healthy_workload'),'_g'].mean(),1),
        idle_flag_pct=round(100*df.loc[(df.split=='test')&(df.context=='normal_idle'),'_g'].mean(),2)))
c=pd.DataFrame(rows); print(c.to_string()); c.to_csv(OUT/'real_consensus.csv',index=False)
