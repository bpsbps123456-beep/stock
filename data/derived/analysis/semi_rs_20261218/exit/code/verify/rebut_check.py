"""반박 1: run.py를 부르지 않고 원자료(1분봉)에서 시가·D1/D2 09:35·09:45·10:00을 다시 계산해 daily.csv와 맞춘다. 비용 0%."""
import json, os
import numpy as np, pandas as pd
H=os.path.dirname(os.path.abspath(__file__)); X=os.path.dirname(os.path.dirname(H)); C=os.path.join(X,"..","cache","exit"); O=os.path.join(X,"results","verify")
d=pd.read_parquet(os.path.join(C,"bars1m_open.parquet")); d=d[d.v>0]
t=d.t.dt.tz_convert("America/New_York"); d=d.assign(day=t.dt.strftime("%Y-%m-%d"),m=t.dt.hour*60+t.dt.minute)
d=d[(d.m>=570)&(d.m<605)].sort_values(["symbol","day","m"])
op=d[d.m<600].groupby(["symbol","day"]).o.first().unstack(0)
def at(m): return d[d.m<m].groupby(["symbol","day"]).c.last().unstack(0).reindex(index=op.index,columns=op.columns)
P={m:at(m) for m in range(571,606)}
mem=json.load(open(os.path.join(X,"results","members_h2.json"),encoding="utf-8"))
R=pd.read_csv(os.path.join(X,"results","daily.csv"),index_col=0); W=pd.read_csv(os.path.join(X,"results","daily_ew.csv"),index_col=0)
days=list(op.index); rows=[];ew=[];curve=[]
for v in sorted(mem.values(),key=lambda z:z["entry"]):
    e=v["entry"]
    if e>"2026-12-22": continue
    n=days[days.index(e)+1]; s=v["ranking"][:3]; M=[x for x in v["members"] if x in op.columns]
    r={"entry":e};w={"entry":e}
    for k,m in (("0935",575),("0945",585),("1000",600)):
        for nm,dd in (("D1_",e),("D2_",n)):
            q=P[m].loc[dd]/op.loc[e]-1; r[nm+k]=q[s].mean(); w[nm+k]=q[M].mean()
    q=op.loc[n]/op.loc[e]-1; r["D2_OPEN"]=q[s].mean(); w["D2_OPEN"]=q[M].mean()
    a=P[600].loc[e]; r["ROLL_1000"]=(P[600].loc[n]/a-1)[s].mean()   # 10:00에 사서 다음 날 10:00에 팔기(한 묶음 회계용)
    r["next_overlap"]=0
    curve.append({"entry":e,**{str(m):(P[m].loc[n]/op.loc[e]-1)[s].mean() for m in P}})
    rows.append(r);ew.append(w)
r=pd.DataFrame(rows).set_index("entry"); w=pd.DataFrame(ew).set_index("entry"); cv=pd.DataFrame(curve).set_index("entry")
ks=[k for k in r if k in R]
out={"n":len(r),"max_abs_diff_top3":{k:float((r[k]-R.loc[r.index,k]).abs().max()) for k in ks},"max_abs_diff_ew":{k:float((w[k]-W.loc[w.index,k]).abs().max()) for k in ks}}
print(json.dumps(out,indent=1)); json.dump(out,open(os.path.join(O,"rebut_check.json"),"w"),indent=1)
r[["ROLL_1000"]].join(cv).to_json(os.path.join(O,"rebut_curve.json"),orient="index")
