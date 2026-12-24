"""독립 재계산 (가): 메뉴 24칸 하루 수익. methods.py·adapt.py·add.py를 보지 않고 BRIEF 문구로 짬."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="2"
import json, pathlib, sys, time
import numpy as np, pandas as pd
A=pathlib.Path(__file__).resolve().parents[2]; C=A.parent/"cache"
OUT=A/"results/verify/recalc.json"
t0=time.time(); JUNE="june" in sys.argv  # june: 앞 연구의 6월 첫 3분 봉까지 넣어 14세션 평균을 온전히 만든다
mem={**json.load(open(A/"results/members_h1.json",encoding="utf-8")),
     **json.load(open(A.parent/"exit/results/members_h2.json",encoding="utf-8"))}
def rd(p,cols):
    d=pd.read_parquet(p,columns=["symbol","t"]+cols); d["d"]=d.t.dt.strftime("%Y-%m-%d"); d["m"]=d.t.dt.hour*60+d.t.dt.minute
    return d
one=pd.concat([rd(C/"adapt/bars1m_open_h1.parquet",list("ohlcv")),rd(C/"exit/bars1m_open.parquet",list("ohlcv"))]+([rd(C/"exit/bars1m_open_june.parquet",list("ohlcv"))] if JUNE else []))
dup=int(one.duplicated(["symbol","d","m"]).sum()); one=one.drop_duplicates(["symbol","d","m"],keep="last")
one=one.sort_values(["symbol","d","m"])
g=lambda q:one[q].groupby(["d","symbol"])
OPEN=g(one.m<600).o.first().unstack()                  # 정규장 시가(10:00 전 첫 봉)
P1000=g(one.m<600).c.last().unstack()                  # 10:00 직전 봉 종가
P0933=g(one.m<573).c.last().unstack(); P0934=g(one.m<574).c.last().unstack()
HI=g(one.m<573).h.max().unstack(); LO=g(one.m<573).l.min().unstack(); VOL=g(one.m<573).v.sum().unstack()
b=one[one.m<573].pivot(index=["d","symbol"],columns="m",values="c")
inc=((b[570]<b[571])&(b[571]<b[572])).unstack().fillna(False).astype(bool)
day=pd.read_parquet(C/"adapt/bars1d.parquet"); day["d"]=day.t.dt.strftime("%Y-%m-%d")
CL=day.pivot(index="d",columns="symbol",values="c"); VD=day.pivot(index="d",columns="symbol",values="v")
sess=list(CL.index); pos={d:i for i,d in enumerate(sess)}
pre=[rd(C/"adapt/bars5m_pre_h1.parquet",["h"])]
x=rd(C/"exit/bars5m_ext.parquet",["h"]); pre.append(x[(x.m>=240)&(x.m<570)])
pre=pd.concat(pre); PH=pre[pre.m<570].groupby(["d","symbol"]).h.max().unstack()
AVG14=VOL.reindex([s for s in sess if s>=VOL.index[0]]).shift(1).rolling(14,min_periods=5).mean()  # 최소 5세션(methods.py 79~81행 확인 뒤 맞춤, 처음엔 1)
ev={"E2":(5,1),"E3":(20,1),"E4":(1,-1),"E5":(5,-1)}
rows=[];picks={}
for dd,m in mem.items():
    e=m["entry"]
    if e>"2026-12-22": continue
    i=pos[dd]; assert sess[i+1]==e,(dd,e); nx=sess[i+2]; M=[s for s in m["members"]]
    sel={"E1":m["ranking"][:3]}
    for k,(n,s) in ev.items():
        r=(CL.iloc[i]/CL.iloc[i-n]-1).reindex(M).dropna()*s
        sel[k]=list(r.sort_values(ascending=False,kind="stable").index[:3])
    up=(CL.iloc[i]>CL.iloc[i-1]).reindex(M).fillna(False)
    vr=(VD.iloc[i]/VD.iloc[i-20:i].mean()).reindex(M)
    sel["E6"]=list(vr[up].dropna().sort_values(ascending=False,kind="stable").index[:3])
    p=P0933.loc[e].reindex(M); o=OPEN.loc[e].reindex(M); so=p/o-1
    top=lambda s:list(s.dropna().sort_values(ascending=False,kind="stable").index[:3])
    sel["S1"]=top(so); sel["S2"]=top(p/CL.loc[dd].reindex(M)-1)
    rg=(HI.loc[e]-LO.loc[e]).reindex(M); cp=(p-LO.loc[e].reindex(M))/rg
    sel["S3"]=top(so[inc.loc[e].reindex(M).fillna(False)&(cp>=.8)])
    sel["S4"]=top((VOL.loc[e]/AVG14.loc[e]).reindex(M)[so>0])
    sel["S5"]=top(so[p>PH.loc[e].reindex(M)])
    sel["S6"]=top(so.reindex(m["ranking"]))
    row={"entry":e}
    for k,L in sel.items():
        buy=(OPEN if k[0]=="E" else P0934).loc[e]
        for ex,sell in (("1000",P1000.loc[e]),("NEXT",OPEN.loc[nx])):
            r=[sell[s]/buy[s]-1 for s in L]
            row[f"{k}|{ex}"]=float(np.nansum(r))/3; picks[(e,f"{k}|{ex}")]=dict(zip(L,r))
    rows.append(row)
R=pd.DataFrame(rows).set_index("entry")
ref=pd.read_csv(A/"results/methods.csv",index_col=0)
assert list(R.index)==list(ref.index)
pk=pd.read_csv(A/"results/picks.csv"); pk={k:dict(zip(v.ticker,v.ret)) for k,v in pk.groupby(["entry","method"])}
rep={}
for c in R:
    df=(R[c]-ref[c]).abs(); bad=df.index[df>1e-6]
    rep[c]=dict(max_abs=float(df.max()),n_bad=len(bad),n_bad_h2=int((bad>="2026-07-01").sum()),pick_diff=sum(set(picks[(e,c)])!=set(pk.get((e,c),{})) for e in R.index),
        examples=[dict(entry=e,mine={k:round(v,6) for k,v in picks[(e,c)].items()},ref={k:round(v,6) for k,v in pk.get((e,c),{}).items()}) for e in bad[:4]])
    print(c,{k:v for k,v in rep[c].items() if k!="examples"}); [print("   ",x) for x in rep[c]["examples"]]
j=json.load(open(OUT,encoding="utf-8")) if OUT.exists() else {}
j["menu_june" if JUNE else "menu"]=dict(days=len(R),dup_1m=dup,cells=rep); json.dump(j,open(OUT,"w",encoding="utf-8"),ensure_ascii=False,indent=1)

print("sec",time.time()-t0)
