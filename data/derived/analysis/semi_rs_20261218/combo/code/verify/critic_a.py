"""비판 검증 A: 코드-문구 대조용 독립 재계산, T1 이득 분해, 23:55 매도, 시각 대안. 출력 results/verify/critic_a.json"""
import json, os, sys
import numpy as np, pandas as pd
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.dirname(H)); sys.dont_write_bytecode=True
import combo as c
B=c.B_; F=c.F; out={}
p=pd.read_parquet(os.path.join(c.CA,"panel.parquet")); D=c.build(p); dy=D["days"]
S={k:(dy>=a)&(dy<=b) for k,(a,b) in c.WINS.items()}; S["Q3"]=S["Q3"]
cum=c.cum; TH=c.TH
x3,rn,r10,base=D["x"][:,:3],D["rn"][:,:3],D["r10"][:,:3],D["base"]
e=np.mean([np.nan_to_num(x3)>=h for h in TH],0)
T1=(e*r10+(1-e)*rn).mean(1); d=T1-base
# 1 온도계 독립 재계산(날짜 순서 사전)
s=pd.Series(D["surge"],index=dy); bad=0
for W in c.WS:
    m=c.meter(D["surge"],W)
    for i in range(W+1,len(dy)):
        v=s.iloc[i-W-1:i-1].mean()
        bad+=not np.isclose(v,m[i],equal_nan=True)
bad2=0
for L in c.LS:
    t=c.trail(base,L)
    for i in range(L+1,len(dy)): bad2+=(np.prod(1+base[i-1-L:i-1])>1)!=bool(t[i])
out["온도계 불일치"],out["쉬기 불일치"]=int(bad),int(bad2)
q=pd.read_csv(os.path.join(c.RES,"rates.csv"),index_col=0); d5=q.ff_dec27.diff(5); z=d5/d5.rolling(60).std().shift(1)
z7=z[(z.index>="2026-06-20")]; out["ff_dec27 결측"]=int(q.ff_dec27.isna().sum()); out["z 결측 7월 이후"]=int(z7.isna().sum())
hit=D["sg"]>0
out["긴축 충격 결정일 수 H2"]=int((hit&S["H2"]).sum()); out["R1c 쉰 비율 lag별"]={l:float(c.after(hit,l)[S["H2"]].mean()) for l in c.LAG}
# S1f가 20위 안에서 3개를 못 채운 날
out["S1f 20위 안 못 채운 날(θ5%)"]=int((np.isclose(c.fill_w(np.nan_to_num(D["x"])>=.05).sum(1),1)==False)[S["H2"]].sum())
# 2 T1 이득 분해: 산 가격 대비 10:00→다음 시가 몫 g=rn-r10, d=-mean(e*g)
g=rn-r10
dec={}
for k in ("H2","7~10월","N2w","11월","12월"):
    z=S[k]; ez,gz=e[z],g[z]; tot=-(ez*gz).mean()*100
    lvl=-ez.mean()*gz.mean()*100
    day=-(ez.mean(1)*gz.mean(1)).mean()*100-lvl
    stk=tot-lvl-day
    dec[k]={"하루 이득 %p":tot,"그냥 덜 들고 간 몫":lvl,"날 고르기 몫":day,"같은 날 종목 고르기 몫":stk,"먼저 판 비율":float(ez.mean()),"전체 3종목 10:00→다음시가 %":gz.mean()*100,"급등 날 비율":float((ez.max(1)>0).mean())}
out["분해"]=dec
# 급등/비급등 10:00→시가 원수익, 날짜 묶음 t
def tt(v): v=np.asarray(v,float); v=v[np.isfinite(v)]; return {"mean":float(v.mean()*100),"sd":float(v.std(ddof=1)*100),"t":float(v.mean()/v.std(ddof=1)*len(v)**.5),"n":len(v)}
fl=np.nan_to_num(x3)>=.05
def dm(mask,z): return [g[i][mask[i]].mean() for i in np.where(z)[0] if mask[i].any()]
out["raw night"]={k:{"급등":tt(dm(fl,S[k])),"비급등":tt(dm(~fl,S[k]))} for k in ("H2","7~10월","N2w","11월","12월")}
# 전부 24:00 / 무작위로 같은 비율
rng=np.random.default_rng(1)
out["비교"]={k:{"탭":cum(base[S[k]]),"T1":cum(T1[S[k]]),"전부 10:00":cum(r10.mean(1)[S[k]]),"모두 같은 비율로 일부만 10:00":cum((base+(r10.mean(1)-base)*e[S[k]].mean())[S[k]]),
   "급등 있는 날만 그날 비율대로 3종목 고르게":cum((base+(r10.mean(1)-base)*e.mean(1))[S[k]])} for k in S}
# 5일묶음으로 날 섞기: 표시 행렬 e를 날짜 단위로 재배열
for k in ("H2","N2w"):
    ix=np.where(S[k])[0]; v=[]
    for _ in range(5000):
        o=ix[rng.permutation(len(ix))]; v.append(cum((e[o]*r10[ix]+(1-e[o])*rn[ix]).mean(1)))
    out["비교"][k]["날 섞기 백분위"]=float((np.array(v)<cum(T1[ix])).mean()*100); out["비교"][k]["날 섞기 중앙"]=float(np.median(v))
# 대칭 다듬기
out["다듬기"]={}
for k in ("H2","7~10월","N2w","11월","12월"):
    v=np.sort(d[S[k]])*100; nz=v[v!=0]
    out["다듬기"][k]={"합":v.sum(),"좋은3 뺌":v[:-3].sum(),"양쪽3 뺌":v[3:-3].sum(),"좋은3":v[-3:].tolist(),"나쁜3":v[:3].tolist(),"차이 난 날":len(nz),"이긴 날":int((nz>0).sum())}
out["좋은 날"]=[(dy[i],float(d[i]*100)) for i in np.where(S["N2w"])[0] if abs(d[i])>.02]
# 3 T1 매도 시각 바꾸기: 1분봉
mem=p[p["rank"]<=3]; syms=set(mem.ticker)
b=pd.concat([pd.read_parquet(os.path.join(F,"cache","exit","bars1m_open.parquet"))])
b=b[b.symbol.isin(syms)]; t=b.t.dt.tz_convert("America/New_York"); b=b.assign(d=t.dt.strftime("%Y-%m-%d"),m=t.dt.hour*60+t.dt.minute-570)
C=b.pivot_table(index=["d","symbol"],columns="m",values="c").reindex(columns=range(35)).ffill(axis=1)
O=b.sort_values("m").groupby(["d","symbol"]).o.first()
tk=mem.pivot(index="e",columns="rank",values="ticker").reindex(dy).to_numpy()
def at(m):   # m분 봉 종가
    r=np.full(rn.shape,np.nan)
    for i in np.where(S["H2"])[0]:
        for j in range(3):
            key=(dy[i],tk[i,j])
            if key in C.index: r[i,j]=C.loc[key,m]/O.loc[key]-1
    return r
A={m:at(m) for m in (4,9,14,19,21,24,26,27,29,34)}
out["1분봉 10:00 재현 최대오차"]=float(np.nanmax(np.abs(A[29]-r10)[S["H2"]])); out["1분봉 결측"]=int(np.isnan(A[29][S["H2"]]).sum())
out["매도 시각"]={}
for m,r in A.items():
    v=(e*np.nan_to_num(r)+(1-e)*rn).mean(1); lab=f"09:{31+m:02d}" if m<29 else f"10:{m-29:02d}"
    out["매도 시각"][lab]={k:cum(v[S[k]]) for k in S}|{"t_H2":tt((v-base)[S["H2"]])["t"],"t_N2w":tt((v-base)[S["N2w"]])["t"]}
v55=(e*np.nan_to_num(A[24])+(1-e)*rn).mean(1); w=dy>="2026-11-02"
mix=np.where(w,v55,T1); out["겨울만 09:55"]={k:cum(mix[S[k]]) for k in S}
out["09:55-10:00 하루차"]={k:tt((v55-T1)[S[k]]) for k in ("H2","N2w","11월","12월")}
out["09:55 좋은3 뺌"]={k:float(np.sort((mix-base)[S[k]])[:-3].sum()*100) for k in ("H2","N2w")}
np.savez(os.path.join(__import__("tempfile").gettempdir(),"_critic_tmp.npz"),dy=dy.astype(str),d=d,base=base,T1=T1,e=e,rn=rn,r10=r10,v55=mix)
json.dump(out,open(os.path.join(B,"results","verify","critic_a.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print(json.dumps(out,ensure_ascii=False,indent=0,default=float))
