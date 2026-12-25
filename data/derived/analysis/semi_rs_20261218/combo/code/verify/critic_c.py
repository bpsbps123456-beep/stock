"""비판 검증 C: 검정력·종이 기록 규칙 모의, 09:31 매수·23:55 매도 실행판, T3 2025 원인, T1을 넣은 이동 선택. 출력 results/verify/critic_c.json"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.dirname(H)); sys.dont_write_bytecode=True
import combo as c
import add as ad
B=c.B_; F=c.F; out={}; cum=c.cum
z=np.load(os.path.join(__import__("tempfile").gettempdir(),"_critic_tmp.npz")); dy,d,base,T1,e,rn,r10,v55=(z[k] for k in ("dy","d","base","T1","e","rn","r10","v55"))
S={k:(dy>=a)&(dy<=b) for k,(a,b) in c.WINS.items()}
def tt(v): v=np.asarray(v,float); v=v[np.isfinite(v)]; return {"mean":float(v.mean()*100),"sd":float(v.std(ddof=1)*100),"t":float(v.mean()/v.std(ddof=1)*len(v)**.5),"n":len(v)}
# 검정력
za,zb,z2=norm.ppf(.95),norm.ppf(.8),norm.ppf(.975); P={}
for lab,s in (("7월 이후",S["H2"]),("11월 이후",S["N2w"])):
    q=tt((v55-base)[s]) if False else tt(d[s])
    for sc,k in (("관측",1),("절반",.5),("3분의 1",1/3)):
        P[f"{lab} {sc}"]={"평균":q["mean"]*k,"sd":q["sd"],"한쪽5% 일수":int(np.ceil(((za+zb)*q["sd"]/(q["mean"]*k))**2)),"양쪽5% 일수":int(np.ceil(((z2+zb)*q["sd"]/(q["mean"]*k))**2))}
out["검정력"]=P
out["하루차 자기상관"]=[float(np.corrcoef(d[S["H2"]][:-k],d[S["H2"]][k:])[0,1]) for k in (1,2,3)]
# 종이 기록 규칙 모의(%p 합). 40일부터 매일 멈춤 점검, 80·120·160일에 채택 점검
rng=np.random.default_rng(3); v=d[S["H2"]]*100; v0=v-v.mean(); n=len(v)
def sim(mu,stop,ad_,N=160,R=20000):
    st=rng.integers(0,n,(R,N//5)); ix=((st[:,:,None]+np.arange(5))%n).reshape(R,-1); X=v0[ix]+mu; C=X.cumsum(1)
    done=np.zeros(R,int); day=np.full(R,N)
    for t in range(40,N+1):
        s=C[:,t-1]; live=done==0
        if t in ad_:
            top=np.sort(X[:,:t],1)[:,-3:].sum(1); a=live&(s>=ad_[t])&(s-top>0); done[a]=1; day[a]=t; live=done==0
        b=live&(s<=stop); done[b]=-1; day[b]=t
    r=done==0
    return {"채택":float((done==1).mean()),"중단":float((done==-1).mean()),"끝까지 미결(채택 안 함)":float(r.mean()),"평균 일수":float(day.mean())}
R={}
for nm,stop,a in (("A 멈춤-20 채택 80일+45·120일+45·160일+45",-20,{80:45,120:45,160:45}),("B 멈춤-15 채택 80일+45·120일+40·160일+45",-15,{80:45,120:40,160:45}),("C 멈춤-15 채택 120일+38만",-15,{120:38}),("D 멈춤-20 채택 60일+40·120일+40",-20,{60:40,120:40})):
    N=160 if 160 in a else 120
    R[nm]={f"참값 {m:.2f}":sim(m,stop,a,N) for m in (0,.18,.28,.40,.55)}
out["종이 규칙 모의"]=R
# 실행판: 09:31 매수
p=pd.read_parquet(os.path.join(c.CA,"panel.parquet")); D=c.build(p); mem=p[p["rank"]<=3]; tk=mem.pivot(index="e",columns="rank",values="ticker").reindex(dy).to_numpy()
b=pd.read_parquet(os.path.join(F,"cache","exit","bars1m_open.parquet"),columns=["symbol","t","o","c"]); b=b[b.symbol.isin(set(mem.ticker))]; t=b.t.dt.tz_convert("America/New_York"); b=b.assign(d=t.dt.strftime("%Y-%m-%d"),m=t.dt.hour*60+t.dt.minute-570)
C=b.pivot_table(index=["d","symbol"],columns="m",values="c").reindex(columns=range(35)).ffill(axis=1); O=b.sort_values("m").groupby(["d","symbol"]).o.first()
r31=np.full(rn.shape,np.nan); r55=r31.copy()
for i in np.where(S["H2"])[0]:
    for j in range(3):
        k=(dy[i],tk[i,j]); r31[i,j]=C.loc[k,0]/O.loc[k]-1; r55[i,j]=C.loc[k,24]/O.loc[k]-1
r31=np.nan_to_num(r31); wn=(dy>="2026-11-02")[:,None]; sell=np.where(wn,np.nan_to_num(r55),r10)
f=lambda r:(1+r)/(1+r31)-1
tab31=f(rn).mean(1); t131=(e*f(sell)+(1-e)*f(rn)).mean(1)
out["09:31 매수판"]={k:{"탭":cum(tab31[s]),"T1(겨울 09:55)":cum(t131[s]),"t":tt((t131-tab31)[s])["t"]} for k,s in S.items()}
out["스프레드 편도"]={f"{h:.2%}":{k:{"탭":cum(((1+base)*(1-h)**2-1)[s]),"T1":cum(((1+v55)*(1-h)**2-1)[s])} for k,s in S.items() if k in ("H2","N2w","11월","12월")} for h in (0,.001,.0025)}
# T3 2025·상반기
w=pd.read_parquet(os.path.join(c.CA,"wide.parquet")); out["wide 진입 끝"]=w[w.r_next.notna()].e.max()
g=w[(w.dvr<=100)&w.r_next.notna()&w.r_h1.notna()].copy(); q=g[g.s2.notna()].sort_values(["e","s2","s0","ticker"],ascending=[True,False,False,True]); q["rank"]=q.groupby("e").cumcount()+1
days=np.array(sorted(g.e.unique())); ew=g.groupby("e").r_next.mean().reindex(days).to_numpy(); sn=g[g.ret1>=.05].groupby("e").r_next.mean().reindex(days).to_numpy()-ew
G=c.grid_of(q,["ret1","r_next","r_h1"],3); en,on=ad.split_w(G["ret1"],sn); Rn,R1=np.nan_to_num(G["r_next"]),np.nan_to_num(G["r_h1"]); bs=Rn.mean(1); t1=(en*R1+(1-en)*Rn).mean(1); t3=on[:,0]*t1+(1-on[:,0])*bs
fl=np.nan_to_num(G["ret1"])>=.05; nt=(1+Rn)/(1+R1)-1
for lab,a,b_ in (("2025","2025-03-20","2025-12-31"),("2026H1","2026-01-02","2026-06-30")):
    s=(days>=a)&(days<=b_); out[f"T3 {lab}"]={"탭":cum(bs[s]),"T1":cum(t1[s]),"T3":cum(t3[s]),"온도계 켜짐":float(on[s].mean()),"T3-탭":tt((t3-bs)[s]),"T1-탭":tt((t1-bs)[s]),"급등−평균(상위100)":tt(sn[s]),"급등 상위3 10:30→시가":tt([nt[i][fl[i]].mean() for i in np.where(s)[0] if fl[i].any()])}
a=D["a"]; T3=a*T1+(1-a)*base; s=dy<"2026-07-01"; out["T3 2026H1 10:00"]={"탭":cum(base[s]),"T1":cum(T1[s]),"T3":cum(T3[s])}
# T1·T3를 넣고 매달·매주 갈아타기
X=pd.read_csv(os.path.join(c.RES,"grid_daily.csv"),index_col=0).reindex(dy); nm=list(X.columns)+["T1","T3"]; X=np.c_[X.to_numpy(),T1,T3]; K=np.vstack([np.zeros(len(nm)),np.cumsum(np.log1p(X),0)])
wk=np.array([pd.Timestamp(str(q_)).toordinal()-1 for q_ in dy])//7; mo=np.array([q_[:7] for q_ in dy]); W={}
for per,gg in (("매달",mo),("매주",wk)):
    fi=np.where(np.r_[True,gg[1:]!=gg[:-1]])[0]
    for L in (21,42,63):
        r=np.full(len(dy),np.nan); pk=[]
        for j,s0 in enumerate(fi):
            if dy[s0]<"2026-09-01": continue
            en_=fi[j+1] if j+1<len(fi) else len(dy); k=int((K[s0-1]-K[s0-1-L]).argmax()); r[s0:en_]=X[s0:en_,k]; pk.append(nm[k])
        W[f"{per}|{L}"]={k:cum(r[S[k]]) for k in ("N2w","11월","12월")}|{"T1 고른 횟수":pk.count("T1"),"번":len(pk)}
out["T1 넣은 갈아타기"]=W
# 규칙 13개만 두고 10월 말까지 7월~ 누적 1위
RU={**{r:c.combo(D,*k) for r,k in c.RULES.items()},"T1":T1,"T3":T3}
rk=pd.Series({k:cum(v[S["7~10월"]]) for k,v in RU.items()}).sort_values(ascending=False); out["13개 7~10월 순위"]=rk.round(1).to_dict()
i=int(np.where(dy=="2026-11-24")[0][0]); out["11/24"]=[[tk[i,j],round(float(D["x"][i,j]*100),1),round(float(r10[i,j]*100),1),round(float(rn[i,j]*100),1)] for j in range(3)]
out["11/24 뺀 누적"]={k:{"탭":cum(base[s&(dy!="2026-11-24")]),"T1":cum(T1[s&(dy!="2026-11-24")]),"차 합":float(d[s&(dy!="2026-11-24")].sum()*100)} for k,s in S.items() if k in("H2","N2w","11월")}
json.dump(out,open(os.path.join(B,"results","verify","critic_c.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=1); print(json.dumps(out,ensure_ascii=False,default=float))
