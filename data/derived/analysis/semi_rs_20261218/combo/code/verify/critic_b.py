"""비판 검증 B: 7~10월만으로 골랐을 때, 다중 시험 할인, 검정력, 멈춤 규칙 모의, 뉴스 차이, 시간대 분해, T6 판정. 출력 results/verify/critic_b.json"""
import json, os, sys, itertools
import numpy as np, pandas as pd
from scipy.stats import norm
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.dirname(H)); sys.dont_write_bytecode=True
import combo as c
B=c.B_; F=c.F; out={}; cum=c.cum
z=np.load(os.path.join(__import__("tempfile").gettempdir(),"_critic_tmp.npz")); dy,d,base,T1,e,rn,r10,v55=(z[k] for k in ("dy","d","base","T1","e","rn","r10","v55"))
S={k:(dy>=a)&(dy<=b) for k,(a,b) in c.WINS.items()}
p=pd.read_parquet(os.path.join(c.CA,"panel.parquet")); D=c.build(p); x=np.nan_to_num(D["x"][:,:3])
def tt(v):
    v=np.asarray(v,float); v=v[np.isfinite(v)]; return {"mean":float(v.mean()*100),"sd":float(v.std(ddof=1)*100),"t":float(v.mean()/v.std(ddof=1)*len(v)**.5),"n":len(v)}
J,N=S["7~10월"],S["N2w"]
# --- 시각 × 문턱 × 방향 메뉴: 5분봉
mem=p[p["rank"]<=3]; tk=mem.pivot(index="e",columns="rank",values="ticker").reindex(dy).to_numpy()
b=pd.read_parquet(os.path.join(F,"cache","exit","bars5m_ext.parquet"),columns=["symbol","t","o","c"]); b=b[b.symbol.isin(set(mem.ticker))]
t=b.t.dt.tz_convert("America/New_York"); b=b.assign(d=t.dt.strftime("%Y-%m-%d"),m=(t.dt.hour*60+t.dt.minute))
Cc=b.pivot_table(index=["d","symbol"],columns="m",values="c").reindex(columns=range(240,1200,5)).ffill(axis=1)
O1=pd.read_parquet(os.path.join(F,"cache","exit","bars1m_open.parquet"),columns=["symbol","t","o"]); O1=O1[O1.symbol.isin(set(mem.ticker))]
O1=O1.assign(d=O1.t.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")).sort_values("t").groupby(["d","symbol"]).o.first()
def px(m):   # m분(자정부터)에 끝나는 5분봉 종가 / 시가 − 1
    r=np.full(rn.shape,np.nan)
    for i in np.where(S["H2"])[0]:
        for j in range(3):
            k=(dy[i],tk[i,j])
            if k in Cc.index: r[i,j]=Cc.loc[k,m-5]/O1.loc[k]-1
    return r
half=np.isin(dy,["2026-11-27","2026-12-24"])
TM={"10:00":600,"10:30":630,"11:00":660,"12:00":720,"13:00":780,"15:00":900,"16:00":960,"18:05":1085,"19:05":1145}
R={k:px(v) for k,v in TM.items()}
out["5분봉 10:00 대 1분봉 최대차"]=float(np.nanmax(np.abs(R["10:00"]-r10)[S["H2"]])); out["결측"]={k:int(np.isnan(v[S["H2"]]).sum()) for k,v in R.items()}
f=lambda r:np.where(np.isfinite(r),r,rn)
out["T1 매도 시각 더"]={k:{w:cum((e*f(r)+(1-e)*rn).mean(1)[S[w]]) for w in S}|{"t_H2":tt(((e*f(r)+(1-e)*rn).mean(1)-base)[S["H2"]])["t"]} for k,r in R.items()}
su=dy<"2026-11-01"
am8=np.where(su[:,None],f(R["19:05"]),f(R["18:05"])); v8=(e*am8+(1-e)*rn).mean(1); out["급등만 한국 08:05 매도(애프터)"]={w:cum(v8[S[w]]) for w in S}
k24=np.where(su[:,None],f(R["11:00"]),f(R["10:00"])); v24=(e*k24+(1-e)*rn).mean(1); out["급등만 한국 24:00 실시각(여름 11:00 ET)"]={w:cum(v24[S[w]]) for w in S}|{"t_H2":tt((v24-base)[S["H2"]])["t"]}
# 손해가 언제 났나: 급등(5%) 상위 3, 날짜 묶음
fl=x>=.05; fin=f(R["16:00"])
seg={"시가→10:00":r10,"10:00→16:00":(1+fin)/(1+r10)-1,"16:00→다음 시가":(1+rn)/(1+fin)-1}
out["구간별 원수익"]={k:{g:{w:tt([r[i][m[i]].mean() for i in np.where(S[w])[0] if m[i].any()]) for w in ("H2","7~10월","N2w")} for g,m in (("급등",fl),("비급등",~fl))} for k,r in seg.items()}
# --- (3) 7~10월만으로 고르기
G=pd.read_csv(os.path.join(c.RES,"grid_daily.csv"),index_col=0); X=G.reindex(dy).to_numpy(); nm=list(G.columns)
menu={n:X[:,j] for j,n in enumerate(nm)}; menu["T1"]=T1; a=D["a"]; menu["T3"]=a*T1+(1-a)*base
rk=lambda v,s:pd.Series({k:cum(u[s]) for k,u in v.items()}).sort_values(ascending=False)
r=rk(menu,J); rN=rk(menu,N); out["격자338 7~10월 순위"]={"T1 순위":int(r.index.get_loc("T1")+1),"T3":int(r.index.get_loc("T3")+1),"상위10":[[k,round(v,1),round(rN[k],1)] for k,v in r.head(10).items()],"T1 11월 이후 순위":int(rN.index.get_loc("T1")+1)}
sh=pd.Series({k:u[J].mean()/u[J].std(ddof=1) for k,u in menu.items() if u[J].std()>0}).sort_values(ascending=False); out["격자338 7~10월 샤프 순위 T1"]=int(sh.index.get_loc("T1")+1)
# 파는 방식 메뉴: 조건(급등/비급등/모두/전날 하락/갭상승/갭하락/거래량)×문턱×시각
q=p[p["rank"]<=3]; pv=lambda col:q.pivot(index="e",columns="rank",values=col).reindex(dy).to_numpy(float)
gap,rv,clv,r2=pv("gap_open"),pv("relvol"),pv("clv"),np.expm1(pv("ret2")); xx=pv("ret1"); xx=np.expm1(xx)
cond={"모두":np.ones_like(fl)}
for h in (.02,.03,.04,.05,.06,.07,.08,.10): cond[f"전날≥{h:.0%}"]=xx>=h; cond[f"전날<{h:.0%}"]=xx<h; cond[f"이틀≥{h:.0%}"]=r2>=h
for h in (0,.01,.02,.03): cond[f"갭≥{h:.0%}"]=gap>=h; cond[f"갭<{-h:.0%}"]=gap<-h if h else gap<0
for h in (1.5,2,3): cond[f"거래량≥{h}"]=rv>=h
for h in (.3,.5,.7): cond[f"종가위치<{h}"]=clv<h; cond[f"종가위치≥{h}"]=clv>=h
T={"10:00":r10,**{k:f(R[k]) for k in ("10:30","11:00","12:00","13:00","15:00","16:00")}}
M={}
for (cn,m),(tn,r_) in itertools.product(cond.items(),T.items()):
    M[f"{cn} → {tn}"]=np.where(m,r_,rn).mean(1); M[f"{cn} → 안 삼"]=np.where(m,0,rn).mean(1)
M["T1(문턱 평균) → 10:00"]=T1; M["탭"]=base
r=rk(M,J); rN=rk(M,N); out["파는 조건 메뉴"]={"개수":len(M),"T1 7~10월 순위":int(r.index.get_loc("T1(문턱 평균) → 10:00")+1),"상위15(7~10월,11월 이후)":[[k,round(v,1),round(rN[k],1)] for k,v in r.head(15).items()],
  "7~10월 상위 10%의 11월 이후 평균":float(rN[r.index[:len(M)//10]].mean()),"상위 10% 중 탭보다 높은 비율":float((rN[r.index[:len(M)//10]]>rN["탭"]).mean()),"전체 중 탭보다 높은 비율":float((rN>rN["탭"]).mean()),"7~10월 상위 1위의 11월 이후":float(rN[r.index[0]]),
  "T1 11월 이후 순위":int(rN.index.get_loc("T1(문턱 평균) → 10:00")+1),"순위 상관":float(r.rank().corr(rN.rank().reindex(r.index)))}
# 언제 알 수 있었나(확장 창)
g=(1+rn)/(1+r10)-1; ng=np.array([g[i][fl[i]].mean() if fl[i].any() else np.nan for i in range(len(dy))])
out["언제 알 수 있었나"]={f"{lo}~{hi}":{"급등 상위3 10:00→시가":tt(ng[(dy>=lo)&(dy<=hi)]),"T1-탭":tt(d[(dy>=lo)&(dy<=hi)])} for lo,hi in (("2026-01-02","2026-06-30"),("2026-07-01","2026-07-31"),("2026-07-01","2026-08-31"),("2026-07-01","2026-09-30"),("2026-07-01","2026-10-31"),("2026-01-02","2026-10-31"),("2026-11-02","2026-12-23"))}
out["2026 상반기 10:00 정확한 T1"]={"탭":cum(base[dy<"2026-07-01"]),"T1":cum(T1[dy<"2026-07-01"]),"전부 10:00":cum(r10.mean(1)[dy<"2026-07-01"])}
# --- 할인
n=int(S["H2"].sum()); th=tt(d[S["H2"]]); tn=tt(d[N]); tj=tt(d[J])
pv1=lambda t:1-norm.cdf(t)
out["다중 시험"]={"t":{"H2":th,"7~10월":tj,"11월 이후":tn},"한쪽 p H2":float(pv1(th["t"])),"본페로니":{k:float(min(1,pv1(th["t"])*k)) for k in (13,29,40,100,336,1000)},"무실력 최고 t 기대":{k:float((1-.5772)*norm.ppf(1-1/k)+.5772*norm.ppf(1-1/(k*np.e))) for k in (13,29,40,100,336,1000)}}
sel=[k for k in M if k!="탭"]; di=np.array([M[k]-base for k in sel]).T
def shrink(DI,s):
    Y=DI[s]*100; mu=Y.mean(0); se=Y.std(0,ddof=1)/len(Y)**.5; ok=se>0; tau2=max(0,(mu[ok]**2-se[ok]**2).mean()); return tau2
rng=np.random.default_rng(7)
for lab,s in (("7~10월",J),("H2",S["H2"])):
    tau2=shrink(di,s); v=tt(d[s]); se2=(v["mean"]/v["t"])**2; k=tau2/(tau2+se2); out.setdefault("수축",{})[lab]={"tau %p/일":tau2**.5,"수축 계수(0 중심)":k,"관측":v["mean"],"수축 뒤":v["mean"]*k}
# 뒤 구간 배율
out["뒤/앞 배율"]=tn["mean"]/tj["mean"]; out["뒤/앞 (11/24 제외)"]=float(d[N&(dy!="2026-11-24")].mean()*100/tj["mean"])
# 7~10월에서 고른 상위 규칙의 이득이 뒤에서 얼마나 남나(기준 대비 하루 %p)
mj,mn=di[J].mean(0)*100,di[N].mean(0)*100; o=np.argsort(-mj)[:len(sel)//10]; out["상위10% 이득 유지율"]={"앞":float(mj[o].mean()),"뒤":float(mn[o].mean()),"비율":float(mn[o].mean()/mj[o].mean())}
# 메뉴 최고를 고른 효과 보정(5일 묶음)
Y=di[S["H2"]]; keep=Y.std(0)>0; pb,mx=c.white(np.c_[Y[:,keep],d[S["H2"]]],rng,n=2000); out["메뉴 전체 White p(T1, H2)"]={"p":float(pb[-1]),"p_max":mx[len(pb)-1]}
Y=di[J]; keep=Y.std(0)>0; pb,mx=c.white(np.c_[Y[:,keep],d[J]],rng,n=2000); out["메뉴 전체 White p(T1, 7~10월만)"]={"p":float(pb[-1]),"p_max":mx[len(pb)-1]}
# --- 뉴스 차이
q=p[p.e>="2026-07-01"].copy(); q["x"]=np.expm1(q.ret1); q["ex"]=q.r_next-q.groupby("e").r_next.transform("mean"); q=q[q.x>=.05]; q["nw"]=np.where(q.n_pos>=1,"호재",np.where(q.n_news>=1,"기타","없음"))
def clus(s):   # 종목 평균 차이(없음−호재), 날짜 묶음 부트스트랩
    es=s.e.unique(); gb={k:v for k,v in s.groupby("e")}; A=np.array([[gb[k].ex[gb[k].nw==u].sum() for u in ("없음","호재")]+[(gb[k].nw==u).sum() for u in ("없음","호재")] for k in es])
    def st(w): u=w.sum(0); return (u[0]/u[2]-u[1]/u[3])*100
    v=np.array([st(A[rng.integers(0,len(es),len(es))]) for _ in range(4000)]); dd=s.pivot_table(index="e",columns="nw",values="ex"); dd=(dd["없음"]-dd["호재"]).dropna()
    return {"종목 평균 차이 %p":float(st(A)),"95%":[float(np.percentile(v,2.5)),float(np.percentile(v,97.5))],"같은 날 짝 차이":tt(dd)}
out["뉴스 없음−호재"]={f"{u}|{w}":clus(q[(q["rank"]<=n_)&(q.e>=c.WINS[w][0])&(q.e<=c.WINS[w][1])]) for u,n_ in (("100종목",100),("상위20",20)) for w in ("H2","7~10월","N2w")}
s4,s5=X[:,nm.index("S4c|없음|NEXT|없음")],X[:,nm.index("S5c|없음|NEXT|없음")]; out["S4c−S5c 하루차"]={w:tt((s4-s5)[S[w]]) for w in ("H2","7~10월","N2w")}
# --- T6 판정
ad=pd.read_csv(os.path.join(F,"adapt","results","methods.csv"),index_col=0); m=len(ad); idle=1-D["W"]["S1c"].sum(1)[:m]; s1=(D["W"]["S1c"]*D["rn"]).sum(1)[:m]
co=[k for k in ad.columns if k.endswith("|1000") and k!="E1|1000"]; T6=np.mean([s1+idle*ad[k].to_numpy() for k in co],0)
o=c.stats(T6,base[:m],np.ones(m),{k:v[:m] for k,v in S.items()}); out["T6 판정"]={k:{a:v[a] for a in ("cum","base","t","diff_wo_best3")} for k,v in o.items()}
json.dump(out,open(os.path.join(B,"results","verify","critic_b.json"),"w",encoding="utf-8"),ensure_ascii=False,indent=1); print(json.dumps(out,ensure_ascii=False,default=float))
