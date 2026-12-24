"""독립 재계산 (나)(다)(라): methods.csv -> 갈아타기 규칙, 귀무, 시점. adapt.py·add.py를 보지 않고 BRIEF 문구로 짬."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[k]="2"
import json, pathlib, sys, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
A=pathlib.Path(__file__).resolve().parents[2]; OUT=A/"results/verify/recalc.json"
D=pd.read_csv(A/"results/methods.csv",index_col=0).drop(columns=["CASH","QQQ"]); names=list(D); X=D.values; N,K=X.shape
dates=np.array(D.index); s2=int((dates<"2026-07-01").sum()); s3=int((dates<"2026-11-02").sum()); sh=int((dates<"2026-03-30").sum())
Ls=(5,10,21,42,63)
wk=pd.to_datetime(dates); wk=np.array([(d-pd.Timedelta(days=d.weekday())).strftime("%Y-%m-%d") for d in wk])
def score(X,L,lag=1):
    """행 i = 진입일 i에 쓰는 점수: i-lag-L … i-lag-1 (lag=1이면 마지막이 D-2)"""
    cs=np.vstack([np.zeros((1,X.shape[1])),np.cumsum(np.log1p(X),0)]); S=np.full(X.shape,np.nan)
    i=np.arange(L+lag,len(X)); S[i]=np.exp(cs[i-lag]-cs[i-lag-L])-1; return S
def weights(X,rule,L,p,step,lag=1,cur0=None,start=None):
    S=score(X,L,lag); n,k=X.shape; W=np.full((n,k),np.nan); slots=[]; cur=None; w=None
    for i in range(n):
        if rule[0]=="F" and i==start: cur=cur0
        if FL[step][p][i] and not np.isnan(S[i,0]):
            s=S[i]
            if rule[0]=="A": w=np.eye(k)[np.argmax(s)]
            elif rule[0]=="R": w=np.eye(k)[np.argmin(s)]
            elif rule[0]=="C": w=np.zeros(k); w[np.argsort(-s,kind="stable")[:6]]=1/6
            elif rule[0]=="D": w=np.full(k,1/18); w[np.argsort(s,kind="stable")[:6]]=0
            elif rule[0]=="B":
                slots=(slots+[np.argmax(s)])[-4:]; w=np.zeros(k)
                for q in slots: w[q]+=1/4
                w+=(4-len(slots))/4/k   # 아직 없던 칸은 고르게 섞기
            elif rule[0]=="F" and cur is not None and s[cur]<s.mean(): cur=int(np.argmax(s))
        if rule[0]=="F": w=None if cur is None else np.eye(k)[cur]
        if w is not None: W[i]=w
    return W
def wmat(a):
    u=sorted(set(wk[a:])); M=np.zeros((N,len(u)))
    for i in range(a,N): M[i,u.index(wk[i])]=1
    return M,len(u)
M2,n2=wmat(s2); M3,n3=wmat(s3)
MOD5="mod5" in sys.argv   # 첫 재계산 방식. 기본은 달력 요일(그 요일이 휴장이면 다음 거래일)
def flag(step):
    i=np.arange(N)
    if step==21 or MOD5: return [i%step==p for p in range(step)]
    dt=pd.to_datetime(dates).values; o=[]
    for p in range(5):
        f=np.zeros(N,bool)
        for u in sorted(set(wk)):
            q=np.searchsorted(dt,np.datetime64(pd.Timestamp(str(u))+pd.Timedelta(days=p)))
            if q<N: f[q]=1
        o.append(f)
    return o
FL={5:flag(5),21:flag(21)}
RULES={"A":5,"B":5,"C":5,"R":5,"D":5,"Am":21,"Bm":21,"Dm":21,"F":5,"Fm":21,"F_tab":5,"Fm_tab":21}
def allW(X,rule,lag=1,Lset=Ls):
    step=RULES[rule]; o=[]
    for L in Lset:
        for p in range(step):
            if rule in("F","Fm"): o.append(np.mean([weights(X,"F",L,p,step,lag,c,s2) for c in range(K)],0))
            elif rule[0]=="F": o.append(weights(X,"F",L,p,step,lag,1,s2))
            else: o.append(weights(X,rule,L,p,step,lag))
    return np.array(o)
def week(W,X,M):       # (칸, 주) %p
    d=((np.nan_to_num(W)-1/K)*X).sum(-1)*100
    return d@M
if __name__=="__main__":
    t0=time.time(); sm=json.load(open(A/"results/summary.json",encoding="utf-8")); ad=json.load(open(A/"results/add.json",encoding="utf-8"))
    ref={**sm["rules"],**ad["rules"]}; j=json.load(open(OUT,encoding="utf-8")) if OUT.exists() else {}
    if "null" not in sys.argv:
        r={}; WW={}
        for q in RULES:
            W=allW(X,q); WW[q]=W; assert not np.isnan(W[:,s2:]).any(),q
            a,b=week(W,X,M2),week(W,X,M3); T=a.mean(); wm=a.mean(0)
            r[q]=dict(T=T,win=float((a>0).mean()),win_worst=float((a>0).mean(1).min()),T_N2w=float(b.mean()),win_N2w=float((b>0).mean()),
                T_wo2=float(np.sort(a,1)[:,:-2].mean()),tilt=float(((np.nan_to_num(W).mean(0)[s2:].mean(0)-1/K)*X[s2:].mean(0)).sum()*100*(N-s2)/n2),weeks=[n2,n3])
            z=ref[q]; r[q]["ref"]=dict(T=z["H2"]["T"],win=z["H2"]["win_mean"],win_worst=z["H2"]["win_worst"],T_N2w=z["N2w"]["T"],win_N2w=z["N2w"]["win_mean"],T_wo2=z["H2"]["T_wo_best2"])
            r[q]["max_gap"]=max(abs(r[q][k]-v) for k,v in r[q]["ref"].items())
            print(q,{k:round(v,4) if not isinstance(v,(list,dict)) else v for k,v in r[q].items() if k!="ref"})
        # 선택 표(시작 요일 0) choices.csv는 뜻을 몰라 위상 전부와 견준다
        # 달 1위의 다음 달 순위
        mo=np.array([d[:7] for d in dates]); um=sorted(set(mo)); MR=np.array([np.prod(1+X[mo==u],0)-1 for u in um])
        nx=[]
        for i,u in enumerate(um[:-1]):
            best=int(np.argmax(MR[i])); rk=1+int((MR[i+1]>MR[i+1][best]).sum()); nx.append([u,names[best],rk])
        h2=[x[2] for x in nx if x[0]>="2026-07"]
        print(nx,np.mean(h2),np.mean([x[2] for x in nx]))
        # 이어짐 상관(스피어만): 매 진입일을 결정일로, H2
        rk=lambda s: pd.Series(s).rank().values
        ic={}
        for h in (5,21):
            for start,lab in ((s2,"H2"),(0,"all")):
                for endin in (True,):
                    ic[f"next{h}|{lab}"]={L:float(np.mean([np.corrcoef(rk(S[i]),rk(np.prod(1+X[i:i+h],0)))[0,1] for i in range(max(start,L+1),N-h+1)])) for L in Ls for S in [score(X,L)]}
            print(h,ic[f"next{h}|H2"],np.mean(list(ic[f"next{h}|H2"].values())),"all",np.mean(list(ic[f"next{h}|all"].values())),"ref",sm["persistence"][f"next{h}"]["ic_L"])
        # (라) 시점: D-1 진입분(결정일 하루 앞)을 바꾸면 선택이 바뀌는가
        rng=np.random.default_rng(3); tm={}
        for q in ("A","B","C","R","D","Am","F_tab"):
            step=RULES[q]; ch1=ch2=tot=0
            for L in Ls:
                for p in range(step):
                    for i in range(s2,N):
                        if not FL[step][p][i] or (q!="A" and i%7): continue
                        base=weights(X[:i+1],q,L,p,step,1,1,s2)[i]
                        Y=X[:i+1].copy(); Y[i-1:]=rng.normal(0,.3,Y[i-1:].shape).clip(-.9); ch1+=not np.allclose(weights(Y,q,L,p,step,1,1,s2)[i],base)
                        Y=X[:i+1].copy(); Y[i-2]=rng.normal(0,.3,K).clip(-.9); ch2+=not np.allclose(weights(Y,q,L,p,step,1,1,s2)[i],base); tot+=1
            W0=allW(X,q,lag=0)
            tm[q]=dict(decisions=tot,changed_if_D1_and_later_scrambled=ch1,changed_if_D2_scrambled=ch2,T_lag1=r[q]["T"],T_if_D1_included=float(week(W0,X,M2).mean()),T_if_one_more_day_old=float(week(allW(X,q,lag=2),X,M2).mean()),
                    cells_choice_differs_when_D1_included=float((np.abs(W0[:,s2:]-WW[q][:,s2:]).sum(-1)>1e-9).mean()))
            print(q,tm[q])
        # choices.csv 대조
        cf=pd.read_csv(A/"results/choices.csv"); print(cf[cf.entry.between("2026-07-01","2026-07-14")].to_string())
        cm={}
        for L in Ls:
            v=cf[f"L{L}"].values; best=None
            for lag in (0,1,2):
                am=np.argmax(np.nan_to_num(score(X,L,lag),nan=-9),1); 
                cm[f"L{L}|daily1st|lag{lag}"]=float(np.mean([v[i]==names[am[i]] for i in range(s2,N)]))
                for p in range(5):
                    w=weights(X,"A",L,p,5,lag); cm[f"L{L}|wk{p}|lag{lag}"]=float(np.mean([v[i]==names[int(np.argmax(w[i]))] for i in range(s2,N)]))
        print({k:v for k,v in cm.items() if v>.99}); 
        j["rules_mod5" if MOD5 else "rules"]=r; j.update(months=dict(rows=nx,mean_jul_nov=float(np.mean(h2)),mean_all=float(np.mean([x[2] for x in nx]))),persistence=ic,timing=tm,choices_match={k:v for k,v in cm.items() if v>.99})
    else:
        R=1000; rng=np.random.default_rng(777); res={}; seg=[(M2,"H2"),(M3,"N2w")]
        refn={**sm["null"],**ad["null"]}; ST=[ [i for i,n in enumerate(names) if (n[0],n[3:])==g] for g in (("E","1000"),("E","NEXT"),("S","1000"),("S","NEXT"))]
        perms=[rng.permutation(K) for _ in range(R)]
        sp=[]
        for _ in range(R):
            q=np.arange(K)
            for g in ST: q[g]=rng.permutation(g)
            sp.append(q)
        for q in ("A","B","C","R","D","Am","Bm","Dm","F","Fm"):
            Wm=allW(X,q); Wm=np.nan_to_num(Wm).mean(0)-1/K
            for M,lab in seg:
                G=(Wm.T@(M.sum(1)[:,None]*X))*100/M.shape[1]   # G[a,b]: a의 비중을 b의 수익에 달았을 때
                T=np.trace(G); f=lambda P:np.array([G[np.arange(K),p].sum() for p in P])
                a,b=f(perms),f(sp); res[f"N1|{q}|{lab}"]=dict(T=float(T),pct=float((a<T).mean()*100),pct_strata=float((b<T).mean()*100),sd=float(a.std()),ref=refn[f"N1|{q}|{lab}"].get("pct"),ref_strata=refn[f"N1|{q}|{lab}"].get("pct_strata"))
        # N2: 넘파이로 한꺼번에(A,B,C,R,D,Am,Bm,Dm). 3/30 앞은 그대로 둔다
        blk=[np.arange(i,min(i+5,N)) for i in range(sh,N,5)]; Wcal=M2.sum(1); tot={q:[] for q in ("A","B","C","R","D","Am","Bm","Dm")}
        idx=np.arange(N)
        def Tfast(Y):
            o={q:0. for q in tot}; cnt={5:0,21:0}; base=(Y.mean(1)*Wcal).sum()
            for L in Ls:
                S=score(Y,L); ok=~np.isnan(S[:,0]); top=np.argmax(np.where(np.isnan(S),-9,S),1); lo=np.argmin(np.where(np.isnan(S),9,S),1)
                order=np.argsort(np.where(np.isnan(S),0,S),1,kind="stable")
                for step in (5,21):
                    for p in range(step):
                        last=np.maximum.accumulate(np.where(FL[step][p],idx,-1)); i=idx[s2:]; l=last[s2:]; c=Wcal[s2:]; m="" if step==5 else "m"
                        first=np.argmax(ok&FL[step][p]); l=np.maximum(l,first)
                        y=Y[i]; g=lambda cols:(np.take_along_axis(y,cols,1).mean(1)*c).sum()
                        o["A"+m]+=g(top[l][:,None])-base*0; cnt[step]+=1
                        # B: 최근 4번의 1위(기록이 모자라면 있는 만큼)
                        de=np.where(FL[step][p]&ok)[0]; at=np.searchsorted(de,l); tt=np.stack([top[de[np.maximum(at-k,0)]] for k in range(4)],1); have=np.stack([at>=k for k in range(4)],1)
                        v=np.take_along_axis(y,tt,1); o["B"+m]+=(((v*have).sum(1)/4+(~have).sum(1)/4*y.mean(1))*c).sum()
                        o["D"+m]+=g(order[l][:,6:])
                        if step==5: o["R"]+=g(lo[l][:,None]); o["C"]+=g(order[l][:,-6:])
            return {q:(o[q]/cnt[21 if q[-1]=="m" else 5]-(Y*Wcal[:,None]).mean(1).sum())*100/n2 for q in tot}
        obs=Tfast(X); print({k:round(v,5) for k,v in obs.items()})
        for r_ in range(R):
            Y=X.copy(); Y[sh:]=X[np.concatenate([blk[i] for i in rng.permutation(len(blk))])]
            for q,v in Tfast(Y).items(): tot[q].append(v)
        for q,v in tot.items():
            v=np.array(v); res[f"N2|{q}|H2"]=dict(T=obs[q],pct=float((v<obs[q]).mean()*100),mean=float(v.mean()),sd=float(v.std()),q95=float(np.quantile(v,.95)),ref=refn.get(f"N2|{q}|H2",{}).get("pct"),ref_mean=refn.get(f"N2|{q}|H2",{}).get("mean"))
        # 이어짐 상관의 주 순서 섞기, 달 흩어짐(결론 3)
        from scipy.stats import rankdata
        def IC(Y):
            o=[]
            for h in (5,21):
                lc=np.vstack([np.zeros((1,K)),np.cumsum(np.log1p(Y),0)]); i=np.arange(s2,N-h+1); f=rankdata(np.round(lc[i+h]-lc[i],10),axis=1)
                v=[]
                for L in Ls:
                    a=rankdata(np.round(lc[i-1]-lc[i-1-L],10),axis=1); u,w=a-a.mean(1,keepdims=True),f-f.mean(1,keepdims=True)
                    v.append(((u*w).sum(1)/np.sqrt((u*u).sum(1)*(w*w).sum(1))).mean())
                o.append(np.mean(v))
            return o
        ob=IC(X); z=[]
        for _ in range(R):
            Y=X.copy(); Y[sh:]=X[np.concatenate([blk[i] for i in rng.permutation(len(blk))])]; z.append(IC(Y))
        z=np.array(z)
        for q,h in enumerate((5,21)): res[f"IC|next{h}"]=dict(T=ob[q],pct=float((z[:,q]<ob[q]).mean()*100),mean=float(z[:,q].mean()),ref=sm["persistence"][f"next{h}"]["pct_vs_shuffle"],ref_T=sm["persistence"][f"next{h}"]["ic_mean"])
        mo=np.array([d[:7] for d in dates])
        def SP(Y,g):
            E=Y-Y.mean(1,keepdims=True); return sum((g==u).sum()*((E[g==u].mean(0)-E.mean(0))**2).sum() for u in np.unique(g))
        for lab,a0 in (("7/1~12/22",s2),("1/2~12/22",0)):
            Y=X[a0:]; g=mo[a0:]; b5=[np.arange(i,min(i+5,len(Y))) for i in range(0,len(Y),5)]; t=SP(Y,g)
            v=np.array([SP(Y[np.concatenate([b5[i] for i in rng.permutation(len(b5))])],g) for _ in range(R)])
            res[f"달 흩어짐|{lab}"]=dict(T=t,pct=float((v<t).mean()*100),mean=float(v.mean()),ref=ad["alive"][lab]["month_pct"])
        for k,v in res.items(): print(k,{a:round(b,4) if b is not None else None for a,b in v.items()})
        j["null_mod5" if MOD5 else "null"]=dict(R=R,seed=777,cells=res)
    json.dump(j,open(OUT,"w",encoding="utf-8"),ensure_ascii=False,indent=1,default=float); print("sec",time.time()-t0)
