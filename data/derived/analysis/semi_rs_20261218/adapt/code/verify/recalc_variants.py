"""어긋난 칸의 원인 찾기: 주별 위상 정의, B 첫 칸 채우기, F 비교 상대·첫날 점검 변형."""
import recalc_rules as Q, numpy as np, pandas as pd, json, itertools, time
X,N,K,s2=Q.X,Q.N,Q.K,Q.s2; t0=time.time()
wd=pd.to_datetime(Q.dates).weekday.values
idx=np.arange(N)
def cal(kind):
    o=[]
    for p in range(5):
        f=np.zeros(N,bool)
        for w in sorted(set(Q.wk)):
            i=idx[Q.wk==w]
            if kind=="next": c=i[wd[i]>=p]; f[c[0] if len(c) else i[-1]]=1      # 그 요일이 휴장이면 다음 거래일, 없으면 그 주 마지막 날
            elif kind=="prev": c=i[wd[i]<=p]; f[c[-1] if len(c) else i[0]]=1
            elif kind=="skip": f[i[wd[i]==p]]=1
            elif kind=="nth": f[i[min(p,len(i)-1)]]=1
            elif kind=="next_only": c=i[wd[i]>=p]; f[c[:1]]=1
        o.append(f)
    return o
mod=lambda step,o0=0:[(idx-o0)%step==p for p in range(step)]
def run(rule,flags,fill="avail",cmp="mean",skip0=False,Fstart=None):
    a=[]
    for L in Q.Ls:
        S=Q.score(X,L); ok=~np.isnan(S[:,0]); ew=Q.score(X.mean(1,keepdims=True),L)[:,0]; med=np.median(S,1)
        ref={"mean":S.mean(1),"ewm":ew,"log":np.expm1(np.log1p(S).mean(1)),"median":med}[cmp]; top=np.argmax(np.where(np.isnan(S),-9,S),1)
        for f in flags:
            cols=[]
            if rule=="F":
                W=np.zeros((N,K)); cur=np.arange(K) if Fstart is None else np.array([Fstart])
                for i in range(s2,N):
                    if (f[i] or (skip0=='force' and i==s2)) and not(skip0 is True and i==s2): cur=np.where(S[i,cur]<ref[i],top[i],cur)
                    np.add.at(W[i],cur,1/len(cur))
            else:
                W=np.zeros((N,K)); sl=[]; w=None
                for i in range(N):
                    if f[i] and ok[i]:
                        if rule=="B":
                            if fill=="same" and not sl: sl=[top[i]]*4
                            sl=(sl+[top[i]])[-4:]; w=np.zeros(K)
                            for q in sl: w[q]+=1/(4 if fill=="ewrest" else len(sl))
                            if fill=="ewrest": w+=(4-len(sl))/4/K
                        elif rule=="A": w=np.eye(K)[top[i]]
                        elif rule=="R": w=np.eye(K)[np.argmin(S[i])]
                        elif rule=="C": w=np.zeros(K); w[np.argsort(-S[i],kind="stable")[:6]]=1/6
                        elif rule=="D": w=np.full(K,1/18); w[np.argsort(S[i],kind="stable")[:6]]=0
                    if w is not None: W[i]=w
            a.append(W)
    global LAST; W=np.array(a); LAST=W; x=Q.week(W,X,Q.M2); y=Q.week(W,X,Q.M3)
    return dict(T=x.mean(),win=(x>0).mean(),win_worst=(x>0).mean(1).min(),T_N2w=y.mean(),T_wo2=np.sort(x.mean(0))[:-2].mean())
sm=json.load(open(Q.A/"results/summary.json",encoding="utf-8"));ad=json.load(open(Q.A/"results/add.json",encoding="utf-8")); ref={**sm["rules"],**ad["rules"]}
def show(q,l,r):
    z=ref[q]; g=dict(T=z["H2"]["T"],win=z["H2"]["win_mean"],win_worst=z["H2"]["win_worst"],T_N2w=z["N2w"]["T"]); gap=max(abs(r[k]-v) for k,v in g.items())
    print(q,l,{k:round(float(v),4) for k,v in r.items()},"gap",round(float(gap),6)); return dict(rule=q,variant=l,gap=float(gap),**{k:float(v) for k,v in r.items()})
out=[]
for kind in ("next","prev","skip","nth","next_only"):
    fl=cal(kind)
    for q in "ARCDB": out.append(show(q,kind,run(q,fl)))
for fill in ("same","ewrest"):
    out.append(show("B","next "+fill,run("B",cal("next"),fill))); out.append(show("Bm",fill,run("Bm"[0],mod(21),fill)))
for cmp,sk in itertools.product(("mean","ewm","median"),(False,True)):
    for nm,fl in (("cal-next",cal("next")),("cal-skip",cal("skip")),("mod5",mod(5))):
        out.append(show("F",f"{nm} {cmp} skip0={sk}",run("F",fl,cmp=cmp,skip0=sk)))
        out.append(show("F_tab",f"{nm} {cmp} skip0={sk}",run("F",fl,cmp=cmp,skip0=sk,Fstart=1)))
    for nm,fl in (("mod21",mod(21)),("mod21 from 7/1",mod(21,s2))):
        out.append(show("Fm",f"{nm} {cmp} skip0={sk}",run("F",fl,cmp=cmp,skip0=sk)))
        out.append(show("Fm_tab",f"{nm} {cmp} skip0={sk}",run("F",fl,cmp=cmp,skip0=sk,Fstart=1)))
j=json.load(open(Q.OUT,encoding="utf-8")); j["variants"]=out; json.dump(j,open(Q.OUT,"w",encoding="utf-8"),ensure_ascii=False,indent=1,default=float); print(time.time()-t0)
print("==== roll")
def roll():
    o=[]; dt=pd.to_datetime(Q.dates).values
    for p in range(5):
        f=np.zeros(N,bool)
        for w in sorted(set(Q.wk)):
            i=np.searchsorted(dt,np.datetime64(pd.Timestamp(str(w))+pd.Timedelta(days=p)))
            if i<N: f[i]=1
        o.append(f)
    return o
for q in "ARCDB": out.append(show(q,"roll",run(q,roll(),"ewrest" if q=="B" else "avail")))
for sk in (False,True):
    for cmp in ("mean","ewm"):
        for q,fs in (("F",None),("F_tab",1)): out.append(show(q,f"roll {cmp} skip0={sk}",run("F",roll(),cmp=cmp,skip0=sk,Fstart=fs)))
print("==== force")
for cmp in ("log","mean"):
    for sk in ("force",False):
        for q,fl,fs in (("F",roll(),None),("F_tab",roll(),1),("Fm",mod(21),None),("Fm_tab",mod(21),1)): out.append(show(q,f"{cmp} skip0={sk}",run("F",fl,cmp=cmp,skip0=sk,Fstart=fs)))
j=json.load(open(Q.OUT,encoding="utf-8")); j["variants"]=out; json.dump(j,open(Q.OUT,"w",encoding="utf-8"),ensure_ascii=False,indent=1,default=float)
