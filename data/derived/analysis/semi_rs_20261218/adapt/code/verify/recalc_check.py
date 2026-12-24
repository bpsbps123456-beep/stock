"""이름 섞기를 5만 회로 늘려 표본 오차를 없애고, 원본 adapt.py의 함수에 가짜 자료를 넣어 시점을 확인한다(원본은 읽기만)."""
import sys; sys.dont_write_bytecode=True
import recalc_rules as Q, numpy as np, json
import recalc_variants as V
X,N,K,s2=Q.X,Q.N,Q.K,Q.s2; names=Q.names; rng=np.random.default_rng(99); n=50000
P=np.argsort(rng.random((n,K)),1); G=[[i for i,x in enumerate(names) if (x[0],x[3:])==g] for g in (("E","1000"),("E","NEXT"),("S","1000"),("S","NEXT"))]
PS=np.tile(np.arange(K),(n,1))
for g in G: PS[:,g]=np.array(g)[np.argsort(rng.random((n,len(g))),1)]
PX=np.tile(np.arange(K),(n,1))
for e in ("1000","NEXT"):
    g=[i for i,x in enumerate(names) if x[3:]==e]; PX[:,g]=np.array(g)[np.argsort(rng.random((n,len(g))),1)]
o={}; mean={}
for q in ("A","B","C","R","D","Am","Bm","Dm"): mean[q]=np.nan_to_num(Q.allW(X,q)).mean(0)
for q,fl in (("F",V.roll()),("Fm",V.mod(21))): V.run("F",fl,cmp="log",skip0="force"); mean[q+"_as_coded"]=V.LAST.mean(0)
sm=json.load(open(Q.A/"results/summary.json",encoding="utf-8"));ad=json.load(open(Q.A/"results/add.json",encoding="utf-8")); rf={**sm["null"],**ad["null"]}
for q,W in mean.items():
    for M,l in ((Q.M2,"H2"),(Q.M3,"N2w")):
        g=((W-1/K).T@(M.sum(1)[:,None]*X))*100/M.shape[1]; T=np.trace(g); f=lambda p:float((g[np.arange(K),p].sum(1)<T-1e-12).mean()*100)
        o[f"{q}|{l}"]=dict(T=float(T),pct=f(P),pct_strata=f(PS),pct_within_sell_time=f(PX),ref=rf[f"N1|{q[:q.find('_')] if '_' in q else q}|{l}"]["pct"]); print(q,l,{k:round(v,3) for k,v in o[f"{q}|{l}"].items()})
W=mean["D"][s2:].mean(0); ex=1-W*18; d={x:round(float(e),3) for x,e in zip(names,ex)}; print("D가 뺀 비율",dict(sorted(d.items(),key=lambda t:-t[1])))
nx=[i for i,x in enumerate(names) if x.endswith("NEXT")]; o["D_excluded_share"]=d; o["D_excluded_NEXT_avg"]=float(ex[nx].mean()); print("NEXT 평균",ex[nx].mean(),"1000 평균",np.delete(ex,nx).mean())
# 고정 비교: 7월 이후 다음날 시가 매도 12칸 / 10시 매도 12칸을 고르게
wkT=lambda r:float(((r-X.mean(1))*Q.M2.sum(1)).sum()*100/Q.n2)
o["fixed_12_sell1000_T"]=wkT(np.delete(X,nx,1).mean(1)); o["fixed_12_NEXT_T"]=wkT(X[:,nx].mean(1)); print(o["fixed_12_sell1000_T"],o["fixed_12_NEXT_T"])
# 원본 함수 시점 시험
sys.path.insert(0,str(Q.A/"code")); import adapt as a, add as b
S0=a.scores(X); r0=a.rules(X,1.,("A","B","Am","Bm","C","R")); r0["D"]=[a.hold(b.drop_w(z),"week") for z in S0]; r0["F"]=b.f_weights(X,"week")
bad1=bad2=0; tot=0
for D in range(s2,N,6):
    Y=X.copy(); Y[D-1:]=rng.normal(0,.2,Y[D-1:].shape).clip(-.9); r1=a.rules(Y,1.,("A","B","Am","Bm","C","R")); z=a.scores(Y); r1["D"]=[a.hold(b.drop_w(q),"week") for q in z]; r1["F"]=b.f_weights(Y,"week")
    Y2=X.copy(); Y2[D-2]=rng.normal(0,.2,K).clip(-.9); r2=a.rules(Y2,1.,("A","B","Am","Bm","C","R"))
    for q in r0:
        for i in range(5):
            for p in range(len(r0[q][i])):
                tot+=1; bad1+=not np.allclose(np.asarray(r0[q][i][p])[:D+1],np.asarray(r1[q][i][p])[:D+1],equal_nan=True)
                if q in r2: bad2+=not np.allclose(np.asarray(r0[q][i][p])[D],np.asarray(r2[q][i][p])[D],equal_nan=True)
o["original_code_timing"]=dict(checks=tot,changed_when_D1_and_later_scrambled=bad1,changed_when_only_D2_scrambled=bad2); print(o["original_code_timing"])
j=json.load(open(Q.OUT,encoding="utf-8")); j["null_50000"]=o; json.dump(j,open(Q.OUT,"w",encoding="utf-8"),ensure_ascii=False,indent=1,default=float)
