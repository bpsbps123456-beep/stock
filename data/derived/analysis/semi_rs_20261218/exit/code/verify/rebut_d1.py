"""반박 2: 산 날 09:35~10:00 매도를 위험 대비로 본다(새 매도 규칙 없음). 비용 0%."""
import json, os, sys
import numpy as np, pandas as pd
H=os.path.dirname(os.path.abspath(__file__)); X=os.path.dirname(os.path.dirname(H)); O=os.path.join(X,"results","verify")
R=pd.read_csv(os.path.join(X,"results","daily.csv"),index_col=0).loc[:"2026-12-22"]; W=pd.read_csv(os.path.join(X,"results","daily_ew.csv"),index_col=0).loc[:"2026-12-22"]
WIN={"H2":("2026-07-01","2026-12-22"),"N2":("2026-11-02","2026-12-22"),"Q3":("2026-07-01","2026-09-30"),"Q4":("2026-10-01","2026-12-22")}
cum=lambda x:(np.prod(1+np.asarray(x))-1)*100
def mdd(x): v=np.r_[1,np.cumprod(1+np.asarray(x))]; return (v/np.maximum.accumulate(v)-1).min()*100
R["A"]=R["A 산 날 초반"]; W["A"]=W["A 산 날 초반"]
B="D2_OPEN"; rng=np.random.default_rng(20261225); out={}
def bi(n,nb=5000,bl=5):
    s=rng.integers(0,n,(nb,-(-n//bl))); return ((s[:,:,None]+np.arange(bl))%n).reshape(nb,-1)[:,:n]
sh=lambda x,ax=None:x.mean(ax)/x.std(ax,ddof=1)
for w,(a,b) in WIN.items():
    q=R.loc[a:b]; z=W.loc[a:b]; base=q[B].to_numpy(); ix=bi(len(q)); o={}
    o["base"]={"cum":cum(base),"mean_pp":base.mean()*100,"sd":base.std(ddof=1)*100,"sr":sh(base),"mdd":mdd(base),"log_per_day_pp":np.log1p(base).mean()*100}
    dn=z[B].to_numpy()<0; dnb=base<0
    for k in ("D1_0935","D1_0945","D1_1000","A"):
        x=q[k].to_numpy(); f=x.std(ddof=1)/base.std(ddof=1); fb=f*base; L=1/f
        d=np.log1p(x)-np.log1p(fb); od=np.argsort(-d)
        dl=lambda drop:cum(np.delete(x,od[:drop]))-cum(np.delete(fb,od[:drop]))
        o[k]={"cum":cum(x),"mean_pp":x.mean()*100,"sd":x.std(ddof=1)*100,"sr":sh(x),"mdd":mdd(x),"P_sr_gt_base":float((sh(x[ix],1)>sh(base[ix],1)).mean()),
          "f":f,"base_scaled_cum":cum(fb),"base_scaled_mdd":mdd(fb),"matched_delta":cum(x)-cum(fb),"matched_wo1":dl(1),"matched_wo3":dl(3),"levered_cum":cum(L*x),"L":L,"levered_mdd":mdd(L*x),
          "downday_mean_pp":x[dn].mean()*100,"base_downday_mean_pp":base[dn].mean()*100,"base_scaled_downday_pp":fb[dn].mean()*100,"upday_mean_pp":x[~dn].mean()*100,"base_scaled_upday_pp":fb[~dn].mean()*100,"n_down":int(dn.sum()),
          "corr_base":float(np.corrcoef(x,base)[0,1])}
        if k!="A":
            y=q[k+"|ent0931"].to_numpy(); bb=q[B+"|ent0931"].to_numpy(); o[k]["ent0931_cum"]=cum(y); o[k]["ent0931_sr"]=sh(y); o[k]["base_ent0931_cum"]=cum(bb); o[k]["base_ent0931_sr"]=sh(bb)
            y=q[k+"|entvwap"].to_numpy(); o[k]["entvwap_cum"]=cum(y); o[k]["entvwap_sr"]=sh(y); o[k]["ew_ent0931_cum"]=cum(z[k+"|ent0931"])
    # 돈 한 묶음에서 실제 가능한 기준과 비교
    P2=q[["PM_06","PM_08","PM_09"]].mean(axis=1).to_numpy(); o["P2"]={"cum":cum(P2),"sr":sh(P2),"mdd":mdd(P2),"sd":P2.std(ddof=1)*100}
    out[w]=o
# 앞 구간(Q3)에서 정한 비율을 Q4·N2에 쓰기
f3={k:R.loc[slice(*WIN["Q3"]),k].std()/R.loc[slice(*WIN["Q3"]),B].std() for k in("D1_0935","D1_0945","D1_1000","A")}
out["Q3_ratio_applied"]={w:{k:{"f":f3[k],"delta":cum(R.loc[slice(*WIN[w]),k])-cum(f3[k]*R.loc[slice(*WIN[w]),B])} for k in f3} for w in("Q4","N2")}
# 월별
m=R.index.str[:7]; out["monthly"]={mm:{k:cum(R.loc[m==mm,k]) for k in(B,"D1_0935","D1_0945","D1_1000","A","D2_1000")} for mm in sorted(set(m))}
json.dump(out,open(os.path.join(O,"rebut_d1.json"),"w"),indent=1,default=float)
for w in WIN:
    print("==",w,{k:round(v,3) for k,v in out[w]["base"].items()},"P2",{k:round(v,3) for k,v in out[w]["P2"].items()})
    for k in("D1_0935","D1_0945","D1_1000","A"): print(k,{a:round(b,3) for a,b in out[w][k].items()})
print(out["Q3_ratio_applied"]); print(pd.DataFrame(out["monthly"]).T.round(1))
