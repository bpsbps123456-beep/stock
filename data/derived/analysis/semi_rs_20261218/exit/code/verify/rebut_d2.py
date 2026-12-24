"""반박 3: 다음 날 10:00 매도(D2_1000) — 사전 기준, 고른 효과 보정, 의존도, 이웃 시각, 돈 두 배 회계. 비용 0%."""
import json, os
import numpy as np, pandas as pd
H=os.path.dirname(os.path.abspath(__file__)); X=os.path.dirname(os.path.dirname(H)); O=os.path.join(X,"results","verify")
R=pd.read_csv(os.path.join(X,"results","daily.csv"),index_col=0).loc[:"2026-12-22"]; W=pd.read_csv(os.path.join(X,"results","daily_ew.csv"),index_col=0).loc[:"2026-12-22"]
T=pd.read_csv(os.path.join(X,"results","trades.csv")); T=T[T.entry<="2026-12-22"]; S=json.load(open(os.path.join(X,"results","summary.json"),encoding="utf-8"))
CV=pd.DataFrame(json.load(open(os.path.join(O,"rebut_curve.json")))).T.sort_index()
WIN={"H2":("2026-07-01","2026-12-22"),"N2":("2026-11-02","2026-12-22"),"Q3":("2026-07-01","2026-09-30"),"Q4":("2026-10-01","2026-12-22")}
cum=lambda x:(np.prod(1+np.asarray(x))-1)*100
B="D2_OPEN"; K="D2_1000"; names=[k for k in S["settings"] if k!=B]; man=["D1_0935","D1_0945","D1_1000","AH_K08","PM_04","PM_06","PM_08","PM_09","D2_0935","D2_0945","D2_1000","H_2","H_3","H_5"]
out={"n_settings_excl_base":len(names)}
sl={w:slice(*v) for w,v in WIN.items()}
# 기준 1~4·6을 단일 설정마다
def crit(k):
    z=S["settings"][k]; return [z["H2"]["delta_pp"]>0 and z["N2"]["delta_pp"]>0, z["Q3"]["delta_pp"]>0 and z["Q4"]["delta_pp"]>0, z["H2"]["delta_wo3_pp"]>0, z["N2"]["delta_wo1_pp"]>0, z["H2"]["excess_pp"]>0 and z["N2"]["excess_pp"]>0]
out["crit_single(1,2,3,4,6)"]={k:crit(k) for k in names if sum(crit(k))>=4}; out["pass_all"]=[k for k in names if all(crit(k))]
out["all_four_windows_positive"]=[k for k in names if all(S["settings"][k][w]["delta_pp"]>0 for w in WIN)]
# 최댓값 보정: 로그 차이. 날짜 공통 부호 뒤집기(1일·5일 묶음), 중심 맞춘 5일 묶음 되뽑기
b=np.log1p(R[B].to_numpy()); D=np.log1p(R[names].to_numpy())-b[:,None]; rng=np.random.default_rng(20261226); NB=4000
def tst(x):  # 표본 안에서 값이 전부 같으면(갭 거르기가 안 걸린 되뽑기) t를 만들지 않는다
    s=np.asarray(x.std(0,ddof=1)); m=np.asarray(x.mean(0)); return np.where(s>1e-9,m/np.where(s>1e-9,s,1)*np.sqrt(len(x)),-99.0)
def maxp(pos,cols,w):
    x=D[pos][:,cols]; n=len(x); j=[names[c] for c in cols].index(K); obs_m=x.mean(0); obs_t=tst(x); r={"best_mean":names[cols[obs_m.argmax()]],"best_t":names[cols[obs_t.argmax()]],"t_1000":obs_t[j]}
    sq=(x**2).sum(0)
    for bl in(1,5):
        g=rng.choice([-1.,1.],(NB,-(-n//bl))); g=np.repeat(g,bl,axis=1)[:,:n]; m=g@x/n; t=m/np.sqrt((sq/n-m**2)/(n-1))
        r[f"flip{bl}"]={"p_alone":float((t[:,j]>=obs_t[j]).mean()),"p_max_mean":float((m.max(1)>=obs_m[j]).mean()),"p_max_t":float((t.max(1)>=obs_t[j]).mean()),"p_best_t":float((t.max(1)>=obs_t.max()).mean())}
    c=x-obs_m; mm=[];tt=[]
    for _ in range(NB):
        s=rng.integers(0,n,-(-n//5)); q=c[((s[:,None]+np.arange(5))%n).ravel()[:n]]; mm.append(q.mean(0)); tt.append(tst(q))
    mm=np.array(mm);tt=np.array(tt)
    r["boot5"]={"p_alone":float((tt[:,j]>=obs_t[j]).mean()),"p_max_mean":float((mm.max(1)>=obs_m[j]).mean()),"p_max_t":float((tt.max(1)>=obs_t[j]).mean())}
    return r
idx=np.arange(len(R)); P={w:idx[(R.index>=a)&(R.index<=c)] for w,(a,c) in WIN.items()}
allc=list(range(len(names))); mc=[names.index(k) for k in man]
out["max_p"]={w:{"all48":maxp(P[w],allc,w),"manual14":maxp(P[w],mc,w)} for w in WIN}
# 아무 효과가 없을 때 48개·14개 중 하나라도 기준 1~4를 통과할 확률(5일 묶음 부호)
def passes(d):  # d: n×k 로그 차이
    def dl(p,drop):
        x=d[p]; bb=b[p]
        if not drop: return np.exp((x+bb[:,None]).sum(0))-np.exp(bb.sum())
        o=np.argsort(-x,axis=0)[:drop]; sx=np.take_along_axis(x,o,0).sum(0); sb=bb[o].sum(0)
        return np.exp(x.sum(0)+bb.sum()-sx-sb)-np.exp(bb.sum()-sb)
    return (dl(P["H2"],0)>0)&(dl(P["N2"],0)>0)&(dl(P["Q3"],0)>0)&(dl(P["Q4"],0)>0)&(dl(P["H2"],3)>0)&(dl(P["N2"],1)>0)
o0=passes(D); out["pass_1to4_actual"]=[names[i] for i in np.where(o0)[0]]
for bl in(1,5):
    c=[]
    for _ in range(3000):
        g=np.repeat(rng.choice([-1.,1.],-(-len(D)//bl)),bl)[:len(D),None]; c.append(passes(D*g))
    c=np.array(c); out[f"null_any_pass_flip{bl}"]={"any48":float(c.any(1).mean()),"any14":float(c[:,mc].any(1).mean()),"D2_1000":float(c[:,names.index(K)].mean()),"mean_count":float(c.sum(1).mean())}
# 며칠·종목 의존
dep={}
for w in WIN:
    x=R.loc[sl[w],K]; y=R.loc[sl[w],B]; d=np.log1p(x)-np.log1p(y); o=d.sort_values(ascending=False)
    dl=[cum(x.drop(o.index[:i]))-cum(y.drop(o.index[:i])) for i in range(0,16)]
    t=T[(T.entry>=WIN[w][0])&(T.entry<=WIN[w][1])]; inc=(t[K]-t[B])/3; by=inc.groupby(t.ticker).sum().sort_values(ascending=False)*100
    def without(tk):
        z=t.copy(); m=z.ticker.isin(tk); z.loc[m,K]=z.loc[m,B]; return cum(z.groupby("entry")[K].mean())-cum(y)
    dep[w]={"n":len(x),"mean_diff_pp":float((x-y).mean()*100),"median_diff_pp":float((x-y).median()*100),"win":float((x>y).mean()),"top_days":{k:round(v*100,2) for k,v in o.head(5).items()},"days_to_flip":next((i for i,v in enumerate(dl) if v<=0),None),"delta_by_drop":[round(v,1) for v in dl[:8]],
      "tickers":int(t.ticker.nunique()),"sum_inc_pp":float(by.sum()),"top_tickers":by.head(5).round(2).to_dict(),"bottom":by.tail(3).round(2).to_dict(),"delta_wo_top1_ticker":without(by.index[:1]),"delta_wo_top3_ticker":without(by.index[:3])}
out["dependence"]=dep
# 이웃 시각·분별 곡선(다음 날 09:31~10:05)과 구간 증분
nb={}
for w in WIN:
    y=R.loc[sl[w],B]; c=CV.loc[sl[w]]; nb[w]={"minute_delta":{f"{int(m)//60:02d}:{int(m)%60:02d}":round(cum(c[m])-cum(y),1) for m in c if m.isdigit() and int(m) in (571,573,575,577,580,583,585,588,590,593,595,596,597,598,599,600,601,602,603,604,605)}}
    ch=[B,"D2_0935","D2_0945","D2_1000","D2_1030","D2_1100","D2_CLOSE"]; r=R.loc[sl[w]]; e=W.loc[sl[w]]
    nb[w]["legs"]={f"{u}->{v}":{"pick_pp":float((np.log1p(r[v])-np.log1p(r[u])).mean()*100),"ew_pp":float((np.log1p(e[v])-np.log1p(e[u])).mean()*100),"t":float(tst((np.log1p(r[v])-np.log1p(r[u])).to_numpy()))} for u,v in zip(ch,ch[1:])}
out["neighbors"]=nb
# 회계
ac={}
for w in WIN:
    r=R.loc[sl[w]]; x=r[K].to_numpy(); y=r[B].to_numpy(); roll=CV.loc[sl[w],"ROLL_1000"].to_numpy(); alt=lambda v:((np.prod(1+v[0::2])+np.prod(1+v[1::2]))/2-1)*100
    h=x/2; d=np.log1p(h)-np.log1p(y); o=np.argsort(-d); g=lambda n:cum(np.delete(h,o[:n]))-cum(np.delete(y,o[:n]))
    old=(1+r[K])/(1+r[B])-1; new=r["D1_1000"].shift(-1)  # 다음 날 산 새 종목의 같은 30분
    m=new.notna(); dd=(old-new)[m]
    ac[w]={"full(2x 30min)":cum(x),"base_full":cum(y),"half_alternate":alt(x),"base_half_alternate":alt(y),"half_every_day":cum(h),"base_half_every_day":cum(y/2),"half_vs_base_delta":g(0),"half_vs_base_wo1":g(1),"half_vs_base_wo3":g(3),
      "roll10to10_one_pot":cum(roll),"P1_0931":cum(r[B+"|ent0931"]),"old_30min_pp":float(old[m].mean()*100),"new_30min_pp":float(new[m].mean()*100),"old_minus_new_pp":float(dd.mean()*100),"t":float(dd.mean()/dd.std()*np.sqrt(len(dd))),
      "sr_full":float(x.mean()/x.std(ddof=1)),"sr_base":float(y.mean()/y.std(ddof=1))}
out["accounting"]=ac
q=S["settings"]; out["rank"]={w:{K:1+sum(q[k][w]["cum"]>q[K][w]["cum"] for k in q),"of":len(q)} for w in WIN}
json.dump(out,open(os.path.join(O,"rebut_d2.json"),"w",encoding="utf-8"),indent=1,default=float,ensure_ascii=False)
print(json.dumps(out,ensure_ascii=False,default=lambda v:round(float(v),3)))
