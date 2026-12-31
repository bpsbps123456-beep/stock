"""One-step forecasts for the second half of 2026, percent returns, no trades."""
import numpy as np
import pandas as pd

from model import D, DAYS, FUNDS, source, annual, rank, vote, align, detail, locked
from capture import BACK, LIVE, PRE, ALL, manifest, freeze

START="2026-07-01"
CUT="2026-12-30"
VIEWS={"Jul+":START, "Q4":"2026-10-01", "Nov+":"2026-11-01", "Dec":"2026-12-01"}
RULES=["main","up","all_years","nearest","change","end","prior_month","prior20","check"]
N=20000


def predict(book, date):
    ref=rank(book,date)
    names=" ".join(str(x[0]) for x in ref[:3])
    return dict(main=vote(ref[:3]),up=1,all_years=vote(ref),nearest=vote(ref[:1]),
                change=vote(rank(book,date,"change")[:3]),end=vote(rank(book,date,"year_end")[:3]),
                years=names,top_corr=ref[0][2],third_corr=ref[2][2],
                up3=sum(x[3]>0 for x in ref[:3]),down3=sum(x[3]<0 for x in ref[:3]),
                up_all=sum(x[3]>0 for x in ref),down_all=sum(x[3]<0 for x in ref),
                mean3=np.mean([x[3] for x in ref[:3]]))


def use_signal(b):
    k=b[(b.main!=0)&(b.actual!=0)]
    return int((k.actual==k.main).sum())>int((k.actual==1).sum())


def build(price, symbol):
    book=annual(price,symbol)
    check=annual(price,symbol+"_check")
    records=[]
    for i,t in enumerate(DAYS):
        if t<"2026-06-01":
            continue
        assert list(book[2026][0][:i])==DAYS[:i]
        f=predict(book,t)
        chk=vote(rank(check,t)[:3])
        # The only read of the realized target is here, after forecasts have been formed.
        r=book[2026][1][i] if i<len(book[2026][1]) else np.nan
        records.append(dict(fund=symbol,date=t,through=DAYS[i-1],**f,check=chk,
                            actual=np.sign(r),return_pct=r))
    g=pd.DataFrame(records)
    out=[]
    for i,row in g[g.date>=START].iterrows():
        history=g.iloc[:i]
        assert history.date.max()==row.through and history.actual.notna().all()
        mo=(pd.Period(row.date,freq="M")-1).strftime("%Y-%m")
        prev=history[history.date.str.startswith(mo)]
        recent=history.tail(20)
        assert len(recent)==20 and len(prev)>0 and prev.date.max()<row.date
        row["prior_month"]=int(row.main) if use_signal(prev) else 1
        row["prior20"]=int(row.main) if use_signal(recent) else 1
        valid=recent[(recent.main!=0)&(recent.actual!=0)]
        row["prev20_n"]=len(valid)
        row["prev20_hits"]=int((valid.main==valid.actual).sum())
        row["prev20_up"]=int((valid.actual>0).sum())
        out.append(row.to_dict())
    return pd.DataFrame(out)


def windows(g):
    for name,lo in VIEWS.items():
        yield name,g[g.date>=lo]
    yield "Jul-Oct",g[g.date<"2026-11-01"]
    for mo,h in g.groupby(g.date.str[:7]):
        yield mo,h
    yield "last20",g.tail(20)


def metrics(g, rule):
    v=g[(g[rule]!=0)&(g.actual!=0)].copy()
    assert v.actual.notna().all()
    n=len(v)
    hits=int((v[rule]==v.actual).sum())
    up=v[v[rule]>0]
    down=v[v[rule]<0]
    base=int(v.actual.gt(0).sum())
    return dict(n=n,unscored=len(g)-n,correct=hits,accuracy=100*hits/n,always_up=base,
                base_accuracy=100*base/n,edge_pp=100*(hits-base)/n,up=len(up),down=len(down),
                up_hits=int((up.actual>0).sum()),down_hits=int((down.actual<0).sum()),
                if_up_pct=100*(up.actual>0).mean(),if_down_pct=100*(down.actual>0).mean(),
                avg_if_up=up.return_pct.mean(),avg_if_down=down.return_pct.mean(),
                balanced=50*((v.loc[v.actual>0,rule]>0).mean()+(v.loc[v.actual<0,rule]<0).mean()))


def uncertainty(u):
    # Paired difference vs always-up on identical dates. Block length fixed before scoring.
    size=len(u)
    rng=np.random.default_rng(20261231)
    starts=rng.integers(size,size=(N,(size+4)//5))
    ix=((starts[:,:,None]+np.arange(5))%size).reshape(N,-1)[:,:size]
    delta=(u.main.eq(u.actual).astype(int)-u.actual.gt(0).astype(int)).to_numpy(float)
    delta[(u.main.eq(0)|u.actual.eq(0)).values]=np.nan
    boot=np.nanmean(delta[ix],axis=1)*100
    return dict(lo=np.nanpercentile(boot,2.5),hi=np.nanpercentile(boot,97.5))


def chance(book,date):
    # Randomization diagnostics. Preserve each comparison path, rotate its alignment.
    # FFT computes every circular cross-correlation, including the observed shift zero.
    _,x,z,_=align(book,date)
    x=x-x.mean()
    z=z-z.mean(axis=1,keepdims=True)
    c=np.fft.ifft(np.fft.fft(z)*np.conj(np.fft.fft(x)),axis=1).real
    c/=np.linalg.norm(x)*np.linalg.norm(z,axis=1)[:,None]
    obs=rank(book,date)[0][2]
    assert abs(c[:,0].max()-obs)<1e-12
    rng=np.random.default_rng(20261231)
    shifts=rng.integers(len(x),size=(N,len(z)))
    mx=c[np.arange(len(z)),shifts].max(axis=1)
    return dict(date=date,observations=len(x),years=len(z),best=obs,draws=N,
                typical=np.median(mx),chance_pct=100*(mx>=obs-1e-12).mean())


def main():
    manifest.verify(PRE)
    manifest.verify(D/"backcast_manifest.json")
    m=manifest.verify(ALL)
    print("input",manifest.sha12(m))
    locked(detail(source("2026-12-29"),CUT),BACK)
    p=source(CUT)
    locked(detail(p,"2026-12-31"),LIVE)
    freeze(D/"forecast_manifest.json",[LIVE,ALL,D/"model.py"],
           "US 2026-12-31 direction, prior close only, no trading")
    full=pd.concat([build(p,s) for s in FUNDS],ignore_index=True)
    rows,placebos=[],[]
    for s,g in full.groupby("fund",sort=False):
        past=g[g.date<=CUT]
        assert len(past)==127 and past.actual.notna().all()
        assert list(g.loc[g.actual.isna(),"date"])==["2026-12-31"]
        for name,u in windows(past):
            for method in RULES:
                val=metrics(u,method)
                if name in VIEWS and method=="main":
                    val.update(uncertainty(u))
                rows.append(dict(fund=s,window=name,method=method,**val))
        for date in (CUT,"2026-12-31"):
            placebos.append(dict(fund=s,**chance(annual(p,s),date)))
    score=pd.DataFrame(rows)
    diag=pd.DataFrame(placebos)
    for d,f in [(full,"daily"),(score,"scores"),(diag,"rotations")]:
        d.to_csv(D/(f+".csv"),index=False,lineterminator="\n",float_format="%.10f")
    print(score[score.window.isin(VIEWS)&score.method.eq("main")].round(3).to_string(index=False))
    print(diag.round(4).to_string(index=False))
    print(full[full.date>=CUT].round(4).to_string(index=False))


if __name__=="__main__":
    main()
