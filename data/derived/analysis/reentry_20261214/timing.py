"""Separate signal-day discrimination, skipped losses and a delayed fill. No new trading rules."""
import numpy as np
import pandas as pd
from trials import EPS, median


def split_entries(window,w,ep):
    """Observable at the first close: ready vs weak. Only later can we tell late from skipped."""
    rows=[]
    for k in (5,6):
        fill = ep["accepted"][k]
        delay = (ep["enter"][k] > ep["t"]) & fill
        now = fill & ~delay
        for subset, keep in [("immediate",now), ("delayed",delay), ("skipped",~fill)]:
            base, changed = ep["ret"][0,keep],ep["ret"][k,keep]
            complete5 = keep & ep["ok5"][k]
            rows.append(dict(window=window, id=k, group=subset, n=keep.sum(),
                        marked=(ep["end"][keep]==len(w.dates)).sum(),
                        base_loss=(base<-EPS).sum(),base_gain=(base>EPS).sum(),
                        base_big_gain=(base>=.10).sum(),base_big_loss=(base<=-.10).sum(),
                        better=(changed>base+EPS).sum(),worse=(changed<base-EPS).sum(),
                        actual_loss=(changed<-EPS).sum(),actual_gain=(changed>EPS).sum(),
                        actual_big_gain=(changed>=.10).sum(),actual_big_loss=(changed<=-.10).sum(),
                        base_med=median(base),actual_med=median(changed),
                        med_delta=median(changed-base), count5=complete5.sum(),
                        base_down5=(ep["r5"][0,complete5]<-EPS).sum(),down5=(ep["r5"][k,complete5]<-EPS).sum()))
    return pd.DataFrame(rows)


def signal_only(window, w, ep):
    # Classification is made at the original signal close, without knowing if a retest later succeeds.
    s,t=ep["s"],ep["t"]
    volume=w.pos[3,s,t]
    trend=w.pos[4,s,t]
    immediate=w.pos[5,s,t]
    np.testing.assert_array_equal(immediate,volume | trend)
    assert not (ep["enter"][5,immediate] != t[immediate]).any()
    data=pd.DataFrame(dict(sym=np.array(w.names)[s],day=w.dates[t],
        fast=trend,vol=volume,ready=immediate,actual=ep["ret"][0],r5=ep["r5"][0],
        marked=ep["end"]>=len(w.dates),sessions=ep["days"][0],low5=ep["dd5"][0]))
    data["down5"]=data.r5.lt(-EPS).astype(float).where(data.r5.notna())
    data["risk5"]=data.low5.le(-.10).astype(float).where(data.low5.notna())
    data["loss"]=data.actual.lt(-EPS)
    data["day_loss"]=data.loss & data.sessions.eq(1) & ~data.marked
    data["deep"]=data.actual.le(-.10)
    data["big"]=data.actual.ge(.10)
    out,balanced=[],[]
    for key,mask in [("ready",data.ready),("weak",~data.ready),("both",volume&trend),
                     ("trend_only",trend & ~volume),("volume_only",volume & ~trend)]:
        g=data[mask]
        out.append(dict(window=window,signal=key,n=len(g),dates=g.day.nunique(),n5=g.r5.count(),
                        med_ret=g.actual.median(),wins=g.actual.gt(EPS).sum(),loss=g.loss.mean(),
                        loss_1d=g.day_loss.mean(),gain10=g.big.mean(),loss10=g.deep.mean(),
                        marked=g.marked.sum(),down5=g.down5.mean(),med5=g.r5.median(),risk5=g.risk5.mean()))
    for pivot in ["day","sym"]:
        for k in ("actual","loss","day_loss","down5","risk5","r5"):
            p=data.groupby([pivot,"ready"])[k].mean().unstack("ready").reindex(columns=[True,False]).dropna()
            d=p[True]-p[False]
            # Every shared date (or symbol) has one vote. Adjacent five-day observations overlap.
            balanced.append(dict(window=window,match=pivot,metric=k,n=len(d),ready=p[True].mean(),
                               weak=p[False].mean(),delta=d.mean(),med=d.median(),
                               positive=(d>EPS).sum(),negative=(d < -EPS).sum(),
                               drop_min=(d.sum()-d.min())/(len(d)-1) if len(d)>1 else np.nan,
                               drop_max=(d.sum()-d.max())/(len(d)-1) if len(d)>1 else np.nan))
    return pd.DataFrame(out),pd.DataFrame(balanced)


def leave_one_week(window,w,ep):
    """One vote per shared date. Remove each week in turn, without assuming independent trades."""
    s,t=ep["s"],ep["t"]
    ready=w.pos[5,s,t]
    down5=np.where(ep["ok5"][0],(ep["r5"][0]<-EPS).astype(float),np.nan)
    frame=pd.DataFrame(dict(date=w.dates[t],ready=ready,down=down5))
    paired=frame.groupby(["date","ready"]).down.mean().unstack().reindex(columns=[True,False]).dropna()
    paired["week"]=paired.index.to_period("W-FRI")
    rows=[]
    for week in sorted(paired.week.unique()):
        sample=paired.loc[paired.week.ne(week)]
        rows.append(dict(window=window,omitted_week_end=str(week.end_time.date()),n=len(sample),
                         ready=sample[True].mean(),weak=sample[False].mean(),
                         delta=(sample[True]-sample[False]).mean()))
    return pd.DataFrame(rows)
