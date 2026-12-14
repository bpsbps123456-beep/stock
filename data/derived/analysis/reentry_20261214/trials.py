"""Paired baseline episodes and daily marked returns. Fractions, not percentage units."""
import numpy as np
import pandas as pd

from inputs import STUDY
from accounts import path
from rules import FAMILIES, LABELS, lag

EPS = 1e-10


def relative(v, b):
    return np.divide(v,b,out=np.full_like(v,np.nan,dtype=float),where=np.asarray(b)!=0)


def outcomes(w):
    """Each row is one original opportunity, including those that a filter declines."""
    p = w.pos
    s,t = np.nonzero(w.fresh)
    k = np.arange(len(p))[:,None]
    n = len(w.dates)
    ticks = np.arange(n)
    # First future fill or baseline exit, whichever is earlier, capped by the sample end.
    def nearest(mask):
        return np.minimum.accumulate(np.where(mask,ticks,n)[...,::-1],axis=-1)[...,::-1]
    end = nearest(~p[0])[s,t]
    enter = nearest(p | ~p[0])[:,s,t]
    accepted = enter < end
    last = np.minimum(enter,n-1)
    px = w.fills()[k,s,last]
    late = w.late[k,s,last] & accepted
    px = np.where(accepted,px,np.nan)
    finish = np.where(end<n,w.v["o"][s,np.minimum(end,n-1)],w.v["c"][s,-1])
    ret = np.where(accepted,finish/px-1,0.)
    assert np.isfinite(ret).all() and (ret>-1).all()
    assert np.all(accepted[0]) and np.array_equal(enter[0],t)
    days = np.where(accepted,end-enter,0)
    diff = np.log1p(ret)
    pos_log = np.maximum(diff[0],0.)
    neg_log = np.maximum(-diff[0],0.)
    kept = np.clip(diff,0.,pos_log)
    # Use the same fifth session rule as the prior audit, regardless of a subsequent exit.
    ok5 = accepted & (enter+4 < n)
    r5 = np.where(ok5,w.v["c"][s,np.minimum(enter+4,n-1)]/px-1,np.nan)
    first5 = w.v["l"]
    worst = first5[s,last]
    if late.any():
        worst = np.where(late, w.v["post45"][s,last],worst)
    for off in range(1,5):
        worst = np.minimum(worst,first5[s,np.minimum(enter+off,n-1)])
    dd5 = np.where(ok5,worst/px-1,np.nan)
    return dict(s=s,t=t,end=end,enter=enter,accepted=accepted,late=late,entry_px=px,
                exit_px=finish,days=days,ret=ret,lr=diff,good=pos_log,bad=neg_log,kept=kept,
                saved=np.clip(diff-diff[0],0.,neg_log),r5=r5,dd5=dd5,ok5=ok5)


def portfolio(w, minutes=0, fee=0., mask=None):
    p = w.pos if mask is None else mask
    o = w.fills(minutes) if mask is None else np.broadcast_to(w.v["o"],p.shape)
    c = np.broadcast_to(w.v["c"],p.shape)
    low = np.broadcast_to(w.v["l"],p.shape)
    if mask is None and w.late.any():
        low = np.where(w.late,w.v["post45"],low)
    eq, peak, worst, switches = path(p,o,c,low,fee)
    result = dict(ret=eq[...,-1]-1, dd=np.minimum(0.,(eq/peak-1).min(axis=-1)),
                  days=p.sum(axis=-1),changes=switches.sum(axis=-1))
    if not minutes:
        result["lowdd"] = np.minimum(0.,(worst/peak-1).min(axis=-1))
    return result


def median(x):
    a = np.asarray(x)
    return float(np.median(a[np.isfinite(a)])) if np.isfinite(a).any() else np.nan


def summary(w, pf, ep, name, subset=None, rules=None):
    ix = np.ones(len(w.names),bool) if subset is None else np.asarray(subset)
    events = ix[ep["s"]]
    sel = np.flatnonzero(events)
    n = len(sel)
    if not n:
        return pd.DataFrame()
    def field(f,k):
        return ep[f][k,sel]
    def strip(f,k):
        return pf[f][k,ix]
    rows = []
    for k in range(len(w.pos)) if rules is None else rules:
        keep = field("accepted",k)
        good, bad = ep["good"][sel],ep["bad"][sel]
        ok5 = field("ok5",k)
        test = field("r5",k)[ok5]
        matched = field("r5",0)[ok5]
        r, base = field("ret",k),field("ret",0)
        ret, dd = strip("ret",k),strip("dd",k)
        dr, dm = ret-strip("ret",0),dd-strip("dd",0)
        delays = (field("enter",k)-ep["t"][sel])[keep]
        used = keep.sum()
        green = (base>EPS)
        pnl = field("lr",k)-field("lr",0)
        rows.append(dict(
            window=name, id=k, rule=LABELS[k], tickers=int(ix.sum()), sessions=len(w.dates),
            opportunities=n, entered=used, delayed=int((delays>0).sum()), late=field("late",k).sum(),
            skipped=n-used, accepted=used/n, days=field("days",k).sum(), days0=field("days",0).sum(),
            day_share=relative(field("days",k).sum(),field("days",0).sum()).item(),
            winners_kept=relative(field("kept",k).sum(),good.sum()).item(),
            losses_saved=relative(field("saved",k).sum(),bad.sum()).item(),
            positive0=green.sum(), positive_skipped=(~keep & green).sum(), positive_to_loss=(green & (r < -EPS)).sum(),
            positive_saved=((r>EPS)&green).sum(), skipped_losers=(~keep & (base < -EPS)).sum(),
            winner10=(base>=.10).sum(), skipped10=(~keep & (base>=.10)).sum(),
            wins=(r>EPS).sum(), losses=(r < -EPS).sum(), loss10=(r<=-.10).sum(), loss_rate=relative((r < -EPS).sum(),used).item(),
            open_marks=(keep & (ep["end"][sel]==len(w.dates))).sum(),
            median_delay=median(delays), avg_delay=delays.mean() if used else np.nan,
            mean_lr=pnl.mean(), positive_lr=pnl.clip(min=0).sum(), negative_lr=pnl.clip(max=0).sum(),
            count5=len(test), negative5=(test < -EPS).sum(), rate5=(test < -EPS).mean() if len(test) else np.nan,
            match5=(matched < -EPS).mean() if len(test) else np.nan, median5=median(test), median5_base=median(matched),
            price5diff=median(test-matched), danger5=(field("dd5",k)[ok5]<=-.10).mean() if len(test) else np.nan,
            ret=median(ret), dd=median(dd), lowdd=median(strip("lowdd",k)), exposure=median(strip("days",k))/len(w.dates),
            dr=median(dr), dm=median(dm), dl=median(strip("lowdd",k)-strip("lowdd",0)),
            ret_up=int((dr>EPS).sum()), ret_dn=int((dr < -EPS).sum()),
            dd_up=int((dm>EPS).sum()), dd_dn=int((dm < -EPS).sum()),
            both=int(((dm>EPS)&(dr>EPS)).sum()), q10=round(float(np.quantile(dr,.1)),10)))
    tab = pd.DataFrame(rows)
    tab["floor"] = tab[["dr","dm"]].min(axis=1)
    tab["total"] = tab.dr+tab.dm
    tab["coverage"] = (tab.accepted>=.5-EPS) & (tab.day_share>=.6-EPS) & (tab.winners_kept>=.5-EPS)
    tab["eligible"] = tab.coverage & (tab.floor>=-EPS)
    tab.loc[tab.id==0,["eligible","coverage"]] = True
    return tab


def pick(summary_table):
    out = {}
    for family, ids in FAMILIES.items():
        eligible = summary_table[summary_table.id.isin(ids) & summary_table.eligible].copy()
        keys = ["floor","total","winners_kept"]
        eligible[keys] = eligible[keys].round(10)
        order = eligible.sort_values(keys+["id"],ascending=[False,False,False,True])
        out[family] = int(order.iloc[0].id)
    return out


def run(w, name):
    pf = portfolio(w)
    ep = outcomes(w)
    table = summary(w,pf,ep,name)
    return pf,ep,table
