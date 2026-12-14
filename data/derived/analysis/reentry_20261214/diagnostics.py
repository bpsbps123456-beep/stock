"""Robustness diagnostics without re-selection. Compare with the same dates and with the same exposure."""
import numpy as np
import pandas as pd
from trials import portfolio, median, EPS, path

CHECKS = [0,1,2,3,5,9,12,13,14,17,25,26,27,30,31]


def symbol_table(w,pf,window):
    r = len(w.pos)
    blocks = []
    for k in range(r):
        tab = dict(window=window, id=k, sym=w.names, group=w.groups)
        for key in ("ret","dd","lowdd","days","changes"):
            tab[key] = pf[key][k]
        blocks.append(pd.DataFrame(tab))
    return pd.concat(blocks,ignore_index=True)


def ledger(w,ep,rule_ids):
    pieces = []
    s,t,end=ep["s"],ep["t"],ep["end"]
    days = np.array(w.dates.strftime("%Y-%m-%d").tolist()+[""],dtype=object)
    for k in rule_ids:
        ent = ep["accepted"][k]
        delay = np.where(ent,ep["enter"][k]-t,-1)
        when = np.where(ent,days[ep["enter"][k]],"")
        action = np.where(~ent,"skip",np.where(ep["late"][k],"09:45","09:30"))
        pieces.append(pd.DataFrame(dict(id=k,applied=w.rule(k,s,t),sym=np.array(w.names)[s],
            original=days[t],entry=when,clock=action,wait=delay,exit=days[np.minimum(len(days)-2,end)],
            mark=end>=len(w.dates),entry_px=ep["entry_px"][k],end_px=ep["exit_px"],
            base_ret=ep["ret"][0],ret=ep["ret"][k],ret5=ep["r5"][k],original5=ep["r5"][0],
            low5=ep["dd5"][k])))
    return pd.concat(pieces, ignore_index=True)


def deltas(name,k,case,pf):
    a = pf["ret"][k]
    base = pf["ret"][0]
    ok = np.isfinite(base) & np.isfinite(a)
    return dict(window=name,id=k,case=case,n=int(ok.sum()),ret=median(a[ok]),original=median(base[ok]),
                dr=median((a-base)[ok]),dd=median(pf["dd"][k][ok]),
                dm=median((pf["dd"][k]-pf["dd"][0])[ok]))


def sensitivity(name,w,pf,all_time):
    selected = [k for k in CHECKS if k<len(w.pos)]
    records = []
    for case,data in (("none",pf),("fee10",portfolio(w,fee=.001)),("fee25",portfolio(w,fee=.0025)),
                      ("late5",portfolio(w,minutes=5)),("late10",portfolio(w,minutes=10)),
                      ("carry",portfolio(all_time))):
        for k in selected:
            if k < len(data["ret"]):
                records.append(deltas(name,k,case,data))
    return records


def exposures(name,w,ids=CHECKS):
    """Shift the skipped sessions only inside original positions from new episodes.
    Use the same daily open for all rows, so these controls measure date selection only.
    """
    out = []
    available = w.pos[0] & np.maximum.accumulate(w.fresh,axis=-1)
    for s,sym in enumerate(w.names):
        slots = np.flatnonzero(available[s])
        n = len(slots)
        if n<2:
            continue
        take = [k for k in ids if k<len(w.pos) and 0<w.pos[k,s,slots].sum()<n]
        if not take:
            continue
        base = w.pos[0,s]
        # Array [rule, rotation including 0, day]. All nonzero rotations receive equal weight.
        idx = (np.arange(n)[None,:]-np.arange(n)[:,None]) % n
        choices = np.broadcast_to(base,(len(take),n,len(base))).copy()
        chosen = w.pos[take,s][:,slots]
        choices[:,:,slots] = chosen[:,idx]
        assert np.array_equal(choices[:,0],w.pos[take,s])
        assert np.all(choices.sum(axis=-1) == choices[:,:1].sum(axis=-1))
        o,c,l = (np.broadcast_to(w.v[f][s],choices.shape) for f in ("o","c","l"))
        eq,peak,_,_ = path(choices,o,c,l)
        ret = eq[:,:,-1]-1
        dd = np.minimum(0.,(eq/peak-1).min(axis=-1))
        for j,k in enumerate(take):
            out.append(dict(window=name,sym=sym,id=k,n_shift=n-1,open_ret=ret[j,0],open_dd=dd[j,0],
                            over_ret=ret[j,0]-np.median(ret[j,1:]),over_dd=dd[j,0]-np.median(dd[j,1:]),
                            better_ret=(ret[j,1:] < ret[j,0]-EPS).mean(),
                            better_dd=(dd[j,1:] < dd[j,0]-EPS).mean()))
    return out


def attribution(name,w,ep,pf):
    """Separate avoided trades from the price of entering later. No gap goes to an unfilled trade."""
    rows=[]
    s,t=ep["s"],ep["t"]
    for k,ret in enumerate(pf["ret"]):
        live=ep["accepted"][k]
        diff=ep["lr"][k]-ep["lr"][0]
        delta=np.bincount(s,weights=diff,minlength=len(w.names))
        np.testing.assert_allclose(delta,np.log1p(ret)-np.log1p(pf["ret"][0]),atol=1e-10)
        # Leave out the most helpful entry *date*, retaining all other episodes.
        by_date=np.bincount(t,weights=diff,minlength=len(w.dates))
        best=by_date.argmax()
        other=np.bincount(s,weights=diff*(t!=best),minlength=len(w.names))
        closed=ep["end"]<len(w.dates)
        real=np.bincount(s,weights=diff*closed,minlength=len(w.names))
        matched=(np.abs(diff)>EPS) & live
        actual=np.expm1(np.log1p(pf["ret"][0])+other)
        pairs=ep["ok5"][k]
        accepted5=ep["r5"][k,pairs]
        before5=ep["r5"][0,pairs]
        rows.append(dict(window=name,id=k,n=len(diff),sum_log=diff.sum(),mean_gain=delta.mean(),
                    skipped_log=diff[~live].sum(),filled_log=diff[live].sum(),affected=int(matched.sum()),
                    better_price=int(((diff>EPS)&live).sum()),worse_price=int(((diff < -EPS)&live).sum()),
                    original_positive=int((ep["ret"][0]>EPS).sum()),
                    lost10=int(((ep["ret"][0]>=.10) & (ep["ret"][k]<=EPS)).sum()),
                    paired_recovered=int(((before5 < -EPS) & (accepted5>=-EPS)).sum()),
                    paired_failed=int(((before5>=-EPS) & (accepted5 < -EPS)).sum()),
                    best_date=str(w.dates[best].date()),best_log=by_date[best],
                    no_best=median(actual-pf["ret"][0]),no_best_mean_log=other.mean(),
                    closed_med_log=median(real),closed_mean_log=real.mean(),
                    changed=int((np.abs(delta)>EPS).sum()),changed_med=median((ret-pf["ret"][0])[np.abs(delta)>EPS])))
    return rows
