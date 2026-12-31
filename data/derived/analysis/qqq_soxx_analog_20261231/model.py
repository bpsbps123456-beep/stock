"""Daily direction analogues. The target observation is excluded even in a replay."""
import numpy as np
import pandas as pd

from capture import (D, CAL, FUNDS, BEFORE, RESULT, PRE, ALL, BACK, LIVE, freeze, manifest)

YEARS = tuple(range(2016,2026))
DAYS = CAL.sessions_in_range("2026-01-01","2026-12-31").strftime("%Y-%m-%d").tolist()


def source(through):
    if through=="2026-12-29":
        manifest.verify(PRE)
        price=pd.read_csv(BEFORE,index_col="date")
    elif through=="2026-12-30":
        manifest.verify(ALL)
        price=pd.concat([pd.read_csv(p,index_col="date") for p in (BEFORE,RESULT)])
    else:
        raise ValueError(through)
    assert list(price.index)==CAL.sessions_in_range("2015-12-31",through).strftime("%Y-%m-%d").tolist()
    return price


def annual(price, series):
    r=100*price[series].pct_change(fill_method=None).iloc[1:]
    assert r.notna().all()
    return {int(y): (g.index.to_numpy(), g.to_numpy()) for y,g in r.groupby(r.index.str[:4])}


def correlation(now,old):
    x=now-now.mean()
    z=old-old.mean(axis=1,keepdims=True)
    denom=np.linalg.norm(x)*np.linalg.norm(z,axis=1)
    assert (denom>0).all()
    return (z@x)/denom


def align(book,target,anchor="ordinal"):
    i=DAYS.index(target)
    dates,returns=book[2026]
    assert i>2 and list(dates[:i])==DAYS[:i]
    # i is zero-based. Prior observations only; no realized value at i is accessed here.
    if anchor=="ordinal":
        eligible=[(y,i) for y in YEARS if i<len(book[y][0])]
    elif anchor=="year_end":
        eligible=[(y,len(book[y][0])-(len(DAYS)-i)) for y in YEARS]
    else:
        raise ValueError(anchor)
    n=min([i]+[j for y,j in eligible])
    assert n>2 and len(eligible)>=3
    now=returns[i-n:i]
    old=np.stack([book[y][1][j-n:j] for y,j in eligible])
    future=np.array([book[y][1][j] for y,j in eligible])
    return eligible,now,old,future


def rank(book,target,rule="level"):
    idx,x,z,f=align(book,target, "year_end" if rule=="year_end" else "ordinal")
    if rule=="change":
        x,z=np.diff(x),np.diff(z,axis=1)
    elif rule not in ["level","year_end"]:
        raise ValueError(rule)
    scores=correlation(x,z)
    sort=np.argsort(-scores,kind="stable")
    return [(idx[m][0],book[idx[m][0]][0][idx[m][1]],float(scores[m]),float(f[m])) for m in sort]


def vote(rows):
    return int(np.sign(sum(np.sign(x[3]) for x in rows)))


def detail(price,target):
    assert price.index[-1]==DAYS[DAYS.index(target)-1]
    issues=[]
    for symbol in FUNDS:
        rows=rank(annual(price,symbol),target)
        for k,(year,observed,corr,r) in enumerate(rows,1):
            issues.append(dict(target=target,through=price.index[-1],fund=symbol,rank=k,
                               year=year,analog_day=observed,correlation=corr,next_pct=r,
                               selected=int(k<=3),forecast=vote(rows[:3])))
    return pd.DataFrame(issues)


def locked(frame,dest):
    s=frame.to_csv(index=False,float_format="%.10f",lineterminator="\n")
    if dest.exists():
        assert dest.read_bytes()==s.encode("utf8"),dest.name
    else:
        dest.write_text(s,encoding="utf8",newline="\n")


def backcast():
    before=source("2026-12-29")
    forecast=detail(before,"2026-12-30")
    locked(forecast,BACK)
    m=freeze(D/"backcast_manifest.json",[PRE,BACK,D/"model.py"],
             "Backcast saved with US Dec 29 last observation; not a live forecast")
    print(manifest.sha12(m),m["created_at"])
    print(forecast[forecast.selected.eq(1)].to_string(index=False))


if __name__=="__main__":
    backcast()
