"""2026-12-30까지의 주도 업종 관찰. 저장소 루트에서 py <경로>/study.py."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[3]))
from gbrc import manifest

FIRST = "2026-07-01"
LAST = "2026-12-30"
METHODS = ("후보", "지속", "단순5", "단순20", "약화")


def load():
    tag = manifest.sha12(manifest.verify(D / "inputs_manifest.json"))
    q = pd.read_csv(D / "members.csv")
    bars = pd.read_csv(D / "prices.csv")
    assert q.groupby("t").ticker.nunique().eq(100).all() and not q.duplicated(["ticker", "t"]).any()
    assert q.group.notna().all() and q.groupby("ticker").group.nunique().eq(1).all()
    close, op = (bars.pivot(index="date", columns="ticker", values=c) for c in ("close", "open"))
    assert close.index[-1] == LAST and set(q.t) == set(close.loc[q.t.min():].index)
    assert min(bars.open.min(), bars.close.min()) > 0
    return tag, q, close, op


def observe(q, close):
    # 날짜별 확정 명단 전부를 먼저 확인하고 동일 기업의 두 종류 주식은 한 번만 센다.
    q = q[q.t.isin(close.index)].copy()
    q = q[~(q.ticker.eq("GOOG") & q.t.isin(q.loc[q.ticker.eq("GOOGL"), "t"]))]
    ix = pd.MultiIndex.from_frame(q[["t","ticker"]])
    def take(panel):
        return panel.stack().reindex(ix).to_numpy()
    q["known"] = take(close.rolling(21, min_periods=21).count()) == 21
    q = q[q.known].copy()
    ix = pd.MultiIndex.from_frame(q[["t","ticker"]])
    for w in (5,20):
        r = 100 * close.pct_change(w, fill_method=None)
        q[f"r{w}"] = take(r)
        q[f"q{w}"] = q.t.map(r.QQQ)
        q[f"beat{w}"] = q[f"r{w}"] > q[f"q{w}"]
    assert q[["r5","r20","q5","q20"]].notna().all().all()
    by = q.groupby(["t","group"], sort=True)
    f = by.agg(n=("ticker","size"), members=("ticker",lambda s:" ".join(sorted(s))),
               r5=("r5","median"), r20=("r20","median"), b5=("beat5","sum"),
               b20=("beat20","sum"), q5=("q5","first"), q20=("q20","first")).reset_index()
    f = f[f.n>=3].copy()
    for w in (5,20):
        f[f"rank{w}"] = f.groupby("t")[f"r{w}"].rank(method="first",ascending=False).astype(int)
        f[f"top{w}"] = f[f"rank{w}"]<=3
        f[f"wide{w}"] = f[f"top{w}"] & (f[f"r{w}"]>0) & (3*f[f"b{w}"]>=2*f.n)
    # 업종 인원이 부족한 날도 한 거래일로 세되 충족으로 처리하지 않는다.
    dates = close.loc[q.t.min():].index
    def grid(col):
        return f.pivot(index="t",columns="group",values=col).reindex(dates).eq(True)
    def flatten(x):
        return x.stack().reindex(pd.MultiIndex.from_frame(f[["t","group"]])).to_numpy()
    ready = grid("wide20")
    count = ready.rolling(5,min_periods=1).sum()
    strong = ready & (count>=3)
    f["hits"] = flatten(count).astype(int)
    f["후보"] = f.wide5
    f["지속"] = flatten(strong)
    f["약화"] = (~f["지속"]) & (2*f.b5<=f.n) & flatten(strong.shift(1,fill_value=False).rolling(5).sum().gt(0))
    f["단순5"], f["단순20"] = f.top5, f.top20
    for method in METHODS:
        active = grid(method)
        entries = active & ~active.shift(1,fill_value=False)
        for g in entries.columns:
            last = -100
            for i in np.flatnonzero(entries[g].to_numpy()):
                if i-last < 5:
                    entries.iat[i, entries.columns.get_loc(g)] = False
                else:
                    last = i
        f[method+"_new"] = flatten(entries)
    return f[f.t>=FIRST].reset_index(drop=True), q[q.t>=FIRST].reset_index(drop=True)


def score(f, op):
    events, parts = [], []
    for row in f.to_dict("records"):
        t, g = row["t"], row["group"]
        i = op.index.get_loc(t)
        start = op.index[i+1] if i+1<len(op) else None
        names = row["members"].split()
        for method in METHODS:
            if not row[method+"_new"]:
                continue
            e = dict(t=t,group=g,method=method,n=len(names),members=row["members"],entry=start)
            for w in (5,20):
                stop = op.index[i+1+w] if i+1+w<len(op) else None
                e[f"end{w}"] = stop
                if stop is None:
                    continue
                r = 100*(op.loc[stop,names+["QQQ"]]/op.loc[start,names+["QQQ"]]-1)
                assert r.notna().all() and len(names)==len(set(names))
                e[f"ret{w}"] = r[names].mean()
                e[f"bench{w}"] = r.QQQ
                e[f"pp{w}"] = e[f"ret{w}"] - r.QQQ
                for name in names:
                    parts.append(dict(t=t,group=g,method=method,horizon=w,ticker=name,
                                      ret=r[name],bench=r.QQQ,pp=(r[name]-r.QQQ)/len(names)))
            events.append(e)
    return pd.DataFrame(events).sort_values(["t","method","group"]), pd.DataFrame(parts)


def stats(sub,w):
    x = sub[f"pp{w}"].dropna()
    if not len(x):
        return dict(n=0,wins=0)
    return dict(n=len(x),wins=int((x>0).sum()),avg=x.mean(),median=x.median(),
                sector=sub[f"ret{w}"].mean(),bench=sub[f"bench{w}"].mean(),
                positive=int((sub[f"ret{w}"]>0).sum()),low=x.min(),high=x.max())


def evaluate(e):
    out,rolling = [],[]
    for window,begin,end in [("H2",FIRST,LAST),("Q3",FIRST,"2026-09-30"),
                             ("Q4","2026-10-01",LAST),("Nov+","2026-11-01",LAST),
                             ("Dec","2026-12-01",LAST)]:
        for method in METHODS:
            for w in (5,20):
                rows=e[(e.t>=begin)&(e.t<=end)&(e.method==method)]
                sub=rows[rows[f"end{w}"]<=end]
                out.append(dict(period=window,method=method,horizon=w,unscored=len(rows)-len(sub),**stats(sub,w)))
    for month in range(9,13):
        start = f"2026-{month:02}-01"
        prev = f"2026-{month-2:02}-01"
        ready = e[(e.t>=prev)&(e.end5<start)]
        means = [ready.loc[ready.method==m,"pp5"].mean() for m in METHODS[:2]]
        assert np.isfinite(means).all()
        choice = METHODS[int(means[1]>means[0])]
        r = e[e.t.str.startswith(start[:7]) & (e.method==choice)]
        rolling.append(dict(month=start[:7],choice=choice,prior_fast=means[0],prior_slow=means[1],
                            unscored=r.pp5.isna().sum(),**stats(r,5)))
    return pd.DataFrame(out),pd.DataFrame(rolling)


def compare_turns(f, op):
    """같은 날 새로 관찰된 강한 업종과 약해진 직전 강자를 비교. 날짜당 한 표."""
    turns = []
    for t, sub in f.groupby("t"):
        k = op.index.get_loc(t)
        for method in ("후보", "지속"):
            fresh = sub[sub[method+"_new"]]
            fading = sub[sub["약화"] & ~sub.group.isin(fresh.group)]
            if fresh.empty or fading.empty:
                continue
            row = dict(t=t, method=method, new=" / ".join(fresh.group), old=" / ".join(fading.group))
            for w in (5,20):
                if k+1+w >= len(op):
                    continue
                stop = k+1+w
                returns = 100*(op.iloc[stop] / op.iloc[k+1]-1)
                def basket(frame):
                    groups=[]
                    for members in frame.members:
                        values=returns[members.split()]
                        assert values.notna().all()
                        groups.append(values.mean())
                    return np.mean(groups)
                row[f"end{w}"]=op.index[stop]
                row[f"new{w}"],row[f"old{w}"]=basket(fresh),basket(fading)
                row[f"diff{w}"]=row[f"new{w}"]-row[f"old{w}"]
            turns.append(row)
    return pd.DataFrame(turns)


def save(df,name):
    df.to_csv(D/(name+".csv"),index=False,float_format="%.8f",lineterminator="\n")


def main():
    tag, members, close, op = load()
    f, stocks = observe(members,close)
    e, parts = score(f,op)
    summary,rolling = evaluate(e)
    turns = compare_turns(f, op)
    for frame, name in [(f,"daily"),(stocks,"companies"),(e,"events"),(parts,"contribution"),
                        (summary,"summary"),(rolling,"rolling"),(turns,"turns")]:
        save(frame,name)
    print(tag, len(f),len(e))
    print(summary[summary.horizon==5].round(2).to_string(index=False))
    print(rolling.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
