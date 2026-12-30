"""One prespecified co-sector question. Input prices are USD, all returns below are percent."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
ROOT = D.parents[4]
sys.path.insert(0, str(ROOT))
from gbrc import manifest
from desk import config, semi_accel
import watchlist as wl

N13 = D.parent / "nasdaq13"
WINDOWS = {"Jul+": "2026-07-01", "Q4": "2026-10-01", "Nov+": "2026-11-01",
           "Dec": "2026-12-01", "locked": "2026-12-21"}


def load():
    m = manifest.verify(D / "inputs_manifest.json")
    assert manifest.sha12(m) == "c0b63c5640fb"
    cols = ["t", "e", "exit", "rank", "ticker", "open", "next", "o24"]
    h = pd.read_csv(N13 / "input.csv", usecols=cols)
    h = h[h["rank"] <= 3].copy()
    b = pd.read_csv(N13 / "bench.csv", usecols=["e", "EW"])
    h = h.merge(b, on="e", validate="many_to_one")
    assert len(h) == 123 * 3 and h.e.nunique() == 123
    lock = pd.read_csv(D / "locks.csv").set_index("e")
    opening = pd.read_csv(D / "opening.csv").set_index(["e", "ticker"])
    assert lock.index.is_unique and opening.index.is_unique
    cal = config.market_calendar()
    live = []
    for s in (D / "paper.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(s)
        e = row["entry_date"]
        z = lock.loc[e]
        assert [z.r1, z.r2, z.r3] == row["tickers"] == [x["ticker"] for x in row["picks"]]
        assert row["decision_date"] == z.t and row["exit_date"] == z.exit
        assert np.isclose(np.mean([x["exit"]/x["entry"] - 1 for x in row["picks"]]),
                          row["ret"], rtol=0, atol=1e-8)
        for i, x in enumerate(row["picks"], 1):
            q = opening.loc[(e, x["ticker"])]
            assert x["entry"] == q.open and x["exit_type"] == "open"
            live.append(dict(t=z.t, e=e, exit=z.exit, rank=i, ticker=x["ticker"],
                             open=q.open, next=x["exit"], o24=q.o24, EW=row["ew"]))
    p = pd.DataFrame(live)
    ix = ["t", "e", "exit", "rank", "ticker"]
    ov = h.merge(p, on=ix, validate="one_to_one")
    assert len(ov) == 9 and len(p) == 18
    for c in ["open", "next", "o24", "EW"]:
        np.testing.assert_allclose(ov[c+"_x"], ov[c+"_y"], atol=1e-7, rtol=0)
    a = pd.concat([h[~h.e.isin(p.e)], p], ignore_index=True).sort_values(["e", "rank"])
    dates = list(cal.sessions_in_range("2026-06-30", "2026-12-30").strftime("%Y-%m-%d"))
    assert a.e.unique().tolist() == dates[1:-1] and a.t.unique().tolist() == dates[:-2]
    assert a.exit.unique().tolist() == dates[2:] and len(a) == 3 * (len(dates)-2)
    assert not a.duplicated(["e", "ticker"]).any()
    assert (a["rank"].to_numpy().reshape(-1, 3) == [1, 2, 3]).all()
    for i, (e, sub) in enumerate(a.groupby("e", sort=True), 1):
        assert sub.t.eq(dates[i-1]).all() and sub.exit.eq(dates[i+1]).all()
    for e, z in lock.iterrows():
        assert cal.session_close(z.t) + semi_accel.MEMBERS_AFTER <= pd.Timestamp(z.locked) < cal.session_open(e)
        assert cal.next_session(z.t) == pd.Timestamp(e) and cal.next_session(e) == pd.Timestamp(z.exit)
    a["group"] = a.ticker.map({k:v[0] for k,v in wl.COMPANY_PROFILES.items()})
    assert a["group"].isin(wl.PROFILE_GROUPS).all() and len(wl.PROFILE_GROUPS) == 20
    assert a[["open","next","o24"]].gt(0).all().all() and not a.isna().any().any()
    a["r"] = 100 * (a["next"]/a.open - 1)
    a["r24"] = 100 * (a.o24/a.open - 1)
    a["EW"] = 100 * a.EW
    a["match"] = a.duplicated(["e","group"], keep=False)
    a["locked"] = a.e.isin(lock.index)
    return a


def daily(a):
    rows = []
    for e, u in a.groupby("e", sort=True):
        v = u.loc[u.match]
        z = u.loc[~u.match]
        n = len(v)
        sector = v["group"].iat[0] if n else ""
        assert n in (0, 2, 3) and v["group"].nunique() == bool(n)
        rows.append(dict(t=u.t.iat[0], e=e, exit=u.exit.iat[0], locked=u.locked.iat[0],
                         names=" ".join(u.ticker), sector=sector, n=n,
                         ranks="".join(map(str, v["rank"])), matched=" ".join(v.ticker),
                         k3=u.r.mean(), same=v.r.mean(), ew=u.EW.iat[0],
                         other=z.r.iat[0] if n==2 else np.nan, positives=int((v.r>0).sum()),
                         k3_24=u.r24.mean(), same_24=v.r24.mean(), positives24=int((v.r24>0).sum())))
    d = pd.DataFrame(rows)
    d["extra"] = d.same - d.k3
    d["excess"] = d.k3 - d.ew
    d["tilt"] = d.same.fillna(d.k3)
    d["gap"] = d.same - d.other
    return d


def compound(x):
    return 100 * (np.prod(1 + np.asarray(x, dtype=float)/100) - 1)


def stats(d, key):
    r = d[key]
    assert len(r) and r.notna().all()
    nav = np.r_[1., (1 + r.to_numpy()/100).cumprod()]
    return dict(days=len(r), wins=int((r>0).sum()), win_pct=100*(r>0).mean(),
                mean_pct=r.mean(), median_pct=r.median(), compounded_pct=compound(r),
                mean_excess_ew_pp=(r-d.ew).mean() if not key.endswith("_24") else np.nan,
                dd_pct=100*(nav/np.maximum.accumulate(nav)-1).min(),
                best_date=d.loc[r.idxmax(),"e"], best=r.max(),
                worst_date=d.loc[r.idxmin(),"e"], worst=r.min())


def prior(d, now, n=None, start=None):
    hist = d[d.exit <= now]
    if n is not None:
        hist = hist.tail(n)
    if start is not None:
        hist = hist[hist.e>=start]
    assert not len(hist) or (hist.exit.max()<=now and hist.e.max()<now)
    avg = hist.extra.mean()
    return dict(last_exit=hist.exit.max() if len(hist) else "", length=len(hist),
                hits=int(hist.n.gt(0).sum()), delta=avg,
                choose=bool((n is None or len(hist)==n) and pd.notna(avg) and avg>0))


def walk(d):
    w = pd.DataFrame([prior(d,t,n=20) for t in d.t])
    w["e"] = d.e
    w["use_same"] = w.choose & d.n.gt(0)
    d["rolling"] = np.where(w.use_same,d.same,d.k3)
    w["rolling"] = d["rolling"]
    w["k3"] = d.k3
    monthly = []
    for train, split in [("2026-07-01","2026-11"),("2026-11-01","2026-12")]:
        u = d[d.e.str.startswith(split)]
        fit = prior(d,u.t.iat[0],start=train)
        m = u[u.n>0]
        monthly.append(dict(month=split, start=train, decision=u.t.iat[0], **fit,
                            test_hits=len(m), test_delta=m.extra.mean(), k3=compound(u.k3),
                            result=compound(u.tilt if fit["choose"] else u.k3)))
    return w, pd.DataFrame(monthly)


def intervals(g):
    # Resample whole trading days in contiguous circular 5-session blocks.
    # Drop undefined resamples (missing a group). Estimates are descriptive.
    n = len(g)
    rng = np.random.default_rng(20261230)
    starts = rng.integers(n, size=(20000, (n+4)//5))
    ix = ((starts[:,:,None] + np.arange(5)) % n).reshape(len(starts),-1)[:,:n]
    v = g.n.to_numpy()[ix]>0
    def avg(x, mask):
        count = mask.sum(axis=1)
        return np.where(mask,x.to_numpy()[ix],0).sum(axis=1) / np.where(count>0,count,np.nan)
    res = []
    for key, est, boot in [
        ("event-none", g[g.n>0].k3.mean()-g[g.n==0].k3.mean(), avg(g.k3,v)-avg(g.k3,~v)),
        ("event-none_netEW", g[g.n>0].excess.mean()-g[g.n==0].excess.mean(),
         avg(g.excess,v)-avg(g.excess,~v)),
        ("same-k3", g.extra.mean(), avg(g.extra,v))]:
        lo,hi = np.nanquantile(boot,[.025,.975])
        res.append(dict(metric=key, mean_pp=est, low=lo, high=hi, draws=np.isfinite(boot).sum()))
    return res


def groups(d):
    for name, start in WINDOWS.items():
        yield name, d[d.e>=start]
    yield "Jul-Oct", d[d.e<"2026-11-01"]
    for month,g in d.groupby(d.e.str[:7]):
        yield month,g


def summaries(d):
    rows, pair, ci, robustness = [], [], [], []
    for name,g in groups(d):
        ev, mix, two = g[g.n>0], g[g.n==0], g[g.n==2]
        for key, v, c in [("all",g,"k3"),("event",ev,"k3"),("none",mix,"k3"),
                          ("same",ev,"same"),("pair",two,"same"),("isolated",two,"other"),
                          ("tilt",g,"tilt"),("rolling",g,"rolling"),
                          ("same_24",ev,"same_24"),("event_24",ev,"k3_24"),("none_24",mix,"k3_24")]:
            if len(v):
                rows.append(dict(window=name, basket=key, **stats(v,c)))
        pair.append(dict(window=name, total=len(g), event=len(ev), two=len(two),
                         both_up=int(two.positives.eq(2).sum()), both_up24=int(two.positives24.eq(2).sum()),
                         beats_other=int(two.gap.gt(0).sum()), delta_vs_other=two.gap.mean(),
                         same_minus_k3=ev.extra.mean(), all_three=len(ev)-len(two),
                         event_minus_none=ev.k3.mean()-mix.k3.mean()))
        if name not in {"Jul+", "Nov+", "Q4", "Dec"}:
            continue
        ci.extend(dict(window=name,**r) for r in intervals(g))
        for kind, omit in [("best_same",ev.same.idxmax()),("worst_same",ev.same.idxmin()),
                           ("best_k3",ev.k3.idxmax()),("worst_k3",ev.k3.idxmin()),
                           ("dual_class",ev.index[ev.matched.isin(["GOOGL GOOG","GOOG GOOGL"])])]:
            sub=ev.drop(index=omit)
            if len(sub)==len(ev):
                continue
            robustness.append(dict(window=name, omit=kind, date=" ".join(ev.loc[~ev.index.isin(sub.index),"e"]),
                                   n=len(sub), same=sub.same.mean(), k3=sub.k3.mean(),
                                   cum_same=compound(sub.same), cum_k3=compound(sub.k3), extra=sub.extra.mean()))
    return [pd.DataFrame(x) for x in (rows,pair,ci,robustness)]


def contributions(a, d):
    # Allocated dollars per 100 initial, using strategy-specific start-of-day capital.
    split, industries = [], []
    for name in ("Jul+", "Q4", "Nov+", "Dec"):
        ev = d[(d.e>=WINDOWS[name]) & (d.n>0)].copy()
        for key in ("k3","same"):
            v = a[a.e.isin(ev.e)]
            if key=="same":
                v = v[v.match]
            day = ev.set_index("e")[key]
            base = (1 + day/100).cumprod().shift(1,fill_value=1)
            w = v.copy()
            w["pp"] = w.r * w.e.map(base) / w.groupby("e").ticker.transform("size")
            assert np.isclose(w.pp.sum(),compound(day))
            for (symbol,sector), u in w.groupby(["ticker","group"]):
                split.append(dict(window=name,basket=key,ticker=symbol,sector=sector,
                                  days=len(u),pp=u.pp.sum()))
        for sector,u in ev.groupby("sector"):
            industries.append(dict(window=name,sector=sector,days=len(u),wins=int((u.same>0).sum()),
                                   avg=u.same.mean(), cum=compound(u.same), avg3=u.k3.mean(),
                                   pp=w.loc[w["group"]==sector,"pp"].sum()))
    return pd.DataFrame(split), pd.DataFrame(industries)


def save(filename, df):
    df.to_csv(D / (filename+".csv"), index=False, float_format="%.10f",lineterminator="\n")



def diagnostics(a, d):
    # Claude review. Same rank pair frequencies, averaged over all mixed-sector days.
    out = []
    for window, start in WINDOWS.items():
        g = d[d.e>=start]
        two = g[g.n==2]
        no = g[g.n==0]
        ev = g[g.n>0]
        by_rank = a[a.e.isin(no.e)].pivot(index="e", columns="rank", values="r")
        assert len(by_rank) == len(no) and by_rank.notna().all().all()
        weights = two.ranks.value_counts(normalize=True)
        control = sum(float(w)*(by_rank[list(map(int,ranks))]>0).all(axis=1).mean()
                      for ranks,w in weights.items())
        control_avg = sum(float(w)*by_rank[list(map(int,ranks))].mean().mean()
                          for ranks,w in weights.items())
        stripped = two[~two.matched.isin(["GOOGL GOOG", "GOOG GOOGL"])]
        adjusted = sum(float(w)*(by_rank[list(map(int,pair))]>0).all(axis=1).mean()
                       for pair,w in stripped.ranks.value_counts(normalize=True).items())
        out.append(dict(window=window, two=len(two), controls=len(no),
                        freq12=weights.get("12",0),freq13=weights.get("13",0),freq23=weights.get("23",0),
                        both_pct=100*two.positives.eq(2).mean(),control_both_pct=100*control,
                        pair_mean=two.same.mean(),control_mean=control_avg,
                        distinct_firms=len(stripped),both_distinct=int(stripped.positives.eq(2).sum()),
                        control_distinct_pct=100*adjusted, non_event_best=no.loc[no.k3.idxmax(),"e"],
                        delta_wo_best_non_event=ev.k3.mean()-no.drop(index=no.k3.idxmax()).k3.mean()))
    return pd.DataFrame(out)

def main():
    a = load()
    d = daily(a)
    rolling, splits = walk(d)
    s,p,c,r = summaries(d)
    tc,sec = contributions(a,d)
    save("diagnostics", diagnostics(a,d))
    assert int(d.n.sum()) == int(a.match.sum())
    assert len(d)==126 and len(a)==378
    for f,df in (("stocks",a),("daily",d),("summary",s),("pairs",p),("intervals",c),
                 ("leave_one",r),("rolling",rolling),("forward",splits),
                 ("contributions",tc),("sectors",sec)):
        save(f,df)
    print(s[(s.window.isin(WINDOWS)) & (s.basket.isin(["event","none","same","rolling"]))].round(3).to_string(index=False))
    print(c.round(3).to_string(index=False))
    print(splits.round(3).to_string(index=False))
    print("Securities",a.ticker.nunique(),"events",(d.n>0).sum())


if __name__ == "__main__":
    main()
