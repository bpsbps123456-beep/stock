"""Optional desk parity audit. Requires existing local exit/ research caches.
Independent of the primary offline study. Freeze June warm-up bars once.
"""
import json
import numpy as np
import pandas as pd

from study import D, load, manifest, daily as aggregate, save, wl
from desk import semi_accel as sa

S = D.parent
WARM = D / "warmup.csv"
MEM = S / "exit/results/members_h2.json"
SYMS = S / "wide/inputs/symbols.csv"
PX = S / "cache/alp1d_wide.parquet"
BARS = S / "cache/exit/bars5m_ext.parquet"
OPEN = S / "cache/exit/bars1m_open.parquet"
AUDIT = D / "audit_manifest.json"


def inputs():
    if AUDIT.exists():
        return manifest.sha12(manifest.verify(AUDIT))
    assert manifest.sha12(manifest.verify(S / "exit/inputs_manifest.json")) == "1be79a295f7c"
    mem = json.loads(MEM.read_text(encoding="utf8"))
    if not WARM.exists():
        names = sorted({s for m in list(mem.values())[:7] for s in m["members"]})
        windows = [(sa._session_open(t), c-pd.Timedelta(minutes=5)) for t,c in sa.sessions_ending("2026-06-30")]
        raw = sa.fetch_bars(names, windows)
        # Exact last 5m close of each 60m slot (including shortened final slot).
        frames = []
        for sym in names:
            b = raw[sym].copy()
            local = b.index.tz_convert(sa.NY)
            k = (local.hour*60+local.minute-570)//60
            b = b.groupby([local.date,k]).tail(1)
            frames.append(pd.DataFrame(dict(symbol=sym, t=b.index, c=b.Close.values)))
        pd.concat(frames).to_csv(WARM, index=False, lineterminator="\n")
    return manifest.sha12(manifest.write(AUDIT, [WARM, MEM, SYMS, PX, BARS, OPEN, D / "inputs_manifest.json"],
                                         provider="Alpaca SIP daily raw, 5m split, 1m split, stored Nasdaq symbols"))


def audit():
    a = load()
    print("audit", inputs(), flush=True)
    m = json.loads(MEM.read_text(encoding="utf8"))
    # Recompute prices from 1m source, including 09:54 ET. Use desk opening fallback before 10:00 ET. 09:54 must be exact.
    x = pd.read_parquet(OPEN, columns=["t", "symbol", "o", "v"])
    t = x.t.dt.tz_convert(sa.NY)
    sel = (t.dt.hour==9) & t.dt.minute.ge(30) & x.v.gt(0)
    x = x[sel].copy()
    x["date"] = t[sel].dt.strftime("%Y-%m-%d")
    x["minute"] = t[sel].dt.minute
    op = x.pivot(index=["date","symbol"], columns="minute", values="o")
    h = a[a.e <= "2026-12-23"]
    for key, field, minute in (("e","open",30), ("e","o24",54), ("exit","next",30)):
        ix = pd.MultiIndex.from_arrays([h[key],h.ticker])
        exact = op[minute].reindex(ix)
        print(field, len(ix), "missing at exact minute", ix[exact.isna()].tolist(),flush=True)
        if minute == 30:
            valid = op.reindex(ix)
            for j in np.flatnonzero(exact.isna()):
                print("first minute", ix[j], valid.iloc[j].first_valid_index(), flush=True)
            val = valid.bfill(axis=1).iloc[:,0].to_numpy()
        else:
            val = exact.to_numpy()
        np.testing.assert_allclose(val, h[field], atol=1e-7, rtol=0)
    listed = pd.read_csv(SYMS, keep_default_na=False)
    names = set(listed.loc[listed.src.isin(["nasdaq_active","nasdaq_inactive"]), "symbol"])
    daily = pd.read_parquet(PX, columns=["date","symbol","Volume","VWAP","Close"])
    daily.columns = daily.columns.str.lower()
    daily = daily[daily.date.ge("2026-04-01")].sort_values("date").set_index("date",drop=False)
    bars = pd.read_parquet(BARS, columns=["symbol","t","c"])
    warm = pd.read_csv(WARM)
    warm["t"] = pd.to_datetime(warm.t,utc=True).dt.tz_convert(sa.NY)
    bars = pd.concat([warm, bars], ignore_index=True)
    bars["t"] = bars.t.dt.tz_convert(sa.NY)
    by_name = {s:q.set_index("t").sort_index()[["c"]].rename(columns={"c":"Close"})
               for s,q in bars.groupby("symbol")}
    cal = sa.config.market_calendar()
    results = []
    for t, old in m.items():
        if old["src"] != "engine":
            continue
        w = list(cal.sessions_window(t, -40).strftime("%Y-%m-%d"))
        f = daily.loc[w[0]:t].reset_index(drop=True)
        uni = [x["ticker"] for x in sa.n100_members(f,names,w)]
        assert len(uni) == 100
        sessions = sa.sessions_ending(t)
        blocks = {s: by_name[s].loc[sessions[0][0]:t] for s in uni}
        ranked = sa.rank_signals(blocks,sessions,uni)
        new = [v["ticker"] for v in ranked["picks"]]
        prev = a.loc[a.t==t,"ticker"].tolist()
        assert prev == old["ranking"][:3]
        assert ranked["n_signals"] >= 90
        results.append(dict(t=t, e=old["entry"], changed_members=len(set(uni)-set(old["members"])),
                            signals=ranked["n_signals"], history=" ".join(prev), desk=" ".join(new),
                            equal=prev==new))
        if len(results)%30==0:
            print(t,len(results),flush=True)
    r = pd.DataFrame(results)
    print(r.loc[~r.equal | (r.changed_members>0)].to_string(index=False),flush=True)
    print("rank match",r.equal.sum(),len(r),"membership match",r.changed_members.eq(0).sum())
    assert len(r) == 120 and set(r.t) == set(a.loc[~a.locked,"t"])
    save("parity", r)
    compare_feed(a, r, op)


def compare_feed(a, ranking, op):
    # Only variation is the desk source for the same rule. Retain all paper locks.
    alt = a.copy()
    first = op.bfill(axis=1).iloc[:,0]
    for row in ranking[~ranking.equal].itertuples():
        for i, sym in enumerate(row.desk.split(),1):
            j, = alt.index[(alt.e==row.e) & (alt["rank"]==i)]
            start = first.loc[(row.e,sym)]
            following = first.loc[(alt.at[j,"exit"],sym)]
            m24 = op[54].loc[(row.e,sym)]
            assert min(start,following,m24)>0 and np.isfinite(m24)
            alt.loc[j, ["ticker","group","open","next","o24","r","r24"]] = [
                sym,wl.COMPANY_PROFILES[sym][0],start,following,m24,
                100*(following/start-1),100*(m24/start-1)]
    alt["match"] = alt.duplicated(["e","group"], keep=False)
    d = aggregate(a)
    b = aggregate(alt)
    assert (d.n.gt(0) == b.n.gt(0)).all() and d.sector.equals(b.sector)
    assert d.loc[d.e>="2026-10-01"].equals(b.loc[b.e>="2026-10-01"])
    print("SIP July means", b.loc[b.n>0,"k3"].mean(),b.loc[b.n==0,"k3"].mean(),
          b.same.mean(),b.loc[b.sector=="사이버보안","same"].mean())
    save("feed_changes", b[b.names!=d.names].drop(columns=["ew","excess"]))


if __name__ == "__main__":
    audit()
