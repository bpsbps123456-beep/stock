"""Sensitivity checks specified after the early quotes were inspected. No additional selection."""

from math import comb

import numpy as np
import pandas as pd

from prices import D, SRC, aligned, kst, output, quotes, read, manifest, LOCK, PATH
from neighbors import NEAR, LOCK2
from performance import total, dd, periods

NEIGHBORS = {
    "0405": ("0401", "0404", "0406", "0410"),
    "0500": ("0455", "0459", "0501", "0505"),
    "0830": ("0829", "0831"),
}


def locally():
    a = read(SRC / "input.csv")
    a = a[(a["rank"] == 1) & (a.e >= "2026-11")].reset_index(drop=True)
    rec = read(SRC / "flow23/rank1_daily.csv")
    prior = rec.early.shift(1).loc[rec.entry >= "2026-11"].to_numpy(dtype=bool)
    base = rec.model.loc[rec.entry >= "2026-11"].to_numpy()
    assert (a.e.to_numpy() == rec.entry.loc[rec.entry >= "2026-11"].to_numpy()).all()
    q = pd.concat([quotes(), quotes(D / "neighbors.csv", NEAR)]).sort_index()
    out, obs = [], []
    for t, cs in NEIGHBORS.items():
        returns = {}
        for clock in sorted((t,) + cs):
            x = aligned(q.xs(clock, level="clock"), a)
            assert x.feed.eq("sip").all()
            valid = x.gap2.le(0.01).to_numpy() & prior
            for mode, col in (("mid", "mid2"), ("ask", "ask2")):
                entry = np.where(valid, x[col], a.open)
                gain = (1 + base) * a.open.to_numpy() / entry - 1
                if clock == t and mode == "mid":
                    old = read(D / "daily.csv")
                    np.testing.assert_allclose(
                        old.loc[old.e >= "2026-11", "C" + t + "_F23"], gain, atol=2e-10, rtol=0
                    )
                for label, select in periods(a.e).items():
                    if label not in ("Nov+", "Nov", "Dec", "last5"):
                        continue
                    value = total(gain[select])
                    returns.setdefault((label, mode), []).append((clock, value))
                    out.append(
                        dict(
                            group=t,
                            time=clock,
                            winter=kst("2026-12-23", clock).strftime("%H:%M"),
                            mode=mode,
                            window=label,
                            advance=valid[select].sum(),
                            ret=value,
                            bench=total(base[select]),
                            diff_pp=100 * (value - total(base[select])),
                        )
                    )
        for (window, mode), rows in returns.items():
            r = [x for c, x in rows if c != t]
            r0 = next(x for c, x in rows if c == t)
            b = total(base[periods(a.e)[window]])
            obs.append(
                dict(
                    group=t,
                    window=window,
                    mode=mode,
                    center=r0,
                    reference=b,
                    trials=len(r),
                    mean=np.mean(r),
                    worst=min(r),
                    ahead=int((np.array(r) > b).sum()),
                )
            )
    output(pd.DataFrame(out), "nearby")
    output(pd.DataFrame(obs), "near_summary")


def isolate():
    raw = read(D / "daily.csv")
    ent = pd.read_csv(D / "entries.csv", dtype={"clock": str})
    events, gaps = [], []
    for k in ("0405", "0500", "0830"):
        t = ent[ent.clock.eq(k)].copy().reset_index(drop=True)
        for w, mask in periods(t.e).items():
            if w not in ("Q4", "Nov+", "Nov", "Dec", "last5"):
                continue
            x = t[mask]
            base, actual = x.reference.to_numpy(), x.ret.to_numpy()
            advantage = np.log1p(actual) - np.log1p(base)
            lead = int((advantage > 1e-9).sum())
            lag = int((advantage < -1e-9).sum())
            n = lead + lag
            p = min(1.0, 2 * sum(comb(n, i) for i in range(min(lead, lag) + 1)) / 2**n)
            pos = np.argsort(-advantage)
            winners = pos[advantage[pos] > 1e-9]
            diff = []
            # Replace only the changed entry price on the biggest one/two/three dates, leaving all names in.
            for count in (1, 2, 3):
                repl = actual.copy()
                repl[winners[:count]] = base[winners[:count]]
                diff.append((total(repl) - total(base)) * 100)
            events.append(
                dict(
                    window=w,
                    clock=k,
                    cash_days=x.open_free.gt(1e-10).sum(),
                    traded=n,
                    better=lead,
                    worse=lag,
                    p_two_sided=p,
                    extra_pp=(total(actual) - total(base)) * 100,
                    top_dates=" ".join(x.iloc[winners[:3]].e),
                    top_names=" ".join(x.iloc[winners[:3]].ticker),
                    without_one_pp=diff[0],
                    without_two_pp=diff[1],
                    without_three_pp=diff[2],
                    gap_count=x.state.eq("wide").sum(),
                    no_book=x.state.eq("no_book").sum(),
                    held=x.state.eq("held").sum(),
                    unlocked=x.state.eq("unlocked").sum(),
                )
            )
        for r in t.loc[(t.e >= "2026-11") & t.state.eq("wide") & t.spread.le(0.02)].itertuples():
            gaps.append(
                dict(
                    clock=k,
                    e=r.e,
                    ticker=r.ticker,
                    spread=r.spread,
                    ask=r.ask,
                    market=r.opening,
                    delta_pp=100 * (1 + r.reference) * (r.opening / r.ask - 1),
                )
            )
    output(pd.DataFrame(events), "concentration")
    output(pd.DataFrame(gaps), "wide")
    # Yields for holding off entirely until a valid "hold" signal appears at 09:53.
    wt = read(D / "wait.csv")
    assert raw.e.equals(wt.e)
    rows = []
    for w, mask in periods(raw.e).items():
        if w in ("Jul+", "trained", "before_switch", "after_switch"):
            continue
        for name in [s for s in wt if s.startswith("wait_")] + ["open"]:
            r = wt[name][mask].to_numpy()
            rows.append(
                dict(
                    window=w,
                    strategy=name,
                    n=len(r),
                    nonzero=int((abs(r) > 1e-10).sum()),
                    ret=total(r),
                    mdd=dd(r),
                )
            )
    output(pd.DataFrame(rows), "wait_summary")


def check_switches():
    """How much of the replay improvement comes from a missing signal or a changed sign?"""
    signals = read(D / "signals.csv")
    a = signals[(signals["rank"] == 1) & (signals.e >= "2026-11")].copy()
    rows = []
    for n in (5, 10, 15, 20, 23, 25, 27):
        for w, mask in periods(a.e).items():
            if w not in ("Nov+", "Nov", "Dec", "last5"):
                continue
            s, j = a.loc[mask, "F" + str(n)], a.loc[mask, "J" + str(n)]
            diff = (s.gt(0) != j.gt(0)) & s.notna() & j.notna()
            rows.append(
                dict(
                    window=w,
                    n=n,
                    days=len(s),
                    missing=int(j.isna().sum()),
                    flips=diff.sum(),
                    missing_names=" ".join(a.loc[j.index[j.isna()], "ticker"]),
                    changed_names=" ".join(a.loc[diff.index[diff], "ticker"]),
                )
            )
    output(pd.DataFrame(rows), "coverage")


if __name__ == "__main__":
    for stamp in (LOCK, PATH, LOCK2):
        print(manifest.sha12(manifest.verify(stamp)))
    locally()
    isolate()
    check_switches()
