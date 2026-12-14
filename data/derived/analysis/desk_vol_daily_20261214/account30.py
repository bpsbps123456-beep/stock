"""Separate reconstructed November starts from continuing accounts. Audit exit dependencies."""

from __future__ import annotations

import sys
import pandas as pd
import numpy as np
import study30 as s

LOCK = s.HERE / "account_manifest.json"
OLD = s.f.ROOT / "data/normalized/desk_finviz"
COMPARE = ("V0.8", "V1", "V1.025", "V1.2")


def seal():
    if "--write" not in sys.argv and not LOCK.exists():
        raise FileNotFoundError(LOCK)
    return s.src.h.seal(LOCK, {s.LOCK, s.HERE / "grid.csv", s.HERE / "study30.py",
                               *[OLD / f"2026-{m}.json" for m in (11, 12)]},
                        "11/01 demonstration account, old monthly snapshots and US November cash restarts.")


def restart(e, root):
    p = e.p
    plan = p.control("20s", start=p.nov)
    assert list(plan) == [p.nov, p.dec]
    for i, weights in plan.items():
        old = s.src.load(p.days[i][:7], OLD)
        assert old["effective_date"] == p.days[i] and old["captured_at"][:10] > p.days[i]
        assert list(p.tickers[list(weights)]) == old["symbols"]
    e.lookup["old", p.nov] = plan
    rows, bias = [], {}
    for mode in ("open", "quote"):
        daily = {}
        for m in ("old", *s.M):
            for r in (s.GRID.values() if m != "old" else ["hold"]):
                book = s.paths(e, m, p.nov, r, mode)
                for key in ("Nov+", "Nov", "Dec"):
                    rows.append(dict(model=m, mode=mode, rule=r, period=key,
                                     **s.stats(book, *p.windows[key])))
                if m != "old":
                    nav = np.cumprod(1 + np.stack([x.krw[p.nov:] for x in book]), axis=1).mean(axis=0)
                    daily[m + "__" + r] = nav / np.r_[1.0, nav[:-1]] - 1
        assert len(daily) == 170
        bias[mode] = s.measure(pd.DataFrame(daily, index=p.days[p.nov:]), "pair5__V1", 30)
        print(mode, bias[mode]["line"])
    frame = s.src.save(root, "account", rows)
    main = s.read("grid").query("mode=='fresh'")
    test = frame.query("mode=='quote' & model!='old'").merge(
        main, on=["model", "rule", "period"], validate="1:1", suffixes=("", "_f"))
    assert len(test) == 510
    for col in ("ret", "dd", "fee10", "fee25", "exits", "usd"):
        np.testing.assert_allclose(test[col], test[col + "_f"], rtol=0, atol=1e-10)
    return bias


def dependency(e, root):
    """Disable profit exits for one issuer at a time from 11/2, retaining all regular rotations."""
    p = e.p
    plan = e.plan("pair5", "defense")
    roster = set()
    for i in range(p.nov, p.t):
        roster.update(plan[max(k for k in plan if k <= i)])
    names = sorted({p.roster.cik.iloc[j] for j in roster})
    rows, repeats = [], []
    for r in COMPARE:
        baseline = s.paths(e, "pair5", "defense", r, "quote", audit=True)
        a = s.stats(baseline, p.nov, p.t)
        for t, book in zip(s.src.CLOCKS, baseline, strict=True):
            for f in book.fills:
                if f.date >= p.nov:
                    repeats.append(dict(rule=r, clock=t, day=p.days[f.date], symbol=p.tickers[f.j],
                                        unit=f.price/p.scale[f.date, f.j], basis=f.basis/p.scale[f.date, f.j]))
        for issuer in names:
            symbols = [j for j in sorted(roster) if p.roster.cik.iloc[j] == issuer]
            omit = {(i, j) for j in symbols for i in range(p.nov, p.t)}
            b = s.paths(e, "pair5", "defense", r, "quote", omit=omit)
            z = s.stats(b, p.nov, p.t)
            rows.append(dict(exclude="/".join(p.tickers[symbols]), rule=r, result=z["ret"], dd=z["dd"],
                             primary=a["ret"], change=z["ret"] - a["ret"]))
    s.src.save(root, "exit_evidence", repeats)
    result = s.src.save(root, "omit_issuer", rows)
    print("issuer checks", len(names), "per rule")
    wide = result.pivot(index="exclude", columns="rule", values="result")
    print(wide.loc["NVDA"])
    print((wide.V1 - wide["V1.025"]).nsmallest(3))


def build(root):
    print("account", seal(), flush=True)
    e = s.Environment()
    s.register()
    s.src.dump(root, "cash_bias", restart(e, root))
    dependency(e, root)


if __name__ == "__main__":
    s.run(build)
