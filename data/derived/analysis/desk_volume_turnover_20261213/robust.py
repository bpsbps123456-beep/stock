"""Post-screen diagnostics. No new selection or tuning here."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import replace

import turnover as t
import split as h
import ledger as l
import evidence as e
from engine import stats
from exits import rebalance
from verify import close
import blend

A = h.Dual("batch4", 15, weight="eq", trigger=35)
B = h.Dual("batch4", 25, weight="eq", trigger=35)
KEYS = (t.BASE, e.BATCH, A, B)


def independent(v):
    """Reconstruct each decision from raw trailing slices without rank matrices."""
    p = v.p
    series = {}
    for i in range(p.july, p.t):
        k = i - 1
        prices = p.cl[i - 61 : i, : p.n]
        r = prices[1:] / prices[:-1] - 1
        risk = np.std(r[-20:], axis=0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rv = p.vol[k, : p.n] / p.vol[k - 63 : k, : p.n].mean(axis=0)
        ok = (
            p.large
            & (p.raw[k, : p.n] >= 10)
            & (np.median(p.dollars[i - 20 : i, : p.n], axis=0) >= 50e6)
            & (risk >= 0.006)
            & np.isfinite(r).all(axis=0)
            & np.isfinite(rv)
        )
        order = sorted(np.where(ok)[0].tolist(), key=lambda j: -round(rv[j], 11))
        assert order == v.orders[k], p.days[i]
        series[i] = order
    rows = []
    for spec in (A, B):
        for start in (p.july, p.oct, p.nov, p.dec):
            positions = set()
            orders = v.plan(spec, start=start)
            path = l.play(v, orders, audit=True)
            for i in range(start, p.t):
                order = series[i]
                universe = set(order)
                laggards = positions - set(order[:35])
                invalid = positions - universe
                review = len(laggards) >= 4
                if not positions:
                    reason = "initial"
                elif review:
                    reason = "four"
                elif invalid:
                    reason = "ineligible"
                else:
                    reason = "hold"
                new = positions & (set(order[: spec.band]) if review else universe)
                for j in order:
                    if len(new) == 5:
                        break
                    if (
                        p.issuer[j] in {p.issuer[y] for y in new}
                        or sum(p.sector[y] == p.sector[j] for y in new) >= 2
                    ):
                        continue
                    new.add(j)
                assert len(new) == 5 and (positions != new) == (i in orders)
                if i in orders:
                    assert orders[i] == {j: 0.2 for j in new}
                if start in (p.nov, p.dec):
                    held = path.holdings[i]
                    rows.append(
                        dict(
                            name=spec.name,
                            start=p.days[start],
                            day=p.days[i],
                            signal=p.days[i - 1],
                            reason=reason,
                            outside35=len(laggards),
                            invalid=len(invalid),
                            swaps=len(positions - new),
                            holdings=" ".join(sorted(p.tickers[list(held)])),
                            trade_count=path.trades[i],
                            resize=path.resize[i],
                            turn=path.turn[i],
                            usd=path.usd[i],
                            krw=path.krw[i],
                            exposure=path.exposure[i],
                        )
                    )
                positions = new
    return t.save("split_ledger", rows)


def staggered(p, orders, first, last):
    """Liquidate names leaving the basket at the first bid. Then reset weights.

    The second quote can change quantities. Membership and weights are frozen.
    At equal clock times this must give the ordinary quote ledger.
    """
    book = {}
    cash = prev = 1.0
    usd = np.zeros(p.t)
    assert first <= last
    for i in range(min(orders), p.t):
        terminal = p.terminal.get(i, {})
        for j, price in terminal.items():
            if j in book:
                cash += price * book.pop(j).qty
        if i in orders:
            w = orders[i]
            for j in sorted(book.keys() - w.keys()):
                cash += book.pop(j).qty * p.quotes[first][i][j][0]
            assert all(j in p.quotes[last][i] for j in book)
            cash, _, skipped, _, _ = rebalance(
                p, i, book, cash, w, {}, {}, terminal, quotes=p.quotes[last]
            )
            assert all(not np.isfinite(p.op[i, j]) or (i, j) in p.blank[last] for j in skipped)
        valuation = cash + sum(q.qty * p.cl[i, j] for j, q in book.items())
        usd[i] = valuation / prev - 1
        prev = valuation
    return (1 + usd) * (1 + p.fx_ret) - 1


def stagger(v):
    p = v.p
    rows = []
    for a in KEYS:
        for start, periods in (
            (None, ("Q4", "Nov+", "Dec")),
            (p.nov, ("new11",)),
            (p.dec, ("new12",)),
        ):
            orders = v.plan(a, start=start)
            for m in t.CLOCKS:
                r = l.play(v, orders, minute=m)
                close(staggered(p, orders, m, m), r.krw)
            for first, last in ((5, 15), (15, 25)):
                krw = staggered(p, orders, first, last)
                for name in periods:
                    lo = start or p.windows[name][0]
                    ret, dd = stats(krw[lo:])
                    rows.append(
                        dict(name=a.name, period=name, sell=first, rebalance=last, ret=ret, dd=dd)
                    )
    return t.save("staggered", rows)


def controls(v):
    p = v.p
    b = blend.Blended(v.x)
    other = b.plan(blend.strategies()["switch_pairRisk6"])
    tests = {"desk": p.old, "pair6": other}
    for a in KEYS:
        tests[a.name] = v.plan(a, switch=True)
    out = []
    prior = t.pair.table("evaluation")
    for name, plan in tests.items():
        for method in ("open", "quote"):
            paths = l.paths(v, [(plan, set())], method, audit=True)
            for period in ("H2", "Q3", "Q4", "Nov+", "Dec", "Oct", "Nov", "Oct13"):
                lo, hi = p.windows[period]
                result = l.stat(paths, lo, hi)
                if name == "pair6":
                    prev = prior[
                        (prior.name == "switch_pairRisk6")
                        & (prior.window == period)
                        & (prior.method == method)
                    ]
                    if len(prev):
                        assert len(prev) == 1
                        for key in ("ret", "dd", "turn"):
                            close(prev.iloc[0][key], result[key])
                out.append(dict(name=name, method=method, period=period, **result))
    return t.save("defense", out)


def samples():
    """Paired circular blocks of observed returns. Estimate sensitivity, not significance."""
    rows = []
    for spec in (e.BATCH, A, B):
        for mode in ("open", "quote"):
            for period in ("Q4", "new11", "new12"):
                data = t.table("series")
                part = t.table("split_series") if isinstance(spec, h.Dual) else data

                def extract(tab, name):
                    return tab[(tab.name == name) & (tab.period == period)].set_index("day")[mode]

                base, trial = extract(data, t.BASE.name), extract(part, spec.name)
                assert base.index.equals(trial.index)
                n = len(base)
                for width in (3, 5, 10):
                    if width >= n:
                        continue
                    blocks = (n + width - 1) // width
                    # All ten seeds contribute exactly 1,000 paired paths.
                    diffs = []
                    for seed in range(10):
                        g = np.random.default_rng(20261213 + seed)
                        loc = g.integers(n, size=(1000, blocks))
                        z = ((loc[:, :, None] + np.arange(width)) % n).reshape(1000, -1)[:, :n]
                        x, y = [(1 + r.to_numpy()[z]).prod(axis=1) for r in (base, trial)]
                        diffs.extend(y - x)
                    diffs = np.array(diffs)
                    vals = np.quantile(diffs, [0.05, 0.5, 0.95])
                    rows.append(
                        dict(
                            name=spec.name,
                            method=mode,
                            period=period,
                            block=width,
                            n=len(diffs),
                            low=vals[0],
                            median=vals[1],
                            high=vals[2],
                            share_positive=np.mean(diffs > 0),
                        )
                    )
    return t.save("paired_blocks", rows)


def local_checks():
    designs = t.table("split_gate")
    passed = designs[designs.passed]
    assert set(passed.name) == {A.name, B.name}
    assert designs.additional.sum() == 120 and not t.table("gate").passed.any()
    summary = []
    for method in ("open", "quote", "lag"):
        orig = t.table(method)
        split = t.table("split_" + method)
        joined = pd.concat([orig, split[split.name.isin(designs[designs.additional].name)]])
        assert len(joined) == 840 * 9 and not joined.duplicated(["name", "period"]).any()
        for period in ("Q3", "Q4", "new11", "new12"):
            frame = joined[joined.period == period].set_index("name")
            ref = frame.loc[t.BASE.name]
            for anchor in (A, B):
                for group, items in (
                    ("trigger", [replace(anchor, trigger=u) for u in t.BANDS]),
                    ("band", [replace(anchor, band=u) for u in t.BANDS]),
                    ("weight", [replace(anchor, weight=u) for u in t.WEIGHTS]),
                    ("count", [replace(anchor, policy="batch" + str(u)) for u in (3, 4)]),
                ):
                    for a in items:
                        name = a.baseline().name if a.trigger == a.band else a.name
                        r = frame.loc[name]
                        summary.append(
                            dict(
                                anchor=anchor.name,
                                axis=group,
                                method=method,
                                period=period,
                                name=name,
                                edge=r.ret - ref.ret,
                                ret=r.ret,
                                dd=r.dd,
                                dd_diff=r.dd - ref.dd,
                                turn_ratio=r.turn / ref.turn,
                                trade_ratio=r.trades / ref.trades,
                            )
                        )
    return t.save("neighborhood", summary)


def verify():
    h.lock()
    selections = t.read("split_picks")
    for fit, d in t.table("split_training").groupby("fit"):
        ref = t.table("training")
        b = ref[(ref.fit == fit) & (ref.name == t.BASE.name)].iloc[0]
        valid = d[(d.turn <= b.turn * 0.7 + 1e-9) & (d.trades <= b.trades * 0.7 + 1e-9)]
        grid = d.set_index("name")
        ranks = []
        for rec in valid.itertuples():
            a = h.Dual.parse(rec.name)
            x, y = t.BANDS.index(a.trigger), t.BANDS.index(a.band)
            if min(x, y) < 1 or max(x, y) > 3:
                continue
            names = [
                f"split{a.policy[-1]}.{t.BANDS[x + dx]}.{t.BANDS[y + dy]}.{a.weight}"
                for dx, dy in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))
            ]
            ranks.append((-grid.loc[names].score.min(), rec.turn, rec.trades, a.name))
        assert selections[fit]["name"] == (min(ranks)[-1] if ranks else t.BASE.name)
        assert selections[fit]["eligible"] == len(ranks)
    series = t.table("split_series")
    for method in ("open", "quote", "lag"):
        tab = t.table("split_" + method).set_index(["period", "name"])
        for (key, label), g in series.groupby(["period", "name"]):
            close(np.prod(1 + g[method]) - 1, tab.at[(key, label), "ret"])
    ledger = t.table("split_ledger")
    for spec in (A, B):
        z = ledger[(ledger.name == spec.name) & (ledger.start == "2026-11-02")]
        r = t.table("split_open").set_index(["period", "name"]).loc["new11", spec.name]
        close(z.trade_count.sum(), r.trades)
        close(z.swaps.sum(), r.swaps)
        close(z.turn.sum(), r.turn)
        close(np.prod(1 + z.krw) - 1, r.ret)
    d = t.table("split_difference")
    for (name, period), g in d.groupby(["name", "period"]):
        a = t.table("open")
        b = t.table("split_open")
        close(
            g["diff"].sum(),
            b[(b.name == name) & (b.period == period)].ret.iloc[0]
            - a[(a.name == t.BASE.name) & (a.period == period)].ret.iloc[0],
        )
    for f in ("split_starts", "starts"):
        for (period, width), g in t.table(f).groupby(["period", "h"]):
            assert set(g.n) == {{"Q4": 51, "Nov+": 29, "Dec": 9}[period] - width + 1}
    print("Cross-checks passed", h.lock())


if __name__ == "__main__":
    v = t.Selector(t.pair.Features(t.panel()))
    h.attach(v.p)
    for task in (independent, stagger, controls):
        print(task.__name__, len(task(v)), flush=True)
    samples()
    local_checks()
    verify()
