"""Matched dates, timing dispersion, static split accounts and decision screens."""

from __future__ import annotations

from functools import lru_cache
from itertools import product
import numpy as np
import pandas as pd
import source27 as f
from uncertainty20 import draws

EPS = 1e-9
BEGIN = {"H2": 7, "Sep+": 9, "Q4": 10, "Oct": 10, "Nov+": 11, "Nov": 11, "Dec": 12}


def span(days, period):
    month = pd.to_datetime(days).month
    take = month == BEGIN[period] if period in ("Oct", "Nov", "Dec") else month >= BEGIN[period]
    loc = np.flatnonzero(take)
    assert loc[-1] - loc[0] == len(loc) - 1
    return slice(loc[0], loc[-1] + 1)


def split(logs):
    """Fixed weights only at July inception. Retain each lane's subsequent drift."""
    assert all(x.shape == logs[0].shape for x in logs)
    nav = np.mean([np.exp(np.cumsum(x, axis=0)) for x in logs], axis=0)
    return np.diff(np.log(nav), axis=0, prepend=0)


def series(logs, section):
    return np.expm1(np.cumsum(logs[section], axis=0))


def outcome(logs, section):
    wealth = 1 + series(logs, section)
    draw = (wealth / np.maximum(1, np.maximum.accumulate(wealth, axis=0)) - 1).min(axis=0)
    return wealth[-1] - 1, draw


def alphas(x, y):
    deltas = x.reshape(-1, 3).mean(axis=1)[:, None] - y.reshape(-1, 3).mean(axis=1)
    return dict(
        diff=float(deltas.mean()),
        min=float(deltas.min()),
        max=float(deltas.max()),
        median=float(np.median(deltas)),
        wins=int((deltas > EPS).sum()),
        ties=int((abs(deltas) <= EPS).sum()),
        losses=int((deltas < -EPS).sum()),
        timing_pairs=deltas.size,
    )


@lru_cache(None)
def blocks(n, k):
    return draws(n, k)


def bootstrap(x, y):
    """Reweight each day identically for all schedules and clocks, then average compounded gains."""
    unique, inverse = np.unique(np.column_stack([x, y]), axis=1, return_inverse=True)
    inverse = inverse.ravel()
    weights = np.bincount(
        inverse,
        weights=np.r_[np.full(x.shape[1], 1 / x.shape[1]), np.full(y.shape[1], -1 / y.shape[1])],
    )
    assert abs(weights.sum()) < 1e-9
    for k in (3, 5, 10):
        d = np.expm1(blocks(len(x), k) @ unique) @ weights
        assert len(d) == 12000
        low, median, high = np.percentile(d, [5, 50, 95])
        yield dict(
            block=k,
            samples=len(d),
            lo05=low,
            median=median,
            hi95=high,
            positive=(d > EPS).mean(),
            zero=(abs(d) <= EPS).mean(),
        )


def weekly(days, x, y):
    dates = pd.to_datetime(days)
    for mon in sorted(set(dates - pd.to_timedelta(dates.weekday, unit="D"))):
        ix = (dates >= mon) & (dates < mon + pd.Timedelta(days=7))

        def performance(z):
            return [np.expm1(z[b].sum(axis=0)).mean() for b in (ix, ~ix)]

        a, ex_a = performance(x)
        b, ex_b = performance(y)
        yield dict(
            start=days[ix][0],
            end=days[ix][-1],
            days=int(ix.sum()),
            a=a,
            b=b,
            delta=a - b,
            other_a=ex_a,
            other_b=ex_b,
            other_diff=ex_a - ex_b,
        )


def family(mode, label=""):
    daily = f.read(label + "daily_" + mode).set_index("day")
    phases = f.read(label + "phases").sort_values("phase")
    curves = {}
    for key, g in phases.groupby("code"):
        names = [path + "_" + str(k) for path, k in product(g.path, f.src.CLOCKS)]
        assert list(g.phase) == list(range(len(g)))
        curves[key] = np.log1p(daily[names].to_numpy())
    return daily.index, curves


def portfolios(mode):
    days, w = family(mode)
    for m, g in f.KEYS:
        w[m + "." + g + ".mix.split"] = split([w[m + ".fixed.fixed." + k] for k in f.POOLS[g]])
    return days, w


def prefix(m, g):
    return m + "." + g + ".cal."


def comparisons():
    for m, g in f.GROUPS:
        a = prefix(m, g)
        for k in f.CAL:
            others = [m + ".fixed.fixed.hold", a + "OctEnd", m + "." + g + ".quarter.Q3"]
            if k != "month":
                others.append(a + "month")
            if k == "week":
                others += [a + "fortnight", a + "confirm"]
            if (m, g) in f.KEYS:
                others += [m + ".fixed.fixed." + r for r in f.POOLS[g]] + [
                    m + "." + g + ".mix.split"
                ]
            for b in others:
                yield a + k, b
    for m, g in f.KEYS:
        r, s = [m + ".fixed.fixed." + k for k in f.POOLS[g]]
        yield r, s
        for k in (r, s):
            yield k, m + ".fixed.fixed.hold"


def allowed(code, period):
    if code.endswith("OctEnd"):
        return period in ("Nov+", "Nov", "Dec")
    if code.endswith(".Q3"):
        return period not in ("H2", "Sep+")
    return True


def compare(days, w, pairs, mode, tables):
    for a, b in pairs:
        for period in ("Q4", "Nov+", "Nov", "Dec"):
            if not allowed(b, period):
                continue
            h = span(days, period)
            x, d = outcome(w[a], h)
            y, e = outcome(w[b], h)
            meta = dict(mode=mode, period=period, method=a, reference=b)
            tables["matched"].append(
                dict(
                    **meta,
                    **alphas(x, y),
                    a_ret=x.mean(),
                    b_ret=y.mean(),
                    a_dd=d.mean(),
                    b_dd=e.mean(),
                    dd_diff=d.mean() - e.mean(),
                    first_a=x[:3].mean(),
                    first_b=y[:3].mean(),
                )
            )
            if period in ("Nov+", "Q4"):
                first, last = w[a][h], w[b][h]
                for row in bootstrap(first, last):
                    tables["paired"].append(dict(**meta, **row))
                if period == "Nov+":
                    for row in weekly(days[h], first, last):
                        tables["week_effect"].append(dict(**meta, **row))


def cuts(tab):
    for (a, b), z in tab.groupby(["method", "reference"]):
        if b.endswith("OctEnd"):
            continue
        v = z[z.period.isin(["Q4", "Nov+"])]
        dec = z[z.period.eq("Dec")]
        assert len(v) == 4 and len(dec) == 2
        ret = v["diff"] > EPS
        dd = v.dd_diff >= -EPS
        pos = dec.a_ret >= -EPS
        yield dict(
            method=a,
            reference=b,
            gain=int(ret.sum()),
            risk=int(dd.sum()),
            dec=int(pos.sum()),
            worst_gain=v["diff"].min(),
            worst_dd=v.dd_diff.min(),
            passes=ret.all() and dd.all() and pos.all(),
        )


def curves(days, w, mode, results, tables):
    for code, a in w.items():
        for period in f.RANGES:
            if not allowed(code, period):
                continue
            h = span(days, period)
            r, dd = outcome(a, h)
            if code.endswith(".mix.split"):
                tables["mix"].append(
                    dict(
                        code=code,
                        mode=mode,
                        period=period,
                        ret=r.mean(),
                        dd=dd.mean(),
                        low=r.min(),
                        worst=dd.min(),
                    )
                )
            else:
                ref = results.loc[(code, mode, period)]
                np.testing.assert_allclose(
                    [
                        r.mean(),
                        dd.mean(),
                        r.reshape(-1, 3).mean(axis=1).min(),
                        r.reshape(-1, 3).mean(axis=1).max(),
                    ],
                    [ref.ret, ref.dd, ref.phase_low, ref.phase_high],
                    atol=1e-10,
                    rtol=1e-10,
                )
            if ".cal." in code or ".fixed." in code or ".mix." in code or ".joint." in code:
                path = series(a, h).reshape(len(days[h]), -1, 3).mean(axis=2)
                if period in ("Q4", "Nov+", "Nov", "Dec"):
                    for day, row in zip(days[h], path, strict=True):
                        tables["equity"].append(
                            dict(
                                code=code,
                                mode=mode,
                                period=period,
                                day=day,
                                ret=row.mean(),
                                low=row.min(),
                                high=row.max(),
                                first=row[0],
                            )
                        )


def build(root):
    """Matched and re-compounded comparisons. Do not treat timing permutations as independent trials."""
    res = f.read("results").set_index(["code", "mode", "period"])
    tables = {k: [] for k in ("mix", "equity", "matched", "paired", "week_effect")}
    for mode in f.MODES:
        days, w = portfolios(mode)
        curves(days, w, mode, res, tables)
        compare(days, w, comparisons(), mode, tables)
    frame = {k: f.save(root, k, v) for k, v in tables.items()}
    screen = f.save(root, "screen", list(cuts(frame["matched"])))
    print("screen", len(screen), int(screen.passes.sum()))
    print(
        screen[screen.method.str.endswith(".week") & screen.reference.str.endswith(".month")]
        .round(5)
        .to_string(index=False)
    )
    print([(k, len(t)) for k, t in frame.items()])


if __name__ == "__main__":
    f.run(build)
