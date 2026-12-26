"""Isolate paper-account differences and the largest overlapping daily return."""

import numpy as np
import pandas as pd

from common37 import (
    HERE,
    LIVE,
    NOV,
    TIMES,
    Plan,
    verify_all,
    carry_rules,
    fixed,
    switch,
    save,
    ret,
    replace,
)
from stress37 import desk_prices
from carry37 import CarryBook
from study37 import drop_best


def attribution(m, plan, legs):
    rows = []
    for j in legs:

        def trace(t, prev, value, previous, opening, position, fills, last, price):
            if t < NOV:
                return
            contribution = {}
            for k in sorted(set(opening) | set(position)):
                q = opening.get(k, 0)
                pos = position.get(k, 0)
                # Value change minus the net cash used for purchasing shares on this day.
                cost = (pos - q) * price(k, pos > q)
                received, execution = fills.get(k, (0.0, 0.0))
                contribution[k] = (
                    (pos - received) * last.get(k, 0)
                    + received * execution
                    - q * previous.get(k, 0)
                    - cost
                )
            np.testing.assert_allclose(sum(contribution.values()), value - prev, atol=1e-12, rtol=0)
            rows.append((t, prev, contribution))

        m.single(plan, j, trace=trace)
    days = pd.Series([u for _, u, _ in rows], index=[t for t, _, _ in rows]).groupby(level=0).sum()
    parts = (
        pd.DataFrame([d for _, _, d in rows], index=[t for t, _, _ in rows])
        .fillna(0)
        .groupby(level=0)
        .sum()
    )
    return parts.div(days, axis=0)


def driver(m):
    base = attribution(m, Plan(), TIMES)
    old = pd.read_csv(HERE / "rolling.csv")
    tested = old.query("method=='usual' & rule=='D' & horizon=='10d'")
    means = []
    for row in tested.itertuples():
        p = switch(carry_rules()["D"], row.start, keep=True)
        v = attribution(m, p, TIMES).loc[row.start : row.end]
        ref = base.loc[row.start : row.end]
        a, b = v.sum(axis=1), ref.sum(axis=1)
        # Scale arithmetic differences to an exact additive decomposition of log excess growth.
        edge = a - b
        log_diff = np.log1p(a) - np.log1p(b)
        coeff = (log_diff / edge).where(abs(edge) > 1e-10, 1 / (1 + b))
        z = v.subtract(ref, fill_value=0).mul(coeff, axis=0)
        np.testing.assert_allclose(z.sum(axis=1), log_diff, atol=1e-10)
        np.testing.assert_allclose(
            log_diff.sum(), np.log1p(row.own) - np.log1p(row.base), atol=1e-10
        )
        means.append(z)
    totals = pd.concat(means).fillna(0).groupby(level=0).sum() / len(means)
    low = pd.read_csv(HERE / "rolling_influence.csv")
    hit = low.query("rule=='D' & method=='usual' & group=='day'").iloc[0]
    assert hit.best == totals.sum(axis=1).idxmax()
    np.testing.assert_allclose(totals.to_numpy().sum(), hit.log_gap, atol=1e-10)
    save(
        totals.stack()
        .loc[lambda x: abs(x) > 1e-12]
        .rename("log_gap")
        .rename_axis(["day", "ticker"])
        .reset_index(),
        "d_influence",
        False,
    )


def paper(m):
    desk_prices(m)
    old = pd.read_csv(HERE / "paper_daily.csv", index_col=0)
    sums = []
    for name, series in old.items():
        method, key = name.split("_", 1)
        base = old[method + "_0"]
        if key == "0":
            continue
        sums.append([method, key, ret(series) - ret(base), *drop_best(series, base)])
    save(
        pd.DataFrame(sums, columns="method rule gap best_day ex_day win loss".split()),
        "paper_check",
        False,
    )
    rules = carry_rules()
    base = attribution(m, fixed(rules["0"], LIVE), [0])
    ratio = (1 + old.usual_0) / (1 + base.sum(axis=1))
    items = {}
    omission = []
    for key in ["A", "B", "C", "D", "equal", "Dlock"]:
        p = fixed(rules[key], LIVE)
        own = attribution(m, p, [0])
        diff = own.subtract(base, fill_value=0).mul(ratio, axis=0)
        np.testing.assert_allclose(diff.sum(axis=1), old["usual_" + key] - old.usual_0, atol=1e-10)
        items[key] = diff.stack().loc[lambda x: abs(x) > 1e-12]
        for ticker in base.columns.union(own.columns):
            a = m.single(replace(p, omit=ticker), 0).usd
            b = m.single(replace(fixed(rules["0"], LIVE), omit=ticker), 0).usd
            u = ret((1 + a) * ratio - 1)
            v = ret((1 + b) * ratio - 1)
            omission.append((key, ticker, u, v, u - v))
    save(
        pd.concat(items, names=["rule", "day", "ticker"]).rename("gap").reset_index(),
        "paper_stock",
        False,
    )
    save(pd.DataFrame(omission, columns="rule omit own base gap".split()), "paper_omit", False)


if __name__ == "__main__":
    print(verify_all())
    market = CarryBook()
    driver(market)
    paper(market)
