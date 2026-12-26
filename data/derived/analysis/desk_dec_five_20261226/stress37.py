"""Reprice the December exit paths with the supplementary frozen SIP records."""

from functools import lru_cache

import numpy as np
import pandas as pd
from common37 import (
    PREV,
    HERE,
    STRESS,
    FIRST,
    LIVE,
    WEIGHTS,
    TIMES,
    Book,
    carry_rules,
    fixed,
    save,
    ret,
    dd,
    average,
    freeze_checked,
    focus,
    extended_focus,
    carry_focus,
)
from collect37 import fill_rows


def get_proof(rolling=False):
    tab = fill_rows()
    sources = ["fills", "extra_fills", "keep_fills"]
    if rolling:
        sources.append("rolling_fills")
    for name in sources:
        extra = fill_rows(HERE, name)
        if set(tab) & set(extra):
            raise ValueError(name)
        tab.update(extra)
    for (day, k, j, cents), (b, lag, first, b0, last, b1, n, count) in tab.items():
        assert b > 0 and 0 <= lag < 540 and 1 <= n <= count
        assert (first == last) == (n == 1)
        assert pd.Timestamp(first) <= pd.Timestamp(last)
        assert b1 >= cents / 100 or n == count
        assert (b0 >= cents / 100 and n == 1) or b0 < cents / 100
    return tab


def calc(m, p, j, method, proof, used, since=FIRST):
    def evidence(day, k, clock, price):
        if day < since:
            return True
        key = day, k, clock, round(price * 100)
        row = proof[key]
        assert abs(key[3] - price * 100) < 1e-6
        used.add(key)
        return method == "usual" or row[3 if method == "first" else 5] >= price

    def sell(day, k, clock, price):
        if day < since:
            return price
        return max(price, proof[day, k, clock, round(price * 100)][0])

    return m.single(p, j, proof=evidence, fill_price=sell if method == "better" else None)


def compare(m, proof):
    seen = set()
    rows = []

    @lru_cache(None)
    def run(p, j, method):
        return calc(m, p, j, method, proof, seen)

    def one(name, method, p):
        legs = {j: run(p, j, method).krw.loc[:] for j in WEIGHTS}
        together = average([legs[j] for j in TIMES])
        dec = together.loc[FIRST:]
        late = together.loc[LIVE:]
        returns = [ret(y.loc[FIRST:]) for y in legs.values()]
        return (
            name,
            method,
            dec.index[0],
            len(dec),
            ret(dec),
            dd(dec),
            ret(late),
            *returns,
            min(returns[1:]),
        )

    for name, p in focus().items():
        for method in STRESS:
            rows.append(one(name, method, p))
    names = [*seen]

    def describe(keys):
        return [
            len(keys),
            sum(proof[k][3] < k[3] / 100 for k in keys),
            sum(proof[k][5] < k[3] / 100 for k in keys),
            sum(proof[k][0] > k[3] / 100 for k in keys),
        ]

    print("core set, first misses, unresolved, higher open bids", *describe(names), flush=True)
    for name, p in extended_focus().items():
        for method in STRESS:
            rows.append(one("x" + name, method, p))
    for name, p in carry_focus().items():
        for method in STRESS:
            rows.append(one("x" + name, method, p))
    hdr = "plan method first_day n composite dd late open m1 m5 m15 worst"
    frame = pd.DataFrame(rows, columns=hdr.split())

    def match(row):
        return "fresh0" if row.first_day == LIVE else "live"

    def compare_to(base):
        series = frame.set_index(["plan", "method"])
        cols = ["composite", "open", "m1", "m5", "m15"]
        arr = []
        for a in frame.itertuples():
            x = series.loc[(a.plan, a.method), cols].to_numpy(float)
            y = series.loc[
                (match(a) if base == "live" or a.first_day == LIVE else base, a.method), cols
            ].to_numpy(float)
            d = x - y
            arr.append((d[0], d[1], d[2:].min(), d[2:].max(), int((d[2:] > 1e-10).sum())))
        return pd.DataFrame(
            arr, columns=[base + "_" + c for c in ["gap", "open", "worst", "best", "wins"]]
        )

    output = pd.concat([frame, compare_to("live"), compare_to("reset")], axis=1)
    save(output, "stress", False)
    print("all indications", *describe(seen))
    return set(names), seen


def desk_prices(m):
    for v in pd.read_csv(PREV / "desk_marks.csv").itertuples():
        if v.ticker in m.px[v.day]:
            a = m.px[v.day][v.ticker]
            assert a.factor == 1
            m.px[v.day][v.ticker] = a._replace(o=v.open, c=v.close)


def adoption(m, proof):
    desk_prices(m)
    performance = pd.read_csv(PREV / "account.csv", index_col=0)["nav_krw"].pct_change().loc[LIVE:]
    marks = pd.read_csv(PREV / "desk_marks.csv")
    covered = set(zip(marks.day, marks.ticker))
    observed = set()
    rows = []
    paths = {}
    base = calc(m, fixed(carry_rules()["0"], LIVE), 0, "usual", proof, observed)
    for method in STRESS:
        for k, r in carry_rules().items():
            leg = calc(m, fixed(r, LIVE), 0, method, proof, observed)
            assert all(
                (day, s) in covered for day, names in leg.names.items() for s in names.split()
            )
            path = (1 + performance) * (1 + leg.usd) / (1 + base.usd) - 1
            if k == "0" and method == "usual":
                np.testing.assert_allclose(path, performance, atol=1e-12)
            paths[method + "_" + k] = path
            rows.append(
                (
                    method,
                    k,
                    ret(path),
                    dd(path),
                    ret(leg.usd),
                    leg.exits.sum(),
                    leg.turn.sum(),
                    leg.exposure.mean(),
                )
            )
    out = pd.DataFrame(rows, columns="method rule overlay drawdown leg_usd exits turn held".split())
    for method in STRESS:
        section = out.method == method
        out.loc[section, "gap"] = (
            out.loc[section, "overlay"] - out.loc[section & (out.rule == "0"), "overlay"].item()
        )
    save(out, "paper", False)
    save(pd.DataFrame(paths), "paper_daily")
    return observed


def main():
    print(freeze_checked())
    m = Book()
    proof = get_proof()
    primary, seen = compare(m, proof)
    paper = adoption(m, proof)
    all_keys = seen | paper
    rows = [
        (*k, *proof[k], int(k in primary), int(k in seen), int(k in paper))
        for k in sorted(all_keys)
    ]
    save(
        pd.DataFrame(
            rows,
            columns="day ticker minute cents bid lag first first_bid last last_bid checked qualifying core within_grid_or_core paper".split(),
        ),
        "fill_audit",
        False,
    )


if __name__ == "__main__":
    main()
