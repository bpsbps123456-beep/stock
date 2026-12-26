"""Reconcile daily, symbol and phase effects to complete currency returns."""

from collections import defaultdict
import numpy as np
import pandas as pd
from core38 import (
    H2,
    NOV,
    DEC,
    LIVE,
    END,
    NOVEND,
    MAIN,
    PAIRS,
    PRIOR,
    PREV,
    plan,
    delays,
    read,
    save,
    ret,
    average,
)
from nested38 import accounts

NEST = "drop5_25"
FIRST_SLOT = "drop1_25"
KEYS = (*MAIN, NEST, FIRST_SLOT, "drop5_20", "four_cash")
COMPARE = (
    *PAIRS,
    (NEST, "five"),
    ("four", NEST),
    ("drop5_20", "five"),
    (NEST, "drop5_20"),
    (NEST, "base"),
    (FIRST_SLOT, "five"),
    (FIRST_SLOT, "four"),
    (FIRST_SLOT, "base"),
    (FIRST_SLOT, NEST),
)
PHASES = ("night", "hold", "exit", "spread")
SCOPE = {
    "nov": ("keep", NOV, NOV, NOVEND),
    "novplus": ("keep", NOV, NOV, END),
    "dec": ("keep", DEC, DEC, END),
    "late": ("keep", LIVE, LIVE, END),
    "dec_reset": ("reset", DEC, DEC, END),
    "dec_fixed": ("fixed", H2, DEC, END),
    "nov_fixed": ("fixed", H2, NOV, NOVEND),
}


def replay(m, p, mode, start, end):
    flows = defaultdict(lambda: np.zeros(9))
    legs = []
    included = defaultdict(set)
    soldnames = defaultdict(list)
    before = []
    dates = [t for t in m.days if start <= t <= end]

    def trace(t, prev, nav, previous, opening, position, filled, last, price):
        if t < start or t > end:
            return
        if t == start:
            before.append(prev)
        total = 0.0
        for k in sorted(set(opening) | set(position)):
            q = opening.get(k, 0.0)
            n = position.get(k, 0.0)
            z, px = filled.get(k, (0.0, 0.0))
            bid = price(k)
            close = m.px[t][k].c
            night = q * (bid - previous.get(k, 0))
            hold = n * (close - bid)
            exit_gain = z * (px - close)
            spread = -max(n - q, 0) * (price(k, True) - bid)
            total += night + hold + exit_gain + spread
            flows[t, k] += np.array(
                [
                    night,
                    hold,
                    exit_gain,
                    spread,
                    q * previous.get(k, 0),
                    n * bid,
                    (n - z) * close,
                    float(z > 0),
                    z * px,
                ]
            )
            if n > 1e-14:
                included[t].add(k)
            if z > 1e-14:
                soldnames[t].append(k)
        assert abs(total - (nav - prev)) < 2e-10

    for j in delays(mode):
        leg = m.execute(p, mode, j, trace=trace)
        legs.append(leg)
    assert len(before) == len(legs)
    raw = average([z.usd for z in legs]).loc[start:end]
    assert all(x.names.equals(legs[0].names) for x in legs)
    assert all(len(legs[0].loc[t, "names"].split()) >= 4 for t in dates)
    return raw, flows, sum(before), legs[0], included, soldnames


def scenario(m, mode, origin, anchor, a, b, paper=False):
    raw = {}
    if paper:
        perf = read("account", PREV, 0).nav_krw.pct_change().loc[LIVE:]
    for key in KEYS:
        raw[key] = replay(m, plan(key, origin, anchor), mode, a, b)
    index = raw["base"][0].index
    factor = (
        ((1 + perf) / (1 + raw["base"][0]))
        if paper
        else pd.Series([1 + m.fx[t] for t in index], index=index)
    )
    mult = factor.prod()
    details = []
    days = []
    totals = {}
    for key, (path, flows, capital, leg, actual, sold) in raw.items():
        daily = (1 + path) * factor - 1
        if paper and key in MAIN:
            name = {"base": "0", "five": "equal", "four": "A"}[key]
            np.testing.assert_allclose(
                daily, read("paper_daily", PRIOR, 0)["usual_" + name], rtol=0, atol=1e-11
            )
        if not paper:
            np.testing.assert_allclose(
                daily, m.series(plan(key, origin, anchor), mode).loc[a:b], rtol=0, atol=1e-11
            )
        totals[key] = ret(daily)
        sums = defaultdict(float)
        for (day, k), z in sorted(flows.items()):
            f = z[:4] * mult / capital
            sums[day] += f.sum()
            details.append(
                dict(
                    rule=key,
                    day=day,
                    ticker=k,
                    amount=f.sum(),
                    **dict(zip(PHASES, f)),
                    opening=z[4] / capital,
                    bought=z[5] / capital,
                    remaining=z[6] / capital,
                    exits=int(z[7]),
                    sold=z[8] / capital,
                )
            )
        assert abs(sum(sums.values()) + mult - 1 - totals[key]) < 1e-10
        for t in index:
            roster = leg.at[t, "names"].split()
            rank_sort = sorted(roster, key=lambda k: (m.rows[t][k].rank, k))
            days.append(
                dict(
                    rule=key,
                    day=t,
                    return_krw=daily[t],
                    amount=sums[t],
                    changed=bool(leg.at[t, "changed"]),
                    reference=" ".join(rank_sort),
                    held_after_trade=" ".join(sorted(actual[t])),
                    exits=" ".join(sorted(sold[t])),
                    fx_or_common=mult - 1,
                )
            )
    return pd.DataFrame(details), pd.DataFrame(days), totals


def comparisons(f, days, totals):
    table = f.set_index(["rule", "day", "ticker"]).sort_index()
    stocks = []
    daily = []
    roles = []
    for left, right in COMPARE:
        x, y = table.loc[left], table.loc[right]
        tag = left + "-" + right
        delta = x.subtract(y, fill_value=0)
        for detail, axis in ((stocks, "ticker"), (daily, "day")):
            z = delta.groupby(level=axis)[["amount", *PHASES]].sum()
            z["left"] = x.amount.groupby(level=axis).sum()
            z["right"] = y.amount.groupby(level=axis).sum()
            z = z.fillna(0)
            np.testing.assert_allclose(z.left - z.right, z.amount, rtol=0, atol=1e-10)
            assert abs(z.amount.sum() - (totals[left] - totals[right])) < 1e-10
            detail.append(z.reset_index().assign(pair=tag))
        # Position sizes are expressed as fractions of starting wealth. Group
        # each half-day by whether each account held that security in any leg.
        for phase, measures in [("opening", ["night"]), ("bought", ["hold", "spread", "exit"])]:
            a = x[phase].reindex(delta.index, fill_value=0) > 1e-12
            b = y[phase].reindex(delta.index, fill_value=0) > 1e-12
            groups = np.where(
                a & b, "both", np.where(a, "left_only", np.where(b, "right_only", "none"))
            )
            z = delta[measures].sum(axis=1)
            for name in ("both", "left_only", "right_only", "none"):
                mask = groups == name
                roles.append(
                    dict(
                        pair=tag, when=phase, role=name, n=int(mask.sum()), amount=z.loc[mask].sum()
                    )
                )
    stock = pd.concat(stocks)
    daily = pd.concat(daily)
    roles = pd.DataFrame(roles)
    np.testing.assert_allclose(
        roles.groupby("pair").amount.sum(), daily.groupby("pair").amount.sum(), rtol=0, atol=1e-10
    )
    names = days.set_index(["rule", "day"])["reference"]
    overlap = []
    for day in names.loc["four"].index:
        four = set(names.loc["four", day].split())
        five = set(names.loc["five", day].split())
        overlap.append(
            dict(
                day=day,
                common=len(four & five),
                five_only=" ".join(sorted(five - four)),
                four_only=" ".join(sorted(four - five)),
            )
        )
    return stock, daily, roles, pd.DataFrame(overlap)


def main():
    m, desk = accounts()
    output = defaultdict(list)
    for mode in ("book", "mid", "paper"):
        job = {"paper": ("cash", LIVE, LIVE, END)} if mode == "paper" else SCOPE
        for scope, (origin, anchor, a, b) in job.items():
            if mode == "paper":
                f, x, totals = scenario(desk, "open", origin, anchor, a, b, True)
            else:
                f, x, totals = scenario(m, mode, origin, anchor, a, b)
            stocks, days, role, names = comparisons(f, x, totals)
            for name, z in zip(
                ("holdings", "calendar", "stocks", "dates", "roles", "overlap"),
                (f, x, stocks, days, role, names),
            ):
                output[name].append(z.assign(mode=mode, scope=scope))
            if mode == "book" and scope == "dec":
                for pair in ("four-five", "four-drop5_25", "five-base"):
                    a1 = stocks[stocks.pair == pair].sort_values("amount")
                    print(
                        pair,
                        pd.concat([a1.head(2), a1.tail(2)])[["ticker", "amount"]]
                        .round(5)
                        .to_dict("records"),
                    )
    for file, frames in output.items():
        saved = save(pd.concat(frames, ignore_index=True), file)
        print(file, len(saved))


if __name__ == "__main__":
    main()
