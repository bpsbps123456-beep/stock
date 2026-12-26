"""Randomization diagnostic, not a search over sample paths.

All five constant-rank controls and the main equal basket are matched to the
accounting engine daily, across all delays. Each draw is shared by all delays.
"""

from itertools import product
import numpy as np
import pandas as pd
from core38 import PREV, HERE, NOV, DEC, LIVE, END, NOVEND, EARLYEND, delays, plan, read, save, ret
from nested38 import accounts, DROPS, verified

SEEDS = (38, 20261102, 20261201, 20261224)
SIZE = 2500


def opening_state(m, mode, j, anchor):
    basis = {}
    entry = {}

    def trace(day, prev, nav, prior, held, bought, sold, last, price):
        if day == anchor:
            cash = prev - sum(q * prior[k] for k, q in held.items())
            assert cash >= -2e-10
            entry.update(cash=cash, prior=prev, q=held.copy(), basis=basis.copy())
        if day >= anchor:
            return
        costs = {}
        for k, q in bought.items():
            if k in sold:
                continue
            kept = min(q, held.get(k, 0.0))
            costs[k] = (kept * basis.get(k, 0) + (q - kept) * price(k, True)) / q
        basis.clear()
        basis.update(costs)

    m.execute(plan("base"), mode, j, trace=trace)
    assert entry["q"].keys() == entry["basis"].keys()
    return entry


def simulate(m, mode, j, first, roster, omissions, paper):
    state = dict(cash=1.0, prior=1.0, q={}, basis={}) if paper else opening_state(m, mode, j, first)
    n = len(omissions)
    names = list(state["q"])
    cash = np.full(n, state["cash"])

    def initial(key):
        return np.tile([state[key][s] for s in names], (n, 1)).astype(float)

    quantity, cost = initial("q"), initial("basis")
    values = [np.full(n, state["prior"])]
    tick = 0
    for day, row in roster.iterrows():
        px = m.px[day]

        def marks(stocks, side):
            return np.asarray(
                [
                    px[k].o if mode == "open" else m.markets[mode][day, k, j][side] * px[k].factor
                    for k in stocks
                ]
            )

        if row.changed:
            nxt = sorted(row.names.split(), key=lambda k: (m.rows[day][k].rank, k))
            nav = cash + np.sum(quantity * marks(names, 0), axis=1)
            q, c = np.zeros((n, 5)), np.zeros((n, 5))
            for i, k in enumerate(nxt):
                if k in names:
                    q[:, i] = quantity[:, names.index(k)]
                    c[:, i] = cost[:, names.index(k)]
            idx = omissions[:, tick : tick + 1]
            w = np.where(idx == 0, 0.2, np.where(idx == np.arange(1, 6), 0.0, 0.25))
            tick += 1
            old = np.minimum(q, nav[:, None] * w / marks(nxt, 0))
            new = np.maximum(0.0, nav[:, None] * w - old * marks(nxt, 0)) / marks(nxt, 1)
            quantity = old + new
            cost = np.divide(
                old * c + new * marks(nxt, 1),
                quantity,
                out=np.zeros_like(quantity),
                where=quantity > 0.0,
            )
            assert np.allclose(w.sum(1), 1)
            cash = np.zeros(n)
            names = nxt
        assert set(names).issubset(row.names.split())
        factors = np.array([px[k].factor for k in names])
        rates = np.clip([m.rows[day][k].volatility for k in names], 0.01, 0.12)
        cents = np.ceil((cost / factors) * (1 + rates) * 100.0 - 1e-8)
        high = np.array(
            [getattr(m.minute[day][k], "high25" if j == 15 else "high15") for k in names]
        )
        sold = (high * 100 + 1e-7 >= cents + 1) & (quantity > 0)
        cash += np.sum(sold * quantity * cents / 100 * factors, axis=1)
        quantity[sold] = 0.0
        cost[sold] = 0.0
        values.append(cash + np.sum(quantity * np.array([px[k].c for k in names]), axis=1))
    assert tick == omissions.shape[1]
    return np.stack(values)


def draw(m, mode, anchor, paper=False):
    origin = "cash" if paper else "keep"
    r = m.legs(plan("five", origin, anchor), mode)[0].loc[anchor:]
    assert r.changed.iloc[0]
    ne = int(r.changed.sum())
    if ne <= 6:
        ids = np.array(list(product(range(1, 6), repeat=ne)), dtype=int)
        label = "complete"
    else:
        ids = np.vstack([np.random.default_rng(seed).integers(1, 6, (SIZE, ne)) for seed in SEEDS])
        label = "random"
    ref = np.repeat(np.arange(6)[:, None], ne, axis=1)
    pick = np.concatenate([ref, ids])
    paths = sum(simulate(m, mode, j, anchor, r, pick, paper) for j in delays(mode))
    ratios = paths[1:] / paths[:-1]
    if paper:
        baseline = m.single(plan("base", "cash", anchor), 0)
        paperpath = read("account", PREV, 0).nav_krw.pct_change().loc[LIVE:]
        fx = (1 + paperpath) / (1 + baseline.usd)
        data = read("adoption_daily", HERE, 0)
    else:
        fx = pd.Series([1 + m.fx[t] for t in r.index], index=r.index)
    daily = ratios * fx.to_numpy()[:, None] - 1
    for i, k in enumerate(("five", *DROPS)):
        expected = (
            data["usual_" + k] if paper else m.series(plan(k, origin, anchor), mode).loc[anchor:]
        )
        np.testing.assert_allclose(daily[:, i], expected, atol=1e-10, rtol=0)
    totals = []
    for end in [NOVEND, END] if anchor == NOV else [EARLYEND, END] if anchor == DEC else [END]:
        length = list(r.index).index(end) + 1
        nav = (daily[:length] + 1).prod(0) - 1
        x = nav[6:]
        changes = int(r.iloc[:length].changed.sum())

        def benchmark(k):
            return (
                ret(data["usual_" + k].iloc[:length])
                if paper
                else ret(m.series(plan(k, origin, anchor), mode).loc[anchor:end])
            )

        for k, v in zip(
            ("five", *DROPS, "four", "base"), [*nav[:6], benchmark("four"), benchmark("base")]
        ):
            ties = np.abs(x - v) < 1e-10
            ahead = x < v - 1e-10
            totals.append(
                dict(
                    mode="paper" if paper else mode,
                    first=anchor,
                    end=end,
                    length=length,
                    events=changes,
                    method=label,
                    draws=len(x),
                    rule=k,
                    gain=v,
                    mean=x.mean(),
                    p05=np.quantile(x, 0.05),
                    median=np.median(x),
                    p95=np.quantile(x, 0.95),
                    strictly_below=int(ahead.sum()),
                    ties=int(ties.sum()),
                    gap=v - x.mean(),
                    percentile=ahead.mean() + 0.5 * ties.mean(),
                )
            )
    return totals


def main():
    print(verified())
    m, desk = accounts()
    out = []
    for mode in ("mid", "book"):
        for start in (NOV, DEC, LIVE):
            out.extend(draw(m, mode, start))
    out.extend(draw(desk, "open", LIVE, True))
    stats = save(out, "random_seat")
    print(
        stats[(stats.rule == "drop5_25") & (stats.end == END)][
            ["mode", "first", "draws", "mean", "gain", "percentile"]
        ]
    )


if __name__ == "__main__":
    main()
