"""Keep the actual 1/3, 50/25/25 and 100% allocations, using only free cash pre-open.

Post-hoc: two existing exit methods at the open and the three previously highlighted
entry times. The overnight position can only fund purchases at the regular open.
"""

import numpy as np
import pandas as pd

from prices import D, SRC, aligned, kst, output, quotes, read_inputs, manifest
from rank_books import RANKS, CHECK
from signals import predict, exits
from performance import periods, total, dd


WEIGHTS = {"K3": np.ones(3) / 3, "Half": np.array([0.5, 0.25, 0.25]), "K1": np.array([1.0, 0.0, 0.0])}


def pre_prices(a, main, extra, c):
    top = a["rank"] == 1
    first = aligned(main.xs(c, level="clock"), a[top])
    rest = aligned(extra.xs(c, level="clock"), a[~top])
    q = pd.concat([first, rest]).sort_index()
    assert a.index.equals(q.index) and q.feed.notna().all()
    assert all(kst(day, c) >= pd.Timestamp(lock) for day, lock in zip(a.e, a.locked) if pd.notna(lock))
    use = q.gap2.le(0.01)
    return [(q[z].where(use, a.open).to_numpy().reshape(-1, 3)) for z in ("mid2", "ask2")] + [
        use.to_numpy().reshape(-1, 3)
    ]


def run(w, op, prices, ok, fast, late):
    # Allocate free cash NOW, reserve every skipped slice, then distribute only realized sale proceeds.
    cash, holding = 1.0, 0.0
    rows = []
    for j in range(len(op)):
        spent = cash * w * ok[j]
        units = spent / prices[j]
        reserved = cash * w - spent
        start = cash + holding
        at_open = reserved + holding * w
        units += at_open / op[j]
        assert cash - spent.sum() >= -1e-10 and (at_open >= -1e-10).all()
        np.testing.assert_allclose((spent + at_open) / start, w, rtol=0, atol=1e-12)
        early, close = units * fast[j], units * late[j]
        pnl = (early + close) / start - w
        rows.append([cash / start, *(spent / start), *pnl])
        cash, holding = early.sum(), close.sum()
    vals = np.array(rows)
    r = vals[:, -3:].sum(axis=1)
    np.testing.assert_allclose(1 + total(r), cash + holding, rtol=1e-10)
    return vals, r


def main():
    manifest.verify(RANKS)
    a, op, cl = read_inputs()
    a = a.reset_index(drop=True)
    top = a[a["rank"] == 1].reset_index(drop=True)
    signals = predict(a, op, cl)
    sales = exits(a, aligned(op, a), signals)
    ref = pd.read_csv(SRC / "comparison.csv", index_col=0)
    targets = pd.read_csv(D / "exit_grid.csv", dtype={"clock": str}).set_index(["clock", "rule", "window"])
    main_quotes = quotes()
    more_quotes = quotes(D / "rank_quotes.csv", CHECK)
    opened = a.open.to_numpy().reshape(-1, 3)
    names = a.ticker.to_numpy().reshape(-1, 3)
    buy = {"OPEN": (opened, opened, np.zeros_like(opened, dtype=bool))}
    for c in CHECK:
        buy[c] = pre_prices(a, main_quotes, more_quotes, c)
    rows, daily, contributions = [], [], []
    for method in ("T1", "F23"):
        sale = sales[method]
        fast = (sale.fraction * sale.price).reshape(-1, 3)
        late = ((1 - sale.fraction) * a["next"].to_numpy()).reshape(-1, 3)
        for mix, weight in WEIGHTS.items():
            control = None
            for clock, (mid, ask, valid) in buy.items():
                for mode, px in (("mid", mid), ("ask", ask)):
                    if clock == "OPEN" and mode == "ask":
                        continue
                    mat, r = run(weight, opened, px, valid, fast, late)
                    if clock == "OPEN":
                        control = r
                        np.testing.assert_allclose(r, ((fast + late) / opened - 1) @ weight, atol=1e-12)
                        if method == "T1":
                            np.testing.assert_allclose(r, ref.loc[top.e, mix + "_T1"], atol=1e-9, rtol=0)
                    tags = dict(rule=method, allocation=mix, clock=clock, mode=mode)
                    day = pd.DataFrame(
                        mat, columns=["free", "buy1", "buy2", "buy3", "pnl1", "pnl2", "pnl3"]
                    ).assign(e=top.e, ret=r, baseline=control, **tags)
                    for i in range(3):
                        day["ticker" + str(i + 1)] = names[:, i]
                    daily.append(day)
                    for window, mask in periods(top.e).items():
                        if window.endswith("_switch"):
                            continue
                        path = r[mask]
                        value = total(path)
                        if mix == "K1":
                            expected = targets.at[(clock, method, window), mode]
                            np.testing.assert_allclose(value, expected, rtol=0, atol=2e-9)
                        invested = mat[mask, 1:4].sum(axis=1)
                        rows.append(
                            dict(
                                **tags,
                                window=window,
                                days=int(mask.sum()),
                                advanced=int((invested > 1e-10).sum()),
                                avg_fraction=invested.mean(),
                                ret=value,
                                mdd=dd(path),
                                baseline=total(control[mask]),
                                extra_pp=100 * (value - total(control[mask])),
                            )
                        )
                        if window in ("Nov+", "Dec", "last5"):
                            start = np.cumprod(np.r_[1, 1 + path[:-1]])
                            pnl = (start[:, None] * mat[mask, -3:]).ravel()
                            idx = names[mask].ravel()
                            by_symbol = pd.Series(pnl, index=idx).groupby(level=0).sum()
                            np.testing.assert_allclose(by_symbol.sum(), value, atol=1e-12)
                            used = np.broadcast_to(weight > 0, names[mask].shape).ravel()
                            for name in np.unique(idx[used]):
                                contributions.append(
                                    dict(
                                        **tags,
                                        window=window,
                                        ticker=name,
                                        days=int(((idx == name) & used).sum()),
                                        pp=by_symbol[name] * 100,
                                    )
                                )
    output(pd.DataFrame(rows), "weights")
    output(pd.concat(daily, ignore_index=True), "weights_days")
    output(pd.DataFrame(contributions), "weights_stocks")
    print("Matched 3 original T1 paths, and single-rank results for all windows and entry books.")


if __name__ == "__main__":
    main()
