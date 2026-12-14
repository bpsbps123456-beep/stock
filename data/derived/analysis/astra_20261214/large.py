"""Daily overlays on the frozen July membership and SOXX/TIME execution calendar."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "defense_h2_20261212"
OLD = HERE.parent / "desk_large_selection_20261214"
sys.path.insert(0, str(BASE))
from engine import Panel, run, stats
from scores import Liquid
from signals import features, signals, protection

CAND = ["70", "65", "75", "70high"]
TEST = [*CAND, "ema", "volume", "original", "nextday"]
REFERENCE = ["rv.A.05.main", "pair.D.05.main", "sector.A.05.main"]
PERIODS = {"H2": (7, 13), "Q3": (7, 10), "Q4": (10, 13), "Nov+": (11, 13), "Dec": (12, 13)}


def panel(p):
    liq = Liquid(p)
    names = np.flatnonzero(p.large)
    h, lows, w = [pd.read_csv(HERE / (k + ".csv"), index_col=0) for k in ("h", "l", "warm")]
    assert h.index.equals(p.days) and h.columns.equals(p.tickers[names])
    assert (
        lows.index.equals(h.index)
        and lows.columns.equals(h.columns)
        and w.columns.equals(h.columns)
    )
    assert w.index.max() < p.days[0]
    H, L = np.full_like(p.cl, np.nan), np.full_like(p.cl, np.nan)
    orders = {k: [[] for _ in p.days] for k in TEST}
    exits = {k: np.zeros_like(p.cl, bool) for k in TEST}
    for j in names:
        t = p.tickers[j]
        adj = p.cl[:, j] / p.raw[:, j]
        H[:, j], L[:, j] = h[t] * adj, lows[t] * adj
        b = pd.DataFrame(
            dict(o=p.op[:, j], c=p.cl[:, j], v=p.vol[:, j], h=H[:, j], l=L[:, j], bias=0)
        )
        assert not (
            (b.h + 1e-6 < b[["o", "c"]].max(axis=1)) | (b.l - 1e-6 > b[["o", "c"]].min(axis=1))
        ).any(), t
        z = features(b, warm=w[t] * adj[0])
        valid = liq.valid[:, j] & np.isfinite(z["rank"].values)
        for rule in TEST:
            buy, sell = signals(z, rule if rule in CAND + ["ema"] else "70")
            if rule == "volume":
                buy = np.ones(p.t, bool)
            exits[rule][1:, j] = sell.values[:-1]
            score = z.long.values
            for k in np.flatnonzero(valid & np.asarray(buy)):
                if k + 1 < p.t:
                    weight = 0 if rule in ("volume", "ema") else score[k]
                    orders[rule][k + 1].append(
                        (-weight, -round(liq.rv[k, j], 9), j, 1.5 * z.atr.iloc[k])
                    )
    return H, L, orders, exits


def simulate(p, pan, base, sw, choice, events):
    H, L, orders, exits = pan
    # Multiply the existing TIME/cash path by the defense sleeve overnight or intraday.
    # On a switch day one side has only the close-to-open leg, the other only open-to-close.
    cash, prev, held = 1.0, 1.0, {}
    rows = []
    for i in range(p.july, p.t):
        key = choice[p.month[i]]
        use = not sw or p.off[i]
        turnover = 0.0
        buys = 0

        def close(j, px, reason):
            nonlocal cash, turnover
            qty, paid, _, _, entry, rule = held.pop(j)
            cash += qty * px
            turnover += qty * px
            events.append(
                (p.tickers[j], p.days[entry], p.days[i], rule, paid, px, px / paid - 1, reason)
            )

        for j in list(held):
            if j in p.terminal.get(i, {}):
                close(j, p.terminal[i][j], "settled")
            elif not use or exits[held[j][-1]][i, j]:
                close(j, p.op[i, j], "switch" if not use else "signal")
            # A gap through a barrier is discovered only at the auction.
            # Its proceeds are unavailable for sizing additional entries at that open.
        nav = cash + sum(pos[0] * p.op[i, j] for j, pos in held.items())
        assert nav > 0 and np.isfinite(nav)
        if use:
            for _, _, j, r in sorted(orders[key][i]):
                if len(held) >= 5 or cash < 1e-10:
                    break
                if j in held:
                    continue
                paid = p.op[i, j]
                if not np.isfinite(paid):
                    continue
                anchor = p.cl[i - 1, j] if key == "original" else paid
                if key == "original" and not anchor - r < paid < anchor + 3 * r:
                    continue
                amount = min(cash, nav / 5)
                held[j] = (amount / paid, paid, anchor - r, anchor + 3 * r, i, key)
                cash -= amount
                turnover += amount
                buys += 1
            for j, pos in list(held.items()):
                if pos[-1] == "nextday" and pos[4] == i:
                    continue
                hit = protection(p.op[i, j], H[i, j], L[i, j], pos[2], pos[3])
                if hit:
                    close(j, *hit)
        cur = cash + sum(pos[0] * p.cl[i, j] for j, pos in held.items())
        assert cur > 0 and cash >= -1e-9 and len(held) <= 5
        usd = cur / prev * (1 + base.usd[i] if sw else 1) - 1
        turn = turnover / nav + (base.turn[i] if sw else 0)
        rows.append(
            dict(
                day=p.days[i],
                month=p.month[i],
                usd=usd,
                ret=(1 + usd) * (1 + p.fx_ret[i]) - 1,
                turn=turn,
                buys=buys,
                active=use,
                weight=1 - cash / cur,
                choice=key,
            )
        )
        prev = cur
    for j, pos in list(held.items()):
        close(j, p.cl[-1, j], "mark")
    return pd.DataFrame(rows).set_index("day")


def study():
    p = Panel()
    pan = panel(p)
    base = run(p, p.control("cash", True))
    out, logs, curves = [], [], []
    for sw in (True, False):
        mode = "switch" if sw else "always"
        path = OLD / "defense" if sw else OLD
        refs = REFERENCE + (["desk", "def_cash"] if sw else [])
        old = pd.read_csv(path / "daily.csv", index_col=0, usecols=["day", *refs])
        assert old.index.equals(p.days[p.july :])
        summary = pd.read_csv(path / ("open.csv" if sw else "grid_open.csv"))
        if sw:
            np.testing.assert_allclose(base.krw[p.july :], old.def_cash, atol=1e-10)
        for ref in refs:
            for period, (a, b) in PERIODS.items():
                sample = old[ref][(p.month[p.july :] >= a) & (p.month[p.july :] < b)]
                ret, dd = stats(sample.to_numpy())
                q = summary[(summary.name == ref) & (summary.period == period)].iloc[0]
                np.testing.assert_allclose([ret, dd], [q.ret, q.dd], atol=1e-9)
                out.append(
                    dict(
                        mode=mode,
                        rule=ref,
                        period=period,
                        ret=ret,
                        dd=dd,
                        usd=q.usd,
                        fee10=q.fee10,
                        fee25=q.fee25,
                    )
                )
        old.columns.name = "rule"
        samples = {}
        for rule in TEST + ["fixed", "rolling"]:
            choice = {m: rule for m in range(7, 13)}
            if rule in ("fixed", "rolling"):
                for m in range(7, 13):
                    if m < 10:
                        choice[m] = "70"
                        continue
                    a, b = (7, 10) if rule == "fixed" else (m - 2, m)

                    def prior(k):
                        d = samples[k]
                        return stats(d.ret[(d.month >= a) & (d.month < b)].to_numpy())[0]

                    choice[m] = max(CAND, key=prior)
            trades = []
            x = simulate(p, pan, base, sw, choice, trades)
            samples[rule] = x
            old[rule] = x.ret
            logs.extend([(mode, rule, *e) for e in trades])
            for period, (a, b) in PERIODS.items():
                if rule in ("fixed", "rolling") and a < 10:
                    continue
                z = x[(x.month >= a) & (x.month < b)]
                ret, dd = stats(z.ret.to_numpy())

                def fee(f):
                    return stats(((1 + z.ret) * (1 - z.turn * f) - 1).to_numpy())[0]

                out.append(
                    dict(
                        mode=mode,
                        rule=rule,
                        period=period,
                        ret=ret,
                        dd=dd,
                        usd=stats(z.usd.to_numpy())[0],
                        fee10=fee(0.001),
                        fee25=fee(0.0025),
                        buys=z.buys.sum(),
                        weight=z.weight[z.active].mean(),
                        choices="/".join(choice[m] for m in range(a, b)),
                    )
                )
        curves.append(old.assign(mode=mode).reset_index())
    return {
        "large_summary": pd.DataFrame(out),
        "large_daily": pd.concat(curves),
        "large_trades": pd.DataFrame(
            logs, columns="mode model ticker entry end rule paid sold ret reason".split()
        ),
    }
