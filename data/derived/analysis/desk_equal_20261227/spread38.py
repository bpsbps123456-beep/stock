"""Hold the inherited book fixed when varying the cost of crossing a displayed spread."""

import math

import numpy as np

from core38 import (
    Desk,
    HERE,
    PRIOR,
    PREV,
    MAIN,
    NOV,
    NOVEND,
    DEC,
    LIVE,
    END,
    TIMES,
    read,
    save,
    ret,
    dd,
    plan,
    average,
)
from nested38 import verified

KEYS = (*MAIN, "drop5_25", "drop1_25")
RATES = (0, 25, 50, 75, 100)
CASES = (("keep", NOV), ("keep", DEC), ("reset", DEC), ("keep", LIVE), ("cash", LIVE))


def lags(m):
    rows = {}
    for directory, file in [(PREV, n) for n in ("quotes", "transition", "late_quotes")] + [
        (PRIOR, "supplement"),
        (HERE, "switch_quotes"),
    ]:
        for r in read(file, directory).itertuples():
            key = (r.day, r.ticker, r.minute)
            assert key not in rows and 0 <= r.lag < 540
            assert max(abs(x - y) for x, y in zip(m.markets["book"][key], (r.bid, r.ask))) < 1e-9
            rows[key] = r.lag
    assert len(rows) == len(m.markets["book"])
    return rows


def map_prices(m, anchor, prior, fraction):
    # Interpolate each side only within the observed spread. These are hypothetical prices.
    result = {}
    for (t, k, j), (b, a) in m.markets["book"].items():
        idx = t, k, j
        if t < anchor:
            result[idx] = m.markets[prior][idx]
        else:
            if fraction == 100:
                result[idx] = (b, a)
            else:
                amount = (a - b) * fraction / 200
                result[idx] = ((b + a) / 2 - amount, (b + a) / 2 + amount)
    return result


def cash_drag(m, lag, k, origin, start):
    # Mark the same quantities as in the book path. This is not a new simulated trading strategy.
    held = []
    row = []
    p = plan(k, origin, start)
    for minute in TIMES:

        def trace(t, prev, nav, previous, opening, position, filled, last, price):
            if t < start:
                return
            if t == start:
                held.append(prev)
            for s in sorted(set(opening) | set(position)):
                amount = position.get(s, 0) - opening.get(s, 0)
                if abs(amount) < 1e-12:
                    continue
                q = abs(amount)
                k0 = t, s, minute
                b, a = m.markets["book"][k0]
                factor = m.px[t][s].factor
                bid, ask = price(s), price(s, True)
                assert abs(bid - b * factor) + abs(ask - a * factor) < 1e-8
                row.append(
                    dict(
                        origin=origin,
                        anchor=start,
                        rule=k,
                        minute=minute,
                        day=t,
                        ticker=s,
                        side="buy" if amount > 0 else "sell",
                        lag=lag[k0],
                        bid=b,
                        ask=a,
                        spread_bp=20000 * (a - b) / (b + a),
                        gross=q * (ask + bid) * 0.5,
                        half=q * (ask - bid) * 0.5,
                    )
                )

        m.execute(p, "book", minute, trace=trace)
    assert len(held) == 3
    for r in row:
        for f in ("gross", "half"):
            r[f] /= sum(held)
    return row


def collect(m):
    rows = []
    capture = []
    lags_by_key = lags(m)
    profile = read("profiles").set_index(["mode", "origin", "anchor", "period", "rule"])
    for origin, t in CASES:
        eligible = KEYS if origin != "cash" else MAIN
        ends = [NOVEND, END] if t == NOV else [END]
        costs = {k: cash_drag(m, lags_by_key, k, origin, t) for k in eligible}
        for r in costs.values():
            capture.extend(r)
        for prev in ("mid", "book") if origin != "cash" else ("cash",):
            for pct in RATES:
                key = f"{prev}_{t}_{pct}"
                m.markets[key] = map_prices(m, t, "mid" if prev == "cash" else prev, pct)
                for k in eligible:
                    p = plan(k, origin, t)
                    legs = [m.execute(p, key, j) for j in TIMES]
                    pool = average([x.krw for x in legs])
                    for end in ends:
                        group = (
                            "Nov"
                            if end == NOVEND
                            else {NOV: "NovPlus", DEC: "Dec", LIVE: "late"}[t]
                        )
                        x = pool.loc[t:end]
                        target = "mid" if pct == 0 else "book" if pct == 100 else ""
                        if target and prev in (target, "cash"):
                            old = profile.loc[(target, origin, t, group, k)]
                            np.testing.assert_allclose(
                                [ret(x), dd(x)], [old.gain, old.dd], rtol=0, atol=1e-11
                            )
                        fx = math.prod(1 + m.fx[d] for d in x.index)
                        trades = [r for r in costs[k] if r["day"] <= end]
                        z = dict(
                            origin=origin,
                            start=t,
                            end=end,
                            period=group,
                            history=prev,
                            cross=pct,
                            rule=k,
                            gain=ret(x),
                            dd=dd(x),
                            exits=sum(z.loc[t:end, "exits"].sum() for z in legs) / 3,
                        )
                        if target == "book" and prev in ("book", "cash"):
                            for side in ("buy", "sell"):
                                z[side] = sum(r["half"] for r in trades if r["side"] == side) * fx
                            z["half"] = z["buy"] + z["sell"]
                            z["full_bp"] = (
                                20000
                                * sum(r["half"] for r in trades)
                                / sum(r["gross"] for r in trades)
                            )
                            z["lag_max"] = max(r["lag"] for r in trades)
                        rows.append(z)
                del m.markets[key]
    q = save(rows, "spread")
    assert len(q) == 265
    d = q[(q.period == "Dec") & (q.origin == "keep") & (q.history == "book")]
    print(d.pivot(index="cross", columns="rule", values="gain").round(5).to_string())
    print(
        d[d.cross == 100][["rule", "buy", "sell", "half", "full_bp", "lag_max"]]
        .round(5)
        .to_string(index=False)
    )
    names = save(capture, "quote_trades")
    assert names.lag.max() < 60


if __name__ == "__main__":
    print(verified())
    collect(Desk())
