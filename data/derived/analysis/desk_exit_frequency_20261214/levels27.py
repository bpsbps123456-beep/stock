"""Describe the actual targets and review decisions without using them for rule selection."""

from __future__ import annotations
import numpy as np
import source27 as f
from overlay23 import Environment
from clock27 import Calendar


def observations(e):
    p = e.p
    for m in f.MODELS:
        orders = e.plan(m, "defense")
        active = None
        committed = None
        for i in range(min(orders), p.t):
            if i in orders:
                active = orders[i]
                committed = i
            if not p.off[i] or i < p.oct:
                continue
            assert active is not None and len(active) == 5
            for j in active:
                price = p.cl[i - 21 : i, j]
                vol = (price[1:] / price[:-1] - 1).std(ddof=1)
                assert len(price) == 21 and np.isfinite(vol)
                assert abs(e.select.x.risk[i - 1, j] - vol) < 1e-10
                yield dict(
                    model=m,
                    day=p.days[i],
                    known=p.days[i - 1],
                    basket=p.days[committed],
                    symbol=p.tickers[j],
                    vol=vol,
                    v2=np.clip(2 * vol, 0.01, 0.12),
                    v1=np.clip(vol, 0.01, 0.12),
                    new=i == committed,
                )


def anchors(e, model, name, plan, daily):
    p = e.p
    # Use the real price and cash state up to every change. Reconstruct the same date prefix
    # with a truncated decision list so future choices cannot affect earlier outcomes.
    from overlay23 import paths
    from clock27 import compact

    for mode in f.MODES:
        actual = daily[mode][[name + "_" + str(k) for k in f.src.CLOCKS]]
        for i, r in plan.program:
            if i < p.oct:
                continue
            short = compact([(j, s) for j, s in plan.observations if j <= i])
            book = paths(
                e, model, "defense", "hold", mode, schedule=dict(short), audit=True, stop=i + 1
            )
            v = np.column_stack([x.krw[p.july : i + 1] for x in book])
            np.testing.assert_allclose(v, actual.values[: len(v)], atol=1e-10, rtol=1e-10)
            yield dict(
                mode=mode,
                code=plan.code,
                phase=plan.phase,
                day=p.days[i],
                rule=r,
                known=p.days[i - 1],
                days=len(v),
            )


def build(root):
    """Check volatility using a separate sample standard deviation. Re-run each actual switch on a prefix."""
    e = Environment()
    p = e.p
    levels = f.save(root, "targets", list(observations(e)))
    points = []
    for m in f.MODELS:
        for period in ("Q4", "Nov+", "Nov", "Dec"):
            lo, hi = p.windows[period]
            g = levels[(levels.model == m) & levels.day.between(p.days[lo], p.days[hi - 1])]
            points.append(
                dict(
                    period=period,
                    model=m,
                    days=g.day.nunique(),
                    rotations=g.basket[g.new].nunique(),
                    symbol_days=len(g),
                    symbols=g.symbol.nunique(),
                    mean=g.v2.mean(),
                    median=g.v2.median(),
                    low=g.v2.min(),
                    high=g.v2.max(),
                    q25=g.v2.quantile(0.25),
                    q75=g.v2.quantile(0.75),
                    below8=int((g.v2 < 0.08).sum()),
                    capped=int((g.v2 >= 0.12).sum()),
                )
            )
    t = f.save(root, "target_summary", points)
    print(t[t.period == "Nov+"].round(5).to_string(index=False))
    lookup = f.read("phases").set_index(["code", "phase"])
    daily = {m: f.read("daily_" + m).set_index("day") for m in f.MODES}
    tested = set()
    rows = []
    for plan in Calendar(p).calendar(groups=f.KEYS):
        series = lookup.loc[(plan.code, plan.phase)]
        key = (plan.model, plan.program)
        if key in tested:
            continue
        tested.add(key)
        rows.extend(anchors(e, plan.model, series.path, plan, daily))
    print("Switch prefixes", len(rows), flush=True)
    f.save(root, "prefixes", rows)


if __name__ == "__main__":
    f.run(build)
