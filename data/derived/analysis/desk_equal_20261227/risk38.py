"""Joint-day resampling and candidate-family checks. No new model selection."""

from itertools import product
import numpy as np
import pandas as pd
from core38 import (
    Desk,
    H2,
    NOV,
    DEC,
    LIVE,
    MAIN,
    PAIRS,
    RULES,
    WINDOWS,
    HERE,
    plan,
    read,
    ret,
    save,
)
from common37 import describe

SEEDS = (38, 20261102, 20261201, 20261224)
BOOT = 2500
BLOCKS = (2, 5, 10)
NEST = "drop5_25"
TOP = "drop1_25"
EXTRA = PAIRS + tuple((i, k) for i in (NEST, TOP) for k in MAIN) + ((TOP, NEST),)


def blocks(n, b, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (BOOT, n))
    again = rng.random((BOOT, n))
    for i in range(1, n):
        keep = again[:, i] >= 1 / b
        idx[keep, i] = (idx[keep, i - 1] + 1) % n
    return idx


def uncertainty(panel, meta):
    periods = []
    cols = {k: i for i, k in enumerate(panel)}
    n = len(panel)
    log = np.log1p(panel.to_numpy())
    observed = ret(panel)
    days = pd.to_datetime(panel.index)
    week = days.strftime("%G-%V")
    c = pd.DataFrame(log, index=week, columns=panel.columns).groupby(level=0).sum()
    # Paired draws of the already realized paths; do not refit to resampled prices.
    for b in BLOCKS:
        nav = np.concatenate([np.expm1(log[blocks(n, b, seed)].sum(axis=1)) for seed in SEEDS])
        assert nav.shape == (len(SEEDS) * BOOT, len(cols))
        for left, right in EXTRA:
            y = nav[:, cols[left]] - nav[:, cols[right]]
            gain = observed[left] - observed[right]
            q = np.quantile(y, [0.025, 0.5, 0.975])
            gap = panel[left] - panel[right]
            rel = (1 + observed[left]) / (1 + observed[right]) - 1
            periods.append(
                dict(
                    **meta,
                    left=left,
                    right=right,
                    n=n,
                    days_ahead=(gap > 1e-10).sum(),
                    weeks=len(c),
                    weeks_ahead=(c[left] > c[right] + 1e-10).sum(),
                    gap=gain,
                    relative=rel,
                    block=b,
                    draws=len(y),
                    low=q[0],
                    median=q[1],
                    high=q[2],
                    positive=(y > 1e-10).mean(),
                )
            )
    return periods


def robustness(m):
    rows = []
    for mode in ("book", "mid"):
        for start, origin in [
            (H2, "fixed"),
            (NOV, "keep"),
            (DEC, "keep"),
            (LIVE, "keep"),
            (DEC, "reset"),
        ]:
            panel = m.panel(mode, origin, start, (*MAIN, NEST, TOP))
            for name, (a, b) in WINDOWS.items():
                if a < start:
                    continue
                meta = dict(mode=mode, origin=origin, anchor=start, period=name)
                rows.extend(uncertainty(panel.loc[a:b], meta))
    raw = read("adoption_daily", HERE, 0)
    pane = raw[["usual_" + k for k in (*MAIN, NEST, TOP)]].copy()
    pane.columns = [*MAIN, NEST, TOP]
    rows.extend(uncertainty(pane, dict(mode="paper", origin="cash", anchor=LIVE, period="late")))
    save(rows, "uncertainty")


def multirule(m):
    data = []
    panel = read("walk_daily", HERE, 0)
    for mode in ("mid", "book"):
        z = m.panel(mode, keys=RULES)
        dyn = panel[[c for c in panel if c.startswith(mode + "_") and c.endswith("_pool")]]
        all_rules = pd.concat([z, dyn], axis=1)
        assert all_rules.shape == (124, 40) and not all_rules.isna().any().any()
        for start, kind in product((H2, NOV, DEC), ("absolute", "excess")):
            x = all_rules.loc[start:]
            if kind == "excess":
                x = (1 + x).div(1 + x.base, axis=0) - 1
                x = x.loc[:, x.abs().max() > 1e-11]
            for k in ("five", "four", NEST, TOP):
                text = describe(x.to_numpy(), x.columns.get_loc(k), 38)
                data.append(
                    dict(
                        mode=mode,
                        start=start,
                        kind=kind,
                        rule=k,
                        days=len(x),
                        trials=x.shape[1],
                        distinct=x.T.round(9).drop_duplicates().shape[0],
                        report=text,
                    )
                )
    save(data, "overfit")


def exposure(m):
    out = []
    for mode in ("book", "mid"):
        for origin, start in (("keep", NOV), ("keep", DEC), ("keep", LIVE), ("fixed", H2)):
            for k in (*MAIN, NEST, TOP):
                p = plan(k, origin, start)
                legs = m.legs(p, mode)
                before = pd.concat(
                    [(1 + z.krw).cumprod().shift().fillna(1) for z in legs],
                    axis=1,
                    ignore_index=True,
                )
                agg = before.div(before.sum(axis=1), axis=0)
                for day in m.days:
                    if day < start or day < NOV:
                        continue
                    nav = 0
                    for j, leg in enumerate(legs):
                        row = leg.loc[day]
                        nav += (1 + row.krw) * agg.loc[day, j]
                    sold = [leg.at[day, "sold"] for leg in legs]
                    s = sum(len(x.split()) for x in sold)
                    no_repeat = not legs[0].at[day, "changed"]
                    cash = (
                        sum(
                            agg.loc[day, j]
                            * (1 + leg.at[day, "krw"])
                            * (1 - leg.at[day, "exposure"])
                            for j, leg in enumerate(legs)
                        )
                        / nav
                    )
                    out.append(
                        dict(
                            mode=mode,
                            origin=origin,
                            anchor=start,
                            rule=k,
                            day=day,
                            unchanged=no_repeat,
                            cash_frac=cash,
                            exits=s / len(legs),
                            exit1=sold[0],
                            exit5=sold[1],
                            exit15=sold[2],
                        )
                    )
    save(out, "cash")


if __name__ == "__main__":
    m = Desk()
    multirule(m)
    print("40 rule diagnostics computed")
    exposure(m)
    robustness(m)
