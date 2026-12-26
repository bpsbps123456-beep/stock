"""Fixed and inherited accounts, matched fifth-seat controls and fill checks."""

from itertools import product
import numpy as np
import pandas as pd
from core38 import (
    Desk,
    H2,
    NOV,
    DEC,
    ANCHORS,
    MAIN,
    PAIRS,
    RULES,
    WINDOWS,
    PRICES,
    PRIOR,
    ret,
    dd,
    combine,
    plan,
    stats,
    read,
    save,
)


def profiles(m):
    rows = []
    panels = []
    for mode in PRICES:
        cases = [("fixed", H2), *product(("keep", "reset", "cash"), ANCHORS)]
        for origin, start in cases:
            for k in RULES:
                legs = m.legs(plan(k, origin, start), mode)
                if k in MAIN:
                    x = combine(legs).loc[start:]
                    x.index.name = "day"
                    panels.append(
                        x.reset_index().assign(mode=mode, origin=origin, anchor=start, rule=k)
                    )
                for period, (a, b) in WINDOWS.items():
                    if a < start:
                        continue
                    rows.append(
                        dict(
                            mode=mode,
                            origin=origin,
                            anchor=start,
                            rule=k,
                            period=period,
                            **stats(legs, a, b),
                        )
                    )
    save(rows, "profiles")
    save(pd.concat(panels, ignore_index=True), "daily")
    # 37th-generation reference quantities are controls, not selected inputs to allocation.
    old = read("daily", PRIOR, 0)
    for k, label in zip(MAIN, ("live", "fixedequal", "fixedA")):
        x = m.series(plan(k), "book")
        np.testing.assert_allclose(x, old[label], atol=1e-11, rtol=0)
        for mode, ref in (("reset", "common_grid"), ("keep", "carry_grid")):
            y = m.panel("book", mode, DEC)
            code = {"base": "5_25_0_all", "four": "4_25_0_all", "five": "equal"}[k]
            np.testing.assert_allclose(
                ret(y[k]), read(ref, PRIOR, 0).loc[code, "Dec"], atol=1e-11, rtol=0
            )
    return pd.DataFrame(rows)


def decomposition(out):
    p = out.pivot(index=["mode", "origin", "anchor", "period"], columns="rule", values="gain")
    pieces = {}
    for place in range(1, 6):
        empty = p[f"drop{place}_20"]
        resized = p[f"drop{place}_25"]
        pieces[place] = (
            pd.DataFrame(
                {
                    "five": p.five,
                    "four": p.four,
                    "four_minus_five": p.four - p.five,
                    "blanked": empty,
                    "resized": resized,
                    "drop_to_cash": empty - p.five,
                    "increase_remaining": resized - empty,
                    "independent_list": p.four - resized,
                    "independent_first": p.four_cash - p.five,
                    "increase_last": p.four - p.four_cash,
                    "no_profit_gap": p.four_off - p.five_off,
                    "profit_interaction": (p.four - p.five) - (p.four_off - p.five_off),
                    "weight_only": p.five - p.base,
                    "weight_no_profit": p.five_off - p.base_off,
                }
            )
            .reset_index()
            .assign(rank_in_five=place)
        )
    z = pd.concat(pieces.values())
    np.testing.assert_allclose(
        z.four_minus_five, z.drop_to_cash + z.increase_remaining + z.independent_list, atol=1e-12
    )
    save(z, "seats")


def windows(m):
    rows = []
    for mode in ("mid", "book"):
        for day in (d for d in m.days if d >= NOV):
            legs = {k: m.legs(plan(k, "keep", day), mode) for k in MAIN}
            x = m.panel(mode, "keep", day)
            for h in (5, 10, 20, 0):
                if len(x) < h:
                    continue
                seq = x.iloc[: h or None]
                end = seq.index[-1]
                g = ret(seq)
                d = dd(seq)
                delayed = {k: np.array([ret(z.krw.loc[day:end]) for z in legs[k]]) for k in MAIN}
                for left, right in PAIRS:
                    w = delayed[left] - delayed[right]
                    rows.append(
                        dict(
                            mode=mode,
                            start=day,
                            end=end,
                            h=h,
                            days=len(seq),
                            pair=left + "-" + right,
                            own=g[left],
                            ref=g[right],
                            gap=g[left] - g[right],
                            dd_gap=d[left] - d[right],
                            m1=w[0],
                            m5=w[1],
                            m15=w[2],
                            low=min(w),
                            high=max(w),
                        )
                    )
    z = save(rows, "starts")
    # Verify previous evidence before using paired fill comparisons.
    s = read("rolling", PRIOR)
    prior = s[(s.method == "usual") & (s.rule.isin(["A", "equal"]))]
    keys = ["start", "end", "pair", "h"]
    for h in [5, 10]:
        before = prior[prior.horizon == f"{h}d"].copy()
        before["h"] = h
        before["pair"] = before.rule.map({"A": "four-base", "equal": "five-base"})
        after = z[(z["mode"] == "book") & (z.h == h) & (z.pair != "four-five")]
        fields = ["own", "base", "gap", "m1", "m5", "m15"]
        np.testing.assert_allclose(
            before.set_index(keys).sort_index()[fields],
            after.rename(columns={"ref": "base"}).set_index(keys).sort_index()[fields],
            rtol=0,
            atol=2e-11,
        )
    checks = []
    for keys0, x in s[s.rule.isin(["A", "equal"])].groupby(["method", "horizon", "start", "end"]):
        x = x.set_index("rule")
        assert len(x) == 2 and x.loc["A", "base"] == x.loc["equal", "base"]
        a = x.loc["A"]
        b = x.loc["equal"]
        v = [a[j] - b[j] for j in ("m1", "m5", "m15")]
        checks.append([*keys0, a.own, b.own, a.own - b.own, *v, min(v), max(v)])
    save(
        pd.DataFrame(checks, columns="fill h start end four five gap m1 m5 m15 low high".split()),
        "fill_pairs",
    )
    summary = []
    for (mode, h, pair), set0 in z.groupby(["mode", "h", "pair"]):
        for period, u in [
            ("both", set0),
            ("nov_start", set0[set0.start < DEC]),
            ("dec_start", set0[set0.start >= DEC]),
            ("nov_only", set0[set0.end < DEC]),
        ]:
            if u.empty:
                continue
            diff = u.gap
            summary.append(
                dict(
                    mode=mode,
                    pair=pair,
                    h=h,
                    period=period,
                    starts=len(u),
                    wins=(diff > 1e-10).sum(),
                    ties=(diff.abs() <= 1e-10).sum(),
                    avg=diff.mean(),
                    med=diff.median(),
                    worst=diff.min(),
                    best=diff.max(),
                    every_delay=(u.low > 1e-10).sum(),
                    none=(u.high < -1e-10).sum(),
                    no_deeper=(u.dd_gap >= -1e-10).sum(),
                )
            )
    save(summary, "start_summary")


def paper():
    x = read("paper_daily", PRIOR, 0)
    rows = []
    for fill in ("usual", "first", "retry", "better"):
        a = x[[fill + "_" + k for k in ["0", "equal", "A"]]].copy()
        a.columns = MAIN
        for k in MAIN:
            win = a[k] > a.base + 1e-12
            rows.append(
                dict(
                    fill=fill,
                    rule=k,
                    gain=ret(a[k]),
                    drawdown=dd(a[k]),
                    gap=ret(a[k]) - ret(a.base),
                    vs_five=ret(a[k]) - ret(a.five),
                    wins=win.sum(),
                )
            )
    save(rows, "paper")


def main():
    m = Desk()
    z = profiles(m)
    print("profiles", len(z), flush=True)
    decomposition(z)
    windows(m)
    paper()
    print("profiles, controls, switches and prior checks OK")


if __name__ == "__main__":
    main()
