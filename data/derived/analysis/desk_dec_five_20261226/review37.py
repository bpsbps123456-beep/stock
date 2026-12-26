"""Reproduce the independent review's counterexamples and bridge Dec 14–24.

All rates are decimals. No account files outside the frozen research inputs.
"""

import numpy as np
import pandas as pd
from common37 import (
    HERE,
    PREV,
    FIRST,
    LIVE,
    NOV,
    TIMES,
    Book,
    Plan,
    raw,
    fixed,
    factors,
    BASE,
    CHOICE,
    ret,
    average,
    save,
    verify_all,
)
from stress37 import desk_prices


def table(name, root=HERE):
    return pd.read_csv(root / (name + ".csv"), float_precision="round_trip")


def difference(x, y):
    z = np.log1p(x) - np.log1p(y)
    best, worst = z.idxmax(), z.idxmin()
    gap = {}
    for tag, drop in (
        ("all", []),
        ("no_best", [best]),
        ("no_worst", [worst]),
        ("trim", [best, worst]),
    ):
        a, b = x.drop(drop), y.drop(drop)
        gap[tag] = ret(a) - ret(b)
    t = z.mean() * np.sqrt(len(z)) / z.std(ddof=1)
    return dict(best=best, worst=worst, raw_t=t, **gap)


def counterexamples(daily):
    rows = []
    for label, start in (("Dec", FIRST), ("late", LIVE)):
        p = daily.loc[start:]
        for k, x in [("live-reset", p.live)] + [(k, p["raw" + k]) for k in "ABCDEF"]:
            y = p.reset if k == "live-reset" else p.live
            rows.append(
                {
                    "period": label,
                    "rule": k,
                    "candidate": ret(x),
                    "reference": ret(y),
                    **difference(x, y),
                }
            )
    out = pd.DataFrame(rows)
    save(out, "review_checks", False)
    dec = out[out.period == "Dec"].set_index("rule")
    for group in ("ABCDE", "ABCDEF"):
        print("mean gap", group, dec.loc[list(group), "all"].mean())
    print(dec.loc[["A", "B", "live-reset"], ["best", "worst", "all", "no_best", "trim", "raw_t"]])


def timing(daily):
    refit = table("refit")
    for row in refit.itertuples():
        assert row.last == daily.index[daily.index.get_loc(row.day) - 1]
    dec = refit[refit.day == FIRST]
    assert len(dec) == 6 and set(dec["last"]) == {"2026-11-30"}
    q = pd.concat(
        [table(n, PREV) for n in ("quotes", "late_quotes", "transition")] + [table("supplement")]
    )
    assert q.duplicated(["day", "ticker", "minute"]).sum() == 0
    q = q[q.day >= NOV].copy()
    assert set(q.minute) == set(TIMES) and q.lag.min() >= 0
    q["lead"] = (q.minute.map({1: 15, 5: 15, 15: 25}) - q.minute) * 60 - q.lag
    assert q.lead.min() > 0
    print("quotes", q.groupby("minute").agg({"lag": "max", "lead": "min"}))
    proof = pd.concat(
        [table("review_fills", PREV)]
        + [table(i + "_fills" if i else "fills") for i in ("", "extra", "keep", "rolling")]
    )
    assert proof.duplicated(["day", "ticker", "minute", "cents"]).sum() == 0
    start = pd.to_datetime(proof.day + " 09:30").dt.tz_localize(
        "America/New_York"
    ) + pd.to_timedelta(proof.minute, unit="m")
    for field in ("first", "last"):
        hit = pd.to_datetime(proof[field], utc=True)
        assert (hit >= start).all()
        assert ((hit - start).dt.total_seconds() < (390 - proof.minute) * 60).all()
    print("valid first & last triggers", len(proof))


def replay(m, plan, opening):
    # The full decision history through Dec 11 is preserved, including leg weights.
    # Starting Dec 14 only, replace delayed quotes with their midpoints or the open.
    if not opening:
        return average([m.single(plan, j).krw for j in TIMES]).loc[LIVE:]
    quotes, minutes = m.quotes, m.minute
    q = quotes.copy()
    t = minutes.copy()
    for day in m.days:
        if day < LIVE:
            continue
        assert m.off[day]
        for k, p in m.px[day].items():
            for j in TIMES:
                key = (day, k, j)
                if opening == "midpoint":
                    if key in quotes:
                        bid, ask = quotes[key]
                        q[key] = ((bid + ask) / 2,) * 2
                else:
                    q[key] = (p.o / p.factor,) * 2
        if opening == "open15":
            t[day] = {k: a._replace(high25=a.high15) for k, a in t[day].items()}
    m.quotes, m.minute = q, t
    try:
        parts = [m.single(plan, j).krw for j in TIMES]
        if plan.start == LIVE and opening == "open15":
            direct = m.single(plan, 0).krw
            for x in parts:
                np.testing.assert_allclose(x, direct, atol=1e-11, rtol=0)
        return average(parts).loc[LIVE:]
    finally:
        m.quotes, m.minute = quotes, minutes


def bridge(daily):
    m = Book()
    panel = table("paper_daily").set_index("date")
    plans = {"0": Plan(), **{k: raw(k) for k in "ABCDEF"}}
    rules = {"0": BASE, **CHOICE, "equal": factors()["equal"]}
    plans["equal"] = fixed(rules["equal"])
    rows = []
    cases = []
    for origin in ("continued", "cash"):
        for method in ("quotes", "midpoint", "open", "open15"):
            acc = {}
            for k in plans:
                p = plans[k] if origin == "continued" else fixed(rules[k], LIVE)
                x = replay(m, p, None if method == "quotes" else method)
                if origin == "continued" and method == "quotes":
                    label = {"0": "live", "equal": "fixedequal"}.get(k, "raw" + k)
                    np.testing.assert_allclose(x, daily.loc[LIVE:, label], rtol=0, atol=1e-11)
                acc[k] = x
            cases.append((origin, method, pd.DataFrame(acc)))
    desk_prices(m)
    account = {}
    for k in plans:
        if k == "F":
            continue
        a = m.single(fixed(rules[k], LIVE), 0)
        account[k] = a.krw
    book = pd.DataFrame(account)
    overlay = panel[["usual_" + ("D" if k == "E" else k) for k in book]].copy()
    overlay.columns = book.columns
    overlay.index.name = book.index.name
    # All names are measured at the same saved desk marks, with the same FX & starting adjustment.
    np.testing.assert_allclose(
        (1 + book).div(1 + book["0"], axis=0),
        (1 + overlay).div(1 + overlay["0"], axis=0),
        rtol=0,
        atol=1e-11,
    )
    cases.extend([("cash", "desk", book), ("paper", "desk", overlay)])
    detail = []
    for origin, method, frame in cases:
        for k in frame:
            comp = frame["0"]
            rel = np.log1p(frame[k]) - np.log1p(comp)
            for day in frame.index:
                detail.append((origin, method, k, day, frame.at[day, k], comp.at[day], rel.at[day]))
            amount = ret(frame[k])
            np.testing.assert_allclose(
                rel.sum(), np.log1p(amount) - np.log1p(ret(comp)), atol=1e-11, rtol=0
            )
            rows.append(
                (
                    origin,
                    method,
                    k,
                    amount,
                    ret(comp),
                    amount - ret(comp),
                    np.log1p(amount) - np.log1p(ret(comp)),
                )
            )
    out = pd.DataFrame(rows, columns="origin method rule candidate reference gap log_gap".split())
    save(out, "late_bridge", False)
    save(
        pd.DataFrame(detail, columns="origin method rule day candidate reference log_gap".split()),
        "late_daily",
        False,
    )
    print(out[out.rule == "B"].to_string(index=False))


def main():
    print(verify_all())
    daily = table("daily").set_index("Unnamed: 0")
    counterexamples(daily)
    timing(daily)
    bridge(daily)


if __name__ == "__main__":
    main()
