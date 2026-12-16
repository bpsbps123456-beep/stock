"""Determine whether the R1 chart result comes from latency or signal eligibility."""

import numpy as np
import pandas as pd

from study_atr import (
    CACHE,
    EXEC,
    manifest,
    PERIODS,
    MIN,
    END,
    Signal,
    read,
    save,
    book,
    simulate,
    numbers,
    tradable,
    kst,
    Clock,
)


def run(m, pools, cuts):
    b = read(CACHE / "bars.csv")
    sig = read(CACHE / "signals.csv").signal.to_numpy()
    t = b.t.to_numpy()
    wall = b.wall.to_numpy()
    j = t.searchsorted(sig)
    j = j[j < len(t)]
    j = j + (wall[j] == 240)
    j = j[j < len(t)]
    good = (t[j] < END) & (t[j] - sig[: len(j)] <= 15 * MIN) & tradable(t[j])
    raw = t[j[good]]
    shown = (
        read(EXEC / "results/ledger.csv").query("rule=='r1' and scenario=='chart'").plan.to_numpy()
    )
    assert set(shown) <= set(raw) and len(np.unique(raw)) == len(raw)
    clock = Clock(m)
    rows, ledger, daily = [], [], {}
    for lag in (0, 1, 5):
        for stream, plans in (("visible", shown), ("raw", raw)):
            signals = []
            for n, when in enumerate(plans):
                i = m.first_open(when + lag * MIN)
                if i < 0 or not tradable(m.t[i]):
                    continue
                until = m.closes[m.closes.searchsorted(m.t[i], "right") + 1]
                signals.append(Signal(n, "r1", when, i, until))
            for option in ("base", "wider"):
                xs = [simulate(m, s, option) for s in signals]
                for win, (a, end) in PERIODS.items():
                    deals = book(xs, a, end)
                    if lag == 1 and stream == "visible":
                        other = book(pools["r1", "main", option], a, end)
                        assert [
                            (x.plan, x.exit, x.sold if x.exit <= end else None) for x in deals
                        ] == [(x.plan, x.exit, x.sold if x.exit <= end else None) for x in other]
                    metrics = numbers(deals, m, a, end)
                    rows.append(dict(window=win, lag=lag, signals=stream, policy=option, **metrics))
                    if win == "Q4":
                        curve = clock.curve(deals)[0][cuts]
                        daily[f"r1_sensitivity_{lag}_{stream}_{option}"] = (
                            curve / np.r_[1.0, curve[:-1]] - 1
                        )
                        for x in deals:
                            ledger.append(
                                dict(
                                    lag=lag,
                                    signals=stream,
                                    policy=option,
                                    plan=kst(x.plan),
                                    entry=kst(x.entry),
                                    exit=kst(x.exit),
                                    entry_px=x.paid,
                                    reason=x.why,
                                    initial=x.initial,
                                    ret=x.ret(m),
                                )
                            )
    save("r1_timing", rows)
    save("r1_timing_ledger", ledger)
    # Keep the supplemental diagnostics distinct from prespecified R1 chart rows.
    table = (
        pd.DataFrame(rows)
        .query("window=='Q4'")
        .pivot(index=["lag", "signals"], columns="policy", values="cum")
    )
    print(table)
    return daily


def asks(m, cuts, checks):
    """Use only historical first asks from the execution study. Preserve rounded targets."""
    from sources import scratch
    from quotes import scale_at

    roots = [scratch(), *sorted(CACHE.parent.glob("soxs_exec_*"))]
    folder = next(root for root in roots if (root / "quotes/first.csv").is_file())
    proof = manifest.verify(EXEC / "quotes_manifest.json", folder)
    checks["quote_input"] = manifest.sha12(proof)
    q = read(folder / "quotes/first.csv").set_index("t")
    q["factor"] = scale_at(folder / "quotes/factors.csv", q.index)
    assert q.index.is_unique
    original = read(EXEC / "results/ledger.csv")
    clock = Clock(m)
    summary, daily = [], {}
    for r, options in (("r1", ("base", "wider", "entry")), ("day", ("base", "entry"))):
        src = original[(original.rule == r) & (original.scenario == "chart")]
        for lag in (0, 1, 5):
            pool = []
            for x in src.itertuples():
                i = m.first_open(x.plan + lag * MIN)
                if i < 0 or not tradable(m.t[i]) or m.t[i] >= x.exit:
                    continue
                ask = q.loc[m.t[i]]
                if not np.isfinite(ask.ask):
                    continue
                assert 0 <= ask["at"] - m.t[i] < MIN
                end = m.closes[m.closes.searchsorted(m.t[i], "right") + int(r == "r1")]
                pool.append(
                    (Signal(x.id, r, x.plan, i, end), (ask.ask * ask.factor, 0.01 * ask.factor))
                )
            for option in options:
                trades = [simulate(m, s, option, quote=quote) for s, quote in pool]
                if option == "base":
                    old = original[(original.rule == r) & (original.scenario == f"ask{lag}")]
                    xs = book(trades)
                    np.testing.assert_array_equal([x.entry for x in xs], old.entry)
                    np.testing.assert_array_equal([x.exit for x in xs], old.exit)
                    np.testing.assert_allclose([x.sold for x in xs], old.exit_px, atol=1e-8, rtol=0)
                for win, (start, end) in PERIODS.items():
                    xs = book(trades, start, end)
                    summary.append(
                        dict(
                            rule=r, window=win, lag=lag, policy=option, **numbers(xs, m, start, end)
                        )
                    )
                    if win == "Q4":
                        equity = clock.curve(xs)[0][cuts]
                        daily[f"{r}_ask{lag}_{option}"] = equity / np.r_[1.0, equity[:-1]] - 1
    save("asks", summary)
    print(
        pd.DataFrame(summary)
        .query("window=='Q4'")
        .pivot(index=["rule", "lag"], columns="policy", values="cum")
    )
    return daily
