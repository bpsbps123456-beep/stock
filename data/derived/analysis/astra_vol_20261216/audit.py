"""Checks against the archived fills, price-level invariants, truncated tapes and scalar replay."""

from copy import copy
import numpy as np

from model import (
    mk,
    Lab,
    lock,
    tape,
    read,
    FIX,
    GRID,
    BOOKS,
    SPANS,
    AD,
    AST,
    HERE,
    JUL,
    OCT,
    END,
    LAST,
    MIN,
    INF,
    MONTHS,
    performance,
    ranks,
    tradable,
)
from experiment import pick
from rules import Spec


def same(book, ref):
    assert len(book) == len(ref)
    for x, y in zip(book, ref):
        assert (x.plan, x.entry, x.exit, x.why, x.tie) == (y.plan, y.entry, y.exit, y.why, y.tie)
        np.testing.assert_allclose([x.paid, x.sold], [y.paid, y.sold], rtol=0, atol=1e-8, equal_nan=True)


def archive(lab):
    old = read(AD / "stress_ledger.csv")
    size = {}
    for label, name in (("base_lag1", "F150"), ("wide_lag1", "F300")):
        xs = [x for x in lab.run(name, "fill") if x.entry < END]
        ref = old[old.book == label]
        assert len(xs) == len(ref)
        for x, y in zip(xs, ref.itertuples()):
            assert (x.plan, x.entry, x.exit, x.why, x.tie) == (y.plan, y.entry, y.exit, y.reason, y.tie)
            np.testing.assert_allclose([x.paid, x.sold], [y.paid, y.sold], rtol=0, atol=1e-8)
        size[label] = len(xs)
    table = read(AST / "minute_summary.csv")
    original = table.query("sym == 'SOXS' and case == 'lag1' and rule == '15m_original'")
    book = lab.run("F150")
    for period in ("Q3", "Q4"):
        row = performance(book, lab.m, period)
        old = original[original.window == period.lower()].iloc[0]
        for key in ("n", "cum", "mdd", "win", "cost10", "cost25", "worst"):
            assert abs(row[key] - old[key]) < 1e-9
    for name, k in FIX.items():
        ref = lab.e.simulate(Spec(sl=k), price=lambda t, i, c: c)
        same(lab.run(name), ref)
    return size


def prefix(lab):
    checks = {}
    for cut in (OCT, MONTHS[4], MONTHS[5], END):
        m = copy(lab.m)
        m.n = m.t.searchsorted(cut)
        for k in ("t", "ends", "o", "h", "l", "c", "v", "wall", "ok", "rth", "auction", "feed"):
            setattr(m, k, getattr(m, k)[: m.n])
        m.available = m.available[m.available < m.n]
        z = mk.chart(m)
        old = lab.z.iloc[: len(z)]
        assert z.index[-1] <= cut and np.array_equal(z.index.values, old.index.values)
        for k in ("buy", "sell", "atr", "close", "rank"):
            np.testing.assert_allclose(z[k], old[k], rtol=0, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(
            ranks(z).values, lab.p.iloc[: len(z)].values, rtol=0, atol=1e-12, equal_nan=True
        )
        checks[mk.et(cut)] = len(z)
    return checks


def scalar(lab, rule, x):
    m = lab.m
    s = next(s for s in lab.alerts[1] if s.t == x.plan)
    first = x.start
    if rule in FIX:
        mode = "entry"
        assert first == FIX[rule]
    else:
        key, mode = rule.rsplit("_", 1)
        assert first == lab.mult[key][lab.t.searchsorted(s.t)]
    val = first
    edits = 0
    last = 0
    for i in range(s.i + 1, s.j):
        now = int(m.t[i])
        if mode != "entry" and m.ok[i] and tradable(now) and tradable(now - MIN):
            at = now - MIN
            if mode == "day":
                at -= ((at // MIN + 540 - 480) % 1440) * MIN
            u = lab.t.searchsorted(at, side="right") - 1
            if lab.t[u] > s.t and u != last:
                mult = lab.mult[key][u]
                if mode == "both":
                    mult = min(3, max(1.5, mult * (lab.atr[u] / s.risk)))
                elif mode == "tighten":
                    mult = min(mult, val)
                elif mode == "expand":
                    mult = max(mult, val)
                edits += int(abs(mult - val) > 1e-12)
                val = mult
                last = u
        stop = s.close - val * s.risk
        goal = s.close + 4.5 * s.risk
        if m.o[i] <= stop:
            price, cause = m.o[i], "stop"
        elif m.o[i] >= goal * 1.0002:
            price, cause = m.o[i], "target"
        elif m.l[i] <= stop:
            price, cause = stop, "stop"
        elif m.h[i] >= goal * 1.0002:
            price, cause = goal, "target"
        else:
            continue
        assert (x.exit, x.why, x.sold) == (m.ends[i], cause, price)
        break
    else:
        if s.j == m.n:
            assert x.exit == INF and x.why == "open"
        else:
            assert (x.exit, x.why, x.sold) == (m.t[s.j], "opposite", m.o[s.j])
    assert abs(val - x.final) < 1e-12 and edits == x.updates, (val, edits, x)


def main():
    fingerprint = lock()
    lab = Lab(tape())
    results = dict(input=fingerprint, archived=archive(lab), prefix_bars=prefix(lab))
    pool = {k: lab.run(k) for k in GRID}
    methods, choices = pick(lab, pool)
    table = read(HERE / "selection.csv")
    assert list(table.rule) == [x["rule"] for x in choices]
    for name in ("Q3_fixed", "Q3_adaptive"):
        assert isinstance(methods[name], str)
    signals = {s.t: s for s in lab.alerts[1]}
    assert all(lab.z.loc[t, "buy"] and not lab.z.loc[t, "sell"] for t in signals)
    assert len(signals) == len(lab.alerts[1])
    q = read(HERE / "grid.csv").set_index(["method", "period"])
    count = 0
    for k, xs in pool.items():
        for x in xs:
            s = signals[x.plan]
            assert (
                x.base == s.close
                and x.atr == s.risk
                and x.t1 == s.close + 2.25 * s.risk
                and x.t2 == s.close + 4.5 * s.risk
            )
            assert 1.5 <= x.start <= 3 and 1.5 <= x.final <= 3
            assert x.entry >= x.plan + MIN and tradable(x.entry)
            if x.why == "target":
                assert x.sold >= x.t2
            count += 1
        for p in ("Q3", "Q4", "DecPlus"):
            a, b = SPANS[p]
            end = 1.0
            peak = 1.0
            drawdown = 0.0
            for x in xs:
                if a <= x.entry < b:
                    final = x.sold if x.exit <= b else lab.m.mark(b)
                    m = lab.m
                    sl = slice(
                        m.ends.searchsorted(x.entry, "right"), m.ends.searchsorted(min(b, x.exit))
                    )
                    marks = np.r_[m.c[sl], final] * end / x.paid
                    high = np.maximum(peak, np.maximum.accumulate(marks))
                    drawdown = min(drawdown, np.min(marks / high) - 1.0)
                    peak, end = float(high[-1]), float(marks[-1])
            row = q.loc[(k, p)]
            np.testing.assert_allclose([end - 1, drawdown], [row["cum"], row["mdd"]], rtol=0, atol=1e-9)
    tested = list(dict.fromkeys([*BOOKS, *table.rule, "p1840_thirds_entry", "p460_half_expand"]))
    n = 0
    for key in tested:
        for x in pool.get(key) or lab.run(key):
            scalar(lab, key, x)
            n += 1
    for x in (lab.offset[1, False], lab.offset[1, True], lab.offset[5, False], lab.offset[5, True]):
        change = np.flatnonzero((np.diff(x, prepend=-1) > 0) & (lab.m.t >= JUL))
        assert tradable(lab.m.t[change]).all()
        assert (lab.t[x[change]] + MIN <= lab.m.t[change]).all()
    grid = read(HERE / "grid_daily.csv")
    assert len(grid) == 115 and len(grid.columns) == 152
    assert not grid.isna().any().any()
    assert all(k in grid.columns for k in GRID)
    assert len(pool) == 151
    results.update(
        checked_positions=count,
        scalar_books=tested,
        scalar_trades=n,
        tie_count=sum(x.tie for xs in pool.values() for x in xs),
        signals=len(signals),
        hour_eligible_to_dec11=sum(t < END for t in signals),
        missing_ask_to_dec11=sum(lab.m.t[s.i] not in lab.ask for s in signals.values() if s.t < END),
        original_visible_to_dec11=sum(t in lab.visible and t < END for t in signals),
        selected_matches=True,
        chart_targets_unchanged=True,
        price_end=mk.et(LAST),
    )
    results = {k: int(v) if isinstance(v, np.integer) else v for k, v in results.items()}
    mk.write_json(results, "checks.json", HERE)
    print(results)


if __name__ == "__main__":
    main()
