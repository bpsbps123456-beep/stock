"""Audit daily wealth, share conservation, exact controls, stop timing, selection prefixes and prior engine."""

from __future__ import annotations
from types import SimpleNamespace as Box
import source23 as src
import numpy as np
from overlay23 import Environment, play, paths, Window
from sweep23 import command, scenarios, MODES, choose, schedules
from rules23 import RULES
from controls23 import seal
from exits import Rule, simulate, Lot
from review23 import daily
from proof23 import seal as price_seal
from paired23 import lock as resample_lock
from range23 import seal as range_lock


def eq(a, b):
    np.testing.assert_allclose(a, b, atol=3e-10, rtol=1e-10)


def artificial():
    # Single-share prices. Changing today's high must not trigger a next-open order today.
    p = Box(
        t=6,
        july=1,
        nov=3,
        terminal={},
        fx_ret=np.zeros(6),
        scale=np.ones((6, 1)),
        off=np.ones(6, dtype=bool),
        op=np.array([100, 100, 105, 99, 107, 100.0])[:, None],
        cl=np.array([100, 104, 106, 100, 107, 100.0])[:, None],
    )
    plan = {1: {0: 1.0}}
    tape = {(i, 0, 5): Window(5, 100.0, 100.0, 100.0, ((5, 90.0, 6, 92.0),)) for i in range(1, p.t)}
    e = Box(
        p=p,
        orders=lambda *args: (plan, []),
        first={(i, 0): 0 for i in range(1, p.t)},
        select=Box(x=Box(risk=np.full(p.cl.shape, 0.02))),
        tape=tape,
    )

    def one(r, **kw):
        return play(e, "toy", "defense", r, 5, audit=True, **kw)

    # The sale needs a full cent through the rounded order, not a touch or a sub-penny.
    def peak(i, v, minute=5):
        tape[i, 0, minute] = Window(minute, 100.0, v, 100.0, ((minute, 90.0, minute + 1, 92.0),))

    peak(1, 103.009)
    peak(2, 103.01)
    a = one("L3")
    assert len(a.fills) == 1 and a.fills[0].date == 2
    eq(a.fills[0].price, 103.0)
    eq((1 + a.krw).prod(), 1.03)
    assert not one("L3", mode="strict").fills
    assert not one("L3", proof=lambda *args: False).fills
    peak(1, 104.01)
    b = one("D2_4h")
    assert [(r.date, r.stage) for r in b.fills] == [(1, 1), (1, 2)]
    eq([r.size for r in b.fills], [0.005, 0.005])
    eq((1 + b.krw).prod(), 1.03)
    peak(1, 102.01)
    peak(2, 102.1)
    peak(3, 104.01)
    assert [(z.date, z.stage) for z in one("D2_4h").fills] == [(1, 1), (3, 2)]
    e.first[1, 0] = 5
    peak(1, 105.02)
    peak(1, 100, 15)
    assert one("L3").fills[0].date == 3
    e.first[1, 0] = 0
    a = one("C3")
    assert [(z.date, z.price) for z in a.fills] == [(2, 105.0)]
    assert one("W3h").exits.sum() == 1
    c = one("T3_1")
    assert [(z.date, z.price) for z in c.fills] == [(4, 107.0)]
    assert one("hold", schedule={2: "C3"}).fills[0].date == 3
    assert one("C3", schedule={2: "hold"}).fills[0].date == 2
    p.off[2] = False
    assert one("C3").fills == [] or one("C3").fills[0].date > 2
    p.off[2] = True
    plan[2] = {0: 1.0}
    assert one("K3").count[2] == 0 and one("L3").count[2] == 1
    plan[3] = {}
    plan[4] = {0: 1.0}
    assert one("K3").count[4] == 1
    assert one("W3").exits[2] == 0
    del plan[2], plan[3], plan[4]
    s = Window(6, 99.0, 101.0, 100.0, ((6, 97.0, 9, 96.0), (9, 94.0, None, None)))
    assert s.stop(100.0) == (99.0, 6, "gap") and s.stop(98.0) == (96.0, 9, "next")
    assert s.stop(95.0) == (None, None, "defer") and s.stop(93.0) == (None, None, "none")
    tape[2, 0, 5] = Window(5, 106.0, 107.0, 106.0, ((389, 98.0, None, None),))
    stop = one("P3_1")
    assert stop.deferred[2] and stop.atloss[3] and stop.fills[0].price == 99
    lot = Lot(1, 100.0, 1, 104.0)
    eq(RULES["P3_1"].protection(lot, 1.0), 102.96)
    eq(RULES["V2"].terms(100.0, 0.5, 101.0, 0.09, 0, 0)[0], 224.0)
    eq(RULES["V1"].terms(100.0, 1.0, 101.0, 0.002, 0, 0)[0], 101.0)
    eq(RULES["A5_2"].terms(100.0, 1.0, 101.0, 0.02, 1, 0)[0], 102.0)
    eq(RULES["R2"].terms(100.0, 1.0, 105.0, 0.02, 0, 0)[0], 107.1)
    eq(RULES["L3"].terms(100.02, 1.0, 100.0, 0.03, 1, 0)[0], 103.03)
    return True


def sources():
    v = src.read("sessions")
    assert len(v) == 1553 and v.bars.sum() == 589263 and (v.bars <= v.span).all()
    windows = src.read("windows")
    old = src.read("highs", src.h.D)
    for m in src.TIMES:
        t = windows[windows.minute.eq(m)].merge(old, on=["day", "symbol"], validate="one_to_one")
        assert len(t) == 1340
        for field in ("px", "high"):
            eq(t[field], t[field + str(m)])
    return dict(
        sessions=len(v),
        bars=int(v.bars.sum()),
        available=float(v.bars.sum() / v.span.sum()),
        overlap=len(t),
        matches=2 * len(src.TIMES) * len(t),
        max_open_gap=v.open_gap.abs().max(),
        max_close_gap=v.close_gap.abs().max(),
    )


def check_wealth(p):
    checked = 0
    for mode in MODES:
        grid = src.read("grid_" + mode).set_index(["case", "period", "model", "rule"])
        for case, (start, periods) in scenarios(p).items():
            df = daily(case, mode)
            for key, (lo, hi) in periods.items():
                t = df[df.day.between(p.days[lo], p.days[hi - 1])]
                n = hi - lo
                z = t.iloc[:, 2:].to_numpy().reshape(3, n, -1)
                nav = np.cumprod(1 + z, axis=1)
                gain = nav[:, -1] - 1
                dd = (nav / np.maximum(1, np.maximum.accumulate(nav, axis=1)) - 1).min(axis=1)
                stats = grid.xs((case, key), level=("case", "period"))
                assert list(t.columns[2:]) == [m + "__" + r for m, r in stats.index]
                eq(gain.T, stats[["m5", "m15", "m25"]])
                eq(dd.T, stats[["d5", "d15", "d25"]])
                eq(gain.mean(axis=0), stats.ret)
                eq(dd.mean(axis=0), stats.dd)
                eq((1 + gain.mean(axis=0)) / np.prod(1 + p.fx_ret[lo:hi]) - 1, stats.usd)
                checked += 9 * len(stats)
    return checked


def check_fit(p):
    frame = src.read("defense_open")
    fit = src.read("training")
    names = src.load("choices")
    count = 0
    for tag, (lo, hi) in src.reg.g.sw.fits(p).items():
        cutoff = p.days[hi - 1]
        z = frame[frame.day.between(p.days[lo], cutoff)]
        assert z.day.max() == cutoff and cutoff < p.days[hi]
        nav = np.cumprod(1 + z.iloc[:, 2:].to_numpy().reshape(3, hi - lo, -1), axis=1)
        score = (
            nav[:, -1]
            - 1
            + (nav / np.maximum(1, np.maximum.accumulate(nav, axis=1)) - 1).min(axis=1)
        )
        observed = (score.mean(axis=0) + score.min(axis=0)) / 2
        check = fit[fit.fit.eq(tag)].copy()
        assert len(check) == 447 and check["last"].eq(cutoff).all()
        assert list(check.model + "__" + check.rule) == list(z.columns[2:])
        eq(check.score, observed)
        check["score"] = observed
        for m in src.SPECS:
            assert choose(check[check.model.eq(m)], "score") == names[m][tag]
        count += len(check)
    return count


def ledger(e):
    p = e.p
    marks = 0
    cut = 0
    # The inherited ledger can reproduce simple and close-based rules
    # independently of this study's new intraday and cycle state machine.
    p.records = {
        (i, j, m): [(t, low, px) for t, low, n, px in w.lows] for (i, j, m), w in e.tape.items()
    }
    for mode in MODES:
        series = daily("defense", mode)
        for model in src.SPECS:
            for choice, exit_rule in RULES.items():
                book = paths(e, model, "defense", choice, mode, audit=True)
                x = np.concatenate([r.krw[p.july :] for r in book])
                eq(series[model + "__" + choice], x)
                for clock, z in zip(src.CLOCKS, book, strict=True):
                    assert len(z.fills) == z.exits.sum()
                    assert all(p.off[f.date] for f in z.fills)
                    assert all(-1e-7 < r <= 1 + 1e-7 for r in z.exposure[p.july :])
                    assert all(
                        abs(sum(z.holdings[i].values()) - z.exposure[i]) < 1e-8 for i in z.holdings
                    )
                    for f in z.fills:
                        assert f.entered <= f.date and f.size > 0
                        if f.role == "limit":
                            scale = p.scale[f.date, f.j]
                            assert f.target > f.basis and f.minute in src.TIMES
                            assert (
                                e.tape[f.date, f.j, f.minute].high - f.target / scale >= 0.01 - 1e-8
                            )
                        if f.role == "next_open":
                            assert f.date > f.entered
                    if exit_rule.kind not in ("H", "L", "K", "C", "T") and not (
                        exit_rule.kind == "P" and exit_rule.giveback == 1
                    ):
                        continue
                    q = clock if mode == "quote" else None
                    other = Rule(
                        {"H": "hold", "K": "L"}.get(exit_rule.kind, exit_rule.kind),
                        exit_rule.level,
                        exit_rule.fraction,
                        exit_rule.giveback,
                        exit_rule.kind == "K",
                        "defense",
                    )
                    plan = e.orders(model, "defense", q)[0]
                    old = simulate(
                        p, plan, other, clock + 4 if q else clock, quotes=p.quotes[q] if q else None
                    )
                    eq(old.krw, z.krw)
                    eq(old.turn, z.turn)
                    eq(old.exposure, z.exposure)
                    marks += 1
            pick = src.load("choices")[model]
            for key, seq in schedules(p, pick).items():
                # Keep the entire history up to each cutoff. Altering all later
                # rule choices must not change even one return before it.
                for clock in src.CLOCKS:
                    full = play(e, model, "defense", "hold", clock, mode, schedule=seq)
                    no = play(e, model, "defense", "hold", clock, mode)
                    eq(full.krw[: min(seq)], no.krw[: min(seq)])
                    for until in (p.oct, p.nov, p.dec):
                        partial = play(
                            e,
                            model,
                            "defense",
                            "hold",
                            clock,
                            mode,
                            schedule={i: v for i, v in seq.items() if i < until},
                            stop=until,
                        )
                        eq(partial.krw[:until], full.krw[:until])
                        cut += 1
            print(mode, model, "prior matches", marks, "causality", cut, flush=True)
    return marks, cut


def build(root):
    assertions = artificial()
    hashes = [seal(), price_seal(), resample_lock(), range_lock()]
    e = Environment()
    source = sources()
    p = e.p
    totals = check_wealth(p)
    prefixes = check_fit(p)
    ledgers, slices = ledger(e)
    src.dump(
        root,
        "checks",
        dict(
            inputs=e.digest,
            supplement=hashes,
            synthetic=assertions,
            **source,
            paths_with_attribute_checks=447 * 6,
            prior_daily_ledgers=ledgers,
            prefixes=slices,
            wealth_checks=totals,
            fit_scores=prefixes,
        ),
    )


if __name__ == "__main__":
    command(__doc__, build)
