"""Second implementation for tests only. Clock-grid SOXX samples and scalar SOXS event order."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from exits import END, EPS, HERE, INF, JUL, MIN, RULE
from verification import study
from compare_exits import json_save

WHY = ("open", "target", "stop", "turn", "close")


@njit
def positive_series(t, xgrid, epoch, bp, n):
    cursor = (t - epoch) // MIN
    for pos in range(cursor, cursor - n, -1):
        here = xgrid[pos]
        if here <= 0:
            return False
        old = 0.0
        for when in range(pos - 60, pos - 66, -1):
            if xgrid[when] > 0:
                old = xgrid[when]
                break
        if old <= 0 or (here - old) * 10000.0 <= (bp + 1e-8) * old:
            return False
    return True


@njit
def scalar_rule(t, o, h, low, c, ok, xgrid, epoch, events, bp, n, initial, second, last, a, b):
    # No call to the production reversal precomputation, price resolver, or equity path function.
    result = np.zeros((len(events), 4), dtype=np.int64)
    prices = np.zeros(len(events))
    free, count = JUL, 0
    equity, peak, dd = 1.0, 1.0, 0.0
    for r in range(len(events)):
        ident, signal, start, i, deadline = events[r]
        width = initial
        goal = o[i] * 1.02
        at, what, px = INF, 0, c[-1]
        for j in range(i, len(t)):
            now = t[j]
            if now >= deadline:
                at, what, px = deadline, 4, o[j] if now == deadline else c[j - 1]
                break
            manual = ((now // MIN + 9 * 60) % (24 * 60)) >= 8 * 60 and ok[j]
            duration = (now - start) // MIN
            if a and manual and duration >= a:
                width = last if duration >= b else second
            floor = o[i] * (1.0 - width / 100.0)
            if width > 0 and o[j] <= floor:
                at, what, px = now + MIN, 2, o[j]
            elif o[j] >= goal * 1.0002:
                at, what, px = now + MIN, 1, goal
            elif n > 0 and duration >= n and manual and positive_series(now, xgrid, epoch, bp, n):
                at, what, px = now, 3, o[j]
            elif width > 0 and low[j] <= floor:
                at, what, px = now + MIN, 2, floor
            elif h[j] >= goal * 1.0002:
                at, what, px = now + MIN, 1, goal
            else:
                continue
            break
        result[r, 0] = ident
        result[r, 1] = at
        result[r, 2] = what
        prices[r] = px
        if signal < free:
            continue
        result[r, 3] = 1
        count += 1
        for j in range(i, len(t)):
            if t[j] + MIN >= min(at, END):
                break
            marked = equity * c[j] / o[i]
            peak = max(peak, marked)
            dd = min(dd, marked / peak - 1.0)
        equity = equity * px / o[i]
        peak = max(equity, peak)
        dd = min(dd, equity / peak - 1.0)
        free = at + int(what == 3 or what == 4)
    return result, prices, count, equity - 1.0, dd


def check(sim, x, accepted, out):
    m = sim.tape
    epoch = JUL - 2 * 24 * 60 * MIN
    series = np.zeros((END - epoch) // MIN + 1)
    active = (x.ends >= epoch) & (x.ends <= END)
    series[(x.ends[active] - epoch) // MIN] = x.c[active]
    events = np.asarray(accepted, dtype=np.int64)
    known = pd.read_csv(out / "grid.csv")
    table = known.loc[known.window == "h2"].set_index("code")
    total = 0
    for name, p in RULE.items():
        s = p.stop
        trials, px, count, value, risk = scalar_rule(
            m.t,
            m.o,
            m.h,
            m.l,
            m.c,
            m.ok,
            series,
            epoch,
            events,
            p.bp,
            p.hold,
            float(s.initial),
            s.mid,
            s.final,
            s.first,
            s.second,
        )
        pool = sim.candidates("main", name)
        for row, price in zip(trials, px, strict=True):
            ident, at, kind, selected = row
            q = pool[ident]
            assert q.exit == at and q.why == WHY[kind], (name, q, at, kind)
            assert abs((q.sold if at <= END else m.c[-1]) - price) < EPS
        book = sim.run(name)
        assert trials[trials[:, 3] > 0, 0].tolist() == [q.id for q in book]
        ref = table.loc[name]
        assert count == ref.n and abs(value - ref["cum"]) < EPS and abs(risk - ref.mdd) < EPS
        total += count
    return dict(
        configurations=len(RULE),
        raw_exits=len(RULE) * len(events),
        booked=total,
        compared_equity_paths=len(table),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    opt = parser.parse_args()
    with study(opt.source) as (exp, soxx, verified, calendar, results):
        facts = check(exp, soxx, verified, opt.out)
        print("독립 대조", facts, flush=True)
        json_save(opt.out, "oracle", dict(**results, **facts))
