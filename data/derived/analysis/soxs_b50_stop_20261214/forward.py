"""Precommitted training, chronological application and paired ET-week path checks."""
from __future__ import annotations

import numpy as np

from backtest import GRID, MODES, JUL, OCT, END, MONTHS, MIN, kst, summarize
from outputs import write, desc

FLOORS = {"half": .5, "third": 1/3, "two_thirds": 2/3, "positive": 0.}
CHECKS = {
    "q4": [(JUL, OCT, END)],
    "roll": [(MONTHS[i - 2], MONTHS[i], MONTHS[i+1]) for i in range(2, 6)],
}


def choose(stats, floor):
    candidates = [
        pct for pct, s in stats.items() if pct > 0 and s["n"] - s["pending"] >= 5
        and s["cum"] > 0 and s["cum"] >= floor * stats[0]["cum"]
    ]
    def key(pct):
        return (*(round(stats[pct][k], 12) for k in ("mdd", "worst", "cum")), -pct)
    return max(candidates, key=key, default=0.)


def schedule(sim, spans):
    train = []
    plans = {label: [] for label in FLOORS}
    for a, b, c in spans:
        # Reprice the position still open at b at that boundary, even if it later exits at a loss.
        table = {pct: summarize(sim.run(pct, start=a, end=b), sim.tape, a, b) for pct in GRID}
        best = {name: choose(table, cutoff) for name, cutoff in FLOORS.items()}
        for name, pct in best.items():
            plans[name].append((b, c, pct))
        for pct, row in table.items():
            train.append(dict(from_kst=kst(a), until_kst=kst(b), use_until_kst=kst(c), pct=pct,
                              **row, **{f"pick_{k}": v == pct for k, v in best.items()}))
    return train, plans


def week_path(v, ix):
    # Each block is completely described for concatenation by its close, high, low, internal DD.
    out = []
    for i, j in zip(ix, ix[1:]):
        u = v[i:j+1] / v[i]
        out.append((u[-1], max(u), min(u), np.min(u / np.maximum.accumulate(u))))
    return np.array(out)


def splice(weeks, indices):
    n = len(indices)
    nav, peak, floor = np.ones(n), np.ones(n), np.ones(n)
    for k in indices.T:
        end, high, low, local = weeks[k].T
        floor = np.minimum(np.minimum(floor, local), nav * low / peak)
        peak = np.maximum(peak, nav * high)
        nav = nav * end
    return nav - 1., floor - 1.


def paired(clock, start, plan_trades, base_trades):
    a = clock.curve(plan_trades)[0]
    b = clock.curve(base_trades)[0]
    _, _, times = clock.blocks(a, b, start, END)
    ix = (times - JUL) // MIN
    selected, ref = week_path(a, ix), week_path(b, ix)
    n = len(selected)
    # Reconstruction must agree with the original 1-minute path both in wealth and MDD.
    for raw, blocks in ((a, selected), (b, ref)):
        cum, dd = splice(blocks, np.arange(n)[None, :])
        v = raw[ix[0]:ix[-1]+1]
        assert abs(cum[0] - (v[-1] / v[0] - 1)) < 1e-10
        assert abs(dd[0] - (v / np.maximum.accumulate(v) - 1).min()) < 1e-10
    draws = np.random.default_rng(20261214).integers(n, size=(2000, n))
    ret_a, dd_a = splice(selected, draws)
    ret_b, dd_b = splice(ref, draws)
    gap, risk = ret_a - ret_b, dd_a - dd_b
    summary = dict(weeks=n, gap_p025=np.quantile(gap, .025), gap_p975=np.quantile(gap, .975),
                   risk_p025=np.quantile(risk, .025), risk_p975=np.quantile(risk, .975),
                   lower_dd=np.mean(risk > 1e-10),
                   lower_dd_and_half=np.mean((risk > 1e-10) & (ret_a > 0) & (ret_a >= .5 * ret_b)))
    keep = np.array([np.delete(np.arange(n), i) for i in range(n)])
    ret_a, dd_a = splice(selected, keep)
    ret_b, dd_b = splice(ref, keep)
    leave = [dict(removed_from_kst=kst(times[i]), removed_to_kst=kst(times[i+1]),
                  cum=ret_a[i], base_cum=ret_b[i], mdd=dd_a[i], base_mdd=dd_b[i],
                  lower_dd=bool(dd_a[i] > dd_b[i]+1e-10), half=bool(ret_a[i] >= .5*ret_b[i] and ret_a[i] > 0))
             for i in range(n)]
    return summary, leave


def evaluate(sim, out, modes=MODES):
    logs, tests, book, omitted, seqs = [], [], [], [], {}
    for name, spans in CHECKS.items():
        start = spans[0][1]
        records, plans = schedule(sim, spans)
        seqs[name] = plans
        logs.extend(dict(window=name, **row) for row in records)
        for mode in modes:
            base = sim.run(0, mode, start)
            ref = summarize(base, sim.tape, start, END, detailed=True)
            for method, plan in plans.items():
                if mode != "chart" and method != "half":
                    continue
                selected = sim.run(plan, mode, start)
                stats = summarize(selected, sim.tape, start, END, detailed=True)
                common = dict(window=name, mode=mode, method=method)
                label = "|".join(f"{pct:g}" for _, _, pct in plan)
                extra = {}
                if method == "half":
                    extra, leave = paired(sim.clock, start, selected, base)
                    omitted.extend(dict(**common, **x) for x in leave)
                    for group, trades in (("pick", selected), ("none", base)):
                        book.extend(dict(**common, policy=group, **desc(x, sim.tape, mode)) for x in trades)
                passed = (stats["cum"] > 0 and stats["cum"] >= ref["cum"] * .5
                          and stats["mdd"] > ref["mdd"] + 1e-10 and stats["worst"] > ref["worst"] + 1e-10)
                tests.append(dict(**common, selection=label, **stats,
                                  **{"base_" + k: v for k, v in ref.items()}, passed=passed, **extra))
    write(out, "training", logs)
    write(out, "forward", tests)
    write(out, "forward_ledger", book)
    write(out, "omit_week", omitted)
    return seqs
