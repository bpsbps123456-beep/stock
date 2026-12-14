"""Alternative entry dates and execution tests for the requested two-rule decisions."""

from __future__ import annotations
from bisect import bisect_right
import copy
from itertools import product
import source27 as f
import numpy as np
import pandas as pd
from replay27 import summary, FIELDS
from overlay23 import Environment, paths, play
from clock27 import Calendar, compact
from sweep23 import stats
from controls23 import attach_windows
from range23 import delayed


class StickyPlan(dict):
    """A zero target keeps cash reserved until membership first drops the sold security."""

    def __init__(self, plan, off, seq):
        super().__init__(plan)
        self.off = off
        self.seq = seq
        self.times = [i for i, s in seq]
        self.blocked = set()

    def get(self, i, default=None):
        row = super().get(i, default)
        if not self.off[i]:
            self.blocked.clear()
        if row is None:
            return row
        self.blocked.intersection_update(row)
        if self.blocked:
            return {j: 0.0 if j in self.blocked else weight for j, weight in row.items()}
        return row

    def accepted(self, i, j, m, price):
        pos = bisect_right(self.times, i) - 1
        assert pos >= 0 and j not in self.blocked
        if self.seq[pos][1] == "K8":
            self.blocked.add(j)
        return True


def sticky(e, m, program, mode):
    book = []
    for clock in f.src.CLOCKS:
        q = clock if mode == "quote" else None
        source, events = e.orders(m, "defense", q)
        z = StickyPlan(source, e.p.off, program)
        env = copy.copy(e)
        env.cache = {(m, "defense", q): (z, events)}
        result = play(
            env,
            m,
            "defense",
            "hold",
            clock,
            mode,
            schedule=dict(program),
            proof=z.accepted,
            audit=True,
        )
        book.append(result)
    return book


def next_plan(e, m, obs):
    events = e.plan(m, "defense")
    choices = {}
    for i, s in obs:
        event = next((d for d in events if d >= i), None)
        if event is not None:
            choices[event] = s
    return compact(choices.items())


def signed_steps(e, case, plan):
    if case == "lag":
        return tuple((i + 1, s) for i, s in plan.program if i + 1 < e.p.t)
    if case == "next":
        return next_plan(e, plan.model, plan.observations)
    return plan.program


def account(e, lag, case, m, mode, seq):
    p = e.p
    if case == "sticky":
        return sticky(e, m, seq, mode)
    env = lag if case == "lag" else e
    label = p.nov if case == "fresh" else "defense"
    tape = (
        "open"
        if case == "lag"
        else ("qstrict" if mode == "quote" else "strict")
        if case == "strict"
        else mode
    )
    omit = None
    if case == "omit":
        omit = {(i, p.id[s]) for i, s in product(range(p.nov, p.t), ("NVDA", "FFIV"))}
    return paths(env, m, label, "hold", tape, schedule=dict(seq), omit=omit, audit=True)


def build(root):
    """Challenge the calendar choices without fitting any settings to the challenges."""
    e = Environment()
    p = e.p
    lag, wanted = delayed(e)
    attach_windows(lag, wanted, "lag_windows")
    c = Calendar(p)
    regular = [*c.fixed(), *c.calendar(groups=f.KEYS)]
    new = [*c.fixed(p.nov), *c.calendar(start=p.nov)]
    details = []
    memory = {}
    for case in ("enable", "fresh", "lag", "strict", "next", "sticky", "omit"):
        plans = new if case in ("enable", "fresh") else regular
        periods = (
            ("Nov+", "Nov", "Dec")
            if case in ("enable", "fresh", "omit")
            else ("Q4", "Nov+", "Nov", "Dec")
        )
        for a in plans:
            seq = signed_steps(e, case, a)
            for mode in ("lag",) if case == "lag" else f.MODES:
                key = case, a.model, mode, seq
                if key not in memory:
                    book = account(e, lag, case, a.model, mode, seq)
                    measures = {}
                    for period in periods:
                        row = stats(book, *p.windows[period])
                        measures[period] = {k: row[k] for k in FIELDS}
                    memory[key] = measures
                for period, v in memory[key].items():
                    details.append(
                        dict(case=case, mode=mode, code=a.code, phase=a.phase, period=period, **v)
                    )
        print(case, len(memory), len(details), flush=True)
    frame = pd.DataFrame(details)
    out = []
    for (case, mode, code, period), part in frame.groupby(
        ["case", "mode", "code", "period"], sort=False
    ):
        m, g, look, k = code.split(".")
        out.append(
            dict(
                case=case,
                mode=mode,
                model=m,
                pool=g,
                every=k,
                code=code,
                period=period,
                **summary(part),
            )
        )
    a = f.save(root, "sensitivity", out)
    f.save(root, "sensitivity_phases", frame[frame.period.eq("Nov+")])
    fixed = a[a.pool.eq("fixed")]
    hits = 0
    for mode in f.MODES:
        baseline = f.src.read("grid_" + mode)
        for r in fixed[
            (fixed["mode"] == mode)
            & fixed.period.eq("Nov+")
            & fixed.case.isin(["enable", "fresh", "sticky", "next"])
        ].itertuples():
            case = {"next": "defense", "sticky": "defense"}.get(r.case, r.case)
            period = "new11" if r.case == "fresh" else "Nov+"
            prior = baseline[
                (baseline.case == case)
                & (baseline.period == period)
                & (baseline.model == r.model)
                & (baseline.rule == r.every)
            ]
            assert len(prior) == 1
            np.testing.assert_allclose(
                prior[["ret", "dd", "turn", "exits"]].to_numpy()[0],
                [r.ret, r.dd, r.turn, r.exits],
                atol=1e-10,
                rtol=1e-10,
            )
            hits += 1
    ref = f.src.read("levels")
    for r in ref[
        (ref["mode"] == "lag") & (ref.ratio == 1) & ref.period.eq("Nov+") & ref.model.isin(f.MODELS)
    ].itertuples():
        prior = fixed[
            (fixed["mode"] == "lag")
            & fixed.period.eq("Nov+")
            & fixed.model.eq(r.model)
            & fixed.every.eq(r.rule)
        ]
        assert len(prior) == 1 and abs(prior.ret.item() - r.ret) < 1e-10
        hits += 1
    print("Exact controls", hits)
    print(
        a[a.period.eq("Nov+") & a.pool.isin(["dual", "special"])]
        .pivot(index=["case", "mode", "model", "pool"], columns="every", values="ret")
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    f.run(build)
