"""Perturb fixed thresholds symmetrically. No search for another winner."""

from __future__ import annotations
import copy
from collections import defaultdict
from dataclasses import replace
import sys
import source23 as src
import numpy as np
import pandas as pd
from rules23 import RULES
from controls23 import attach_windows, pull_windows, CONTROLS
from overlay23 import Environment, paths
from engine import run
from review23 import daily, mixed
from bias23 import base, prior_union, measure
from sweep23 import stats, command, TOL

LOCK = src.HERE / "range_manifest.json"
CENTERS = {"pair5": ("R2", "V1"), "sector8": ("R8",), "sector5": ("K8", "L8", "V2")}
RATIOS = tuple(k / 16 for k in range(12, 21))
GEN = 25


def seal(write=False):
    if not write and not LOCK.exists():
        raise FileNotFoundError(LOCK)
    assert src.lock() == "7497e87e67a8"
    return src.h.seal(
        LOCK,
        {
            src.BASE,
            src.DEF / "lag.csv",
            *(
                src.HERE / name
                for name in (
                    "RANGE.md",
                    "lag_windows.csv",
                    "defense_open.csv",
                    "control_defense_open.csv",
                    "controls_manifest.json",
                    "controls23.py",
                    "grid_open.csv",
                    "grid_quote.csv",
                    "calendar.csv",
                )
            ),
        },
        "Gen 25. Symmetric threshold checks and missing regular-minute windows for the prior delayed-order control. No optimization.",
    )


def delayed(e):
    p = e.p
    lag = copy.copy(e)
    lag.p = copy.copy(p)
    lag.p.off = np.r_[False, p.off[:-1]]
    lag.lookup = {}
    lag.cache = {}
    lag.first = e.first.copy()
    lag.tape = e.tape.copy()
    wanted = defaultdict(set)
    for model in src.SPECS:
        plan = {i + 1: w for i, w in e.plan(model, "defense").items() if i + 1 < p.t}
        lag.lookup[model, "defense"] = plan
        book = run(lag.p, plan, detail=True)
        for i, held in book.holdings.items():
            if i >= p.july and lag.p.off[i]:
                wanted[i].update(j for j in held if (i, j) not in lag.first)
    return lag, {i: v for i, v in wanted.items() if v}


def collect():
    if not LOCK.exists():
        lag, wanted = delayed(Environment())
        pull_windows(lag.p, wanted, "lag_windows")
    print(seal(True))


def bias(root, p, samples, extra):
    days = p.days[p.july :]
    matrix = pd.DataFrame(samples, index=days)
    assert matrix.shape == (115, 54)
    lead = "sector5__K8"
    prior = prior_union(base(), mixed(daily("defense", "open")), src.SPECS)
    prior = prior_union(prior, mixed(daily("defense", "open", True)), CONTROLS)
    for x in set(matrix) - set(extra):
        np.testing.assert_allclose(prior[x], matrix[x], atol=1e-10, rtol=1e-10)
    total = pd.concat([prior, matrix[extra]], axis=1)
    assert total.columns.is_unique and len(total.columns) == 9896 + len(extra)
    both = src.reg.g.sw.describe(total, total, GEN, lead, {lead: matrix[lead]})
    report = dict(
        this=measure(matrix, lead, GEN),
        defense=measure(matrix[p.off[p.july :]], lead, GEN),
        combined=both["combined"],
        distinct=both["distinct"],
        new=len(extra),
    )
    print(report["this"]["line"], report["defense"]["line"], len(extra), flush=True)
    src.dump(root, "bias25", report)


def build(root):
    print("range", seal(), flush=True)
    e = Environment()
    p = e.p
    lag, wanted = delayed(e)
    attach_windows(lag, wanted, "lag_windows")
    rows = []
    daily_open = {}
    extra = []
    periods = ("H2", "Q3", "Q4", "Nov+", "Nov", "Dec")
    existing = src.read("lag", src.DEF).set_index(["name", "period"])
    registered = set(RULES)
    for mode in ("open", "quote", "lag"):
        engine = lag if mode == "lag" else e
        pricing = "open" if mode == "lag" else mode
        if mode != "lag":
            z = (
                src.read("grid_" + mode)
                .query("case=='defense'")
                .set_index(["model", "rule", "period"])
            )
        for model, centers in CENTERS.items():
            hold = paths(engine, model, "defense", "hold", pricing)
            control = {key: stats(hold, *p.windows[key]) for key in periods}
            for key in periods:
                a = (
                    existing.loc[(src.SPECS[model], key)]
                    if mode == "lag"
                    else z.loc[(model, "hold", key)]
                )
                for attr in ("ret", "dd", "turn", "usd"):
                    assert abs(control[key][attr] - a[attr]) < 1e-9, (model, key, mode, attr)
            for center in centers:
                seed = RULES[center]
                for ratio in RATIOS:
                    r = replace(seed, level=ratio * seed.level)
                    assert RULES.setdefault(r.name, r) == r
                    book = paths(engine, model, "defense", r.name, pricing)
                    if mode == "open":
                        k = model + "__" + r.name
                        daily_open[k] = src.reg.g.rp.l.mixed(book, p.july, p.t)
                        if r.name not in registered:
                            extra.append(k)
                    for key in periods:
                        base_row = control[key]
                        point = stats(book, *p.windows[key])
                        if r.name in registered and mode != "lag":
                            old = z.loc[(model, r.name, key)]
                            assert (
                                abs(old.ret - point["ret"]) < 1e-10
                                and abs(old.dd - point["dd"]) < 1e-10
                            )
                        rows.append(
                            dict(
                                model=model,
                                mode=mode,
                                period=key,
                                center=center,
                                ratio=ratio,
                                rule=r.name,
                                level=r.level,
                                original=base_row["ret"],
                                base_dd=base_row["dd"],
                                edge=point["ret"] - base_row["ret"],
                                safer=point["dd"] - base_row["dd"],
                                **point,
                            )
                        )
    t = src.save(root, "levels", rows)
    a = t.assign(ahead=t.edge > TOL, joint=(t.edge > TOL) & (t.safer >= -TOL))
    s = a.groupby(["model", "mode", "period", "center"], as_index=False, sort=False).agg(
        n=("edge", "size"),
        ahead=("ahead", "sum"),
        joint=("joint", "sum"),
        lowest=("edge", "min"),
        mean=("edge", "mean"),
        median=("edge", "median"),
        best=("edge", "max"),
    )
    src.save(root, "level_summary", s)
    print(s.loc[s.period.eq("Nov+")].round(4).to_string(index=False), flush=True)
    bias(root, p, daily_open, extra)


if __name__ == "__main__":
    if sys.argv[1:] == ["--collect"]:
        collect()
    else:
        command(__doc__, build)
