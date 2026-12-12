"""Predeclared full grid, front-to-back comparisons and rolling replay."""

from __future__ import annotations
from dataclasses import dataclass
import json
import numpy as np
import pandas as pd

from market import Market, Attack, CURRENT, HERE
from exits import paths, HOLD, ATTACK_RULES, grid, check
from engine import stats, run
from gbrc import overfit


def save(rows, name):
    df = pd.DataFrame(rows)
    num = df.select_dtypes(include=[np.number]).columns
    for k in num:
        df.loc[df[k].abs() < 1e-11, k] = 0
    df.to_csv(HERE / (name + ".csv"), index=False, float_format="%.10g", lineterminator="\n")


def combined(sims, lo, hi=None, metric="krw"):
    # Equal initial capital across activation times, no implicit daily rebalancing.
    nav = np.mean([np.cumprod(1 + getattr(x, metric)[lo:hi]) for x in sims], axis=0)
    return nav / np.r_[1.0, nav[:-1]] - 1


def result(sims, lo, hi):
    a = np.array([stats(x.krw[lo:hi]) for x in sims])
    ret, mdd = a.T
    net = a.sum(axis=1)
    return dict(
        ret=ret.mean(),
        dd=mdd.mean(),
        low=ret.min(),
        worst=mdd.min(),
        score=(net.mean() + net.min()) / 2,
        turn=np.mean([x.turn[lo:hi].sum() for x in sims]),
        exposure=np.mean([x.exposure[lo:hi].mean() for x in sims]),
        usd=np.mean([stats(x.usd[lo:hi])[0] for x in sims]),
    )


def compact(p, sims):
    row = {}
    for name, (lo, hi) in p.windows.items():
        g = result(sims, lo, hi)
        cols = ["ret", "dd"]
        if name in ("H2", "Q3", "Q4", "Nov+", "Dec"):
            cols = list(g)
        row.update({name + "_" + k: g[k] for k in cols})
    return row


@dataclass
class Item:
    key: str
    name: str
    rule: object
    sims: list


def rank(items, lo, hi):
    scores = {}
    for label, z in items.items():
        row = result(z.sims, lo, hi)
        scores[label] = (-round(row["score"], 12), round(row["turn"], 10))
    return sorted(items, key=lambda k: scores[k])


def activation(p, items):
    keys = list(items)
    matrix = np.column_stack([combined(items[k].sims, p.july) for k in keys])
    assert np.isfinite(matrix).all()
    chosen = rank(items, p.july, p.oct)[0]
    return matrix, keys, chosen


def choose(p, items):
    choices = {}
    for m in (9, 10, 11, 12):
        choices[m] = rank(items, p.first[m - 2], p.first[m])[0]
    return choices


def rolling(p, a, items, choices, kind):
    """The simulated account carries its own cash, basis, FX and overnight P&L."""
    start = p.first[9]
    schedule, plan = {}, {}
    last = None
    if kind != "attack":
        plan = p.both[kind]
    for m, label in choices.items():
        pick = items[label]
        lo, hi = p.months[m]
        if last is None or pick.rule != last.rule:
            schedule[lo] = pick.rule
        if kind == "attack":
            orders = a.plan(pick.name)
            if lo not in orders and (last is None or pick.name != last.name):
                plan[lo] = run(p, orders, detail=True).holdings[lo - 1]
            plan.update({i: w for i, w in orders.items() if lo <= i < hi})
        last = pick
    return paths(p, plan, HOLD, start_exit=start, schedule=schedule, detail=True)


def families(p, a):
    rules = grid()
    groups = {}
    for tag, plan in p.both.items():
        groups[tag] = {k: Item(k, tag, r, paths(p, plan, r)) for k, r in rules.items()}
    group = {}
    for name in a.names():
        for r in ATTACK_RULES:
            key = name + "." + r.label
            group[key] = Item(key, name, r, paths(p, a.plan(name), r))
    groups["attack"] = group
    return groups


def calc(p, a):
    print("start", p.digest, p.nb, p.nd, "target parity", a.check(), flush=True)
    check(p)
    groups = families(p, a)
    grids, rolling_rows, opt, selected, matrices = [], [], {}, {}, {}
    panel = {}
    for kind, items in groups.items():
        matrix, keys, chosen = activation(p, items)
        matrices[kind] = matrix
        selected[kind] = chosen
        order = rank(items, p.july, p.oct)
        choices = choose(p, items)
        for label, item in items.items():
            grids.append(
                dict(
                    model=kind,
                    id=label,
                    rank_q3=order.index(label) + 1,
                    missing=max(x.missing.sum() for x in item.sims),
                    **compact(p, item.sims),
                )
            )
            panel[kind + "|" + label] = combined(item.sims, p.july)
        roll = rolling(p, a, items, choices, kind)
        for m in choices:
            lo, hi = p.months[m]
            rolling_rows.append(
                dict(
                    model=kind,
                    month=m,
                    selected=choices[m],
                    train=round(result(items[choices[m]].sims, p.first[m - 2], lo)["score"], 10),
                    **result(roll, lo, hi),
                )
            )
        for w in ("Sep+", "Q4", "Nov+", "Dec"):
            rolling_rows.append(
                dict(model=kind, month=w, selected="rolling", **result(roll, *p.windows[w]))
            )
        print(
            kind,
            len(items),
            chosen,
            "rolling",
            choices,
            "Q4",
            round(result(roll, p.oct, p.t)["ret"], 4),
            flush=True,
        )
        if len(keys) > 100:
            opt[kind] = overfit.report_line(matrix, keys.index(chosen), 11)
    exit_grid = np.column_stack((matrices["old"], matrices["volume"]))
    for k, name in enumerate(p.both):
        idx = len(groups[name]) * k + list(groups[name]).index(selected[name])
        opt[name] = overfit.report_line(exit_grid, idx, 11)
    merged = np.column_stack(list(matrices.values()))
    for model, group in groups.items():
        idx = list(panel).index(model + "|" + selected[model])
        opt["all_" + model] = overfit.report_line(merged, idx, 11)
    print(opt, flush=True)
    save(grids, "grid")
    save(rolling_rows, "rolling")
    save(pd.DataFrame(panel, index=p.days[p.july :]).reset_index(names="day"), "grid_daily")
    (HERE / "selection.json").write_bytes(
        (
            json.dumps(
                dict(hash=p.digest, picks=selected, diagnostics=opt), ensure_ascii=False, indent=2
            )
            + "\n"
        ).encode()
    )
    return groups, selected


def parity_phase(p, a, groups, selected):
    rows, impacts = [], []
    for name, z in groups["attack"].items():
        for phase in range(5):
            plan = a.plan(z.name, phase)
            sim = z.sims if phase == 0 else paths(p, plan, z.rule)
            fields = {}
            for w in ("Q3", "Q4", "H2", "Nov+", "Dec"):
                lo, hi = p.windows[w]
                outcomes = np.array([stats(x.krw[lo:hi]) for x in sim])
                fields.update(
                    {
                        w + "_ret": outcomes[:, 0].mean(),
                        w + "_dd": outcomes[:, 1].mean(),
                        w + "_low": outcomes[:, 0].min(),
                    }
                )
            rows.append(
                dict(
                    id=name,
                    phase=phase,
                    trades=len(plan),
                    missing=max(x.missing.sum() for x in sim),
                    **fields,
                )
            )
    save(rows, "phase")
    # Pair one selected attack with both desks. Hold the other component constant.
    for kind in p.both:
        cand = groups["attack"][selected["attack"]]
        chosen = groups[kind][selected[kind]].rule
        for name in dict.fromkeys([CURRENT, cand.name]):
            plan = a.switched(kind, name)
            for code, off, defense in [
                ("hold", HOLD, HOLD),
                ("exit_only", cand.rule, HOLD),
                ("desk", chosen, chosen),
                ("combine", cand.rule, chosen),
            ]:
                sch = {}
                for i in range(p.initial, p.t):
                    if i == p.initial or p.off[i] != p.off[i - 1]:
                        sch[i] = defense if p.off[i] else off
                sims = paths(p, plan, HOLD, schedule=sch)
                impacts.append(
                    dict(
                        model=kind,
                        attack=name,
                        scenario=code,
                        risk_on=off.label,
                        risk_off=defense.label,
                        **compact(p, sims),
                    )
                )
    save(impacts, "combination")


def main():
    from observations import attach
    from limit_proof import AUDIT, LOCK
    from starts import LOCK as STARTS, evaluate
    from remainder import run_check, LEDGER
    from gbrc import manifest
    from robustness import analyze
    from inference import bootstrap
    from hours import LOCK as HOURS, compare as trading_hours

    for f in (LOCK, AUDIT, STARTS, LEDGER, HOURS):
        manifest.verify(f)
    p = attach(Market())
    a = Attack(p)
    groups, selected = calc(p, a)
    parity_phase(p, a, groups, selected)
    analyze(p)
    run_check(p)
    evaluate(p)
    bootstrap(p)
    trading_hours(p)


if __name__ == "__main__":
    main()
