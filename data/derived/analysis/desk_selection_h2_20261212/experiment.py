"""Generation 14. Separate training, subsequent tests and ex-post diagnostics."""

from __future__ import annotations
from dataclasses import asdict

import numpy as np
import pandas as pd

from selection import (
    BOOKS,
    CORE,
    FUND_SIZES,
    GEN,
    PERIODS,
    SIZES,
    Spec,
    Features,
    configs,
    dump,
    load,
    save,
    setup,
    volumes,
)
from gbrc import overfit
from engine import run

TIME = Spec("fund", "TIME", "res60", "weekly", 7, "nav")
ROLL = (9, 10, 11, 12)
REFERENCE = dict(all="all_07", switch="switch_07", fund="TIME")


def spans(p):
    return {
        **{k: p.windows[k] for k in PERIODS},
        **{f"fit{m}": (p.first[m - 2], p.first[m]) for m in ROLL},
    }


def summary(row, paths, p, phase_rows):
    """Arithmetic mean and minimum of phase results. Never select a phase."""
    returns = np.array([x.krw for x in paths])
    dollar = np.array([x.usd for x in paths])
    turn = np.array([x.turn for x in paths])
    assert np.isfinite(returns[:, p.july :]).all()
    phases = [dict(name=row["name"], phase=q) for q in range(len(paths))]
    row["events"] = sum(len(a.events) for a in paths)
    row["phases"] = len(paths)
    for k, (lo, hi) in spans(p).items():
        nav = np.cumprod(1 + returns[:, lo:hi], axis=1)
        peak = np.maximum(1, np.maximum.accumulate(nav, axis=1))
        ret, dd = nav[:, -1] - 1, (nav / peak - 1).min(axis=1)
        score = ret + dd
        row[k + "_score"] = float((score.mean() + score.min()) / 2)
        row[k + "_turn"] = float(turn[:, lo:hi].sum(axis=1).mean())
        if k in PERIODS:
            row[k] = float(ret.mean())
            row[k + "_dd"] = float(dd.mean())
            row[k + "_min"] = float(ret.min())
            row[k + "_worst"] = float(dd.min())
            row[k + "_usd"] = float(np.prod(1 + dollar[:, lo:hi], axis=1).mean() - 1)
            for r, ri, di in zip(phases, ret, dd):
                r[k], r[k + "_dd"] = ri, di
    phase_rows.extend(phases)
    # One column per configuration for overfit tests. Equal initial capital per
    # phase on July 1, drifting afterwards. No rebalancing between phases.
    nav = np.cumprod(1 + returns[:, p.july :], axis=1).mean(axis=0)
    return nav / np.r_[1.0, nav[:-1]] - 1


def neighborhood(a):
    universe = FUND_SIZES if a.role == "fund" else SIZES
    k = universe.index(a.n)
    if k == 0 or k == len(universe) - 1 or not 4 <= a.n <= 20:
        return None
    return tuple(a.resize(n).key().name for n in universe[k - 1 : k + 2])


def pick(frame, period):
    """The only selection inputs are scores and turnover in the specified prefix."""
    s = frame[period + "_score"].to_dict()
    t = frame[period + "_turn"].to_dict()
    eligible = {}
    for label in s:
        peers = neighborhood(Spec.parse(label))
        if peers:
            eligible[label] = peers

    def key(a):
        # Suppress floating-point artifacts in score ties.
        return (-round(min(s[k] for k in eligible[a]), 12), round(t[a], 12), a)

    win = min(eligible, key=key)
    raw = min(s, key=lambda a: (-round(s[a], 12), round(t[a], 12), a))
    return dict(
        chosen=win,
        score=min(s[k] for k in eligible[win]),
        neighbors=eligible[win],
        values=[s[k] for k in eligible[win]],
        eligible=len(eligible),
        raw=raw,
    )


def decisions(frame, p):
    result = {}
    for role in BOOKS:
        one = frame[frame.role == role]
        result[role] = {}
        for k, (lo, hi) in spans(p).items():
            if k not in ("Q3", "Q4") and not k.startswith("fit"):
                continue
            record = pick(one, k)
            record["from"] = p.days[lo]
            record["until"] = p.days[hi - 1]
            record["next"] = p.days[hi] if hi < p.t else None
            result[role][k] = record
    return result


def multiple(frame, daily, picks):
    results = {}
    for group, sub in {
        "total": frame,
        **{k: frame[frame.role == k] for k in BOOKS},
        "core": frame[frame.rule.isin(CORE)],
        "extra": frame[(frame.role != "fund") & ~frame.rule.isin(CORE)],
    }.items():
        name = picks[group if group in BOOKS else "all"]["Q3"]["chosen"]
        if name not in sub.index:
            name = volumes(14).name if group == "extra" else volumes(7).name
        data = daily.loc[:, sub.index].to_numpy()
        line = overfit.report_line(data, sub.index.get_loc(name), GEN)
        results[group] = dict(name=name, report=line)
        print(group, name, line, flush=True)
    return results


def experiment(x):
    p = x.p
    rows, phases, series = [], [], {}
    for i, a in enumerate(configs()):
        paths = [run(p, x.plan(a, q)) for q in range(a.phases)]
        row = dict(name=a.name, **asdict(a))
        series[a.name] = summary(row, paths, p, phases)
        rows.append(row)
        if (i + 1) % 400 == 0:
            print(i + 1, a.name, flush=True)
    assert len(series) == len(rows) == 3814
    daily = pd.DataFrame(series, index=p.days[p.july :])
    frame = pd.DataFrame(rows).set_index("name", drop=False)
    picks = decisions(frame, p)
    for role in BOOKS:
        print(role, [a["chosen"] for k, a in picks[role].items() if k != "Q4"], flush=True)
    save("grid", rows)
    save("phase", phases)
    save("daily", daily.rename_axis("day").reset_index())
    dump("picks", picks)
    dump("overfit", multiple(frame, daily, picks))
    coef = [
        dict(
            day=p.days[i],
            pool=pool,
            **dict(zip([s for f, s in x.scores if f == pool and s != "learn"], w[i])),
        )
        for pool, w in x.weights.items()
        for i in range(p.july - 1, p.t)
    ]
    save("ridge", coef)


def splice(p, schedule):
    """At each model switch copy the shadow account's prior close if no override."""
    ans = {}
    prev = None
    for m, (model, src) in sorted(schedule.items()):
        lo, hi = p.months[m]
        if model != prev and lo not in src:
            before = {i: w for i, w in src.items() if i < lo}
            ans[lo] = run(p, before, detail=True).holdings[lo - 1]
        ans.update({i: w for i, w in src.items() if lo <= i < hi})
        prev = model
    return ans


def rolling(x, role, picks, phase):
    schedule = {}
    for m in ROLL:
        a = Spec.parse(picks[role][f"fit{m}"]["chosen"])
        schedule[m] = (a.name, x.plan(a, phase % a.phases))
    return splice(x.p, schedule)


def designs():
    picks = load("picks")
    cases = {}
    for role in BOOKS[:2]:
        for n in SIZES:
            cases[f"{role}_{n:02d}"] = volumes(n, role)
        for n in (5, 6, 7, 8, 10, 14):
            cases[f"{role}_risk{n}"] = volumes(n, role, "risk")
        for score, rule in [
            ("rv", "buffer"),
            ("rv", "reset"),
            ("rv", "free"),
            ("rv", "decor"),
            ("pulse", "buffer"),
            ("repeat", "buffer"),
            ("strong", "reset"),
        ]:
            for n in (5, 7, 14):
                cases[f"{role}_{score}_{rule}{n}"] = Spec(role, "large", score, rule, n)
        cases[role + "_strong4"] = Spec(role, "broad", "strong", "reset", 4)
    for role in BOOKS:
        cases[role + "_q3"] = Spec.parse(picks[role]["Q3"]["chosen"])
    for f in ("TIME", "KoAct", "Union"):
        cases[f] = Spec("fund", f, "res60", "weekly", 7, "nav")
        cases[f + "_down"] = Spec("fund", f, "down60", "daily", 5, "eq")
    return cases


def independent(p):
    return sorted({p.oct, p.nov, p.dec, *range(p.windows["Nov20"][0], p.t - 2)})


def focus_starts(cases):
    core = (
        "all_07",
        "all_14",
        "all_21",
        "all_35",
        "all_q3",
        "switch_q3",
        "fund_q3",
        "TIME",
        "all_risk5",
        "all_risk6",
        "all_risk7",
        "all_risk8",
        "all_pulse_buffer5",
        "all_repeat_buffer5",
        "all_strong4",
        "switch_07",
        "switch_14",
    )
    return {name: cases[name] for name in core}


def focused(x, with_starts=False):
    p = x.p
    picks = load("picks")
    plans = {
        (k, 0, 0): v
        for k, v in {
            "desk": p.old,
            "monthly": p.control("20s"),
            "old30": p.control("30l", True),
            **{k: p.control(k) for k in ("SPY", "RSP", "USMV", "cash", "QQQ")},
            **{f"switch_{k}": p.control(k, True) for k in ("SPY", "RSP", "USMV", "cash")},
        }.items()
    }
    cases = designs()
    for name, a in cases.items():
        for q in range(a.phases):
            plans[name, 0, q] = x.plan(a, q)
    plans["TIME_actual", 0, 0] = plans["TIME", 0, 0]
    for role in BOOKS:
        for q in range(5):
            plans[role + "_rolling", 0, q] = rolling(x, role, picks, q)
    if with_starts:
        for start in independent(p):
            for name, a in focus_starts(cases).items():
                for q in range(a.phases):
                    plans[name, start, q] = x.plan(a, q, start)
            plans["monthly", start, 0] = p.fresh("old", start)
            if start >= p.windows["Nov20"][0]:
                plans["available", start, 0] = p.fresh("late" if start < p.late else "old", start)
                plans["keep", start, 0] = p.fresh("keep", start)
            for k in ("USMV", "SPY", "cash"):
                plans[k, start, 0] = p.control(k, start=start)
    return plans


if __name__ == "__main__":
    experiment(Features(setup()))
