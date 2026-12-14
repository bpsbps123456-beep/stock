"""Predeclared comparison, train/test splits, and aggregates for the first ten minutes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from signals31 import s, run
from ledger31 import group, validate, Tape, NOW, GRID, TESTS, PRIMARY
from evaluate import average
from sweep23 import curve


def periods(p):
    return dict(
        H2=(p.july, p.t),
        Q3=(p.july, p.oct),
        Q4=(p.oct, p.t),
        **{"Nov+": (p.nov, p.t)},
        Nov=(p.nov, p.dec),
        Dec=(p.dec, p.t),
    )


def stats(paths, lo, hi):
    a = average(paths, lo, hi)
    for k in ("cancelled", "missed", "missing_high", "fills"):
        assert a.pop(k) == 0
    z = slice(lo, hi)
    for key in ("trades", "exits", "eligible", "waits", "bought", "budgets", "reserved", "deployed"):
        a[key] = np.mean([getattr(w, key)[z].sum() for w in paths])
    a["fill_rate"] = a["bought"] / a["waits"] if a["waits"] else 0.0
    a["fill_cash"] = a["deployed"] / a["reserved"] if a["reserved"] else 0.0
    a["spent"] = 1 - (a["reserved"] - a["deployed"]) / a["budgets"] if a["budgets"] else 0.0
    ret, dd = curve(paths, lo, hi)
    for j, (r, d) in enumerate(zip(ret, dd, strict=True), 1):
        a[f"ret{j}"], a[f"dd{j}"] = r, d
    score = ret + dd
    a["score"] = (score.mean() + min(score)) / 2
    return a


def portfolio(paths, lo, hi):
    curves = np.cumprod(1 + np.array([w.krw[lo:hi] for w in paths]), axis=1)
    nav = curves.mean(axis=0)
    return nav / np.r_[1.0, nav[:-1]] - 1


def pick(rows):
    # No arbitrary ranking of start times, no cash/time controls in the selection.
    possible = [x for x in rows if x["name"] in TESTS or x["name"] == NOW]
    best = max(x["score"] for x in possible)
    eligible = [x for x in possible if x["score"] >= best - 0.005 - 1e-12]
    return min(eligible, key=lambda x: (GRID[x["name"]][1], -x["score"], x["name"]))["name"]


def metric(panel, lead):
    out = s.measure(panel, lead, 31)
    print(out["line"], flush=True)
    return out


def bias(daily, p):
    primary = "Op100_50"
    reports = {}
    for mode, frame in daily.items():
        assert frame.shape == (115, 153) and frame.index.is_unique
        short = frame.loc[p.days[p.nov] :]
        reports[mode] = dict(
            h2=metric(frame, primary),
            recent=metric(short, primary),
            h2_fine=s.measure(frame, primary, 31, 0.99),
            recent_best=s.measure(short, (1 + short).prod().idxmax(), 31),
        )
    # Desk +15 min exits are directly comparable with exactly that clock of generation 30.
    prior = s.read("daily_open").set_index("day").filter(regex="_15$")
    assert prior.shape == (115, 170)
    np.testing.assert_allclose(prior["pair5__V1_15"], daily["open"][NOW], rtol=0, atol=1e-10)
    wide = pd.concat([prior, daily["open"].drop(columns=[NOW])], axis=1)
    reports["prior_plus_open"] = metric(wide, primary)
    return reports


def ahead(tape, picks, mode):
    p = tape.p
    common = dict(manual=mode == "manual")
    configs = {
        "rolling": {p.first[m]: picks[m] for m in range(9, 13)},
        "nov_fixed": {p.nov: picks[11]},
        "dec_fixed": {p.dec: picks[12]},
        "dec_now": {p.dec: NOW},
        "baseline": {},
        "half_from_nov": {p.nov: PRIMARY[1]},
        "all_from_nov": {p.nov: PRIMARY[-1]},
        "half_from_dec": {p.dec: PRIMARY[1]},
        "all_from_dec": {p.dec: PRIMARY[-1]},
    }
    for label, schedule in configs.items():
        z = group(tape, **common, schedule=schedule)
        windows = {
            "Sep+": (p.first[9], p.t),
            "Sep": p.months[9],
            "Oct": p.months[10],
            "Q4": (p.oct, p.t),
            "Nov+": (p.nov, p.t),
            "Nov": p.months[11],
            "Dec": p.months[12],
        }
        for tag, (a, b) in windows.items():
            if schedule and a < min(schedule):
                continue
            yield dict(mode=mode, test=label, period=tag, **stats(z, a, b))


def sweep(tape, root):
    p = tape.p
    summary, training, forward, daily, history = [], [], [], {}, []
    choices = {}
    for mode in ("open", "manual"):
        manual = mode == "manual"
        ret = {}
        fit = {m: [] for m in range(9, 13)}
        for case in ("carry", "fresh", "switch"):
            for name in GRID:
                a, n = GRID[name]
                if case == "switch":
                    z = group(tape, manual=manual, schedule={p.nov: name})
                else:
                    z = group(tape, name, manual, scenario="defense" if case == "carry" else p.nov)
                ctx = dict(mode=mode, case=case, name=name, trigger=a, wait=n)
                for label, (lo, hi) in periods(p).items():
                    if case != "carry" and lo < p.nov:
                        continue
                    summary.append(dict(**ctx, period=label, **stats(z, lo, hi)))
                if case == "carry":
                    for m in fit:
                        lo, hi = p.first[m - 2], p.first[m]
                        fit[m].append(
                            dict(
                                mode=mode,
                                month=m,
                                name=name,
                                train_from=p.days[lo],
                                train_to=p.days[hi - 1],
                                **stats(z, lo, hi),
                            )
                        )
                    ret[name] = portfolio(z, p.july, p.t)
                start = p.july if case == "carry" else p.nov
                for i in range(start, p.t):
                    history.append(
                        dict(
                            mode=mode,
                            case=case,
                            name=name,
                            day=p.days[i],
                            r1=z[0].krw[i],
                            r2=z[1].krw[i],
                            r3=z[2].krw[i],
                        )
                    )
            print(mode, case, len(summary), flush=True)
        daily[mode] = pd.DataFrame(ret, index=p.days[p.july :]).rename_axis("day")
        s.src.save(root, "daily_" + mode, daily[mode].reset_index())
        picks = {m: pick(fit[m]) for m in fit}
        choices[mode] = picks
        print(mode, picks, flush=True)
        for m in fit:
            training.extend(dict(**x, chosen=x["name"] == picks[m]) for x in fit[m])
        forward.extend(ahead(tape, picks, mode))
        if manual:
            forward.extend(
                dict(rec, test="transfer_" + rec["test"])
                for rec in ahead(tape, choices["open"], mode)
                if rec["test"] in ("rolling", "nov_fixed", "dec_fixed")
            )
    s.src.save(root, "grid", summary)
    s.src.save(root, "train", training)
    s.src.save(root, "forward", forward)
    s.src.save(root, "history", history)
    s.src.dump(root, "bias", bias(daily, p))


def build(root):
    tape = Tape(s.Environment())
    validate(tape)
    sweep(tape, root)


if __name__ == "__main__":
    run(build)
