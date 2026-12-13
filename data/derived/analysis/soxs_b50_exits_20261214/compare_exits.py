"""Prespecified screening and walk-forward selection for SOXS adaptive exits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from exits import EPS, FAMILIES, GRID, HERE, RULE, WINDOWS, days, kst, summarize, tradable
from verification import study
from focus import passed
from forward import CHECKS
from gbrc import overfit
from outputs import write

GROUPS = FAMILIES + ("all",)
RISK = ("mdd", "worst", "cum")
COUNT = ("n", "pending", "tp", "turns", "stops", "actions")
SUMMARY = COUNT + ("cum", "mdd", "worst", "closed_mdd", "worst5", "cost10", "cost25")
SCOPES = ("h2", "q4", "nov", "recent", "m12")


def stats(book, m, a, b, detail=False):
    s = summarize(book, m, a, b, detailed=detail)
    done = [q for q in book if q.exit <= b]
    rs = np.array([1.0 + q.ret(m, b) for q in done])
    closed = np.r_[1.0, rs.cumprod()]
    turns = [q for q in done if q.why == "turn"]
    s.update(
        turns=len(turns),
        actions=len(turns) + s["stops"],
        out_kst_turns=sum(not tradable(q.exit) for q in turns),
        outside_turns=sum(not m.rth[q.bar] for q in turns),
        tightened=sum(q.level > 0 and q.why == "stop" for q in done),
        gap_stops=sum(q.why == "stop" and q.ret(m, b) < -q.width / 100 - EPS for q in done),
        closed_mdd=(closed / np.maximum.accumulate(closed)).min() - 1,
        worst5=(
            np.lib.stride_tricks.sliding_window_view(rs, 5).prod(axis=1).min() - 1
            if len(rs) >= 5
            else np.nan
        ),
    )
    return s


def pick(table, group, minimum):
    floor = 0.5 * table["F0"]["cum"]
    pool = {}
    for code, s in table.items():
        family = RULE[code].family
        if family == "fixed" or group not in (family, "all"):
            continue
        if (
            s["n"] - s["pending"] >= 5
            and s["actions"] >= minimum
            and s["cum"] > 0
            and s["cum"] >= floor
        ):
            pool[code] = tuple(round(float(s[k]), 12) for k in RISK)
    if not pool:
        return "F0", 0, 0
    best = max(pool, key=pool.get)
    return best, len(pool), sum(v == pool[best] for v in pool.values())


def training(sim, out):
    data, selected, plans = [], [], {}
    for window, spans in CHECKS.items():
        for a, b, c in spans:
            common = dict(window=window, from_kst=kst(a), until_kst=kst(b), apply_until_kst=kst(c))
            table = {name: stats(sim.run(name, start=a, end=b), sim.tape, a, b) for name in RULE}
            for code, row in table.items():
                data.append(
                    dict(
                        **common,
                        code=code,
                        family=RULE[code].family,
                        **{k: row[k] for k in SUMMARY},
                    )
                )
            for minimum in (0, 3):
                for family in GROUPS:
                    code, eligible, tied = pick(table, family, minimum)
                    plans.setdefault((window, family, minimum), []).append((b, c, code))
                    row = table[code]
                    selected.append(
                        dict(
                            **common,
                            family=family,
                            minimum=minimum,
                            code=code,
                            eligible=eligible,
                            tied=tied,
                            **{k: row[k] for k in SUMMARY},
                        )
                    )
            print(
                "훈련 끝", window, kst(b), [plans[window, g, 0][-1][-1] for g in GROUPS], flush=True
            )
    write(out, "training", data)
    write(out, "choices", selected)
    return plans


def base_diff(s, ref, eight):
    return dict(
        base_cum=ref["cum"],
        base_mdd=ref["mdd"],
        base_worst=ref["worst"],
        keep_half=s["cum"] > 0 and s["cum"] >= 0.5 * ref["cum"],
        pass_base=passed(s, ref),
        pass_eight=passed(s, eight),
        beats_eight=(
            s["cum"] > eight["cum"] + EPS
            and s["mdd"] > eight["mdd"] + EPS
            and s["worst"] >= eight["worst"] - EPS
        ),
    )


def validate(sim, plans, out):
    tests = []
    for (window, group, minimum), plan in plans.items():
        a, b = plan[0][0], plan[-1][1]
        ref, eight, test = [
            stats(sim.run(p, start=a, end=b), sim.tape, a, b, True) for p in ("F0", "F8", plan)
        ]
        tests.append(
            dict(
                window=window,
                family=group,
                minimum=minimum,
                code="|".join(p[-1] for p in plan),
                **test,
                **base_diff(test, ref, eight),
            )
        )
    write(out, "validation", tests)


def grid_stats(sim, sessions, ix, out):
    """Each start is flat. Daily diagnostic paths, in contrast, carry through boundaries."""
    records, daily = [], {}
    by_window = {}
    for w, (a, b) in WINDOWS.items():
        by_window[w] = [
            stats(sim.run(code, start=a, end=b), sim.tape, a, b) for code in ("F0", "F8")
        ]
    for pos, (code, p) in enumerate(RULE.items()):
        all_trades = sim.run(code)
        nav = sim.clock.curve(all_trades)[0]
        daily[code] = nav[ix[1:]] / nav[ix[:-1]] - 1
        for window, (a, b) in WINDOWS.items():
            book = all_trades if window == "h2" else sim.run(code, start=a, end=b)
            s = stats(book, sim.tape, a, b)
            if window == "h2":
                assert abs(nav[-1] - 1.0 - s["cum"]) < EPS
                assert abs((nav / np.maximum.accumulate(nav)).min() - 1 - s["mdd"]) < EPS
            records.append(
                dict(
                    code=code,
                    family=p.family,
                    window=window,
                    **s,
                    **base_diff(s, *by_window[window]),
                )
            )
        if (pos + 1) % 200 == 0:
            print("집계", pos + 1, flush=True)
    table = pd.DataFrame(records)
    write(out, "grid", table)
    frame = pd.DataFrame(daily, index=sessions)
    frame.to_csv(
        out / "daily.csv", lineterminator="\n", float_format="%.17g", index_label="session"
    )
    np.testing.assert_array_equal(
        frame, pd.read_csv(out / "daily.csv", index_col=0, float_precision="round_trip")
    )
    return table, frame


def ranking(table):
    """Descriptive only, never fed into the forward plan."""
    results = []
    for window in WINDOWS:
        part = table[(table.window == window) & (table.family != "fixed")]
        for group in GROUPS:
            sub = part if group == "all" else part[part.family == group]
            active = sub[sub.actions > 0]
            for name, data, rank in (
                ("return", active, ["cum", "mdd", "worst"]),
                ("drawdown", active, list(RISK)),
                ("half", active[active.keep_half], list(RISK)),
                ("protected", active[active.pass_base], list(RISK)),
            ):
                summary = dict(
                    family=group,
                    window=window,
                    metric=name,
                    total=len(sub),
                    active=len(active),
                    eligible=len(data),
                )
                if len(data):
                    rounded = data[rank].round(12)
                    top = rounded.sort_values(rank, ascending=False, kind="stable").index[0]
                    winner = data.loc[top]
                    ties = rounded.eq(rounded.loc[top]).all(axis=1)
                    summary.update(
                        tied=int(ties.sum()), code=winner.code, **{k: winner[k] for k in SUMMARY}
                    )
                results.append(summary)
    return results


def ruleset():
    return [
        dict(
            code=p.name,
            family=p.family,
            bp=p.bp,
            confirm=p.hold,
            initial=p.stop.initial,
            mid=p.stop.mid,
            final=p.stop.final,
            minute1=p.stop.first,
            minute2=p.stop.second,
        )
        for p in GRID
    ]


def diagnostics(frame, chosen, generation=7):
    data = frame.values
    pos = frame.columns.get_loc(chosen)
    eff = overfit.effective_trials(data)
    std = data.std(axis=0, ddof=1)
    sr = np.divide(data.mean(axis=0), std, out=np.zeros_like(std), where=std > 0)
    return dict(
        summary=overfit.report_line(data, pos, generation),
        chosen=chosen,
        sessions=len(frame),
        unique=int(frame.T.round(12).drop_duplicates().shape[0]),
        cscv=overfit.cscv_pbo(data),
        effective=eff,
        sharpe=overfit.deflated_sharpe(data[:, pos], sr, eff),
    )


def json_save(out, name, data):
    (out / f"{name}.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )


def main(source, out):
    out.mkdir(exist_ok=True, parents=True)
    with study(source) as (sim, x, accepted, cal, checks):
        sessions, ix = days(cal)
        write(out, "rules", ruleset())
        plans = training(sim, out)
        validate(sim, plans, out)
        table, daily = grid_stats(sim, sessions, ix, out)
        write(out, "ranking", ranking(table))
        checks["daily"] = diagnostics(daily, plans["q4", "all", 0][0][2])
        print(checks["daily"]["summary"], flush=True)
        checks["closed_h2"] = int(table.loc[table.window == "h2", "n"].sum())
        assert table[table.window == "h2"].pending.eq(0).all()
        json_save(out, "checks", checks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    main(args.source, args.out)
