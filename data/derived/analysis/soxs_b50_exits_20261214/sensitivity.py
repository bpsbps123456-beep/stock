"""Fixed prespecified policies under other execution assumptions. Never reselect on these results."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from exits import END, HERE, MODES, OCT, REFERENCE, RULE, days, kst, ready
from compare_exits import CHECKS, SUMMARY, base_diff, diagnostics, json_save, stats
from verification import study
from outputs import write

EXPANDED = ("all_hours", "entry_turn1", "asof5")
OBSERVED = ("T12b30", "R25x1", "R150x15")


def plans_from(out):
    df = pd.read_csv(out / "choices.csv")
    plans = {}
    for (window, family, n), group in df.groupby(["window", "family", "minimum"], sort=False):
        spans = CHECKS[window]
        assert [(v.from_kst, v.until_kst, v.apply_until_kst) for v in group.itertuples()] == [
            (kst(a), kst(b), kst(c)) for a, b, c in spans
        ]
        plans[window, family, n] = [
            (b, c, name) for (_, b, c), name in zip(spans, group.code, strict=True)
        ]
    return plans


def examples(plans):
    seq = [code for plan in plans.values() for a, b, code in plan]
    return list(dict.fromkeys([*REFERENCE, *seq, *OBSERVED]))


def compact(s):
    return {
        k: s[k]
        for k in (
            *SUMMARY,
            "outside_turns",
            "out_kst_turns",
            "outside_stops",
            "out_kst_stops",
            "tightened",
            "gap_stops",
            "ties",
        )
    }


def omit(sim, name, blocked):
    held, book = OCT, []
    for q in sim.candidates("main", name).values():
        if q.plan < held or q.id == blocked:
            continue
        book.append(q)
        held = ready(q)
    return book


def q4_matrix(sim, mode, codes, probe):
    def replay(name):
        if mode == "omit403":
            return omit(sim, name, probe)
        return sim.run(name, mode, start=OCT)

    rows = []
    ref, eight = [stats(replay(p), sim.tape, OCT, END) for p in ("F0", "F8")]
    for code in codes:
        s = stats(replay(code), sim.tape, OCT, END)
        rows.append(
            dict(
                mode=mode,
                code=code,
                family=RULE[code].family,
                **compact(s),
                **base_diff(s, ref, eight),
            )
        )
    return rows


def forward_stress(sim, plans):
    rows = []
    for mode in MODES:
        for (window, group, minimum), plan in plans.items():
            if minimum:
                continue
            a = plan[0][0]
            ref, eight, test = [
                stats(sim.run(p, mode, start=a), sim.tape, a, END) for p in ("F0", "F8", plan)
            ]
            rows.append(
                dict(
                    window=window,
                    family=group,
                    mode=mode,
                    code="|".join(z[-1] for z in plan),
                    **compact(test),
                    **base_diff(test, ref, eight),
                )
            )
    return rows


def main(source, out):
    plans = plans_from(out)
    primary = plans["q4", "all", 0][0][2]
    names = examples(plans)
    with study(source) as (sim, x, accepted, cal, checks):
        sessions, ix = days(cal)
        daily = pd.read_csv(out / "daily.csv", index_col=0, float_precision="round_trip")
        assert daily.index.tolist() == sessions.strftime("%Y-%m-%d").tolist()
        assert list(daily.columns) == list(RULE)
        matrix, series = [], {}
        for mode in (*EXPANDED, "omit403", *(m for m in MODES if m not in (*EXPANDED, "main"))):
            codes = list(RULE) if mode in (*EXPANDED, "omit403") else names
            matrix.extend(q4_matrix(sim, mode, codes, checks["probe_id"]))
            if mode != "omit403":
                for name in codes:
                    v = sim.clock.curve(sim.run(name, mode))[0]
                    series[f"{mode}_{name}"] = v[ix[1:]] / v[ix[:-1]] - 1.0
            print("청산 조건", mode, len(codes), flush=True)
        write(out, "stress", matrix)
        write(out, "stress_forward", forward_stress(sim, plans))
        extra = pd.DataFrame(series, index=daily.index)
        extra.to_csv(
            out / "extra_daily.csv",
            index_label="session",
            lineterminator="\n",
            float_format="%.17g",
        )
        np.testing.assert_array_equal(
            extra, pd.read_csv(out / "extra_daily.csv", index_col=0, float_precision="round_trip")
        )
        both = pd.concat([daily, extra], axis=1)
        assert both.columns.is_unique
        four = both.iloc[:, : len(RULE) * 4]
        data = dict(
            inputs=checks["inputs"],
            examples=names,
            core=diagnostics(four, primary, 8),
            full=diagnostics(both, primary, 8),
        )
        json_save(out, "sensitivity", data)
        print(data["full"]["summary"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    opts = ap.parse_args()
    main(opts.source, opts.out)
