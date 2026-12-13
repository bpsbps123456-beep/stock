"""Trade-for-trade effects, carry, substitutions and continuous equity diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from exits import EPS, ET, HERE, MIN, RULE, WINDOWS, Stop, days, kst, tradable
from compare_exits import SCOPES, stats
from verification import study
from focus import path_risk, rolling
from forward import paired
from outputs import write
from sensitivity import examples, plans_from


def wealth(seq, m):
    return float(np.prod([1 + q.ret(m) for q in seq]))


def prior_close_dd(book, m):
    """Check whether marking the previous close AND the new open at a turn changes MDD."""
    peak, balance, mdd = 1.0, 1.0, 0.0
    for q in book:
        last = m.ends.searchsorted(q.exit, "right" if q.why == "turn" else "left")
        first = m.ends.searchsorted(q.entry, "right")
        path = balance * np.r_[m.c[first:last], q.sold] / q.paid
        highs = np.maximum(peak, np.maximum.accumulate(path))
        peak, balance, mdd = highs[-1], path[-1], min(mdd, (path / highs).min() - 1)
    return mdd


def attribution(sim, book, baseline, code, window, ledger):
    """Credit extra entries once. Also track the later path for every early exit, even on new signals."""
    m = sim.tape
    plain = sim.candidates("main", "F0")
    base, changed = ({q.id: q for q in seq} for seq in (baseline, book))
    added = [q for q in book if q.id not in base]
    lost = [q for q in baseline if q.id not in changed]
    actions = [q for q in book if q.why in ("turn", "stop")]
    common = [q for q in actions if q.id in base]
    touched = [q for q in actions if plain[q.id].why == "target"]
    recovered = [q for q in touched if q.sold < q.paid]
    improved = [q for q in actions if q.ret(m) > plain[q.id].ret(m) + EPS]
    saved = [q for q in improved if plain[q.id].ret(m) < 0]
    common_move = wealth(common, m) / wealth([plain[q.id] for q in common], m)
    new_ret, missed_ret = wealth(added, m), wealth(lost, m)
    assert abs(common_move * new_ret / missed_ret - wealth(book, m) / wealth(baseline, m)) < EPS
    assert len(actions) == sum(q.why in ("turn", "stop") for q in book)
    for q in book + lost:
        alt = plain[q.id]
        assert q.exit <= alt.exit
        i, j = m.t.searchsorted([q.entry, alt.exit])
        trace = m.l[i:j]
        reason = "missed" if q.id not in changed else ("added" if q.id not in base else "common")
        ledger.append(
            dict(
                window=window,
                code=code,
                id=q.id,
                role=reason,
                signal_kst=kst(q.plan),
                start_kst=kst(q.entry),
                end_kst=kst(q.exit),
                paid=q.paid,
                sold=q.sold,
                ret=q.ret(m),
                reason=q.why,
                step=q.level,
                width=q.width,
                gap_stop=q.why == "stop" and q.ret(m) < -q.width / 100 - EPS,
                turn_kst=kst(q.decided),
                soxx_move=q.move,
                minute_kst=kst(m.t[q.bar]) if q.bar >= 0 else "",
                trigger_in_kst=bool(tradable(m.t[q.bar])) if q.bar >= 0 else False,
                at_open=q.at_open,
                original_exit=kst(alt.exit),
                original_reason=alt.why,
                original_ret=alt.ret(m),
                original_low=trace.min() / q.paid - 1,
                minutes_left=(alt.exit - q.exit) // MIN,
            )
        )
    return dict(
        same_back_tp=len(touched),
        loss_back_tp=len(recovered),
        improved=len(improved),
        saved_loss=len(saved),
        common_actions=len(common),
        common_back_tp=sum(plain[q.id].why == "target" for q in common),
        later_tp_median_min=np.median([(plain[q.id].exit - q.exit) / MIN for q in touched])
        if touched
        else np.nan,
        new=len(added),
        missed=len(lost),
        common_effect=common_move - 1.0,
        added_ret=new_ret - 1.0,
        missed_ret=missed_ret - 1.0,
    )


def incremental(grid):
    """Hold the other exit rule fixed to isolate each mechanism."""
    pairs = []
    for window in SCOPES:
        g = grid[grid.window == window].set_index("code")
        for code, spec in RULE.items():
            if spec.family == "fixed":
                continue
            s = g.loc[code]
            controls = []
            if spec.family == "time":
                controls.append(("taper", Stop(spec.stop.initial).name))
            if spec.family == "both" and spec.stop.initial == 8:
                controls.append(("taper", f"R{spec.bp}x{spec.hold}_F8"))
            if spec.family in ("turn", "turn8", "both"):
                controls.append(("turn", spec.stop.name))
            if spec.family == "both":
                controls.append(("with_time", f"R{spec.bp}x{spec.hold}"))
            for action, parent in controls:
                base = g.loc[parent]
                pairs.append(
                    dict(
                        window=window,
                        code=code,
                        family=spec.family,
                        change=action,
                        parent=parent,
                        gain=s["cum"] - base["cum"],
                        lower_dd=s.mdd - base.mdd,
                        better_worst=s.worst - base.worst,
                        stops=s.stops,
                        tightened=s.tightened,
                        turns=s.turns,
                    )
                )
    return pairs


def main(source, out):
    plans = plans_from(out)
    with study(source) as (sim, _, _, cal, checks):
        sessions, ix = days(cal)
        closes = (sessions.tz_localize(ET) + pd.Timedelta(hours=20)).as_unit("ns").asi8
        table, paths, ledger, weekly, removed, moving = [], [], [], [], [], []
        cases = [(name, name, SCOPES) for name in examples(plans)]
        # Post-hoc attribution only. Keep the prespecified training and stress sets intact.
        if not any(name == "T8a180" for name, _, _ in cases):
            cases.append(("T8a180", "T8a180", SCOPES))
        for (window, family, n), plan in plans.items():
            if window == "roll" and n == 0:
                cases.append(("roll_" + family, plan, ("roll",)))
        for code, plan, windows in cases:
            for window in windows:
                a, b = WINDOWS[window]
                old = sim.run("F0", start=a)
                book = sim.run(plan, start=a)
                s = stats(book, sim.tape, a, b, True)
                assert s["pending"] == 0
                effect = attribution(sim, book, old, code, window, ledger)
                labels = sessions[closes > a].strftime("%Y-%m-%d").tolist()
                risk = path_risk(sim, book, a, ix, labels, window, code, paths)
                for k in ("cum", "mdd", "closed_mdd", "end_dd", "worst5"):
                    assert abs(s[k] - risk.pop(k)) < EPS
                meta = dict(window=window, code=code)
                extra_dd = prior_close_dd(book, sim.tape)
                assert extra_dd <= s["mdd"] + EPS
                table.append(dict(**meta, **s, **risk, **effect, pre_turn_mdd=extra_dd))
                if window in ("q4", "roll"):
                    info, omit = paired(sim.clock, a, book, old)
                    weekly.append(dict(**meta, **info))
                    removed.extend(dict(**meta, **o) for o in omit)
                if window in ("h2", "q4"):
                    v = sim.clock.curve(book)[0]
                    moving.append(dict(**meta, **rolling(sim, v, sessions, ix, a)))
        write(out, "impact", table)
        write(out, "ledger", ledger)
        write(
            out,
            "paths",
            pd.DataFrame(paths, columns=["window", "code", "session", "low_dd", "cum"]),
        )
        write(out, "weekly", weekly)
        write(out, "remove_week", removed)
        write(out, "rolling20", moving)
        write(
            out,
            "increment",
            incremental(pd.read_csv(out / "grid.csv", float_precision="round_trip")),
        )
        print("손익 대조", len(table), "세부 거래", len(ledger), "일별 낙폭", len(paths))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    main(args.source, args.out)
