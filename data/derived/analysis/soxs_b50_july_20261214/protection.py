"""Independent execution check and diagnostic replays. The main settings remain frozen."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cohort import FOCUS, RESULTS, SPEC, timeline
from july import WINDOW_MAP, account, bench
from compare_exits import stats, json_save
from oracle import WHY, scalar_rule
from impact import attribution
from exits import JUL, END, MIN, EPS, kst, ready, days
from forward import paired, week_path, splice
from sensitivity import compact
from outputs import write

STRESS = ("main", "entry_turn1", "regular_stop", "regular_both", "all_hours", "count_bars")


def audit(sim, events, out):
    """Use the separate temporal scanner from the preceding study for all 993 settings."""
    m, x = sim.tape, sim.soxx
    epoch = JUL - 2880 * MIN
    grid = np.zeros((END - epoch) // MIN + 1)
    use = (x.ends >= epoch) & (x.ends <= END)
    grid[(x.ends[use] - epoch) // MIN] = x.c[use]
    candidate = np.asarray(events, dtype=np.int64)
    previous = pd.read_csv(out / "accounts.csv").query("window=='h2'").set_index("code")
    count = 0
    for code, r in SPEC.items():
        p = r.stop
        trials, prices, n, total, dd = scalar_rule(
            m.t,
            m.o,
            m.h,
            m.l,
            m.c,
            m.ok,
            grid,
            epoch,
            candidate,
            r.bp,
            r.hold,
            float(p.initial),
            p.mid,
            p.final,
            p.first,
            p.second,
        )
        pool = sim.candidates("main", code)
        for row, px in zip(trials, prices, strict=True):
            ident, t, reason, _ = row
            q = pool[int(ident)]
            assert q.exit == t and WHY[reason] == q.why and abs(px - q.sold) < EPS, (
                code,
                ident,
                t,
                reason,
            )
        ref = previous.loc[code]
        assert trials[trials[:, 3] > 0, 0].tolist() == [q.id for q in sim.run(code)]
        assert n == ref.n and abs(total - ref["cum"]) < EPS and abs(dd - ref.mdd) < EPS
        count += n
    return dict(settings=len(SPEC), candidate_exits=len(events) * len(SPEC), trades=count)


def leave_one(pool, blocked):
    book, free = [], JUL
    for q in pool:
        if q.id != blocked and q.plan >= free:
            book.append(q)
            free = ready(q)
    return book


def influence(sim, out):
    """Recalculate all later opportunities. Express each row against the same deleted signal."""
    removed, summary = [], []
    counter = {e.id: {} for e in sim.signals}
    for code in FOCUS:
        pool = list(sim.candidates("main", code).values())
        book = sim.run(code)
        base = stats(book, sim.tape, JUL, END)
        for event in sim.signals:
            seq = leave_one(pool, event.id)
            r = stats(seq, sim.tape, JUL, END) if seq != book else base
            assert all(q.id != event.id for q in seq)
            counter[event.id][code] = r
            removed.append(
                dict(
                    code=code,
                    id=event.id,
                    entry_kst=kst(event.entry),
                    was_held=seq != book,
                    substitutes=len({v.id for v in seq} - {v.id for v in book}),
                    **{k: r[k] for k in ("n", "cum", "mdd", "worst", "closed_mdd")},
                )
            )
    for row in removed:
        same = counter[row["id"]]
        row.update(bench(row, same["F0"], same["F8"]))
    frame = pd.DataFrame(removed)
    write(out, "leave_signal", frame)
    for name, chunk in frame.groupby("code", sort=False):
        summary.append(
            dict(
                code=name,
                cases=len(chunk),
                effective=int(chunk.was_held.sum()),
                pass_base=int(chunk.pass_base.sum()),
                higher8=int((chunk.delta8 > EPS).sum()),
                shallower8=int((chunk.risk8 > EPS).sum()),
                both8=int(chunk.beats_both.sum()),
                worst_cum=chunk["cum"].min(),
                best_cum=chunk["cum"].max(),
                worst_dd=chunk.mdd.min(),
                best_dd=chunk.mdd.max(),
                smallest_gap8=chunk.delta8.min(),
                largest_gap8=chunk.delta8.max(),
            )
        )
    write(out, "leave_summary", summary)


def worst_low(q, m):
    """Only complete holding bars before an intrabar exit, then the actual liquidation price."""
    start = int(m.t.searchsorted(q.entry))
    end = q.bar if q.bar >= 0 else int(m.t.searchsorted(q.exit))
    low = q.sold
    at = q.exit
    if end > start:
        j = start + int(np.argmin(m.l[start:end]))
        if m.l[j] < low:
            low = m.l[j]
            at = m.t[j]
    return min(0.0, low / q.paid - 1), kst(at)


def intervening(q, m):
    if q.why not in ("turn", "stop"):
        return None
    return kst(m.t[q.bar])


def examine(sim, cal, out):
    ledger, impacts, contrast, traces = [], [], [], []
    m = sim.tape
    plain = sim.run("F0")
    eight = {q.id: q for q in sim.run("F8")}
    sessions, ix = days(cal)
    for name in FOCUS:
        book = sim.run(name)
        new = {q.id: q for q in book}
        sv = []
        effect = attribution(sim, book, plain, name, "h2", sv)
        lows = {}
        for q in book:
            lows[q.id] = worst_low(q, m)
        for row in sv:
            q = new.get(row["id"])
            if q is not None:
                row.update(
                    low_held=lows[q.id][0],
                    low_held_kst=lows[q.id][1],
                    trigger_kst=intervening(q, m),
                    duration_min=(q.exit - q.entry) // MIN,
                )
            ledger.append(row)
        for label in sorted(set(new) | set(eight)):
            p = eight.get(label)
            q = new.get(label)
            v, w = p.ret(m) if p else 0.0, q.ret(m) if q else 0.0
            if abs(w - v) > EPS or p is None or q is None:
                contrast.append(
                    dict(
                        code=name,
                        id=label,
                        entry=kst((p or q).entry),
                        ref_exit=kst(p.exit) if p else None,
                        case_exit=kst(q.exit) if q else None,
                        ref_ret=v if p else None,
                        case_ret=w if q else None,
                        wealth_ratio=(1 + w) / (1 + v),
                        kind="extra"
                        if not p
                        else "missed"
                        if not q
                        else "better"
                        if w > v
                        else "worse",
                    )
                )
        nav = sim.clock.curve(book)[0]
        ref = sim.clock.curve(list(eight.values()))[0]
        rel = np.prod([x["wealth_ratio"] for x in contrast if x["code"] == name])
        assert abs(nav[-1] / ref[-1] - rel) < EPS
        draw = nav / np.maximum.accumulate(nav) - 1.0
        lowdd = np.minimum.reduceat(draw[1:], ix[:-1])
        for j, end in enumerate(ix[1:]):
            traces.append(
                dict(
                    code=name,
                    date=sessions[j].strftime("%Y-%m-%d"),
                    cum=nav[end] - 1,
                    dd=draw[end],
                    deepest=lowdd[j],
                )
            )
        lowest = min(lows, key=lambda k: lows[k][0])
        actions = [t for t in sv if t["role"] != "missed" and t["reason"] == "stop"]
        impacts.append(
            dict(
                code=name,
                **effect,
                worst_low=lows[lowest][0],
                low_id=lowest,
                low_time=lows[lowest][1],
                stops_before_rebound=sum(r["original_reason"] == "target" for r in actions),
                below_stop=sum(r["gap_stop"] for r in actions),
                target_early=sum(q.why == "target" and q.exit == q.entry + MIN for q in book),
                max_hold_min=max(q.exit - q.entry for q in book) // MIN,
            )
        )
    for tag, records in (
        ("ledger", ledger),
        ("impact", impacts),
        ("vs8", contrast),
        ("day_path", traces),
    ):
        write(out, tag, records)


def week_check(sim, out):
    rows, deleted = [], []
    base = sim.run("F0")
    ref = sim.run("F8")
    clock = sim.clock
    v = clock.curve(ref)[0]
    _, _, times = clock.blocks(v, v, JUL, END)
    cuts = (times - JUL) // MIN
    n = len(cuts) - 1
    sample = np.random.default_rng(20261214).integers(n, size=(2000, n))
    parent = week_path(v, cuts)
    orig_r, orig_dd = splice(parent, sample)
    for name in FOCUS:
        book = sim.run(name)
        info, leave = paired(clock, JUL, book, base)
        specific, comp = paired(clock, JUL, book, ref)
        nav = clock.curve(book)[0]
        ret, dd = splice(week_path(nav, cuts), sample)
        assert abs(specific["lower_dd"] - np.mean(dd - orig_dd > EPS)) < EPS
        rows.append(
            dict(
                code=name,
                **info,
                higher8=np.mean(ret - orig_r > EPS),
                lower_dd8=specific["lower_dd"],
                both8=np.mean((ret - orig_r > EPS) & (dd - orig_dd > EPS)),
                gap8_p025=specific["gap_p025"],
                gap8_p975=specific["gap_p975"],
            )
        )
        for item, c in zip(leave, comp, strict=True):
            assert item["removed_from_kst"] == c["removed_from_kst"]
            deleted.append(
                dict(
                    code=name,
                    **item,
                    ref8_cum=c["base_cum"],
                    ref8_mdd=c["base_mdd"],
                    lower_dd8=c["lower_dd"],
                    higher8=item["cum"] > c["base_cum"] + EPS,
                )
            )
    write(out, "weeks", rows)
    write(out, "leave_week", deleted)


def stress(sim, cal, out):
    sessions, ix = days(cal)
    rows, series = [], {}
    for mode in STRESS:
        for window in ("h2", "q4"):
            a, b = WINDOW_MAP[window]
            ref, eight = [account(sim, v, a, b, mode) for v in ("F0", "F8")]
            for name in FOCUS:
                seq = sim.run(name, mode, a, b)
                result = stats(seq, sim.tape, a, b)
                rows.append(
                    dict(
                        mode=mode,
                        window=window,
                        code=name,
                        **compact(result),
                        **bench(result, ref, eight),
                    )
                )
                if mode != "main" and window == "h2":
                    nav = sim.clock.curve(seq)[0]
                    series[f"{mode}_{name}"] = nav[ix[1:]] / nav[ix[:-1]] - 1
    write(out, "stress", rows)
    pd.DataFrame(series, index=sessions).to_csv(
        out / "stress_daily.csv", index_label="session", lineterminator="\n", float_format="%.17g"
    )


def main(source, out):
    with timeline(source) as (sim, events, cal, checks):
        check = audit(sim, events, out)
        print("독립 대조", check, flush=True)
        examine(sim, cal, out)
        influence(sim, out)
        week_check(sim, out)
        stress(sim, cal, out)
        json_save(out, "audit", dict(**checks, **check, focus=len(FOCUS), stress_modes=STRESS))
        print("주·신호 제외, 비용·시간 점검 완료", len(FOCUS), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()
    main(args.source, args.out)
