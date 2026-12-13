"""SOXX 60분 하락을 통과한 B50의 손절 폭과 계좌 방어 비교."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from audit import HERE, from_bars, match_legacy, minute_check, pin
from backtest import (ET, END, GRID, JUL, MODES, WINDOWS, Replay, Tape,
                      inputs, kst, resolve, summarize)
from b50_checks import check_edges
from forward import CHECKS, choose, evaluate, paired
from option import confirmed
from outputs import write
from stop_grid import days, diagnose, diagnostic_grid

FINE = (0.,) + tuple(i/10 for i in range(5, 201))
EXTRA = tuple(p for p in FINE if p not in GRID)
SCOPES = ("h2", "q3", "q4", "roll", "nov", "recent", "m12")
LIVE = ("h2", "q4", "nov", "recent", "m12")
EPS = 1e-10


def extend(sim):
    assert len(FINE) == 197 and len(EXTRA) == 156
    # Reuse the same signal, touch and re-entry engine at intermediate widths.
    for p in EXTRA:
        sim.pool["chart", p] = [
            resolve(sim.tape, r.id, r.signal, int(sim.tape.t.searchsorted(r.entry)), p, "chart")
            for r in sim.signals
        ]


def passed(s, base):
    return (s["cum"] > 0 and s["cum"] >= .5 * base["cum"]
            and s["mdd"] > base["mdd"] + EPS and s["worst"] > base["worst"] + EPS)


def select_fine(sim, standard_plans, out):
    """Use the existing training function; ties are decided before any validation observations."""
    train, tests, omissions = [], [], []
    for label, spans in CHECKS.items():
        plans = {"standard": [], "fine": []}
        for a, b, c in spans:
            stats = {p: summarize(sim.run(p, start=a, end=b), sim.tape, a, b) for p in FINE}
            picks = {}
            for family, grid in (("standard", GRID), ("fine", FINE)):
                pick = choose({p: stats[p] for p in grid}, .5)
                plans[family].append((b, c, pick))
                picks[family] = pick
            for p, s in stats.items():
                train.append(dict(window=label, start_kst=kst(a), until_kst=kst(b), use_until_kst=kst(c),
                                  pct=p, **{k: s[k] for k in ("n", "pending", "stops", "cum", "mdd", "worst")},
                                  **{family: p == selected for family, selected in picks.items()}))
        assert plans["standard"] == standard_plans[label]["half"]
        start = spans[0][1]
        base = sim.run(0, start=start)
        ref = summarize(base, sim.tape, start, END, detailed=True)
        for family, plan in plans.items():
            book = sim.run(plan, start=start)
            s = summarize(book, sim.tape, start, END, detailed=True)
            info, omitted = paired(sim.clock, start, book, base)
            omissions.extend(dict(window=label, family=family, **o) for o in omitted)
            tests.append(dict(window=label, family=family, pct="|".join(f"{p:g}" for _, _, p in plan),
                              **s, **{"base_" + k: ref[k] for k in ("n", "cum", "mdd", "worst")},
                              passed=passed(s, ref), **info))
    write(out, "train", train)
    write(out, "validation", tests)
    write(out, "omit_week", omissions)
    return float(tests[1]["pct"])


def trades_effect(book, base, pool, m, pct, window, detail):
    """Decompose relative wealth exactly, keeping the replacing trades separate."""
    original = {q.id: q for q in base}
    current = {q.id: q for q in book}
    new, lost = current.keys() - original.keys(), original.keys() - current.keys()
    stops = [q for q in book if q.why == "stop"]
    common = [q for q in stops if q.id in original]
    good = [q for q in common if q.ret(m) > original[q.id].ret(m) + EPS]
    bad = [q for q in common if q.ret(m) < original[q.id].ret(m) - EPS]
    rebound = [q for q in common if original[q.id].why == "target"]

    def wealth(entries):
        return np.prod([1 + q.ret(m) for q in entries])

    added = wealth([q for q in book if q.id in new])
    skipped = wealth([q for q in base if q.id in lost])
    overlap = wealth(common) / wealth([original[q.id] for q in common])
    assert abs(wealth(book) / wealth(base) - overlap * added / skipped) < EPS
    if window == "h2":
        for q in book + [s for s in base if s.id in lost]:
            if q.id in new:
                kind = "added"
            elif q.id in lost:
                kind = "missed"
            elif q.why == "stop":
                kind = "stopped"
            else:
                continue
            alt = pool[q.id]
            i, j = m.t.searchsorted([q.entry, alt.exit])
            detail.append(dict(pct=pct, id=q.id, effect=kind, start_kst=kst(q.entry), end_kst=kst(q.exit),
                               paid=q.paid, sold=q.sold, reason=q.why, ret=q.ret(m),
                               plain_end_kst=kst(alt.exit), plain_reason=alt.why, plain_ret=alt.ret(m),
                               plain_bar_low=m.l[i:j].min()/q.paid - 1))
    return dict(common_stops=len(common), stopped_better=len(good), stopped_worse=len(bad),
                back_to_tp=len(rebound), new=len(new), missed=len(lost), common_effect=overlap - 1,
                added_ret=added - 1, missed_ret=skipped - 1)


def path_risk(sim, book, start, ix, labels, key, pct, paths):
    """Count 20 ET-to-20 ET sessions with deep dips; no overnight carry is discarded."""
    clock, tape = sim.clock, sim.tape
    nav = clock.curve(book)[0]
    start_i = clock.index(start)
    ends = ix[ix > start_i]
    cuts = np.r_[0, ends - start_i]
    u = nav[start_i:]
    draw = u / np.maximum.accumulate(u) - 1
    by_day = np.minimum.reduceat(draw[1:], cuts[:-1])
    assert len(by_day) == len(labels) and cuts[-1] == len(draw)-1
    # The date names the US session ending at 20:00 ET. Use 1-minute values, not daily-close proxies.
    paths.extend((key, pct, day, worst, last) for day, worst, last in
                 zip(labels, by_day, u[cuts[1:]]-1., strict=True))
    rs = np.array([1 + q.ret(tape) for q in book])
    worst5 = np.lib.stride_tricks.sliding_window_view(rs, 5).prod(axis=1).min() - 1 if len(rs) >= 5 else np.nan
    closed = np.r_[1., rs.cumprod()]
    return dict(days=len(by_day), deep_days=int((by_day <= -.10 + EPS).sum()), worst5=worst5,
                closed_mdd=(closed / np.maximum.accumulate(closed)).min() - 1,
                end_dd=draw[-1], mdd=draw.min(), cum=u[-1] - 1)


def rolling(sim, nav, sessions, ix, start):
    """Slice all 20-session windows from continuous accounts and retain cross-month holdings."""
    first = int(sessions.tz_localize(ET).as_unit("ns").asi8.searchsorted(start))
    pairs = []
    for i in range(first, len(sessions) - 19):
        a = max(ix[i], sim.clock.index(start))
        v = nav[a:ix[i+20]+1]
        pairs.append((v[-1]/v[0] - 1., (v / np.maximum.accumulate(v)).min() - 1.))
    r, dd = np.array(pairs).T
    return dict(n=len(pairs), median_cum=np.median(r), negative=(r < -EPS).sum(), worst_cum=r.min(),
                median_dd=np.median(dd), mean_dd=dd.mean(), worst_dd=dd.min(),
                worst_dd_start=sessions[first+dd.argmin()].date(), worst_dd_end=sessions[first+dd.argmin()+19].date())


def stress(sim, ix, out):
    """Fixed 8.1% only, after seeing the primary grid. No additional stop selection."""
    pct = 8.1
    for mode in ("regular", "rth_stop"):
        sim.pool[mode, pct] = [
            resolve(sim.tape, r.id, r.signal, int(sim.tape.t.searchsorted(r.entry)), pct, mode)
            for r in sim.signals
        ]
    extra, rows = {}, []
    for mode in MODES:
        if mode != "chart":
            v = sim.clock.curve(sim.run(pct, mode))[0]
            extra[f"{mode}_{pct:g}"] = v[ix[1:]] / v[ix[:-1]] - 1
        for k in LIVE:
            a, b = WINDOWS[k]
            plain = sim.run(0, mode, start=a, end=b)
            ref = summarize(plain, sim.tape, a, b)
            book = sim.run(pct, mode, start=a, end=b)
            if mode == "chart" and k == "q4":
                _, leave = paired(sim.clock, a, book, plain)
                write(out, "stress_omit", leave)
            for cents in ((0, 1, 2) if mode == "chart" else (0,)):
                adjusted = [replace(q, sold=q.sold - cents/100) if q.why == "stop" else q for q in book]
                s = summarize(adjusted, sim.tape, a, b, detailed=True)
                rows.append(dict(mode=mode, pct=pct, worse_cents=cents, window=k, **s,
                                 **{"base_" + field: ref[field] for field in ("n", "cum", "mdd", "worst")},
                                 passed=passed(s, ref)))
    write(out, "stress", rows)
    return extra


def curves(sim, cal, work, out, audit, fine_pick, coarse_pick):
    sessions, ix = days(cal)
    base = {k: sim.run(0, start=WINDOWS[k][0]) for k in LIVE}
    plain = {q.id: q for q in sim.pool["chart", 0]}
    rows, effects, windows, daily, paths = [], [], [], {}, []
    closes = (sessions.tz_localize(ET) + pd.Timedelta(hours=20)).as_unit("ns").asi8
    labels = {k: sessions[closes > WINDOWS[k][0]].strftime("%Y-%m-%d").tolist() for k in LIVE}
    for p in FINE:
        account = sim.run(p)
        nav = sim.clock.curve(account)[0]
        daily[f"chart_{p:g}"] = nav[ix[1:]] / nav[ix[:-1]] - 1
        for key in ("h2", "q4"):
            windows.append(dict(window=key, pct=p, **rolling(sim, nav, sessions, ix, WINDOWS[key][0])))
        for key in SCOPES:
            a, b = WINDOWS[key]
            book = account if key == "h2" else sim.run(p, start=a, end=b)
            stats = summarize(book, sim.tape, a, b, detailed=key in LIVE)
            if key in LIVE:
                risk = path_risk(sim, book, a, ix, labels[key], key, p, paths)
                for field in ("mdd", "end_dd", "cum"):
                    assert abs(stats[field] - risk.pop(field)) < EPS
                stats.update(risk)
                stats.update(trades_effect(book, base[key], plain, sim.tape, p, key, effects))
            rows.append(dict(window=key, pct=p, standard=p in GRID, **stats))
    table = pd.DataFrame(rows)
    old = pd.read_csv(work / "grid.csv")
    standard = table[table.standard].set_index(["pct", "window"]).sort_index()
    ref = old[(old["mode"] == "chart") & old.window.isin(SCOPES)].set_index(["pct", "window"]).sort_index()
    assert ref.index.equals(standard.index)
    for k in ("n", "pending", "cum", "mdd", "worst", "stops", "cost10", "cost25"):
        np.testing.assert_allclose(ref[k], standard[k], rtol=0, atol=EPS)
    h2 = table.query("window=='h2'").set_index("pct")
    np.testing.assert_allclose(h2[["n", "cum", "mdd"]], audit.set_index("pct"), rtol=0, atol=EPS)
    write(out, "chart", table)
    write(out, "paths", pd.DataFrame(paths, columns=["window", "pct", "session", "low_dd", "cum"]))
    write(out, "changes", effects)
    write(out, "rolling20", windows)
    write(out, "execution", old[old.window.isin(SCOPES) & (old["mode"] != "chart")])
    results = json.loads((work / "bias.json").read_text(encoding="utf8"))
    expanded = pd.DataFrame(daily, index=sessions.strftime("%Y-%m-%d"))
    other = pd.read_csv(work / "daily.csv", index_col="session")
    np.testing.assert_allclose(expanded[other.columns[:len(GRID)]], other.iloc[:, :len(GRID)], rtol=0, atol=EPS)
    assert expanded.index.equals(other.index)
    for mode in MODES[1:]:
        for p in GRID:
            v = sim.clock.curve(sim.run(p, mode))[0]
            daily[f"{mode}_{p:g}"] = v[ix[1:]] / v[ix[:-1]] - 1
    all_days = pd.DataFrame(daily, index=expanded.index)
    np.testing.assert_allclose(all_days[other.columns], other, rtol=0, atol=EPS)
    assert all_days.shape == (115, 402) and all_days.columns.is_unique
    bias = {"standard": results["chart"], "standard_six": results["all"],
            "fine": diagnose(expanded, f"chart_{fine_pick:g}", 5),
            "all": diagnose(all_days, f"chart_{coarse_pick:g}", 5)}
    daily.update(stress(sim, ix, out))
    combined = pd.DataFrame(daily, index=expanded.index)
    assert combined.shape == (115, 407) and combined.columns.is_unique
    bias["stress"] = diagnose(combined, "chart_8.1", 6)
    bias["stress"]["definition"] = "Post-hoc Q4 stop, chart track. Based on daily Sharpe, not MDD."
    # Keep exact binary64 inputs to the bias diagnostic. Rounding can break ties in the daily returns.
    combined.to_csv(out / "daily.csv", index_label="session", lineterminator="\n", float_format="%.17g")
    reloaded = pd.read_csv(out / "daily.csv", index_col=0, float_precision="round_trip")
    np.testing.assert_array_equal(combined, reloaded)
    return table, bias


def compare(t):
    """Descriptive ranking. Inactive stops are reported separately even when they tie the reference."""
    rows = []
    for window, sub in t.groupby("window", sort=False):
        for label, mask in (("standard", sub.standard), ("fine", sub.pct >= 0)):
            s = sub.loc[mask]
            ref = s[s.pct == 0].iloc[0]
            active = s[(s.pct > 0) & (s.stops > 0)]
            half = active[(active["cum"] > 0) & (active["cum"] >= .5 * ref["cum"])]
            both = half[(half.mdd > ref.mdd + EPS) & (half.worst > ref.worst + EPS)]
            inactive = s[(s.pct > 0) & (s.stops == 0)]
            for rule, candidates, key in [("profit", active, ["cum", "mdd", "worst"]),
                                           ("shallow", active, ["mdd", "worst", "cum"]),
                                           ("half", half, ["mdd", "worst", "cum"]),
                                           ("protection", both, ["mdd", "worst", "cum"])]:
                row = dict(window=window, family=label, rule=rule, n_candidates=len(candidates),
                           inactive=len(inactive), inactive_from=inactive.pct.min())
                if len(candidates):
                    best = candidates.sort_values(key, ascending=False, kind="stable").iloc[0]
                    row.update({k: best[k] for k in ("pct", "cum", "mdd", "worst", "stops")})
                rows.append(row)
    return rows


def main(src, out):
    check_edges()
    out.mkdir(parents=True, exist_ok=True)
    with inputs(src, compare_soxx=True) as (scratch, m, events, cal):
        sha = pin(scratch)
        work = scratch / "runs"
        work.mkdir()
        x = Tape("SOXX", scratch, cal)
        chosen = confirmed(x, events, work)
        verified, stale = from_bars(m, x, events, chosen, work / "soxx.csv")
        sim = Replay(m, chosen)
        plans = evaluate(sim, work)
        coarse = plans["q4"]["half"][0][2]
        diagnostic_grid(sim, cal, work, coarse, generation=5)
        counts = match_legacy(scratch, work)
        print("기존 원장과 대조 완료", counts, flush=True)
        extend(sim)
        check = minute_check(sim, verified, FINE, scratch)
        print("독립 체결 대조", len(check), int(check.n.sum()), flush=True)
        fine = select_fine(sim, plans, out)
        t, bias = curves(sim, cal, work, out, check, fine, coarse)
        write(out, "ranking", compare(t))
        shutil.copyfile(work / "forward.csv", out / "execution_forward.csv")
        info = dict(inputs=sha, events=len(events), eligible=len(chosen), stale=stale,
                    not_down=len(events)-len(chosen)-stale, prior_csv_rows=counts,
                    standard_closed=int(check.loc[check.pct.isin(GRID), "n"].sum()),
                    all_chart_closed=int(check.n.sum()), bias=bias)
        (out / "checks.json").write_text(json.dumps(info, ensure_ascii=False, indent=2)+"\n",
                                         encoding="utf8", newline="\n")
        print("완료", sha, coarse, fine, bias["all"]["summary"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    main(args.source, args.out)
