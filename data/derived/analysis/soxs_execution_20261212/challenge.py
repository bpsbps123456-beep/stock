"""관찰 조건 두 개의 구성 봉·장세 전환·같은 시간대 가짜 조건 대조."""

from dataclasses import replace
import json

import numpy as np
import pandas as pd

from sources import ET, MIN, INF, JUL, OCT, END, MONTHS, WINDOWS, RESULTS, Tape, inputs, scratch, tradable
from replay import Trade, candidates, features
from account import Clock, interval, numbers
from outputs import desc, write, make_daily, fit_diagnostic
from rearm import reopened
from matched import location


def apply_plan(stream, rule, flag, start=JUL, end=END):
    out, free = [], start
    for e in stream:
        if e.rule != rule or e.plan < free or e.entry >= end or (flag is not None and not flag[e.id]):
            continue
        out.append(e)
        free = e.exit + int(rule == "b50" and e.why == "close" and e.exit < INF)
    return out


def pick_train(stream, rule, ok, m, a, b):
    choices = []
    for f in (None, ok):
        group = apply_plan(stream, rule, f, a, b)
        closed = [q.ret(m) for q in group if q.exit < b]
        choices.append((len(closed), float(np.prod(1 + np.asarray(closed)) - 1)))
    (n0, r0), (n1, r1) = choices
    take = bool(n1 >= 5 and 2 * n1 >= n0 and r1 > r0 + 1e-12)
    return take, dict(rule=rule, start=a, end=b, all_n=n0, all_cum=r0, alt_n=n1, alt_cum=r1, take=take)


def switches(stream, rule, ok, m):
    scores, logs = [], []
    for win in ("q4", "roll"):
        spans = (
            [(JUL, OCT, END)]
            if win == "q4"
            else [(MONTHS[i - 2], MONTHS[i], MONTHS[i + 1]) for i in range(2, 6)]
        )
        starts = spans[0][1]
        flags = np.ones(len(ok), dtype=bool)
        labels = []
        for a, b, c in spans:
            take, log = pick_train(stream, rule, ok, m, a, b)
            labels.append("condition" if take else "all")
            logs.append(dict(window=win, **log))
            if take:
                for e in stream:
                    if e.rule == rule and b <= e.plan < c:
                        flags[e.id] = ok[e.id]
        base = numbers(apply_plan(stream, rule, None, starts), m, starts, END)
        alt = numbers(apply_plan(stream, rule, flags, starts), m, starts, END)
        scores.append(
            dict(
                rule=rule,
                window=win,
                picks="/".join(labels),
                **{"base_" + k: v for k, v in base.items()},
                **{"alt_" + k: v for k, v in alt.items()},
            )
        )
    return scores, logs


def random_test(stream, rule, ok, tape, clock):
    events = [e for e in stream if e.rule == rule]
    groups = {}
    for ix, e in enumerate(events):
        ym = pd.Timestamp(e.entry, tz="UTC").tz_convert(ET).month
        session = location(e.entry, tape)[2]
        groups.setdefault((ym, session), []).append(ix)
    original = np.array([ok[e.id] for e in events])
    rng = np.random.default_rng(20261212)
    names = ("h2", "q3", "q4", "recent", "roll")
    windows = [WINDOWS[k] for k in names]
    rows = []
    real = apply_plan(stream, rule, ok)
    all_trades = apply_plan(stream, rule, None)
    for name, (a, b) in zip(names, windows):
        v1 = clock.curve(interval(real, a, b))[0]
        v0 = clock.curve(interval(all_trades, a, b))[0]
        rows.append(dict(rule=rule, window=name, **clock.paired(v1, v0, a, b)))
    # 거래의 날짜·수익·기한은 보존하고 달과 세션별 통과 표지만 치환한다.
    rr = np.array([[1 + e.ret(tape, b) if a <= e.entry < b else 1 for a, b in windows] for e in events])
    ins = np.array([[a <= e.entry < b for a, b in windows] for e in events], dtype=int)
    sims = np.zeros((2001, len(windows)))
    counts = np.zeros_like(sims)
    for k in range(len(sims)):
        flags = original.copy()
        if k:
            for indices in groups.values():
                flags[indices] = rng.permutation(original[indices])
        chosen, free = [], JUL
        for i in np.flatnonzero(flags):
            e = events[i]
            if e.plan >= free:
                chosen.append(i)
                free = e.exit + int(rule == "b50" and e.why == "close" and e.exit < INF)
        sims[k] = np.prod(rr[chosen], axis=0) - 1
        counts[k] = ins[chosen].sum(axis=0)
    for j, row in enumerate(rows):
        reference = numbers(interval(real, *windows[j]), tape, *windows[j])
        actual, simulated = sims[0, j], sims[1:, j]
        assert abs(actual - reference["cum"]) < 1e-9 and int(counts[0, j]) == reference["n"]
        lower, mid, upper = np.quantile(simulated, [0.025, 0.5, 0.975])
        row.update(
            actual=actual,
            n=int(counts[0, j]),
            fake_n_mean=counts[1:, j].mean(),
            fake_q025=lower,
            fake_median=mid,
            fake_q975=upper,
            above_rate=np.mean(actual > simulated + 1e-12),
            tied_rate=np.mean(abs(actual - simulated) <= 1e-12),
        )
    return rows


def trace_peers(variants, raw, original, tape, dest):
    """이미 선택된 R1 두 원장의 차이를 설명한다. 선행 지표 한 건을 여러 번 센 경우도 보존한다."""
    primary, local = ({e.id: e for e in variants[k]} for k in ("once", "kst_peers"))
    rows = []
    for i in sorted(set(primary) | set(local)):
        tr = primary.get(i, local.get(i))
        at = raw.at[i, "entry"]
        peers = original[(original.entry < at) & (original.exit > at) & (original.rule != "r1")]
        assert len(peers) and (i not in local or tradable(peers.entry).any())
        if i in primary and i in local:
            assert primary[i] == local[i]
        for p in peers.itertuples():
            rows.append(
                dict(
                    raw_id=i,
                    plan=at,
                    entry=tr.entry,
                    exit=tr.exit,
                    ret=tr.ret(tape),
                    all_peers=i in primary,
                    kst_peers=i in local,
                    peer_id=p.id,
                    peer=p.rule,
                    peer_entry=p.entry,
                    peer_exit=p.exit,
                    peer_in_window=bool(tradable(p.entry)),
                    n_peers=len(peers),
                )
            )
    write(dest, "r1_peers", rows)


def run(temp, d, m, x, clock, cal, dest):
    raw, _ = reopened(temp, d)
    f = features(raw, m, x, d)
    stale = raw.copy()
    stale["entry"] = stale.entry - np.where(stale.rule == "r1", 5 * MIN, MIN)
    earlier = features(stale, m, x, d)
    domestic = features(raw, m, x, d[tradable(d.entry)])
    native = [
        Trade(q.id, q.rule, q.signal, q.entry, q.exit, q.entry_px, q.entry_px * (1 + q.ret), q.reason.lower())
        for q in raw.itertuples()
    ]
    delayed = [replace(q, plan=int(raw.at[q.id, "signal"])) for q in candidates(raw, m)[0]]
    paths, details, logs, forward, stats, falsify = {}, [], [], [], [], []
    for r, col in (("b50", "down60"), ("r1", "agree")):
        ok = f[col].values
        filters = {"all": None, "once": ok, "stable": ok & earlier[col].values}
        if r == "r1":
            filters["kst_peers"] = domestic.agree.values
        for mode, source in (("native", native), ("lag1", delayed)):
            variants = {}
            for flag, mask in filters.items():
                seq = apply_plan(source, r, mask)
                variants[flag] = seq
                if flag == "all" and mode == "native":
                    assert [q.entry for q in seq] == d.loc[d.rule == r, "entry"].tolist()
                if mode == "native" or flag not in ("all", "once"):
                    paths[f"{r}_{mode}_{flag}"] = clock.curve(seq)[0]
                for e in seq:
                    details.append(dict(decision=flag, screen=col, **desc(e, m, mode)))
                for win, (a, b) in WINDOWS.items():
                    u = numbers(interval(seq, a, b), m, a, b)
                    stats.append(dict(mode=mode, rule=r, decision=flag, screen=col, window=win, **u))
            if mode == "lag1" and r == "r1":
                trace_peers(variants, raw, d, m, dest)
        a, b = switches(delayed, r, ok, m)
        forward.extend(a)
        logs.extend(b)
        falsify.extend(random_test(delayed, r, ok, m, clock))
    write(dest, "confirmation", stats)
    write(dest, "confirmation_ledger", details)
    write(dest, "challenge_forward", forward)
    write(dest, "challenge_train", logs)
    write(dest, "placebo", falsify)
    table = make_daily(clock, cal, paths)
    write(dest, "daily_confirmation", table)
    for name in ("daily_rearm", "daily_alerts", "daily_stress", "daily"):
        table = pd.read_csv(dest / (name + ".csv")).merge(table, on="session", validate="one_to_one")
    assert table.shape == (115, 158)
    path = dest / "bias.json"
    diag = json.loads(path.read_text(encoding="utf-8"))
    diag["all_157"] = fit_diagnostic(table)
    path.write_text(json.dumps(diag, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(diag["all_157"])


if __name__ == "__main__":
    tmp = scratch()
    df, _, sched = inputs(tmp)
    tape = Tape("SOXS", tmp, sched)
    run(tmp, df, tape, Tape("SOXX", tmp, sched), Clock(tape), sched, RESULTS)
