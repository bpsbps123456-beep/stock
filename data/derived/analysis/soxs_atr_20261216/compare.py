"""Forward selection, paired counterfactuals, replay of the R1 chart, risk checks."""

from __future__ import annotations

import json
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

from study_atr import (
    A,
    AST,
    HERE,
    ET,
    JUL,
    OCT,
    END,
    MIN,
    RULES,
    MONTH,
    PERIODS,
    book,
    prepare,
    read,
    save,
    widths,
    tradable,
    kst,
    menu,
    Clock,
    numbers,
    overfit,
)


def changed(old, new, m, end):
    before = {x.id: x for x in old}
    after = {x.id: x for x in new}
    total = len(before.keys() ^ after.keys())
    for k in before.keys() & after.keys():
        # At a training boundary a pair of still-open positions cannot count as changed.
        x, y = before[k], after[k]
        total += int(
            min(x.exit, end) != min(y.exit, end) or abs(x.ret(m, end) - y.ret(m, end)) > 1e-10
        )
    return total


def choose(m, pools, r, start, end, history):
    base = book(pools[r, "main", "base"], start, end)
    ref = numbers(base, m, start, end)
    scores = {}
    for option in menu(r):
        trial = book(pools[r, "main", option], start, end)
        stats = numbers(trial, m, start, end)
        delta = changed(base, trial, m, end)
        ok = option == "base" or (
            delta >= 5 and stats["mdd"] >= ref["mdd"] - 1e-11 and stats["cum"] > ref["cum"] + 1e-11
        )
        history.append(
            dict(
                rule=r,
                from_kst=kst(start),
                asof_kst=kst(end),
                option=option,
                changed=delta,
                eligible=ok,
                **stats,
            )
        )
        if ok:
            scores[option] = round(stats["cum"], 11)
    return max(scores, key=scores.get)


def train(m, pools):
    history = []
    chosen = {}
    for r in RULES:
        pick = choose(m, pools, r, JUL, OCT, history)
        months = [choose(m, pools, r, a, b, history) for a, b, _ in MONTH]
        chosen[r] = {"q3": pick, "rolling": months}
        pools[r, "main", "fixed"] = pools[r, "main", pick]
        pools[r, "main", "rolling"] = [
            x
            for mode, (_, start, end) in zip(months, MONTH)
            for x in pools[r, "main", mode]
            if start <= x.plan < end
        ]
    save("training", history)
    print("Walk-forward", chosen)
    return chosen


def detail(x, m, end=END):
    i = int(m.t.searchsorted(x.entry))
    assert m.atime[i] <= x.entry
    return dict(
        id=x.id,
        rule=x.rule,
        policy=x.policy,
        plan_kst=kst(x.plan),
        entry_kst=kst(x.entry),
        atr_close_kst=kst(m.atime[i]),
        atr=m.atr[i],
        atr3_frac=3 * m.atr[i] / x.paid,
        scale=m.factor[i],
        entry=x.paid,
        initial=x.initial,
        final=x.final,
        revisions=x.changes,
        lowered=x.lowered,
        exit_kst=kst(x.exit) if x.exit <= end else "",
        exit=x.sold if x.exit <= end else m.mark(end),
        why=x.why if x.exit <= end else "open",
        ret=x.ret(m, end),
        outside=x.afterhours,
        tie=x.tie,
    )


def paired(m, pools):
    rows = []
    for r in RULES:
        base = book(pools[r, "main", "base"])
        for policy in menu(r)[1:]:
            alternative = {x.id: x for x in pools[r, "main", policy]}
            funded = {x.id for x in book(pools[r, "main", policy])}
            for x in base:
                y = alternative[x.id]
                assert x.paid == y.paid and x.entry == y.entry
                ret = x.ret(m)
                delta = y.ret(m) - ret
                if policy in ("wider", "scale"):
                    assert y.initial >= x.initial - 1e-12
                rows.append(
                    dict(
                        **detail(y, m),
                        window="Q4" if x.entry >= OCT else "Q3",
                        base_ret=ret,
                        base_reason=x.why,
                        base_exit_kst=kst(x.exit),
                        base_initial=x.initial,
                        delta=delta,
                        in_book=x.id in funded,
                        changed=abs(delta) > 1e-10 or x.exit != y.exit,
                    )
                )
    df = pd.DataFrame(rows)
    save("paired", df)
    counts = []
    for (r, win, option), f in df.groupby(["rule", "window", "policy"]):
        d = f.delta
        counts.append(
            dict(
                rule=r,
                window=win,
                policy=option,
                n=len(f),
                median=f.initial.median(),
                wider=(f.initial > f.base_initial + 1e-10).sum(),
                narrower=(f.initial < f.base_initial - 1e-10).sum(),
                revised=f.revisions.gt(0).sum(),
                lowered=f.lowered.gt(0).sum(),
                changed=f.changed.sum(),
                better=(d > 1e-10).sum(),
                worse=(d < -1e-10).sum(),
                saved=((f.base_reason == "stop") & (f.ret > 0)).sum(),
                lost=((f.why == "stop") & (f.base_ret > 0)).sum(),
                skipped=(~f.in_book).sum(),
            )
        )
    save("matched_summary", counts)


def native_chart(m):
    # Same five-minute engine, session clock and raw SOXL signals as R1. Only change
    # the stop line. The intraminute preview is not reproducible on five-minute data.
    sys.path.insert(0, str(A / "r1_open_20261215"))
    import study as native

    b = native.load()
    original = native.resolve
    baseline = (
        read(A / "r1_entry_20261215/summary.csv")
        .query("test=='main' and key=='base'")
        .set_index("window")
    )
    # Map each 5m wall time to the most recently closed 15m interval.
    end15 = prior_bars(m)
    z = end15.index.searchsorted(b.t, "right") - 1
    vol = end15.atr.to_numpy()[z]
    mult = end15.factor.to_numpy()[z]
    assert np.isfinite(vol[b.t < END]).all() and np.isfinite(mult[b.t < END]).all()

    def resolve(b, j, last, rule):
        if mode == "base":
            return original(b, j, last, rule)
        px = b.o[j]
        k = min(last, b.t.searchsorted(b.deadline[j]))
        t = b.t[j + 1 : k]
        w = widths(
            "r1", mode, px, vol[j], mult[j], vol[j + 1 : k], (t - b.t[j]) // MIN, tradable(t)
        )
        line = px * (1 - w)
        hits = np.flatnonzero((b.l[j + 1 : k] <= line) | (b.h[j + 1 : k] >= px * 1.05 * 1.0002))
        if not len(hits):
            if k < last:
                return k, b.deadline[j], b.o[k] if b.t[k] == b.deadline[j] else b.c[k - 1], "LOC"
            return k - 1, b.t[k - 1] + native.P, b.c[k - 1], "mark"
        h = int(hits[0])
        n = j + 1 + h
        if b.l[n] <= line[h]:
            return n, b.t[n] + native.P, min(line[h], b.o[n]), "SL"
        return n, b.t[n] + native.P, max(px * 1.05, b.o[n]), "TP"

    rows = []
    daily = {}
    with patch.object(native, "resolve", resolve):
        for win, (a, end) in PERIODS.items():
            for mode in menu("r1"):
                if mode == "minute":
                    continue
                stats, xs, nav = native.run(b, a, end, native.BASE)
                if mode == "base" and win in ("Q3", "Q4", "M12"):
                    ref = baseline.loc["Dec" if win == "M12" else win]
                    np.testing.assert_allclose(
                        [stats[k] for k in ("n", "ret", "mdd")],
                        ref[["n", "ret", "mdd"]].to_numpy(float),
                        rtol=1e-9,
                    )
                rows.append(dict(window=win, policy=mode, stops=xs.reason.eq("SL").sum(), **stats))
                if win == "Q4":
                    sessions = b.sd[(b.t >= a) & (b.t < end)]
                    closes = nav[1:][np.r_[sessions[:-1] != sessions[1:], True]]
                    assert len(closes) == 51
                    daily["r1_chart_" + mode] = closes / np.r_[1.0, closes[:-1]] - 1
    save("r1_chart", rows)
    return daily


def prior_bars(m):
    # Derive a lookup from the as-of state. Also valid when the next minute is missing.
    frame = pd.DataFrame({"atr": m.atr, "factor": m.factor}, index=m.atime)
    frame = frame[(frame.index >= JUL - 1440 * MIN) & (frame.index <= END)]
    return frame[~frame.index.duplicated()].sort_index()


def path_stats(v, dates, base):
    d = pd.Series(np.log1p(v) - np.log1p(base), index=pd.to_datetime(dates))
    weekly = d.groupby(d.index.to_period("W-SUN")).sum()
    data = pd.DataFrame({"trial": np.log1p(v), "ref": np.log1p(base)}, index=d.index)
    table = data.groupby(data.index.to_period("W-SUN")).sum()
    delta = np.exp(data.trial.sum()) - np.exp(data.ref.sum())

    def drop_top(frame):
        score = frame.trial - frame.ref
        i = score.idxmax()
        removed = np.exp(frame.trial.sum() - frame.loc[i, "trial"]) - np.exp(
            frame.ref.sum() - frame.loc[i, "ref"]
        )
        return str(i)[:10], removed

    day, day_out = drop_top(data)
    best, week_out = drop_top(table)
    return dict(
        delta=delta,
        positive_weeks=(weekly > 1e-10).sum(),
        negative_weeks=(weekly < -1e-10).sum(),
        best_week=best,
        without_week=week_out,
        best_day=day,
        without_day=day_out,
    )


def evaluate(m, pools):
    stats, ledger = [], []
    daily = {}
    cal = read(AST / "xnys.csv").iloc[:, 0]
    dates = cal.loc[(cal >= "2026-10-01") & (cal <= "2026-12-11")].to_list()
    assert len(dates) == 51
    time = np.array([pd.Timestamp(x + " 20:00", tz=ET).value for x in dates])
    assert time[-1] == END
    clock = Clock(m)
    cuts = (time - JUL) // MIN
    for (r, test, mode), pool in pools.items():
        for win, (a, end) in PERIODS.items():
            if test != "main" and win != "Q4":
                continue
            if mode in ("rolling", "fixed", "percent") and win == "Q3":
                continue
            xs = book(pool, a, end)
            info = numbers(xs, m, a, end)
            row = dict(
                rule=r,
                case=test,
                policy=mode,
                window=win,
                stops=sum(x.exit <= end and x.why == "stop" for x in xs),
                targets=sum(x.exit <= end and x.why == "target" for x in xs),
                outside=sum(x.exit <= end and x.afterhours for x in xs),
                **info,
            )
            if win == "Q4":
                curve = clock.curve(xs)[0][cuts]
                returns = curve / np.r_[1.0, curve[:-1]] - 1
                assert np.isclose((1 + returns).prod(), 1 + info["cum"])
                daily[f"{r}_{test}_{mode}"] = returns
                row.update(path_stats(returns, dates, daily[f"{r}_{test}_base"]))
                for x in xs:
                    ledger.append(dict(**detail(x, m), case=test, strategy=mode))
            stats.append(row)
    save("results", stats)
    save("ledger", ledger)
    return dates, daily


def diagnostics(dates, daily):
    panel = pd.DataFrame(daily, index=dates)
    panel.index.name = "date"
    assert np.isfinite(panel).all().all()
    basic = [r + "_main_" + p for r in RULES for p in menu(r)]
    core = panel[basic]
    assert core.shape == (51, 31)
    save("daily", panel.reset_index())
    out = {}
    for label, df in (("core", core), ("all", panel)):
        i = int(np.argmax((df + 1).prod().to_numpy()))
        out[label] = dict(
            line=overfit.report_line(df, chosen=i, generation=20),
            by_return=overfit.cscv_pbo(df, metric="return"),
            best=df.columns[i],
            distinct=len(df.T.round(10).drop_duplicates()),
        )
        print(label, out[label]["line"], df.columns[i], flush=True)
    return out


def run():
    m, pools, checks = prepare()
    checks["selections"] = train(m, pools)
    paired(m, pools)
    dates, daily = evaluate(m, pools)
    daily.update(native_chart(m))
    import r1_timing

    cuts = np.array([(pd.Timestamp(x + " 20:00", tz=ET).value - JUL) // MIN for x in dates])
    daily.update(r1_timing.run(m, pools, cuts))
    daily.update(r1_timing.asks(m, cuts, checks))
    checks["bias"] = diagnostics(dates, daily)
    (HERE / "checks.json").write_bytes(
        (json.dumps(checks, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    )


if __name__ == "__main__":
    run()
