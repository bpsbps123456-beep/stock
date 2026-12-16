"""Additional controls. Derive every entry afresh under the altered chart state."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd

from sealed import base, astra, LAST, END, MIN, full
from slot_signals import red, rest, session_signals
from study_atr import ET, WIDTH, RULES, tradable, book, numbers


def red_plays(m, bt, run):
    original = bt.resolve
    out = {}
    bars = astra.mk.chart(m)
    rank = astra.ranks(bars).slot.to_numpy()
    close = bars.index.to_numpy()

    def resolve(b, j, cut, cap, stop, *args):
        # A native 5-minute bar can open in a gap in the 1-minute recording.
        i = close.searchsorted(b["t"][j], "right") - 1
        assert i >= 0 and close[i] <= b["t"][j]
        high = rank[i] >= 0.5
        if p == "slot":
            stop = (3.0 if high else 1.5) * bars.atr.iloc[i] / b["o"][j]
        elif p == "double" and high:
            stop *= 2.0
        return original(b, j, cut, cap, stop, *args)

    with patch.object(bt, "resolve", resolve):
        for p in ("base", "slot", "double"):
            out["r1", p] = [
                base.Replay(
                    i,
                    "r1",
                    x["entry"],
                    x["entry"],
                    x["exit"],
                    x["entry_px"],
                    x["exit_px"],
                    {"SL": "stop", "TP": "target", "open": "open"}.get(x["how"], "close"),
                    policy=p,
                )
                for i, x in enumerate(run())
            ]
    return out


def minute_trade(m, s, p, one):
    # v3 and the rebound trade watch the entry minute on the original chart.
    deal = one(m, s, p, "main")
    i = s.i
    target, touch, _ = base.thresholds("b50" if s.rule == "v3" else "low", deal.paid)
    sl = deal.paid * (1 - deal.initial)
    if m.l[i] <= sl:
        return replace(deal, exit=int(m.ends[i]), sold=sl, why="stop", final=deal.initial)
    if m.h[i] >= touch:
        return replace(deal, exit=int(m.ends[i]), sold=target, why="target", final=deal.initial)
    return deal


def timed(m, row, p):
    r, t, until = row
    i = int(m.t.searchsorted(t))
    assert m.t[i] == t
    price = m.o[i] if r == "day" else m.mark(t)
    sold = m.auction_px(until) if r == "day" else m.mark(until)
    reason = "close" if r == "day" else "time"
    if p == "slot":
        line = price - (3.0 if m.rank[i] >= 0.5 else 1.5) * m.atr[i]
        ids = np.flatnonzero(m.l[i : m.t.searchsorted(until)] <= line)
        if len(ids):
            j = int(ids[0]) + i
            until, sold, reason = int(m.ends[j]), min(m.o[j], line), "stop"
    return base.Replay(i, r, t, t, until, price, sold, reason, policy=p)


def verify_chart(plays):
    archived = base.read(base.EXEC / "results/ledger.csv").query("scenario=='chart' and rule!='b50'")
    old = base.read(base.OLD / "results/ledger.csv").query("window=='h2' and code=='T8a180'")
    rows = {}
    for r in RULES:
        xs = [x for x in plays[r, "base"] if x.entry < END]
        if r == "v3":
            a, b = old.paid, old.sold
            times = [pd.Timestamp(t, tz="Asia/Seoul").value for t in old.start_kst]
            exits = [pd.Timestamp(t, tz="Asia/Seoul").value for t in old.end_kst]
        else:
            q = archived.loc[archived.rule == r]
            a, b, times, exits = q.entry_px, q.exit_px, q.entry, q.exit
        np.testing.assert_array_equal([x.entry for x in xs], times, err_msg=r)
        np.testing.assert_array_equal([min(x.exit, END) for x in xs], np.minimum(exits, END), err_msg=r)
        np.testing.assert_allclose([x.paid for x in xs], a, rtol=0, atol=1e-8, err_msg=r)
        np.testing.assert_allclose(
            [x.sold if x.exit <= END else np.nan for x in xs], b, rtol=0, atol=1e-8, err_msg=r
        )
        rows[r] = len(xs)
    return rows


def rebuild(m, one):
    x, soxl = full("SOXX"), full("SOXL")
    out = red({"SOXS": m, "SOXX": x, "SOXL": soxl}, lambda bt, run: red_plays(m, bt, run))
    for p in ("base", "slot", "double"):

        def filled(m, s):
            return minute_trade(m, s, p, one)

        out["v3", p] = rest(m, x, filled)
        rows = session_signals(m, soxl, filled)
        out["low", p] = rows["low"]
        if p != "double":
            for r in ("gap", "day"):
                out[r, p] = [timed(m, row, p) for row in rows[r]]
    return out


def variants(m, pools, orders, one):
    plays = rebuild(m, one)
    check = verify_chart(plays)
    print("native ledgers", check, flush=True)
    variants = {}
    for (r, p), xs in plays.items():
        variants[r, "chart", p] = [x for x in xs if tradable(x.entry)]
        rows = [(r, x.plan, x.exit) for x in xs]
        signals = orders(m, rows, 1)[r]
        feedback = [one(m, s, p, "main") for s in signals]
        if p == "base":
            assert [x.plan for x in feedback] == [x.plan for x in pools[r, "main", "base"]]
        else:
            variants[r, "feedback", p] = feedback
    # Controls keep the same staircase and only change when a multiplier of two applies.
    sources = {r: pools[r, "main", "base"] for r in WIDTH}
    with patch.object(m, "factor", np.full(len(m.t), 2.0)):
        for r in WIDTH:
            for p in ("all2", "low2"):
                items = []
                for x in sources[r]:
                    i = int(m.t.searchsorted(x.entry))
                    until = int(m.closes[m.closes.searchsorted(x.entry, "right") + 1])
                    s = base.Signal(x.id, r, x.plan, i, until)
                    y = base.simulate(m, s, "scale") if p == "all2" or m.rank[i] < 0.5 else x
                    items.append(replace(y, policy=p))
                variants[r, "main", p] = items
    assert len(variants) == 27
    return variants, check


def run(m, pools, panels, orders, one, path, save, periods, dayrows):
    with patch.object(base, "END", LAST):
        extra, check = variants(m, pools, orders, one)
    stats, history = [], []
    data = {}
    z = astra.mk.chart(m)
    pct = astra.ranks(z).slot.to_numpy()
    times = z.index.to_numpy()

    def known(entry):
        i = times.searchsorted(entry, "right") - 1
        assert times[i] <= entry and i >= 0
        return dict(rank=pct[i], atr=z.atr.iloc[i], atr_kst=base.kst(int(times[i])))

    for win in ("Q3", "Q4", "Dec"):
        a, b = periods[win]
        for (r, case, p), xs in extra.items():
            ref = extra[r, "chart", "base"] if case == "chart" else pools[r, "main", "base"]
            base_trades = book(ref, a, b)
            trades = book(xs, a, b)
            orig = numbers(base_trades, m, a, b)
            v = numbers(trades, m, a, b)
            old = {x.plan for x in base_trades}
            new = {x.plan for x in trades}
            stats.append(
                dict(
                    rule=r,
                    case=case,
                    policy=p,
                    window=win,
                    orig=orig["cum"],
                    delta=v["cum"] - orig["cum"],
                    delta_mdd=v["mdd"] - orig["mdd"],
                    added=len(new - old),
                    skipped=len(old - new),
                    **v,
                )
            )
            history.extend(
                dict(
                    rule=r,
                    case=case,
                    policy=p,
                    window=win,
                    plan=base.kst(x.plan),
                    entry=base.kst(x.entry),
                    paid=x.paid,
                    why=x.why if x.exit <= b else "open",
                    exit=base.kst(x.exit) if x.exit <= b else "",
                    ret=x.ret(m, b),
                    **known(x.entry),
                )
                for x in trades
            )
            if win not in data and win != "Dec":
                data[win] = panels[win][
                    [col for col in panels[win] if not col.endswith(("_rolling", "_fixed"))]
                ].copy()
            dates = (
                [d for d in panels["Q4"].index if d >= "2026-12-01"] if win == "Dec" else data[win].index
            )
            ticks = np.array([pd.Timestamp(d + " 20:00", tz=ET).value for d in dates])
            nav = path(m, trades, a, b)[(ticks - a) // MIN]
            nav[-1] = 1.0 + v["cum"]
            dayrows.extend(
                dict(rule=r, policy=p, case=case, window=win, day=d, nav=y) for d, y in zip(dates, nav)
            )
            if win == "Dec":
                continue
            frame = data[win]
            frame[f"{r}_{case}_{p}"] = nav / np.r_[1.0, nav[:-1]] - 1
    save("sensitivity", stats)
    save("sensitivity_ledger", history)
    summary = {"replicated": check}
    for win, frame in data.items():
        assert frame.shape[1] == 151
        i = int(np.argmax((frame + 1).prod().values))
        summary[win] = dict(
            line=base.overfit.report_line(frame, chosen=i, generation=22),
            best=frame.columns[i],
            distinct=len(frame.T.round(10).drop_duplicates()),
        )
    save("sensitivity_daily", pd.concat(data, names=["window", "date"]).reset_index())
    return summary
