"""Robustness to prices, time of day, entry priority and rearming in a single account."""

import copy
from dataclasses import replace
import numpy as np
import pandas as pd
from market import INF, END, WIN, MIN, EXEC, Trade, prior, save, tradable
from rules import Engine, Spec, BASE, windows, rows, join
from liquidity import locked_quotes
from forecasts import locked, MODELS, Decisions
from grade import direct, daily_truth
from replay import resolve
from sources import arrivals

SCENARIOS = (
    "lag1",
    "lag5",
    "lag10",
    "regular",
    "ask1",
    "ask_tick",
    "late",
    "next_stop",
    "extended",
    "hybrid",
    "manual",
)
LEAD = {"base": BASE, "wide": Spec(sl=3), "sl125": Spec(sl=1.25)}
OPTIONS = {
    "lag1": {},
    "lag5": dict(delay=5),
    "lag10": dict(delay=10),
    "regular": dict(regular=True),
    "late": dict(late=True),
}


def refs(case):
    raw = pd.read_csv(EXEC / "results/ledger.csv", float_precision="round_trip")
    names = {}
    for k in ("b50", "r1"):
        f = raw[(raw.rule == k) & (raw.scenario == case)]
        names[k] = [
            Trade(x.id, k, x.plan, x.entry, x.exit, x.entry_px, x.exit_px, x.reason, x.tie)
            for x in f.itertuples()
        ]
        assert names[k]
    return names


def peers(m, case):
    if case in ("extended", "hybrid"):
        pool = pd.read_csv(EXEC / "results/ledger.csv", float_precision="round_trip")
        result = {}
        for k in ("b50", "r1"):
            df = pool[(pool.rule == k) & (pool.scenario == "chart")]
            d = arrivals(df, m, 1)
            book = []
            for x in df.itertuples():
                i = d[x.id]
                if isinstance(i, str) or (book and x.entry < book[-1].exit):
                    continue
                book.append(resolve(x, m, i, m.o[i], outside=case))
            result[k] = book
        return result
    return refs({"ask_tick": "ask1", "late": "lag1"}.get(case, case))


def offers(q):
    return {
        int(t): (v.ask * v.factor, v.bid * v.factor, v.factor * 0.01)
        for t, v in q.iterrows()
        if np.isfinite(v.ask)
    }


def single(e, spec, case, q=None, manage=None):
    """Emit the full list of scheduled entries before capital contention. Quotes alter the barriers."""
    m = e.m
    restricted = case in ("extended", "hybrid")
    mm = copy.copy(m)
    if restricted:
        use = (
            (m.wall >= 240) & (m.wall < 1200)
            if case == "extended"
            else m.rth | (tradable(m.t) & tradable(m.t + MIN))
        )
        mm.h = np.where(use, m.h, np.where(m.auction, m.o, -np.inf))
        mm.l = np.where(use, m.l, np.where(m.auction, m.o, np.inf))
    out = []
    for t, i, j, atr, _ in e.candidates(spec, OPTIONS.get(case, {}).get("delay", 1)):
        if manage is None:
            sl, tp = spec.sl, spec.tp
        else:
            a = manage(t)
            if a is None:
                continue
            sl, tp = a
        price = m.o[i]
        if case in ("ask1", "ask_tick"):
            if m.t[i] not in q:
                continue
            price, _, tick = q[m.t[i]]
        stop = price - atr * sl if sl else -np.inf
        goal = price + atr * tp
        if case == "ask_tick":
            stop = np.floor(stop / tick) * tick
            goal = np.ceil(goal / tick) * tick
        hard = False
        if case == "manual":
            due = ((m.t[i] + 540 * MIN) // (1440 * MIN)) * (1440 * MIN) + 895 * MIN
            if m.t[i] >= due or not m.rth_at(due):
                continue
            cutoff = m.first_open(due)
            if cutoff < 0 or not tradable(m.t[cutoff]):
                continue
            if cutoff < j:
                j = cutoff
                hard = True
        x = prior.fill(
            mm,
            [(t, i, j, stop, goal)],
            "15m_late" if case == "late" else spec.tag,
            case == "regular",
        )[0]
        x = replace(x, paid=price, rule=spec.tag)
        if hard and x.why == "opposite":
            x = replace(x, why="kst2355")
        if x.why in ("stop", "target"):
            k = m.t.searchsorted(x.exit - MIN)
            if (
                (case == "next_stop" and x.why == "stop")
                or case == "manual"
                or (case == "hybrid" and not m.rth[k])
            ):
                n = m.first_open(x.exit)
                if n < 0 or n > j or (case in ("hybrid", "manual") and not tradable(m.t[n])):
                    # Any exceptional missing fill must remain visible in the ledger.
                    x = replace(x, why="unmatched_" + x.why)
                else:
                    x = replace(x, exit=m.t[n], sold=m.o[n], why="late_" + x.why)
        out.append(x)
    return out


def quote_direct(truth, m, q):
    results = []
    for key in MODELS:
        book = direct(truth, key)
        alt = []
        for x in book:
            if x.entry in q and x.exit in q:
                alt.append(replace(x, paid=q[x.entry][0], sold=q[x.exit][1]))
        results.extend(windows(m, alt, "direct", key))
    return results


def same_times(m, q, books):
    """A separate check fixing the fills' times; no claim of market-depth availability."""
    out = []
    for label, book in books.items():
        for scope in ("ask_only", "exit_bid", "bid_incl_limit"):
            alt = []
            n = []
            for x in book:
                buy = q.get(x.entry)
                event = (
                    x.exit < END
                    and scope != "ask_only"
                    and (scope == "bid_incl_limit" or x.why not in ("target", "close"))
                )
                sell = q.get(x.exit) if event else None
                if not buy or (event and not sell):
                    n.append(x.entry)
                    continue
                alt.append(replace(x, paid=buy[0], sold=sell[1] if event else x.sold))
            for result in windows(m, alt, label, scope):
                a, b = WIN[result["window"]]
                result["missing"] = sum(a <= t < b for t in n)
                out.append(result)
    return out


def evaluate(e, q, day):
    m = e.m
    summary = []
    ledger = []
    ref = {}
    for case in SCENARIOS:
        pp = peers(m, case)
        r, b = pp["r1"], pp["b50"]
        books = dict(b50=b, r1=r)
        for key, spec in LEAD.items():
            alerts = single(e, spec, case, q)
            book = join(alerts)
            if case in OPTIONS:
                check = e.simulate(spec, **OPTIONS[case])
                assert [(x.plan, x.exit, x.sold) for x in book] == [
                    (x.plan, x.exit, x.sold) for x in check
                ]
            books[key] = book
            for label, peer in (("b50", b), ("r1", r)):
                books[key + "_" + label] = join(peer, book)
                books[key + "_" + label + "_raw"] = join(peer, alerts)
                books[key + "_" + label + "_flip"] = join(book, peer)
        for key in ("gemma", "chat", "logit", "always"):
            dec = Decisions.from_table(day, key)
            manage = dec.options(BASE, "stop", m)["manage"]
            actual = join(single(e, BASE, case, q, manage))
            books[key + "_stop"] = actual
            books[key + "_mix"] = join(b, actual)
        for k, trades in books.items():
            for result in windows(m, trades, k, case):
                if result["window"] not in ("H2", "Q3", "Q4", "Nov+", "M12", "recent"):
                    continue
                a, z = WIN[result["window"]]
                xs = [x for x in trades if a <= x.entry < z]
                ties = sum(x.tie for x in xs)
                outside = sum(x.exit < INF and not tradable(x.exit) for x in xs)
                misses = sum(x.why.startswith("unmatched") for x in xs)
                summary.append(dict(**result, unmatched=misses, ties=ties, outside=outside))
            if case == "lag1":
                ref[k] = trades
            if k in ("base", "wide", "wide_b50", "base_b50", "sl125", "always_stop") and case in (
                "lag1",
                "ask_tick",
                "manual",
                "hybrid",
            ):
                ledger.extend(rows(m, trades, k + "_" + case))
    return summary, ledger, ref


def transfer():
    m = prior.tape("SOXL")
    e = Engine(m, peers=False)
    out = []
    for key, s in LEAD.items():
        out.extend(windows(m, e.simulate(s), "SOXL", key))
    return out


if __name__ == "__main__":
    day, _ = locked()
    q = offers(locked_quotes())
    e = Engine(prior.tape("SOXS"))
    summary, ledger, ref = evaluate(e, q, day)
    save(summary, "stress.csv")
    save(ledger, "stress_ledger.csv")
    save(same_times(e.m, q, ref), "same_times.csv")
    save(quote_direct(daily_truth(e.m, day), e.m, q), "daily_quotes.csv")
    save(transfer(), "transfer.csv")
    print(
        pd.DataFrame(summary)
        .query(
            "window=='Q4' and group in ('b50','base','wide','wide_b50','base_b50','always_stop','gemma_stop')"
        )
        .pivot(index="rule", columns="group", values="cum")
        .round(3)
    )
    print("Unmatched executions", max(x["unmatched"] for x in summary))
