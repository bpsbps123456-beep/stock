"""Cash accounts at the official open and in three pre-midnight quote windows."""

from __future__ import annotations

from collections import defaultdict
import sys
import numpy as np

from selection import setup, Features, WINDOWS, table, manifest, save
from acquire import SAMPLE, TIMES, cases
from highs import CLOCKS, LATER, TARGETS, PROOF
from engine import run, contrib
from exits import simulate, Rule, HOLD

KEYS = (
    "desk",
    "monthly",
    "SPY",
    "RSP",
    "USMV",
    "cash",
    "TIME",
    "KoAct",
    "Union",
    "all_07",
    "all_14",
    "all_risk7",
    "switch_07",
    "switch_14",
    "switch_risk7",
    "all_q3",
    "switch_q3",
    "fund_q3",
    "all_rolling",
    "switch_rolling",
    "fund_rolling",
    "all_alt7",
    "all_bq3",
    "switch_bq3",
    "all_broll",
    "switch_broll",
    "all_pairRisk5",
    "all_pairRisk6",
    "all_pairRisk7",
    "all_pairEq6",
    "all_pairRisk0",
    "switch_pairRisk6",
    "switch_pairRisk5",
    "all_tripleFree5",
    "all_pulse_buffer5",
    "all_strong4",
    "all_repeat_buffer5",
    "all_05",
    "all_06",
    "all_08",
    "all_10",
    "all_12",
    "all_20",
    "all_21",
    "all_28",
    "all_35",
    "all_40",
)
COMPARE = (
    "desk",
    "monthly",
    "all_07",
    "all_14",
    "all_pairRisk5",
    "all_pairRisk6",
    "all_pairRisk7",
    "all_risk7",
    "all_pairEq6",
    "switch_07",
    "switch_pairRisk6",
    "switch_14",
    "all_alt7",
    "all_bq3",
)
SALES = (Rule("C", 3), Rule("T", 3, giveback=1), Rule("L", 1), Rule("L", 3))


def attach_quotes(p):
    p.sample = manifest.sha12(manifest.verify(SAMPLE))
    p.quotes = {m: defaultdict(dict) for m in TIMES}
    p.blank = {m: set() for m in TIMES}
    for m in TIMES:
        for i in range(p.initial, p.july):
            p.quotes[m][i] = {j: (v, v) for j, v in enumerate(p.op[i]) if np.isfinite(v)}
    z = table("quotes")
    assert not z.duplicated(["day", "symbol", "minute"]).any()
    for r in z.itertuples():
        i, j = p.days.get_loc(r.day), p.id[r.symbol]
        if not np.isfinite(r.bid):
            assert np.isnan(r.ask)
            p.blank[r.minute].add((i, j))
            continue
        assert 0 < r.bid <= r.ask and 0 <= r.delay < 240
        scale = p.scale[i, j]
        assert np.isfinite(scale)
        p.quotes[r.minute][i][j] = (r.bid * scale, r.ask * scale)
    print("Quotes", p.sample, len(z), int(z.bid.isna().sum()), flush=True)
    p.first_trade = np.full(p.op.shape, np.nan)
    p.intra = {m: {k: np.full(p.op.shape, np.nan) for k in ("high", "px")} for m in CLOCKS}


def attach_highs(p):
    p.highs = manifest.sha12(manifest.verify(PROOF))
    z = table("highs")
    assert not z.duplicated(["day", "symbol"]).any()
    i, j = p.days.get_indexer(z.day), p.tickers.get_indexer(z.symbol)
    assert min(i) >= p.july and min(j) >= 0
    for m in CLOCKS:
        for key in ("px", "high"):
            p.intra[m][key][i, j] = z[key + str(m)]
    p.first_trade[i, j] = z["first"]
    print("Minute highs", p.highs, len(z), flush=True)


def executable(p, plan, m):
    """Never invent a bid on a holding. Cancel that rebalance if no quote is observed.

    A newly selected unquoted security remains in USD as in the original ledger.
    Check every trade was actually requested, even after a cancellation.
    """
    kept, skipped, held = {}, [], set()
    for i, w in sorted(plan.items()):
        held = {j for j in held if np.isfinite(p.op[i, j])}
        absent = {j for j in held | set(w) if np.isfinite(p.op[i, j]) and j not in p.quotes[m][i]}
        assert all((i, j) in p.blank[m] for j in absent), (
            p.days[i],
            m,
            [p.tickers[j] for j in absent],
        )
        if held & absent:
            skipped.extend((i, j, "cancel") for j in held & absent)
            continue
        kept[i] = w
        held = {j for j in w if np.isfinite(p.op[i, j]) and j not in absent}
    return kept, skipped


def realize(p, plan, method, rule=HOLD, detail=False):
    if method == "open" and rule == HOLD:
        return [run(p, plan, detail=detail)]
    if method == "lag":
        return [run(p, plan, lag=1, detail=detail)]
    sims = []
    for minute in TIMES:
        if method == "open":
            sim = simulate(p, plan, rule, minute, detail=detail)
        elif method == "quote":
            valid, skipped = executable(p, plan, minute)
            sim = simulate(p, valid, rule, LATER[minute], detail=detail, quotes=p.quotes[minute])
            sim.events.extend(skipped)
        else:
            raise ValueError(method)
        sims.append(sim)
    return sims


def timeline(p, tag, start):
    if start:
        return {"end": (start, p.t), "first3": (start, start + 3)}
    return {
        k: p.windows[k]
        for k in WINDOWS
        if not (tag.endswith(("_rolling", "_broll")) and p.windows[k][0] < p.first[9])
    }


def average(paths, lo, hi):
    z = slice(lo, hi)
    krw = np.array([a.krw[z] for a in paths])
    nav = np.cumprod(1 + krw, axis=1)
    turn = np.array([a.turn[z] for a in paths])
    usd = np.array([a.usd[z] for a in paths])
    dd = (nav / np.maximum(np.maximum.accumulate(nav, axis=1), 1) - 1).min(axis=1)
    ret = nav[:, -1] - 1

    def fee(cost):
        return float(np.mean(nav[:, -1] * np.prod(1 - cost * turn, axis=1) - 1))

    return dict(
        ret=float(np.mean(ret)),
        dd=float(np.mean(dd)),
        low=float(min(ret)),
        worst=float(min(dd)),
        best=float(max(ret)),
        cancelled=max(
            sum(lo <= i < hi and why == "cancel" for i, j, why in a.events) for a in paths
        ),
        usd=float(np.prod(1 + usd, axis=1).mean() - 1),
        turn=float(np.mean(turn.sum(axis=1))),
        active=float(np.mean((turn > 1e-10).sum(axis=1))),
        count=float(np.mean([a.count[z] for a in paths])),
        exposure=float(np.mean([a.exposure[z] for a in paths])),
        fee10=fee(0.001),
        fee25=fee(0.0025),
        missed=max(
            sum(lo <= i < hi and why == "unfilled" for i, j, why in a.events) for a in paths
        ),
        missing_high=max(int(a.missing[z].sum()) if hasattr(a, "missing") else 0 for a in paths),
        fills=float(
            np.mean([sum(lo <= e.date < hi for e in getattr(a, "fills", ())) for a in paths])
        ),
    )


def quantities(plans, lo, hi):
    lines = []
    for plan in plans:
        held = set()
        swaps, adds, drops = [], [], []
        for i, w in sorted(plan.items()):
            if lo <= i < hi:
                adds.append(len(set(w) - held))
                drops.append(len(held - set(w)))
                swaps.append(min(adds[-1], drops[-1]))
            held = set(w)
        lines.append([sum(adds), sum(drops), sum(swaps), max(swaps, default=0)])
    return dict(zip(("adds", "drops", "swaps", "max_swaps"), np.mean(lines, axis=0)))


def summarize(p, tag, start, plans, method, rule, chains):
    n = len(chains)
    assert n in (1, 3)
    paths = [a for row in chains for a in row]
    assert len(paths) == len(plans) * n
    base = dict(
        name=tag,
        start=p.days[start] if start else "carry",
        method=method,
        exit=rule.label,
        phases=len(plans),
        clocks=n,
    )
    records = []
    for window, (lo, hi) in timeline(p, tag, start).items():
        if rule != HOLD and window not in (
            "end",
            "first3",
            "H2",
            "Q3",
            "Q4",
            "Nov+",
            "Dec",
            "Nov20",
            "Dec8+",
        ):
            continue
        row = dict(**base, window=window, sessions=hi - lo, **average(paths, lo, hi))
        for m, group in zip(TIMES, chains):
            row[f"r{m}"] = float(np.mean([np.prod(1 + a.krw[lo:hi]) - 1 for a in group]))
        if method == "open" and rule == HOLD:
            row.update(quantities(plans, lo, hi))
        records.append(row)
    return records


def attribution(p, tag, method, paths):
    for key in ("H2", "Q3", "Q4", "Nov+", "Dec", "Nov20"):
        lo, hi = p.windows[key]
        values = defaultdict(float)
        for path in paths:
            for firm, value in contrib(p, path, lo, hi).items():
                values[firm] += value / len(paths)
        assert abs(sum(values.values()) - average(paths, lo, hi)["ret"]) < 1e-9
        for ticker, val in sorted(values.items()):
            yield dict(name=tag, method=method, window=key, symbol=ticker, contribution=val)


def path_data(p, tag, method, paths):
    begin = p.first[9] if tag.endswith(("_rolling", "_broll")) else p.july
    for i in range(begin, p.t):
        yield dict(
            name=tag,
            method=method,
            day=p.days[i],
            off=int(p.off[i]),
            ret=np.mean([a.krw[i] for a in paths]),
            low=min(a.krw[i] for a in paths),
            high=max(a.krw[i] for a in paths),
            turn=np.mean([a.turn[i] for a in paths]),
            n=np.mean([a.count[i] for a in paths]),
        )


def groups(plans):
    grouped = defaultdict(list)
    for (tag, start, q), plan in sorted(plans.items()):
        assert len(grouped[tag, start]) == q
        grouped[tag, start].append(plan)
    return grouped


def measure(p, grouped, exits=False):
    main, starts, relations, series = [], [], [], []
    for i, ((tag, start), items) in enumerate(grouped.items()):
        if exits and tag not in TARGETS:
            continue
        for rule in SALES if exits else (HOLD,):
            for method in ("open", "quote") if exits or start else ("open", "quote", "lag"):
                detail = exits or (not start and tag in COMPARE)
                paths = list(
                    zip(*(realize(p, plan, method, rule, detail=detail) for plan in items))
                )
                rows = summarize(p, tag, start, items, method, rule, paths)
                if start:
                    starts += rows
                else:
                    main += rows
                    if method == "lag" or exits:
                        continue
                    arr = [a for v in paths for a in v]
                    if tag in KEYS:
                        series.extend(path_data(p, tag, method, arr))
                    if tag in COMPARE:
                        relations.extend(attribution(p, tag, method, arr))
        if (i + 1) % 200 == 0:
            print("evaluated", i + 1, flush=True)
    if exits:
        data = save("exit", main + starts)
        print("Exit paths", len(data), "missing highs", data.missing_high.max(), flush=True)
        assert not data.missing_high.max()
    else:
        save("evaluation", main)
        save("starts", starts)
        save("attribution", relations)
        save("paths", series)
        print("Main", len(main), "Fresh", len(starts), "Returns", len(series), flush=True)


if __name__ == "__main__":
    p = setup()
    attach_quotes(p)
    g = groups(cases(Features(p)))
    if "--exit" in sys.argv:
        attach_highs(p)
        measure(p, g, exits=True)
    else:
        measure(p, g)
