"""Preregistered sensitivities and separately labelled generation-12 challenge."""

from __future__ import annotations
import json
import numpy as np
import pandas as pd

from observations import attach, modes, LATER
from market import Market, HERE, MINUTES
from exits import HOLD, Rule, grid, simulate, paths
from engine import stats, run, contrib
from run_study import save, result, compact, combined, Item, choose, rank
from gbrc import overfit

RULES = grid()
ADDITIONAL = (
    Rule("B", 3, giveback=1),
    Rule("R", 3),
    Rule("P", 2),
    Rule("P", 3),
    Rule("P", 5),
    Rule("F", 3),
)
RULES.update({r.label: r for r in ADDITIONAL})
STUDY = ["hold", "L1", "L2", "L3", "L5", "S3", "T2x1", "T3x1", "T3x2", "T5x1"] + [
    r.label for r in ADDITIONAL
]
STRESS = ["hold", "L1", "L2", "L3", "L3h", "L5", "S3", "T3x1", "T3x2", "B3x1", "R3", "P3", "F3"]


def quote_paths(p, plan, r, detail=False):
    # First valid quote in minutes [5,9), [15,19) or [25,29).
    # The new sell order starts after that interval, never inside the fill minute.
    return [simulate(p, plan, r, LATER[m], quotes=p.quotes[m], detail=detail) for m in MINUTES]


def challenge(p):
    rows, rolls, all_paths = [], [], {}
    for name, plan in modes(p).items():
        for label in STUDY:
            r = RULES[label]
            sims = paths(p, plan, r, detail=True)
            key = name + "|" + label
            all_paths[key] = Item(key, name, r, sims)
    ranking = rank(all_paths, p.july, p.oct)
    for key, z in all_paths.items():
        rows.append(
            dict(
                model=z.name,
                id=z.rule.label,
                rank_q3=ranking.index(key) + 1,
                missing=max(x.missing.sum() for x in z.sims),
                carries=max(sum(e[2] == "carry" for e in x.events) for x in z.sims),
                **compact(p, z.sims),
            )
        )
    save(rows, "challenge")
    # Rolling challenger selection among all 64 models, not a retrospective switch.
    picks = choose(p, all_paths)
    plans = modes(p)
    tradelog, schedule = {}, {}
    last = None
    for m, key in picks.items():
        choice = all_paths[key]
        lo, hi = p.months[m]
        source = plans[choice.name]
        if last is None or last.rule != choice.rule:
            schedule[lo] = choice.rule
        if lo not in source and (last is None or last.name != choice.name):
            tradelog[lo] = run(p, source, detail=True).holdings[lo - 1]
        tradelog.update({i: w for i, w in source.items() if lo <= i < hi})
        last = choice
    sims = paths(p, tradelog, HOLD, schedule=schedule, start_exit=p.first[9], detail=True)
    for m, key in picks.items():
        rolls.append(dict(month=m, id=key, **result(sims, *p.months[m])))
    for w in ("Sep+", "Q4", "Nov+", "Dec"):
        rolls.append(dict(month=w, id="rolling", **result(sims, *p.windows[w])))
    save(rolls, "challenge_rolling")
    matrix = pd.read_csv(HERE / "grid_daily.csv", index_col=0)
    assert matrix.index.equals(p.days[p.july :])
    extra = {k: combined(z.sims, p.july) for k, z in all_paths.items()}
    full = pd.DataFrame(extra, index=matrix.index)
    save(full.reset_index(names="day"), "challenge_daily")
    common = sorted(set(full) & set(matrix))
    assert np.max(np.abs(matrix[common].values - full[common].values)) < 1e-9
    merged = pd.concat([matrix, full.drop(columns=common)], axis=1)
    info = {
        "hash": p.execution_digest,
        "pick": ranking[0],
        "rolling": picks,
        "shared": len(common),
        "n": len(merged.columns),
    }
    for key in dict.fromkeys([ranking[0], "daily|T3x1", "volume|T3x1"]):
        info[key] = overfit.report_line(merged.values, merged.columns.get_loc(key), 12)
    (HERE / "stress.json").write_bytes((json.dumps(info, ensure_ascii=False, indent=2) + "\n").encode())
    print("challenge", info, flush=True)
    return all_paths


def cases(p):
    observed = p.days.get_loc("2026-11-20")
    for tag, name, lo in [
        ("Nov", "old", p.nov),
        ("Nov", "volume", p.nov),
        ("keep", "keep", p.nov),
        ("late", "late", p.nov),
        ("actual", "late", observed),
        ("actual", "keep", observed),
        ("actual", "volume", observed),
        ("Dec", "old", p.dec),
        ("Dec", "volume", p.dec),
        ("Dec8", "old", p.late),
        ("Dec8", "volume", p.late),
        ("Q4", "old", p.oct),
        ("Q4", "volume", p.oct),
    ]:
        yield tag, name, lo, p.fresh(name, lo)


def independent(p):
    summary, trade_log, day_log = [], [], []
    for tag, name, lo, plan in cases(p):
        for label in dict.fromkeys([*STRESS, "C3", "T2x1", "T5x1", "L4", "L6", "L8", "L10", "N3"]):
            r = RULES[label]
            books = paths(p, plan, r, detail=True)
            quote = quote_paths(p, plan, r, detail=True)
            measures = dict(tag=tag, name=name, start=p.days[lo], rule=label)
            for key, xs in (("open", books), ("quote", quote)):
                row = result(xs, lo, p.t)
                missing = max(x.missing.sum() for x in xs)
                summary.append(
                    dict(
                        **measures,
                        method=key,
                        **row,
                        missing=missing,
                        count=np.mean([len(x.fills) for x in xs]),
                        **{"r" + str(m): stats(x.krw[lo:])[0] for m, x in zip(MINUTES, xs)},
                    )
                )
                if label in ("hold", "L1", "L2", "L3", "L3h", "L5", "T3x1", "S3", "P3", "F3", "B3x1"):
                    for m, x in zip(MINUTES, xs):
                        for e in x.fills:
                            trade_log.append(dict(**measures, method=key, minute=m, **trade(p, plan, e)))
                    dailylog(p, day_log, xs, lo, measures, key)
    save(summary, "fresh")
    save(day_log, "fresh_daily")
    save(trade_log, "fresh_trades")


def trade(p, plan, e):
    # Single-lot mark until next scheduled opening. Descriptive, not additive over time.
    end = min((i for i in plan if i > e.date), default=p.t)
    ref = p.maturity[end, e.j] if end < p.t else p.cl[-1, e.j]
    scale = p.scale[e.date, e.j]
    return dict(
        day=p.days[e.date],
        symbol=p.tickers[e.j],
        entry=p.days[e.first],
        cause=e.cause,
        age=e.date - e.first + 1,
        avg=e.basis / scale,
        price=e.price / scale,
        target=e.raw_target,
        first_price=e.open_price,
        realized=e.price / e.basis - 1,
        next_day=p.days[end] if end < p.t else "last_close",
        next_mark=ref / scale,
        edge=e.qty * (e.price - ref) / e.prev,
    )


def dailylog(p, rows, xs, lo, measures, key):
    kr, us = combined(xs, lo), combined(xs, lo, metric="usd")
    exposure = np.mean([x.exposure[lo:] for x in xs], axis=0)
    turns = np.mean([x.turn[lo:] for x in xs], axis=0)
    for i, d in enumerate(p.days[lo:]):
        rows.append(
            dict(
                **measures,
                method=key,
                day=d,
                krw=kr[i],
                usd=us[i],
                invested=exposure[i],
                turnover=turns[i],
            )
        )


def summary_stress(p, all_paths):
    rows, daily, trades, contributions = [], [], [], []
    for name, plan in modes(p).items():
        for k in dict.fromkeys(STRESS + STUDY):
            r = RULES[k]
            key = name + "|" + k
            basic = all_paths[key].sims if key in all_paths else paths(p, plan, r, detail=True)
            trials = {
                "open": basic,
                "quote": quote_paths(p, plan, r, True),
                "lag1": paths(p, plan, r, lag=1),
            }
            if r.kind == "L":
                trials.update(
                    {
                        "close1m": paths(p, plan, r, qualify="close"),
                        "two_bars": paths(p, plan, r, qualify="second"),
                        "five_cents": paths(p, plan, r, barrier=0.05),
                        "opening_gain": paths(p, plan, r, improve=True),
                    }
                )
            for method, sims in trials.items():
                info = dict(name=name, rule=k, method=method)
                for w in ("H2", "Q3", "Q4", "Nov+", "Dec", "Dec8+", "Aug+"):
                    lo, hi = p.windows[w]
                    row = result(sims, lo, hi)
                    rows.append(
                        dict(
                            **info,
                            window=w,
                            **row,
                            missing=max(x.missing[lo:hi].sum() for x in sims),
                            fee10=np.mean([stats(x.net(0.001)[lo:hi])[0] for x in sims])
                            if method == "open"
                            else None,
                            fee25=np.mean([stats(x.net(0.0025)[lo:hi])[0] for x in sims])
                            if method == "open"
                            else None,
                            **{"r" + str(m): stats(x.krw[lo:hi])[0] for m, x in zip(MINUTES, sims)},
                        )
                    )
                    if method in ("open", "quote") and w in ("Q4", "Nov+", "Dec", "H2"):
                        vals = [contrib(p, x, lo, hi) for x in sims]
                        for sym in sorted(set().union(*(v.keys() for v in vals))):
                            v = np.mean([d.get(sym, 0.0) for d in vals])
                            contributions.append(dict(**info, window=w, symbol=sym, contribution=v))
                if method in ("open", "quote"):
                    dailylog(p, daily, sims, p.july, dict(name=name, rule=k), method)
                    for m, x in zip(MINUTES, sims):
                        for e in x.fills:
                            trades.append(dict(**info, minute=m, **trade(p, plan, e)))
    save(rows, "stress")
    save(daily, "paths")
    save(contributions, "contributions")
    save(trades, "trades")


def capture(p):
    from limit_proof import LOCK, AUDIT
    from market import manifest

    digest = manifest.sha12(manifest.verify(LOCK))
    manifest.verify(AUDIT)
    proof = pd.read_csv(HERE / "limit_proof.csv")
    proof["backed"] = proof.max_bid >= proof.limit_px
    later = pd.read_csv(HERE / "bid_audit.csv").groupby("id").max_bid.max()
    proof["confirmed"] = proof.backed | (later.reindex(proof.index) >= proof.limit_px)
    rows, losses = [], []
    for (day, m, k), group in proof.groupby(["start", "delay", "level"]):
        start = p.days.get_loc(day)
        end = p.dec if start == p.nov else p.t
        to_open = end == p.dec
        fx = p.fx[end - 1] / p.fx[start - 1]
        plan = p.fresh("old", start)
        weights = plan[start]
        total, ret, backed = (
            1 - sum(weights.values()),
            1 - sum(weights.values()),
            1 - sum(weights.values()),
        )
        live = total
        for row in group.itertuples():
            j = p.id[row.symbol]
            weight = weights[j]
            op = p.op[start, j]
            close = p.op[end, j] if to_open else p.cl[-1, j]
            price = row.limit_px if pd.notna(row.day) else close
            backed_price = row.limit_px if row.backed else close
            total += weight * close / op
            ret += weight * price / op
            backed += weight * backed_price / op
            live += weight * (row.limit_px if row.confirmed else close) / op
            high = p.intra[m]["high"][start:end, j]
            low = p.intra[m]["low"][start:end, j]
            hit = high >= row.limit_px + 0.01 - 1e-9
            assert bool(hit.any()) == pd.notna(row.day)
            if hit.any():
                assert p.days[start + np.argmax(hit)] == row.day
            loss = fx * weight * min(close / op - 1, 0)
            rows.append(
                dict(
                    start=day,
                    finish=p.days[end] if to_open else p.days[-1],
                    valuation="open" if to_open else "close",
                    ticker=row.symbol,
                    delay=m,
                    level=k,
                    initial=weight,
                    mfe=max(high) / op - 1,
                    mae=min(low) / op - 1,
                    return_usd=close / op - 1,
                    day=row.day,
                    minute=row.minute,
                    hit=int(hit.any()),
                    first_bid=int(row.backed),
                    confirmed=int(row.confirmed),
                    loss=loss,
                    protected=loss if hit.any() else 0,
                    unreached=0 if hit.any() else loss,
                    edge=fx * weight * (price - close) / op,
                )
            )
        losses.append(
            dict(
                start=day,
                delay=m,
                level=k,
                hit=group.day.notna().sum(),
                backed=group.backed.sum(),
                hold=total * fx - 1,
                limit=ret * fx - 1,
                bid=backed * fx - 1,
                live=live * fx - 1,
                confirmed=group.confirmed.sum(),
                usd=ret - 1,
                fx=fx - 1,
            )
        )
    save(rows, "reversal")
    save(losses, "reversal_account")
    print(
        "first bid",
        digest,
        proof.backed.sum(),
        "extended",
        proof.confirmed.sum(),
        "/",
        proof.day.notna().sum(),
    )


def compare(p):
    """Residual tests on returns, timed exits and concentration; no model selection."""
    rows, leaveout, swaps, days = [], [], [], []
    for tag, plan in modes(p).items():
        baseline = simulate(p, plan, HOLD, detail=True)
        for key in ("hold", "L1", "L2", "L3", "L5", "L3h", "T3x1", "S3", "B3x1", "P3", "F3"):
            r = RULES[key]
            sims = paths(p, plan, r, detail=True)
            for w in ("H2", "Q4", "Nov+", "Dec", "Aug+"):
                lo, hi = p.windows[w]
                cash = stats(p.fx_ret[lo:hi])[0]
                side = baseline.exposure[lo:hi].mean()
                for m, x in zip(MINUTES, sims):
                    # Ex-post control: allocate a constant fraction of the baseline's
                    # stock risk, retaining the same USD FX. Not an investable signal.
                    share = x.exposure[lo:hi].mean() / side if side else 0.0
                    match = (1 + baseline.usd[lo:hi] * share) * (1 + p.fx_ret[lo:hi]) - 1
                    ret, dd = stats(x.krw[lo:hi])
                    info = dict(name=tag, rule=key, minute=m, window=w)
                    base = stats(baseline.krw[lo:hi])[0]
                    row = dict(
                        **info,
                        ret=ret,
                        dd=dd,
                        cash=cash,
                        exposure=x.exposure[lo:hi].mean(),
                        match=stats(match)[0],
                        base=base,
                        gain=ret - base,
                        edge=ret - stats(match)[0],
                    )
                    for k in (1, 2, 3):
                        top = np.argsort(-x.usd[lo:hi], kind="stable")[:k] + lo
                        a = x.krw[lo:hi].copy()
                        a[top - lo] = p.fx_ret[top]
                        row["no_best" + str(k)] = stats(a)[0]
                        delta = np.log1p(x.krw[lo:hi]) - np.log1p(baseline.krw[lo:hi])
                        top = np.argsort(-delta, kind="stable")[:k]
                        row["no_edge" + str(k)] = np.expm1(delta.sum() - delta[top].sum())
                    rows.append(row)
                    if w == "Nov+" and key in ("T3x1", "L3", "L2", "L1"):
                        for i in range(lo, hi):
                            days.append(
                                dict(
                                    **info,
                                    day=p.days[i],
                                    krw=x.krw[i],
                                    base=baseline.krw[i],
                                    extra=np.log1p(x.krw[i]) - np.log1p(baseline.krw[i]),
                                )
                            )
            if key == "hold":
                continue
            for m, x in zip(MINUTES, sims):
                if m != 15 and r.kind not in ("L", "P", "F", "R"):
                    continue
                recent = [(e.date, e.j) for e in x.fills if e.date >= p.nov]
                base = stats(baseline.krw[p.nov :])[0]
                full = stats(x.krw[p.nov :])[0]
                if key == "T3x1":
                    ignores = [[a] for a in recent] + [[a for a in recent if a[0] >= p.dec]]
                    for n, ignore in enumerate(ignores):
                        test = simulate(p, plan, r, m, ignore=ignore)
                        y = stats(test.krw[p.nov :])[0]
                        label = p.tickers[ignore[0][1]] if n < len(recent) else "all_december"
                        leaveout.append(
                            dict(
                                name=tag,
                                rule=key,
                                minute=m,
                                symbol=label,
                                day=p.days[ignore[0][0]] if n < len(recent) else "",
                                omitted=len(ignore),
                                control=base,
                                full=full,
                                ret=y,
                                gain=y - base,
                            )
                        )
                for lo, hi, w in ((p.oct, p.t, "Q4"), (p.nov, p.t, "Nov+"), (p.dec, p.t, "Dec")):
                    trades = [trade(p, plan, e) for e in x.fills if lo <= e.date < hi]
                    data = np.array([z["edge"] for z in trades])
                    realized = np.array([z["realized"] for z in trades])
                    swaps.append(
                        dict(
                            name=tag,
                            rule=key,
                            minute=m,
                            window=w,
                            count=len(data),
                            improved=(data > 0).sum(),
                            lost=(data < 0).sum(),
                            negative=(realized < 0).sum(),
                            mean=data.mean() if len(data) else None,
                            realized=realized.mean() if len(data) else None,
                        )
                    )
    save(rows, "matched")
    save(leaveout, "leave_out")
    save(swaps, "early")
    save(days, "extra_by_day")


def analyze(p):
    all_paths = challenge(p)
    independent(p)
    summary_stress(p, all_paths)
    capture(p)
    compare(p)


if __name__ == "__main__":
    analyze(attach(Market()))
