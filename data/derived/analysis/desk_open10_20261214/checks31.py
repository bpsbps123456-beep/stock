"""Execution stress, incremental buy attribution, paired dates and issuers."""

from __future__ import annotations

import numpy as np

from signals31 import s, run, MANUAL
from ledger31 import group, Tape, NOW, PRIMARY
from study31 import stats, periods

CASES = ("carry", "switch", "fresh")
# Existing grid entries revisited after the sweep. Never enter the pick() function.
REVIEW = ["Hv50_25", "Hp150_25", "Op50_25"]
KEYS = [NOW, *PRIMARY, *REVIEW, "cash_25", "cash_50", "cash_100", "time_50", "time_100"]
BOTH = ("open", "manual")


def paths(tape, name, mode, case, **kw):
    if case == "switch":
        return group(tape, NOW, mode == "manual", schedule={tape.p.nov: name}, **kw)
    return group(tape, name, mode == "manual", scenario=tape.p.nov if case == "fresh" else "defense", **kw)


def executions(tape, root):
    p = tape.p
    out = []
    variants = {
        "main": {},
        "close": dict(strict=True),
        "wait5": dict(slow=5),
        "wait15": dict(slow=15),
        "combined": dict(slow=15, strict=True),
        "minute": dict(minute_bar=True),
    }
    for mode in BOTH:
        for stress, opts in variants.items():
            for case in CASES:
                if stress == "minute" and (case == "switch" or mode == "open"):
                    continue
                for name in KEYS:
                    if stress == "minute" and name not in PRIMARY:
                        continue
                    if stress not in ("main", "close") and name not in PRIMARY + REVIEW:
                        continue
                    z = paths(tape, name, mode, case, **opts)
                    for tag, (a, b) in periods(p).items():
                        if case != "carry" and a < p.nov:
                            continue
                        out.append(
                            dict(mode=mode, test=stress, case=case, name=name, period=tag, **stats(z, a, b))
                        )
    s.src.save(root, "stress", out)


def rolling_starts(tape, root):
    p = tape.p
    out = []
    for mode in BOTH:
        for i in range(p.nov, p.t):
            for name in KEYS:
                z = group(tape, name, mode == "manual", scenario=i)
                for horizon in (0, 5, 10, 15):
                    end = i + horizon if horizon else p.t
                    if end <= p.t:
                        st = stats(z, i, end)
                        out.append(
                            dict(
                                mode=mode,
                                name=name,
                                start=p.days[i],
                                last=p.days[end - 1],
                                days=end - i,
                                horizon=horizon,
                                **{
                                    k: st[k]
                                    for k in ("ret", "usd", "dd", "low", "worst", "exits", "exposure")
                                },
                            )
                        )
    df = s.src.save(root, "starts", out)
    summary = []
    for (mode, horizon), rows in df.groupby(["mode", "horizon"]):
        pivot = rows.pivot(index="start", columns="name", values="ret")
        assert len(pivot) == 29 - max(horizon - 1, 0) and pivot.notna().all().all()
        for name in KEYS:
            a = pivot[name]
            d = a - pivot[NOW]
            summary.append(
                dict(
                    mode=mode,
                    horizon=horizon,
                    name=name,
                    starts=len(a),
                    mean=a.mean(),
                    median=a.median(),
                    worst=a.min(),
                    mean_diff=d.mean(),
                    worst_diff=d.min(),
                    wins=sum(d > 1e-10),
                    ties=sum(abs(d) <= 1e-10),
                    losses=sum(d < -1e-10),
                    worst_dd=rows.loc[rows.name == name, "worst"].min(),
                )
            )
    s.src.save(root, "starts_summary", summary)


def interval_mark(tape, track, scenario, lag, i, j):
    # At the next rebalance mark the incremental purchase at a hypothetical sale
    # before mixing with the next order. Earlier full take-profits take priority.
    e, p = tape.env, tape.p
    plan = e.plan("pair5", scenario)
    for t in range(i, p.t):
        if t > i:
            if j in p.terminal.get(t, {}):
                return t, p.terminal[t][j], "settled"
            if t in plan:
                price = tape.quotes[lag][t][j][0] if lag in MANUAL and p.off[t] else p.op[t, j]
                return t, price, "rotate"
        if (t, j) in track.profits:
            return t, track.profits[t, j] * p.scale[t, j], "exit"
    return p.t - 1, p.cl[-1, j], "end"


def paired(tape, root):
    """Same immediate account trades and same mark for both alternatives. No strategy fitting."""
    p = tape.p
    data = []
    for mode in BOTH:
        for case, scenario in (("carry", "defense"), ("fresh", p.nov)):
            z = paths(tape, NOW, mode, case, audit=True)
            for w in z:
                for event in w.orders:
                    i, j, lag = event.i, event.j, event.lag
                    c = tape.coverage[i, j]
                    k, value, why = interval_mark(tape, w, scenario, lag, i, j)
                    value /= p.scale[i, j]
                    assert value > 0 and event.planned > 0
                    px = event.px
                    strike, delay = tape.price(lag, i, j, "Op100", 0)
                    hit = int(strike > 0)
                    cents = int(np.floor(c.regular * 99 + 1e-9))
                    bar = int(c.low * 100 <= cents - 1 + 1e-8)
                    old = value / px - 1
                    new = value / strike - 1 if hit else 0.0
                    signal = tape.hits.get((lag, i, j, "Op100"))
                    data.append(
                        dict(
                            mode=mode,
                            case=case,
                            lag=lag,
                            day=p.days[i],
                            ticker=c.ticker,
                            original=px,
                            regular=c.regular,
                            limit=cents / 100,
                            low=c.low,
                            low_hit=bar,
                            planned=event.planned,
                            existing=event.old,
                            hit=hit,
                            sec=delay,
                            still5=signal.slow5 if hit else 0,
                            still15=signal.slow15 if hit else 0,
                            mark_day=p.days[k],
                            why=why,
                            mark=value,
                            base=old,
                            dip=new,
                            diff=new - old,
                            base_eod=event.mark / px - 1,
                            dip_eod=(event.mark / strike - 1) if hit else 0.0,
                        )
                    )
    d = s.src.save(root, "paired_trades", data)
    summary = []
    for (mode, case, lag), group_ in d.groupby(["mode", "case", "lag"]):
        for tag, (lo, hi) in periods(p).items():
            if lo < p.nov and case != "carry":
                continue
            x = group_[(group_.day >= p.days[lo]) & (group_.day <= p.days[hi - 1])]
            if x.empty:
                continue
            hit, miss = x[x.hit == 1], x[x.hit == 0]
            up, down = miss[miss.base > 1e-10], miss[miss.base < -1e-10]
            savings = (hit["diff"] * hit.planned).sum()
            lost = (up.base * up.planned).sum()
            avoided = -(down.base * down.planned).sum()
            assert abs(savings - lost + avoided - (x["diff"] * x.planned).sum()) < 1e-9
            summary.append(
                dict(
                    mode=mode,
                    case=case,
                    lag=lag,
                    period=tag,
                    total=len(x),
                    still5=sum(hit.still5),
                    still15=sum(hit.still15),
                    hits=len(hit),
                    hit_days=hit.day.nunique(),
                    names=hit.ticker.nunique(),
                    before1=sum(hit.sec < 60),
                    before3=sum(hit.sec < 180),
                    before5=sum(hit.sec < 300),
                    median_sec=hit.sec.median(),
                    low_only=sum((x.low_hit > x.hit)),
                    quote_only=sum((x.hit > x.low_hit)),
                    hit_pct=len(hit) / len(x),
                    hit_dollars=hit.planned.sum() / x.planned.sum(),
                    missed=len(miss),
                    missed_up=len(up),
                    missed_down=len(down),
                    gained=savings,
                    forgone=lost,
                    avoided=avoided,
                    net=savings - lost + avoided,
                    hit_avg=hit.dip.mean(),
                    hit_eod_avg=hit.dip_eod.mean(),
                    hit_eod_wins=sum(hit.dip_eod > 1e-10),
                    miss_avg=miss.base.mean(),
                    miss_eod_avg=miss.base_eod.mean(),
                )
            )
    s.src.save(root, "paired_summary", summary)


def resilience(tape, root):
    """Change only the timing decision for one date / one issuer at a time, then replay."""
    p = tape.p
    omit = []
    boot = []
    blended = []
    for mode in BOTH:
        for case in ("fresh", "switch"):

            def simulate(name, **opts):
                return paths(tape, name, mode, case, **opts)

            now = simulate(NOW, audit=True)
            base = stats(now, p.nov, p.t)
            full = np.array([z.krw[p.nov :] for z in now])
            for name in (PRIMARY[1], PRIMARY[-1], "Hv50_25", "time_50"):
                portfolio = simulate(name, audit=True)
                main = stats(portfolio, p.nov, p.t)
                orders = [o for w in portfolio for o in w.orders if o.i >= p.nov]
                assert all(o.rule == name for o in orders)
                for kind, universe in (("date", {o.i for o in orders}), ("symbol", {o.j for o in orders})):
                    for code in sorted(universe):

                        def bypass(i, j):
                            return i >= p.nov and (i if kind == "date" else j) == code

                        result = stats(simulate(name, bypass=bypass), p.nov, p.t)
                        omit.append(
                            dict(
                                mode=mode,
                                case=case,
                                name=name,
                                kind=kind,
                                key=p.days[code] if kind == "date" else p.tickers[code],
                                ret=result["ret"],
                                dd=result["dd"],
                                vs_main=result["ret"] - main["ret"],
                                vs_now=result["ret"] - base["ret"],
                            )
                        )
                # Descriptive, retrospectively matched cash/immediate exposure. Not an investable control.
                cash = simulate("cash_" + name.split("_")[1])
                for label in ("Nov+", "Nov", "Dec"):
                    a, b = periods(p)[label]
                    weights, diff, ref = [], [], []
                    for control, hold, dip in zip(now, cash, portfolio, strict=True):

                        def nav(path):
                            return np.cumprod(1 + path.krw[a:b])

                        def residual(w):
                            c, h = nav(control) * w, nav(hold) * (1 - w)
                            exp = (c * control.exposure[a:b] + h * hold.exposure[a:b]) / (c + h)
                            return exp.mean() - dip.exposure[a:b].mean()

                        if residual(0.0) > 1e-10 or residual(1.0) < -1e-10:
                            continue
                        lo, hi = 0.0, 1.0
                        for _ in range(40):
                            w = (lo + hi) / 2
                            if residual(w) < 0:
                                lo = w
                            else:
                                hi = w
                        assert abs(residual(w)) < 1e-9
                        weights.append(w)
                        mark = w * nav(control)[-1] + (1 - w) * nav(hold)[-1] - 1
                        ref.append(mark)
                        diff.append(nav(dip)[-1] - 1 - mark)
                    if weights:
                        blended.append(
                            dict(
                                mode=mode,
                                case=case,
                                name=name,
                                period=label,
                                matched=len(weights),
                                w=np.mean(weights),
                                control=np.mean(ref),
                                delta=np.mean(diff),
                                worst=min(diff),
                            )
                        )
                # Paired circular moving blocks. Same dates and clocks for the two arms.
                # The three block lengths and the union of all draws are reported.
                alt = np.array([z.krw[p.nov :] for z in portfolio])
                days = full.shape[1]
                for block in (3, 5, 10):
                    deltas = []
                    for seed in range(10):
                        rng = np.random.default_rng(seed)
                        starts = rng.integers(0, days, (1000, (days + block - 1) // block))
                        idx = ((starts[:, :, None] + np.arange(block)) % days).reshape(1000, -1)[:, :days]

                        def subsample(x):
                            return (1 + x[:, idx]).prod(axis=-1).mean(axis=0)

                        deltas.extend(subsample(alt) - subsample(full))
                    d = np.asarray(deltas)
                    q = np.quantile(d, [0.05, 0.5, 0.95])
                    boot.append(
                        dict(
                            mode=mode,
                            case=case,
                            name=name,
                            block=block,
                            samples=len(d),
                            below_0=(d < 0).mean(),
                            mean=d.mean(),
                            lo=q[0],
                            median=q[1],
                            hi=q[2],
                        )
                    )
    s.src.save(root, "bypass", omit)
    s.src.save(root, "matched", blended)
    s.src.save(root, "blocks", boot)


def build(root):
    tape = Tape(s.Environment())
    for fn in (paired, executions, rolling_starts, resilience):
        fn(tape, root)
        print("done", fn.__name__, flush=True)


if __name__ == "__main__":
    run(build)
