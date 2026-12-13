"""Behavior, timing, concentration and forward-window diagnostics for generation 17."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import numpy as np

import turnover as t
import ledger as l
import sweep as s
from engine import contrib

BATCH = t.Spec("batch3")
BULK = t.Spec("batch4", 35, 5, "eq")


def focus():
    f = t.table("gate")
    anchors = [
        t.BASE,
        t.MAIN,
        t.KEEP,
        BATCH,
        BULK,
        t.Spec("batch2"),
        t.Spec("batch4"),
        t.Spec("miss2"),
        t.Spec("step2"),
    ]
    picks = [t.Spec.parse(t.read("picks")["Q3"]["name"])]
    descriptive = [t.Spec.parse(name) for name in f.loc[f.Q4_pass | f.new11_pass, "name"]]
    return list(dict.fromkeys(anchors + picks + descriptive))


def controls(v):
    p = v.p
    picks = t.read("picks")
    fixed = t.Spec.parse(picks["Q3"]["name"])
    tests = {
        "rolling": s.rolling(v, picks),
        "desk": [(p.old, set())],
        "time5": [(t.pair.plans(v.x)[t.pair.TIME], set())],
    }
    tests.update({"switch_" + a.name: l.models(v, a, switch=True) for a in focus()})
    # Match September and October fresh initializations as an extra check.
    tests["roll_base"] = l.models(v, t.BASE, p.first[9])
    tests["roll_batch"] = l.models(v, BATCH, p.first[9])
    tests["Q3_new"] = l.models(v, fixed, p.oct)
    tests["Q3_base"] = l.models(v, t.BASE, p.oct)
    for a in focus():
        tests[a.name] = l.models(v, a)
    output = []
    for label, groups in tests.items():
        for mode in s.MODES:
            replay = l.paths(v, groups, mode)
            for name in (
                "H2",
                "Q3",
                "Sep+",
                "Q4",
                "Nov+",
                "Dec",
                "Sep",
                "Oct",
                "Nov",
                "Oct13",
                "Dec8+",
            ):
                lo, hi = p.windows[name]
                if (label.startswith("roll") and lo < p.first[9]) or (
                    label.startswith("Q3_") and lo < p.oct
                ):
                    continue
                output.append(dict(name=label, method=mode, period=name, **l.stat(replay, lo, hi)))
    return t.save("controls", output)


def time_new(v, start):
    return [(t.pair.plans(v.x, start)[t.pair.TIME], set())]


def restart(v, specs=None, prefix=""):
    p = v.p
    rows = []
    for start in range(p.oct, p.t - 4):
        hi = min(start + 20, p.t)
        for a in specs or focus():
            groups = l.models(v, a, start=start, stop=hi)
            for mode in ("open", "quote"):
                rs = l.paths(v, groups, mode)
                for h in (5, 10, 20):
                    if start + h > hi:
                        continue
                    m = l.stat(rs, start, start + h, False)
                    rows.append(
                        dict(
                            name=a.name,
                            method=mode,
                            first=p.days[start],
                            last=p.days[start + h - 1],
                            h=h,
                            **m,
                        )
                    )
    f = t.save(prefix + "restarts", rows)
    scores = []
    for period in ("Q4", "Nov+", "Dec"):
        for (mode, h), g in f[f["first"] >= p.days[p.windows[period][0]]].groupby(["method", "h"]):
            ret = g.pivot(index="first", columns="name", values="ret")
            for name, x in ret.items():
                d = x - ret[t.BASE.name]
                scores.append(
                    dict(
                        period=period,
                        method=mode,
                        h=h,
                        name=name,
                        n=len(x),
                        mean=x.mean(),
                        median=x.median(),
                        low=x.min(),
                        high=x.max(),
                        positive=(x > 0).sum(),
                        avg_edge=d.mean(),
                        median_edge=d.median(),
                        better=(d > 1e-10).sum(),
                        worse=(d < -1e-10).sum(),
                        worst_edge=d.min(),
                        best_edge=d.max(),
                    )
                )
    return t.save(prefix + "starts", scores)


def runs(v, start):
    plans = {a.name: l.models(v, a, start=start) for a in focus()}
    plans["time5"] = time_new(v, start)
    return plans


def step_metrics(p, paths, i):
    return dict(
        trades=np.mean([r.trades[i] for r in paths]),
        turn=np.mean([r.turn[i] for r in paths]),
        weight=np.mean([r.exposure[i] for r in paths]),
        resize=np.mean([r.resize[i] for r in paths]),
    )


def records(v):
    p = v.p
    rows, serial, totals, trading = [], [], [], []
    for start, windows in s.scenarios(p).items():
        for label, groups in runs(v, start).items():
            opened = l.paths(v, groups, "open")
            quoted = l.paths(v, groups, "quote")
            lagged = l.paths(v, groups, "lag")
            for period, (lo, hi) in windows.items():
                for mode, paths in (("open", opened), ("quote", quoted), ("lag", lagged)):
                    results = l.stat(paths, lo, hi)
                    rows.append(dict(period=period, name=label, method=mode, **results))
                    if period in ("Q4", "new11", "new12") and mode != "lag":
                        attribution = defaultdict(float)
                        for r in paths:
                            for ticker, value in contrib(p, r, lo, hi).items():
                                attribution[ticker] += value / len(paths)
                        t.pair.close(sum(attribution.values()), results["ret"])
                        for ticker, value in sorted(
                            attribution.items(), key=lambda q: (-q[1], q[0])
                        ):
                            totals.append(
                                dict(
                                    period=period,
                                    name=label,
                                    method=mode,
                                    symbol=ticker,
                                    contribution=value,
                                )
                            )
                if period in ("Q3", "H2", "first11", "from11"):
                    continue
                curves = {
                    mode: l.mixed(paths, lo, hi)
                    for mode, paths in (("open", opened), ("quote", quoted), ("lag", lagged))
                }
                for k, m in enumerate(t.CLOCKS):
                    curves[f"m{m}"] = l.mixed(quoted[k::3], lo, hi)
                for i in range(lo, hi):
                    serial.append(
                        dict(
                            period=period,
                            name=label,
                            day=p.days[i],
                            **{k: x[i - lo] for k, x in curves.items()},
                            **step_metrics(p, opened, i),
                        )
                    )
            if start != p.nov or len(opened) > 1:
                continue
            r = opened[0]
            for i in range(start, p.t):
                current, prior = r.holdings[i], r.holdings.get(i - 1, {})

                def syms(ids):
                    return " ".join(sorted(p.tickers[j] for j in ids))

                out = (
                    [j for j in prior if v.ranks[i - 1].get(j, 10**6) > 25]
                    if label != "time5"
                    else []
                )
                trading.append(
                    dict(
                        name=label,
                        day=p.days[i],
                        signal=p.days[i - 1],
                        held=syms(current),
                        entered=syms(current.keys() - prior.keys()),
                        left=syms(prior.keys() - current.keys()),
                        missing=syms(j for j in r.targets.get(i, {}) if j not in current),
                        over25=syms(out),
                        krw=r.krw[i],
                        usd=r.usd[i],
                        fx=p.fx_ret[i],
                        **step_metrics(p, [r], i),
                    )
                )
    t.save("detail", rows)
    t.save("series", serial)
    t.save("ledger", trading)
    return t.save("contribution", totals)


def exposures(v, src, lo, hi):
    """Contributions in KRW points, split by overnight vs session at the open."""
    p = v.p
    data = {}
    wealth = 1.0
    for i in range(lo, hi):
        before, after = src.holdings.get(i - 1, {}), src.holdings[i]
        px = p.terminal.get(i, {})
        data[(i, "FX", "currency")] = wealth * p.fx_ret[i]
        factor = wealth * (1 + p.fx_ret[i])
        for j, w in before.items():
            gap = px.get(j, p.op[i, j]) / p.cl[i - 1, j] - 1
            data[(i, p.tickers[j], "gap")] = factor * w * gap
        for j, w in after.items():
            intraday = (1 + src.usd[i]) * w * (1 - p.op[i, j] / p.cl[i, j])
            data[(i, p.tickers[j], "day")] = factor * intraday
        wealth *= 1 + src.krw[i]
    t.pair.close(sum(data.values()), wealth - 1)
    return data


def paired(v, cases=(t.MAIN, t.KEEP, BATCH, BULK), prefix=""):
    p = v.p
    rows, days, stress = [], [], []
    for period, start, lo in (
        ("new11", p.nov, p.nov),
        ("Q4", None, p.oct),
        ("new12", p.dec, p.dec),
    ):
        src = {a.name: l.paths(v, l.models(v, a, start), "open")[0] for a in (t.BASE, *cases)}
        for a in cases:
            a1 = src[a.name]
            a0 = src[t.BASE.name]
            left, right = exposures(v, a0, lo, p.t), exposures(v, a1, lo, p.t)
            for k in sorted(left.keys() | right.keys()):
                i, ticker, part = k
                if ticker == "FX":
                    kind = "currency"
                    rank = rv = None
                else:
                    j = p.id[ticker]
                    if k not in left:
                        kind = "added"
                    elif k not in right:
                        kind = "omitted"
                    else:
                        kind = "shared"
                    mark = i - 1 if part == "day" else i - 2
                    rank = v.ranks[mark].get(j)
                    rv = v.x.rv[mark, j]
                rows.append(
                    dict(
                        name=a.name,
                        period=period,
                        day=p.days[i],
                        symbol=ticker,
                        part=part,
                        kind=kind,
                        rank=rank,
                        rv=rv,
                        base=left.get(k, 0.0),
                        trial=right.get(k, 0.0),
                        diff=right.get(k, 0.0) - left.get(k, 0.0),
                    )
                )
            for mode in ("open", "quote"):
                comps = [l.paths(v, l.models(v, x, start), mode) for x in (t.BASE, a)]
                daily = [l.mixed(r, lo, p.t) for r in comps]
                one, two = daily
                # Multiplicative comparison. For the leave-one-day-out diagnostic,
                # set that day's two portfolio returns to zero with positions frozen.
                advantage = (1 + two) / (1 + one) - 1
                # Zero the same calendar day in every constituent account, then
                # average their terminal returns (also used by the offline chart).
                gross = [np.array([1 + q.krw[lo:] for q in paths]) for paths in comps]
                without = [(x.prod(axis=1)[:, None] / x).mean(axis=0) - 1 for x in gross]
                for ix, i in enumerate(range(lo, p.t)):
                    days.append(
                        dict(
                            name=a.name,
                            period=period,
                            method=mode,
                            day=p.days[i],
                            base=one[ix],
                            trial=two[ix],
                            relative=advantage[ix],
                            ex_base=without[0][ix],
                            ex_trial=without[1][ix],
                        )
                    )
                for count in (1, 3):
                    for end in ("best", "worst"):
                        pos = np.argsort(advantage, kind="stable")
                        ids = pos[-count:] if end == "best" else pos[:count]
                        keep = np.ones(len(one), bool)
                        keep[ids] = False
                        stress.append(
                            dict(
                                name=a.name,
                                period=period,
                                method=mode,
                                omit=end,
                                n=count,
                                days=" ".join(p.days[lo + ids]),
                                base=gross[0][:, keep].prod(axis=1).mean() - 1,
                                trial=gross[1][:, keep].prod(axis=1).mean() - 1,
                            )
                        )
    t.save(prefix + "difference", rows)
    t.save(prefix + "leave_day", days)
    t.save(prefix + "stress", stress)


def exclusion(v, totals, cases=(t.BASE, t.MAIN, t.KEEP, BATCH, BULK), prefix=""):
    p = v.p
    report = []
    f = totals[(totals.method == "open") & (totals.symbol != "FX")]
    for period, start, lo in (
        ("new11", p.nov, p.nov),
        ("Q4", None, p.oct),
        ("new12", p.dec, p.dec),
    ):
        g = (
            f[f.period == period]
            .pivot(index="symbol", columns="name", values="contribution")
            .fillna(0.0)
        )
        for spec in cases:
            for mode in ("gain", "advantage"):
                if spec == t.BASE and mode == "advantage":
                    continue
                score = g[spec.name].copy()
                if mode == "advantage":
                    score -= g[t.BASE.name]
                for count in (1, 3):
                    tickers = score.nlargest(count).index
                    issuers = {v.x.issuers[p.id[s]] for s in tickers}
                    exclude = {j for j in range(p.n) if v.x.issuers[j] in issuers}
                    screen = t.Selector(v.x, exclude)
                    results = []
                    for a in (t.BASE, spec):
                        paths = l.paths(screen, l.models(screen, a, start), "open")
                        results.append(l.stat(paths, lo, p.t, False))
                    report.append(
                        dict(
                            name=spec.name,
                            period=period,
                            mode=mode,
                            n=count,
                            symbols=" ".join(tickers),
                            removed=score.loc[tickers].sum(),
                            base=results[0]["ret"],
                            trial=results[1]["ret"],
                            dd=results[1]["dd"],
                        )
                    )
    t.save(prefix + "exclusion", report)


def effects():
    rows = []
    for mode in s.MODES:
        raw = t.table(mode)
        for period in ("Q3", "Q4", "new11", "from11", "new12"):
            y = raw[raw.period == period].set_index("name")
            for var, pool, ref in (
                ("limit", t.LIMITS, 5),
                ("band", t.BANDS, 25),
                ("policy", t.POLICIES, "day"),
                ("weight", t.WEIGHTS, "inv"),
            ):
                refnames = [a for a in t.grid() if getattr(a, var) == ref]
                for val in pool:
                    if val == ref:
                        continue
                    left = y.loc[[a.name for a in refnames]].reset_index(drop=True)
                    right = y.loc[[replace(a, **{var: val}).name for a in refnames]].reset_index(
                        drop=True
                    )
                    diff = right.ret - left.ret
                    rows.append(
                        dict(
                            method=mode,
                            period=period,
                            axis=var,
                            ref=str(ref),
                            choice=str(val),
                            n=len(diff),
                            higher=int((diff > 1e-10).sum()),
                            same=int((diff.abs() < 1e-10).sum()),
                            median=diff.median(),
                            average=diff.mean(),
                            dd=(right.dd - left.dd).median(),
                            turn=(right.turn / left.turn - 1).median(),
                            trades=(right.trades / left.trades - 1).median(),
                            both=int(
                                (
                                    (diff > 1e-10)
                                    & (right.dd >= left.dd - 1e-10)
                                    & (right.turn < left.turn)
                                    & (right.trades < left.trades)
                                ).sum()
                            ),
                        )
                    )
    return t.save("effects", rows)


if __name__ == "__main__":
    v = t.Selector(t.pair.Features(t.panel()))
    for task in (controls, records, paired, restart):
        print(task.__name__, flush=True)
        result = task(v)
        if task == records:
            exclusion(v, result)
    effects()
    print("checked", t.lock())
