"""Reproduce the pre-specified comparison and the separately labelled volume challenge."""
from itertools import product
import json

import numpy as np
import pandas as pd

from engine import HERE, Panel, check, contrib, run, stats
from scores import BROAD, FAMILIES, Signals, make_plan, rank_order
from grid import combinations, combo_plan, run_grid, save, windows
from gbrc import overfit

CONTROLS = ("20s", "30l", "match", "keep", "cash", "SPY", "RSP", "USMV", "QQQ")
MODELS = ("triplet", "roll", "rv63")
CORE = (*MODELS, *CONTROLS)


def scores_for(sig, chosen):
    fixed, rolling = combinations(sig.p, sig, chosen)
    names = {"triplet": fixed, "roll": rolling, "rv63": sig.volume_scores(),
             **sig.ranks[BROAD]}
    np.testing.assert_allclose(names["rv63"], sig.ranks["large"]["volume"], equal_nan=True)
    return names


def campaign(p, scores, name, start, switched=False, **kw):
    if name in CONTROLS:
        return p.control(name, switched, start)
    return combo_plan(p, scores[name], name, switched, start, **kw)


def summary(p, path, lo, hi, lag1=None, lag2=None):
    window = slice(lo, hi)
    ret = path.krw[window]
    usd = path.usd[window]
    krw, dd = stats(ret)
    fx = p.fx_ret[window]
    result = dict(n=len(ret), krw=krw, mdd=dd, usd=stats(usd)[0], usd_dd=stats(usd)[1],
                  fx=stats(fx)[0], cost10=stats(path.net(.001)[window])[0],
                  cost25=stats(path.net(.0025)[window])[0],
                  worst=ret.min(), best=ret.max(), up=(ret > 0).sum(),
                  turn=path.turn[window].sum(), turnover_days=(path.turn[window] > 1e-8).sum(),
                  low_count=path.count[window].min(), exp=path.exposure[window].mean(),
                  misses=sum(lo <= i < hi and event == "unfilled" for i, j, event in path.events))
    if lag1 is not None:
        result["lag1"] = stats(lag1.krw[window])[0]
        result["lag2"] = stats(lag2.krw[window])[0]
    # If the best days' equity returns were absent, FX still accrues.
    for n in (1, 2, 3):
        u = usd.copy()
        u[np.argsort(-ret)[:n]] = 0.
        result[f"drop_days{n}"] = stats((1+fx)*(1+u)-1)[0]
    return result


def trades(p, path, lo, hi):
    names = []
    for i in range(lo, hi):
        old, new = set(path.holdings.get(i-1, {})), set(path.holdings.get(i, {}))
        def labels(v):
            return " ".join(sorted(p.symbol_at(j, i) for j in v))
        names.append(dict(day=p.days[i], signal=p.days[i-1], defense=int(p.off[i]),
                          krw=path.krw[i], usd=path.usd[i], turn=path.turn[i],
                          held=labels(new), additions=labels(new-old), departures=labels(old-new),
                          enters=len(new-old), exits=len(old-new), slots=len(new)))
    return names


def compare(p, scores):
    metrics, daily, parts, dropped, risk = [], [], [], [], []
    focus = {}
    spy, soxx = (pd.Series(p.cl[:, p.id[s]]).pct_change().to_numpy() for s in ("SPY", "SOXX"))
    for origin, start, switched in [("july", p.july, False), ("desk", p.july, True),
                                    ("oct", p.oct, False), ("nov", p.nov, False), ("dec", p.dec, False)]:
        models = CORE if origin in ("july", "desk") else (*CORE, *FAMILIES)
        for name in models:
            if origin == "july" and name in ("triplet", "roll"):
                continue
            at = max(start, p.oct) if name in ("triplet", "roll") else start
            plan = campaign(p, scores, name, at, switched)
            path = run(p, plan, detail=True)
            lag1, lag2 = [run(p, plan, lag=k) for k in (1, 2)]
            focus[origin, name] = path
            if name in CORE:
                daily += [dict(origin=origin, model=name, **r) for r in trades(p, path, at, p.t)]
            for tag, (lo, hi) in windows(p).items():
                if lo < at:
                    continue
                key = dict(origin=origin, model=name, window=tag)
                summary_row = summary(p, path, lo, hi, lag1, lag2)
                holdings = [set(path.holdings[i]) for i in range(lo, hi)]
                summary_row["adds"] = sum(len(set(path.holdings[i])-set(path.holdings.get(i-1, {})))
                                          for i in range(lo, hi))
                summary_row["unique"] = len(set.union(*holdings))
                metrics.append({**key, **summary_row})
                if name not in CORE:
                    continue
                split = contrib(p, path, lo, hi)
                for t, piece in split.items():
                    j = p.id[t] if t != "FX" else -1
                    sector = p.roster.sector.iloc[j] if 0 <= j < p.n else ""
                    parts.append(dict(**key, ticker=t, sector=sector, contribution=piece))
                if tag not in ("h2", "q4", "recent", "dec"):
                    continue
                if name in MODELS and not switched:
                    winners = sorted((t for t in split if t != "FX"), key=lambda k: -split[k])
                    for size in (1, 3):
                        omit = winners[:size]
                        test = campaign(p, scores, name, at, exclude=[p.id[t] for t in omit])
                        rr = run(p, test)
                        new, dd = stats(rr.krw[lo:hi])
                        dropped.append(dict(**key, n=size, omit=" ".join(omit),
                                            original=summary_row["krw"], krw=new, mdd=dd))
                sl = slice(lo, hi)
                for ref, change, cut in [("SOXX", soxx, 0.), ("SOXX3", soxx, -.03), ("SPY", spy, 0.)]:
                    mask = change[sl] < cut
                    if not mask.any():
                        continue
                    sub = path.usd[sl][mask]
                    risk.append(dict(**key, index=ref, n=mask.sum(), mean=sub.mean(),
                                     market_mean=change[sl][mask].mean(), down=(sub < 0).sum(),
                                     worst=sub.min(), beat=(sub > change[sl][mask]).sum(),
                                     beta=np.cov(change[sl], path.usd[sl])[0, 1]/np.var(change[sl], ddof=1)))
    for label, rows in [("comparison", metrics), ("daily", daily), ("attribution", parts),
                        ("leave_out", dropped), ("downside", risk)]:
        save(pd.DataFrame(rows), label)
    return focus


def retain_shares(p, plan):
    """Sensitivity only. Do not trade unchanged shares. Spread exit proceeds among new slots."""
    new_plan, qty, cash = {}, {}, 1.
    for i, target in sorted(plan.items()):
        for j, value in p.terminal.get(i, {}).items():
            cash += qty.pop(j, 0)*value
        for j in list(qty):
            if j not in target:
                cash += qty.pop(j)*p.op[i, j]
        new = set(target)-set(qty)
        amount = cash/len(new) if new else 0.
        for j in sorted(new):
            if np.isfinite(p.op[i, j]):
                qty[j] = amount/p.op[i, j]
                cash -= amount
        value = cash+sum(v*p.op[i, j] for j, v in qty.items())
        new_plan[i] = {j: v*p.op[i, j]/value for j, v in qty.items()}
    return new_plan


def neighbors(p, sig, matrix):
    variants, daily = [], []
    def add(name, plan, duplicate, **data):
        path = run(p, plan)
        if not duplicate:
            daily.append(path.krw[p.july:])
        for tag, (lo, hi) in windows(p).items():
            variants.append(dict(kind=name, **data, window=tag,
                                 **summary(p, path, lo, hi)))
    for n, pool in product([42, 63, 84], ["large", BROAD]):
        s = sig.volume_scores(pool, n)
        order = rank_order(s)
        for keep, cap in product((21, 35, 49), (1, 2)):
            plan = make_plan(p, s, cap, retain=keep, order=order)
            add("neighbor", plan, n == 63 and keep == 35, ref=n, pool=pool, retain=keep, cap=cap)
    score = sig.volume_scores()
    for k in [1, 2, 3]:
        add("swaps"+str(k), make_plan(p, score, max_swap=k), False)
    add("keep_shares", retain_shares(p, make_plan(p, score)), False)
    save(pd.DataFrame(variants), "neighbors")
    extended = np.column_stack([matrix]+daily)
    assert extended.shape[1] == 180
    return extended


def choice_rolling(p, sig, frame):
    """Additional diagnostic only. Each phase starts with one fifth, no timing chosen."""
    output, choices = [], {}
    for m in range(9, 13):
        tag = f"roll{m}"
        choices[m] = frame.iloc[frame[tag].argmax()]
    for switched in [False, True]:
        for start in [p.first[9], p.oct]:
            paths = []
            for phase in range(5):
                plan = {i: w for i, w in p.control("20s", True).items() if i < start} if switched else {}
                for month, winner in choices.items():
                    if p.first[month] < start:
                        continue
                    scores = sig.ranks[winner.pool][winner.family]
                    orders = make_plan(p, scores, winner.cap, winner.interval, phase, switched,
                                       start=p.first[month])
                    plan.update({i: w for i, w in orders.items() if p.month[i] == month})
                paths.append(run(p, plan))
            for name, (lo, hi) in {**windows(p), "sep": (p.first[9], p.oct),
                                   "sep_dec": (p.first[9], p.t)}.items():
                if lo < start:
                    continue
                nav = np.cumprod(1+np.stack([r.krw[start:] for r in paths]), axis=1)
                mean = nav.mean(axis=0)
                r = (mean/np.r_[1, mean[:-1]]-1)[lo-start:hi-start]
                phase_metrics = np.array([stats(x.krw[lo:hi]) for x in paths])
                best = choices[p.month[lo]]
                output.append(dict(ledger="desk" if switched else "stocks", begin=p.days[start], window=name,
                                   choice_at_start=f"{best.family}/{best.pool}/{best.cap}/{best.interval}",
                                   ret=stats(r)[0], mdd=stats(r)[1], mean=phase_metrics[:, 0].mean(),
                                   worst=phase_metrics[:, 0].min(), worst_dd=phase_metrics[:, 1].min()))
    save(pd.DataFrame(output), "individual_rolling")


def starts(p, sig):
    score = sig.volume_scores()
    order = rank_order(score)
    tests = []
    for i in range(p.july, p.t):
        plan = make_plan(p, score, start=i, order=order)
        path = run(p, plan)
        baseline = run(p, p.control("20s", start=i))
        for h in (5, 10, 20, None):
            if h is not None and i+h > p.t:
                continue
            hi = p.t if h is None else i+h
            new, dd = stats(path.krw[i:hi])
            old, base_dd = stats(baseline.krw[i:hi])
            tests.append(dict(start=p.days[i], end=p.days[hi-1], horizon=h or "to_end",
                              n=hi-i, krw=new, mdd=dd, old=old, old_mdd=base_dd,
                              cost10=stats(path.net(.001)[i:hi])[0]))
    save(pd.DataFrame(tests), "starts")


def main():
    p = Panel()
    check(p)
    sig = Signals(p)
    chosen, bias, r = run_grid(p, sig)
    frame = pd.read_csv(HERE / "grid.csv")
    index = int(frame.fixed.argmax())
    winner = frame.iloc[index]
    assert (winner.family, winner.pool, winner.cap, winner.interval) == ("volume", "large", 2, "daily")
    scores = scores_for(sig, chosen)
    focus = compare(p, scores)
    np.testing.assert_allclose(r[:, index], focus["july", "rv63"].krw[p.july:], atol=1e-12)
    choice_rolling(p, sig, frame)
    starts(p, sig)
    extended = neighbors(p, sig, r)
    assessment = dict(inputs=p.digest, chosen=chosen, first=bias,
                      individual=overfit.report_line(r, index, 9),
                      extended=overfit.report_line(extended, index, 10),
                      trial_count=extended.shape[1])
    print(assessment, flush=True)
    (HERE / "summary.json").write_text(json.dumps(assessment, ensure_ascii=False, indent=1)+"\n",
                                       encoding="utf-8", newline="\n")
    from challenge import audit
    audit(p, sig, scores, focus, extended, index)


if __name__ == "__main__":
    main()
