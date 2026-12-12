"""Selection stress tests. There is no independent future sample in the packet."""
from __future__ import annotations

import numpy as np
import pandas as pd

from engine import run, stats
from scores import make_plan, rank_order
from grid import windows, save, combo_plan


def randomized(p, sig, plan, name, start, *, trials=5000, match_risk=True):
    """Matched null. Retain the same *slots*, not the tested stocks.

    Refill on the model's rebalance dates with the same sector and, when
    requested, the same trailing risk tertile at entry. Retain the simulated
    name while that model slot persists. Closed positions go to cash. All
    draws matter; dates and risk strata are not optimized.
    """
    rng = np.random.default_rng(20261212 + int(match_risk))
    identity, qty = {}, {}
    cash = np.ones(trials)
    values = []
    pool = sig.valid & (p.large if name == "rv63" else True)
    for i in range(start, p.t):
        if i in plan:
            at_open = cash + sum(qty[k]*p.maturity[i, ids] for k, ids in identity.items())
            # Match actually filled slots. This is a conditional comparison, not a selection feature.
            slots = [j for j in plan[i] if np.isfinite(p.op[i, j])]
            identity = {k: ids for k, ids in identity.items() if k in slots}
            used = [p.issuer[ids] for ids in identity.values()]
            for j in slots:
                if j in identity:
                    continue
                members = np.flatnonzero(pool[i-1] & (p.sector == p.sector[j]))
                if match_risk and len(members) >= 12:
                    vol = sig.risk[i-1]
                    cut = np.quantile(vol[members], [1/3, 2/3])
                    members = members[np.searchsorted(cut, vol[members]) == np.searchsorted(cut, vol[j])]
                assert len(np.unique(p.issuer[members])) >= 2
                ids = np.empty(trials, dtype=int)
                sel = np.arange(trials)
                for _ in range(100):
                    ids[sel] = rng.choice(members, size=len(sel))
                    if not used:
                        break
                    repeat = np.any([x[sel] == p.issuer[ids[sel]] for x in used], axis=0)
                    sel = sel[repeat]
                    if not len(sel):
                        break
                else:
                    raise ValueError("Cannot sample without replacement")
                identity[j] = ids
                used.append(p.issuer[ids])
            qty = {}
            cash = at_open*((7-len(slots))/7)
            for j, ids in identity.items():
                op = p.op[i, ids]
                live = np.isfinite(op)
                qty[j] = np.where(live, at_open/7/op, 0)
                cash += np.where(live, 0, at_open/7)
        close = cash.copy()
        for j, ids in identity.items():
            px = p.cl[i, ids]
            close += qty[j]*np.where(np.isfinite(px), px, p.maturity[i, ids])
        values.append(close*p.fx[i]/p.fx[start-1])
    nav = np.vstack([np.ones(trials), *values])
    assert np.isfinite(nav).all()
    ref = run(p, plan)
    rows = []
    for label, (a, b) in windows(p).items():
        if a < start or label not in ("q4", "recent", "dec", "nov"):
            continue
        window = nav[a-start:b-start+1]
        joint = (window/np.maximum.accumulate(window, axis=0)-1).min(axis=0)
        ret = window[-1]/window[0]-1
        base, dd = stats(ref.krw[a:b])
        rows.append(dict(model=name, start=p.days[start], window=label, risk_match=match_risk,
                         trials=trials, ret=base, mdd=dd, mean=ret.mean(), median=np.median(ret),
                         q05=np.quantile(ret, .05), q95=np.quantile(ret, .95),
                         pct=(ret < base).mean(), beat_both=((ret >= base) & (joint >= dd)).mean(),
                         mdd_pct=(joint < dd).mean(), worst=ret.min()))
    return rows


def blocks(p, extended, anchor, focus, trials=10000):
    """Paired circular block bootstrap. Same days in all strategies, no iid-day claim.

    The multiple-test diagnostic compares the target's standardized mean with
    the maximum across *all* centered alternatives on each resampled path.
    Uses fixed full-sample daily standard deviations. Exploratory only.
    """
    output = []
    for tag, start in (("h2", p.july), ("q4", p.oct), ("recent", p.nov)):
        panel = extended[start-p.july:]
        n = len(panel)
        for block in (3, 5, 10):
            rng = np.random.default_rng(20261212)
            first = rng.integers(n, size=(trials, (n+block-1)//block))
            pick = ((first[:, :, None]+np.arange(block)) % n).reshape(trials, -1)[:, :n]
            weights = np.zeros((trials, n))
            np.add.at(weights, (np.arange(trials)[:, None], pick), 1)
            for label in ("zero", "20s", "keep", "USMV", "cash", "RSP"):
                ref = np.zeros(n) if label == "zero" else focus["july", label].krw[start:]
                gross = panel[:, anchor]
                excess = panel-ref[:, None]
                sigma = excess.std(axis=0, ddof=1)
                mu = excess.mean(axis=0)
                centered = (excess-mu)/np.maximum(sigma, 1e-12)
                z = mu[anchor]/sigma[anchor]*np.sqrt(n)
                # A whole-window log-return difference keeps resampling paired, including FX.
                spread_sim = np.expm1(weights@np.log1p(gross))-np.expm1(weights@np.log1p(ref))
                maxstat = (weights@centered).max(axis=1)/np.sqrt(n)
                output.append(dict(window=tag, days=n, comparison=label, block=block, draws=trials,
                                   krw_gap=stats(gross)[0]-stats(ref)[0],
                                   q025=np.quantile(spread_sim, .025), q975=np.quantile(spread_sim, .975),
                                   prob_nonpositive=(spread_sim <= 0).mean(), maxstat_p=(1+(maxstat >= z).sum())/(trials+1)))
    return output


def audit(p, sig, scores, focus, extended, index):
    rows = []
    for name in ("triplet", "roll", "rv63"):
        for start in (p.oct, p.nov):
            plan = combo_plan(p, scores[name], name, False, start)
            for risk in (False, True):
                rows.extend(randomized(p, sig, plan, name, start, match_risk=risk))
    save(pd.DataFrame(rows), "random")
    save(pd.DataFrame(blocks(p, extended, index, focus)), "bootstrap")
    timing = []
    for label in ("large", "both"):
        s = sig.volume_scores(label)
        order = rank_order(s)
        for start in [p.oct, p.nov, p.dec]:
            for interval in ["monthly", "five", "daily"]:
                phases = range(5) if interval != "daily" else [0]
                runs = [run(p, make_plan(p, s, 2, interval, phase, start=start, order=order))
                        for phase in phases]
                r = np.array([stats(path.krw[start:]) for path in runs])
                timing.append(dict(pool=label, start=p.days[start], interval=interval, phases=len(phases),
                                   avg=r[:, 0].mean(), worst=r[:, 0].min(), dd=r[:, 1].mean(),
                                   dd_worst=r[:, 1].min(), turn=np.mean([x.turn.sum() for x in runs])))
    save(pd.DataFrame(timing), "frequency")
