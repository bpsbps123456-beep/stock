"""Are individual names informative after holding the strategy's sector exposures fixed?"""

from __future__ import annotations

import numpy as np
import pandas as pd

import history as h
import largecap as c
import focus20 as f
from engine import run, stats
from verify import close


def draw(s, plan, start, begin, seed, match_risk=True, trials=1250):
    """Randomize a security only when a new slot appears in the *observed* target.

    The first row follows the real selector for a cash-conservation check and
    is dropped before reporting. A terminated random holding stays as cash.
    """
    p = s.p
    observed = run(p, plan)
    rng = np.random.default_rng(seed)
    size = trials + 1
    cash = np.ones(size)
    identity, shares = {}, {}
    wealth = [cash.copy()]
    relaxed = 0
    entries = 0
    for i in range(start, p.t):
        if i in plan:
            target = plan[i]
            at_open = cash.copy()
            for slot, idx in identity.items():
                at_open += shares[slot] * p.maturity[i, idx]
            assert np.isfinite(at_open).all()
            identity = {k: v for k, v in identity.items() if k in target}
            occupied = [p.issuer[ids] for ids in identity.values()]
            for slot in sorted(target):
                if slot in identity:
                    continue
                entries += trials
                pool = np.flatnonzero((p.sector == p.sector[slot]) & p.large & s.x.valid[i - 1])
                # A uniform draw per issuer, using the more liquid eligible class.
                order = np.argsort(-s.x.med20[i - 1, pool], kind="stable")
                pool = pool[order]
                pool = pool[np.unique(p.issuer[pool], return_index=True)[1]]
                assert len(pool) > slots_in_sector(target, p, slot)
                subset = pool
                if match_risk:
                    risk = s.x.risk[i - 1]
                    cut = np.quantile(risk[pool], [1 / 3, 2 / 3])
                    subset = pool[
                        np.searchsorted(cut, risk[pool]) == np.searchsorted(cut, risk[slot])
                    ]
                pick = np.empty(size, dtype=int)
                pick[0] = slot
                pending = np.arange(1, size)
                # Sampling uniformly among currently unused firms avoids a
                # preferred order from the list of tickers or the random draw.
                avoid = np.asarray(occupied)
                for group in (subset, pool):
                    if not len(pending) or not len(group):
                        continue
                    for _ in range(50):
                        proposed = rng.choice(group, size=len(pending))
                        if not occupied:
                            pick[pending] = proposed
                            pending = pending[:0]
                            break
                        free = ~(avoid[:, pending] == p.issuer[proposed][None, :]).any(axis=0)
                        pick[pending[free]] = proposed[free]
                        pending = pending[~free]
                        if not len(pending):
                            break
                    if group is subset:
                        relaxed += len(pending)
                assert not len(pending)
                assert np.all(p.sector[pick] == p.sector[slot])
                identity[slot] = pick
                occupied.append(p.issuer[pick])
            assert not (np.diff(np.sort(occupied, axis=0), axis=0) == 0).any()
            shares = {}
            cash = at_open * (1 - sum(target.values()))
            for slot, ids in identity.items():
                price = p.op[i, ids]
                available = np.isfinite(price)
                amount = at_open * target[slot]
                shares[slot] = np.divide(amount, price, out=np.zeros(size), where=available)
                cash[~available] += amount[~available]
        nav = cash.copy()
        for slot, idx in identity.items():
            price = p.cl[i, idx]
            nav += shares[slot] * np.where(np.isfinite(price), price, p.maturity[i, idx])
        wealth.append(nav * p.fx[i] / p.fx[start - 1])
    navs = np.asarray(wealth)
    close(navs[1:, 0], np.cumprod(1 + observed.krw[start:]))
    sample = navs[begin - start :, 1:]
    gain = sample[-1] / sample[0] - 1
    dd = (sample / np.maximum.accumulate(sample, axis=0) - 1).min(axis=0)
    assert np.isfinite(gain).all()
    return gain, dd, relaxed, entries


def slots_in_sector(target, p, slot):
    return sum(p.sector[j] == p.sector[slot] for j in target)


def assess(s, a, start, lo, period, match):
    p = s.p
    plan = s.plan(a, start)
    base, dd = stats(run(p, plan).krw[lo:])
    results = [draw(s, plan, start, lo, seed, match) for seed in range(20261214, 20261218)]
    returns, drawdowns, moved, observations = zip(*results, strict=True)
    y = np.concatenate(returns)
    downs = np.concatenate(drawdowns)
    return dict(
        name=a.name,
        period=period,
        match="sector_risk" if match else "sector",
        ret=base,
        dd=dd,
        paths=len(y),
        mean=y.mean(),
        median=np.median(y),
        p05=np.quantile(y, 0.05),
        p95=np.quantile(y, 0.95),
        ahead=float((y < base).mean()),
        min_ahead=min(float((v < base).mean()) for v in returns),
        beats_both=float(((y >= base) & (downs >= dd)).mean()),
        relaxed=sum(moved),
        entries=sum(observations),
    )


def main():
    p = h.market(False)
    s = c.Research(p)
    rows = []
    for a in f.shortlist():
        for start, lo, period in [
            (p.july, p.oct, "Q4"),
            (p.nov, p.nov, "new11"),
            (p.dec, p.dec, "new12"),
        ]:
            for match in (True, False):
                rows.append(assess(s, a, start, lo, period, match))
    z = h.save("peers", pd.DataFrame(rows))
    print("matched peer distributions", len(z), "relaxed", int(z.relaxed.sum()), flush=True)


if __name__ == "__main__":
    main()
