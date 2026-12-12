"""Post-selection challenges. No rule is fitted on these diagnostics."""

from __future__ import annotations
from collections import Counter, defaultdict
from copy import copy
import random

import numpy as np
import pandas as pd

from selection import Features, setup, save, table, dump, volumes
from blend import Blend, Blended, strategies, lock
from experiment import designs
from engine import run, stats, contrib
from gbrc import overfit

PER = ("H2", "Q3", "Q4", "Nov+", "Dec")
MODES = ("all_07", "all_14", "all_pairRisk5", "all_pairRisk6", "all_pairRisk7")
ALT = ("all_risk7", *MODES[1:])
SEEDS = (1, 17, 20261213)
SIMS = 4096
REPLICATES = 512


def specifications():
    return {**designs(), **strategies()}


def joint():
    lock()
    data = pd.concat([table(k).set_index("day") for k in ("daily", "blend_daily")], axis=1)
    assert data.shape == (115, 4354) and data.columns.is_unique
    return data


def challenge_names(x, b, tag, drop, source):
    # Remove the specified issuer(s) from a locked ordering, then rerun all
    # membership, replacement and sizing decisions. Never delete gains alone.
    if isinstance(source, Blend):
        model = copy(b)
        model.orders = b.orders.copy()
        model.inverse = b.inverse.copy()
        for i in range(x.p.july - 1, x.p.t):
            key = source.method, i
            order = [j for j in b.orders[key] if x.issuers[j] not in drop]
            model.orders[key] = order
            model.inverse[key] = {j: r for r, j in enumerate(order, 1)}
    else:
        model = copy(x)
        model.ordered = x.ordered.copy()
        key = source.pool, source.score
        model.ordered[key] = [[j for j in z if x.issuers[j] not in drop] for z in x.ordered[key]]
    return model.plan(source)


def influence(x, b, plans, specs):
    p = x.p
    remove, dates, weight = [], [], []
    base = run(p, plans["all_07"]).krw
    for tag, plan in plans.items():
        r = run(p, plan, detail=True)
        for period in PER:
            lo, hi = p.windows[period]
            y = r.krw[lo:hi]
            z = base[lo:hi]
            active = np.log1p(y) - np.log1p(z)
            raw, dd = stats(y)
            gain = contrib(p, r, lo, hi)
            firms = sorted(
                (n for n in gain if n != "FX" and gain[n] > 0), key=lambda n: (-gain[n], n)
            )
            own = sorted((n for n in gain if n != "FX"), key=lambda n: (gain[n], n))
            for n in (1, 3, 5):
                if n > len(firms):
                    continue
                drop = {x.issuers[p.id[k]] for k in firms[:n]}
                revised = challenge_names(x, b, tag, drop, specs[tag])
                alt = run(p, revised)
                perf, risk = stats(alt.krw[lo:hi])
                remove.append(
                    dict(
                        name=tag,
                        window=period,
                        n=n,
                        leaders=" ".join(firms[:n]),
                        contribution=sum(gain[k] for k in firms[:n]),
                        original=raw,
                        ret=perf,
                        dd=risk,
                        delta=perf - raw,
                        reference=stats(z)[0],
                        bottom=own[0],
                        worst_stock=gain[own[0]],
                    )
                )
                for sort, values in (("best", y), ("worst", -y), ("edge", active)):
                    ix = np.argsort(-values, kind="stable")[:n]
                    w1, w0 = stats(np.delete(y, ix))[0], stats(np.delete(z, ix))[0]
                    dates.append(
                        dict(
                            name=tag,
                            window=period,
                            n=n,
                            skip=sort,
                            days=" ".join(p.days[lo + ix]),
                            original=raw,
                            ret=w1,
                            reference=w0,
                            delta=w1 - w0,
                        )
                    )
            obs = []
            for i in range(lo, hi):
                w = r.holdings.get(i, {})
                sectors = defaultdict(float)
                for j, a in w.items():
                    sectors[x.sectors[j]] += a
                obs.append(
                    (
                        1 / sum(a * a for a in w.values()),
                        max(w.values()),
                        max(sectors.values()),
                        len(sectors),
                    )
                )
            o = np.array(obs)
            weight.append(
                dict(
                    name=tag,
                    window=period,
                    ret=raw,
                    dd=dd,
                    eff_mean=o[:, 0].mean(),
                    eff_min=o[:, 0].min(),
                    max_stock=o[:, 1].max(),
                    max_sector=o[:, 2].max(),
                    sectors=o[:, 3].mean(),
                    max_reset=max(
                        (max(w.values()) for i, w in plan.items() if lo <= i < hi), default=0
                    ),
                    min_day=y.min(),
                    best_day=y.max(),
                    pos=int(sum(y > 0)),
                    active_pos=int(sum(y > z)),
                    days=len(y),
                )
            )
    save("omit_names", remove)
    save("omit_days", dates)
    save("weight", weight)


class Controls:
    """Randomize only new slots on the original signal calendar. Same slot exits and targets."""

    def __init__(self, x, b, spec):
        self.x = x
        self.b = b
        self.key = spec
        self.cache = {}

    def order(self, i):
        return (
            self.b.orders[self.key.method, i]
            if isinstance(self.key, Blend)
            else self.x.ordered["large", "rv"][i]
        )

    def peers(self, i, j):
        if (i, j) not in self.cache:
            x = self.x
            key = x.sectors[j]
            pool = [
                k for k in self.order(i) if x.sectors[k] == key and x.issuers[j] != x.issuers[k]
            ]
            self.cache[i, j] = sorted(pool, key=lambda k: (abs(x.risk[i, k] - x.risk[i, j]), k))
        return self.cache[i, j]

    def draw(self, plan, kind, rng):
        x = self.x
        placebo = {}
        previous = {}
        spill = 0
        for t, w in sorted(plan.items()):
            i = t - 1
            mapping = {j: k for j, k in previous.items() if j in w and np.isfinite(x.p.cl[i, k])}
            # Reuse shadow holdings until their corresponding real slot is replaced.
            occupied = {x.issuers[k] for k in mapping.values()}
            sector = Counter(x.sectors[k] for k in mapping.values())
            cap = (len(w) + 3) // 4
            for j in w:
                if j in mapping:
                    continue
                if kind == "sector":
                    nearest = [k for k in self.peers(i, j) if x.issuers[k] not in occupied]
                    assert nearest
                    k = rng.choice(nearest[:5])
                else:
                    order = self.order(i)
                    candidates = [
                        k
                        for k in order[:35]
                        if x.issuers[k] not in occupied and sector[x.sectors[k]] < cap
                    ]
                    if not candidates:
                        spill += 1
                        candidates = [
                            k
                            for k in order[35:]
                            if x.issuers[k] not in occupied and sector[x.sectors[k]] < cap
                        ]
                    k = rng.choice(candidates)
                mapping[j] = k
                occupied.add(x.issuers[k])
                sector[x.sectors[k]] += 1
            assert max(sector.values()) <= cap and len(occupied) == len(w)
            placebo[t] = {mapping[j]: v for j, v in w.items()}
            previous = mapping
        return placebo, spill


def placebo(x, b, plans, specs):
    p = x.p
    rows = []
    totals = []
    for tag in MODES:
        plan = plans[tag]
        real = run(p, plan)
        sampler = Controls(x, b, specs[tag])
        for kind in ("sector", "top35"):
            values = []
            for seed in range(REPLICATES):
                raw, extra = sampler.draw(plan, kind, random.Random(20261213 + seed))
                fake = run(p, raw)
                rec = dict(name=tag, kind=kind, seed=20261213 + seed, expanded=extra)
                for k in PER:
                    lo, hi = p.windows[k]
                    rec[k], rec[k + "_dd"] = stats(fake.krw[lo:hi])
                    rec[k + "_turn"] = fake.turn[lo:hi].sum()
                values.append(rec)
            rows += values
            data = pd.DataFrame(values)
            for k in PER:
                lo, hi = p.windows[k]
                ret, dd = stats(real.krw[lo:hi])
                totals.append(
                    dict(
                        name=tag,
                        kind=kind,
                        window=k,
                        draws=REPLICATES,
                        ret=ret,
                        dd=dd,
                        mean=data[k].mean(),
                        median=data[k].median(),
                        min=data[k].min(),
                        max=data[k].max(),
                        tail05=data[k].quantile(0.05),
                        tail95=data[k].quantile(0.95),
                        pct=(ret > data[k]).mean(),
                        turnover=real.turn[lo:hi].sum(),
                        shadow_turn=data[k + "_turn"].mean(),
                        shadow_dd=data[k + "_dd"].mean(),
                        max_expand=data.expanded.max(),
                    )
                )
            print("matched", tag, kind, flush=True)
    save("placebo", totals)
    save("placebo_trials", rows)


def bootstrap(p, data, specs):
    """Circular time blocks. All candidates resampled together on the same dates."""
    rows = []
    for period in ("H2", "Q4", "Nov+"):
        lo, hi = p.windows[period]
        block = data.iloc[lo - p.july : hi - p.july]
        n = len(block)
        logs = np.log1p(block.to_numpy())
        base = logs[:, data.columns.get_loc(volumes(7).name)]
        excess = logs - base[:, None]
        centered = excess - excess.mean(axis=0)
        ix = {k: data.columns.get_loc(specs[k].name) for k in ALT}
        for size in (3, 5, 10):
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                offsets = rng.integers(0, n, size=(SIMS, (n + size - 1) // size))
                ids = ((offsets[:, :, None] + np.arange(size)) % n).reshape(SIMS, -1)[:, :n]
                freq = np.zeros((SIMS, n), float)
                np.add.at(freq, (np.arange(SIMS)[:, None], ids), 1)
                assert (freq.sum(axis=1) == n).all()
                # Maximum centered log excess over all 4,354 trials for each draw.
                highest = np.concatenate(
                    [(z @ centered).max(axis=1) for z in np.array_split(freq, 16)]
                )
                for label, j in ix.items():
                    target = excess[:, j].sum()
                    delta = np.exp(freq @ logs[:, j]) - np.exp(freq @ base)
                    raw = np.exp(logs[:, j].sum()) - np.exp(base.sum())
                    null = freq @ centered[:, j]
                    assert np.all(highest >= null - 1e-11)
                    rows.append(
                        dict(
                            name=label,
                            window=period,
                            length=size,
                            seed=seed,
                            draws=SIMS,
                            delta=raw,
                            low=np.quantile(delta, 0.025),
                            high=np.quantile(delta, 0.975),
                            positive=np.mean(delta > 0),
                            p_single=(1 + np.sum(null >= target)) / (1 + SIMS),
                            p_family=(1 + np.sum(highest >= target)) / (1 + SIMS),
                        )
                    )
    save("bootstrap", rows)


def multiples(data, specs):
    rows = {}
    for tag in (
        "all_07",
        "all_14",
        "all_risk7",
        "all_pairRisk5",
        "all_pairRisk6",
        "all_pairRisk7",
        "switch_pairRisk6",
        "switch_07",
    ):
        label = specs[tag].name
        rows[tag] = overfit.report_line(data.to_numpy(), data.columns.get_loc(label), 15)
    dump("adjustment", rows)
    print("6-stock combined diagnostic", rows["all_pairRisk6"], flush=True)


def main():
    p = setup()
    data = joint()
    specs = specifications()
    x = Features(p)
    b = Blended(x)
    plans = {
        k: (b if isinstance(specs[k], Blend) else x).plan(specs[k]) for k in (*MODES, "all_risk7")
    }
    influence(x, b, plans, specs)
    multiples(data, specs)
    bootstrap(p, data, specs)
    placebo(x, b, plans, specs)


if __name__ == "__main__":
    main()
