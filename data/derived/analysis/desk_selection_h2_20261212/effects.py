"""Decompose an already named contrast. The diagnostic controls never enter selection."""

from __future__ import annotations

from itertools import product, permutations
import numpy as np

from selection import volumes, save
from blend import Blended, Blend
from evaluate import average, realize

FACTORS = ("size", "signal", "limit", "risk")
TARGETS = (5, 6)


def matched(x):
    # Keep the 35-place threshold, sector cap, issuers and quotes identical.
    # Vary only the four differences between the named accounts.
    p = x.p
    b = Blended(x)
    for i in range(p.july - 1, p.t):
        order = x.ordered["large", "rv"][i]
        b.orders["rv", i] = order
        b.inverse["rv", i] = {k: r for r, k in enumerate(order, 1)}
    plans = {}
    for lo in (0, p.oct, p.nov, p.dec):
        for n, s, swap, r in product((5, 6, 7), (0, 1), (0, 1), (0, 1)):
            a = Blend(
                method="pair" if s else "rv", limit=2 * swap, n=n, style="risk" if r else "eq"
            )
            plans[lo, n, s, swap, r] = b.plan(a, start=lo or None)
        assert plans[lo, 7, 0, 0, 0] == x.plan(volumes(7), start=lo or None)
    return plans


def decompose(p, plans):
    out = []
    values = {}
    for (lo, n, s, swap, r), plan in sorted(plans.items()):
        periods = (
            {k: p.windows[k] for k in ("H2", "Q3", "Q4", "Nov+", "Dec", "Nov20", "Dec8+")}
            if not lo
            else {p.days[lo]: (lo, p.t)}
        )
        for method in ("open", "quote"):
            sims = realize(p, plan, method)
            for win, (a, z) in periods.items():
                vals = average(sims, a, z)
                rec = dict(
                    window=win,
                    method=method,
                    n=n,
                    signal=s,
                    limit=swap,
                    risk=r,
                    **{k: vals[k] for k in ("ret", "dd", "turn", "low", "worst", "fee10", "fee25")},
                )
                values[method, win, n, s, swap, r] = rec
                out.append(rec)
    save("matched", out)
    rows = []
    for method, win in sorted({k[:2] for k in values}):
        for target in TARGETS:
            for y in ("ret", "dd", "turn", "fee10", "fee25"):

                def metric(active):
                    return values[
                        method,
                        win,
                        target if "size" in active else 7,
                        int("signal" in active),
                        int("limit" in active),
                        int("risk" in active),
                    ][y]

                gains = {k: [] for k in FACTORS}
                for perm in permutations(FACTORS):
                    active = set()
                    start = metric(active)
                    for k in perm:
                        active.add(k)
                        after = metric(active)
                        gains[k].append(after - start)
                        start = after
                avg = {k: np.mean(a) for k, a in gains.items()}
                full, base = metric(FACTORS), metric([])
                assert abs(sum(avg.values()) - (full - base)) < 1e-10
                rows.append(
                    dict(
                        method=method,
                        window=win,
                        target=target,
                        metric=y,
                        base=base,
                        full=full,
                        diff=full - base,
                        **avg,
                        **{k + "_min": min(v) for k, v in gains.items()},
                        **{k + "_max": max(v) for k, v in gains.items()},
                    )
                )
    save("effects", rows)
