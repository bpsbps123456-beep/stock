"""Diagnostics on the locked 5-name selection. No new ranking or parameter search."""

from __future__ import annotations
import sys
from collections import defaultdict
from copy import copy
import numpy as np

from selection import HERE, Features, cap_budget, save, setup, volumes
from cap import LEAD, plan, attach, verify
from blend import Blended, strategies
from engine import contrib, run, stats
from evaluate import average, realize, summarize
from exits import HOLD

sys.path.insert(0, str(HERE))
from challenge import SEEDS, SIMS  # noqa: E402

WINDOWS = ("H2", "Q3", "Q4", "Nov+", "Nov20", "Dec", "Dec8+")


def switched(x):
    # Reprice only the defense side. Applying a 25% inverse-volatility budget to
    # the entire switched plan would silently change the inherited TIME attack.
    p = x.p
    src = x.plan(volumes(5, "switch", "buffer"))
    return {
        i: cap_budget(tuple(w), 1 / x.risk[i - 1, list(w)], 0.25) if p.off[i] else w
        for i, w in src.items()
    }


def scenarios(x, b):
    return {
        "switch_cap5": switched(x),
        "cap5": plan(x, LEAD),
        "eq5": x.plan(volumes(5, rule="buffer")),
        "fixed5": x.plan(volumes(5)),
        "all_07": x.plan(volumes(7)),
        "all_pairRisk6": b.plan(strategies()["all_pairRisk6"]),
        "desk": x.p.old,
    }


def concentration(p, name, method, paths, rows):
    for win in WINDOWS:
        lo, hi = p.windows[win]
        gains = defaultdict(float)
        for r in paths:
            for ticker, value in contrib(p, r, lo, hi).items():
                gains[ticker] += value / len(paths)
        avg = average(paths, lo, hi)
        assert abs(sum(gains.values()) - avg["ret"]) < 1e-10
        for ticker, value in sorted(gains.items()):
            rows.append(
                dict(name=name, method=method, window=win, symbol=ticker, contribution=value)
            )


def stripped(x, excluded):
    alt = copy(x)
    alt.ordered = x.ordered.copy()
    key = "large", "rv"
    skip = {x.issuers[x.p.id[k]] for k in excluded}
    alt.ordered[key] = [[j for j in row if x.issuers[j] not in skip] for row in x.ordered[key]]
    return alt


def exclusion(x):
    p = x.p
    r = run(p, plan(x, LEAD), detail=True)
    rows = []
    for win in WINDOWS:
        lo, hi = p.windows[win]
        v = contrib(p, r, lo, hi)
        firms = sorted((k for k in v if k != "FX" and v[k] > 0), key=lambda k: (-v[k], k))
        for n in (1, 3, 5):
            if len(firms) < n:
                continue
            y = stripped(x, firms[:n])
            alt = run(p, plan(y, LEAD))
            ref = run(p, y.plan(volumes(7)))
            ret, dd = stats(alt.krw[lo:hi])
            rows.append(
                dict(
                    window=win,
                    n=n,
                    removed=" ".join(firms[:n]),
                    total=sum(v[k] for k in firms[:n]),
                    ret=ret,
                    dd=dd,
                    reference=stats(ref.krw[lo:hi])[0],
                )
            )
    save("cap_exclusion", rows)


def resample(p, series):
    # Pair both accounts on identical date blocks, preserving each clock path.
    rows = []
    for win in ("H2", "Q4", "Nov+"):
        lo, hi = p.windows[win]
        n = hi - lo
        for length in (3, 5, 10):
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                z = rng.integers(0, n, size=(SIMS, (n + length - 1) // length))
                ids = ((z[:, :, None] + np.arange(length)) % n).reshape(SIMS, -1)[:, :n]
                freq = np.zeros((SIMS, n))
                np.add.at(freq, (np.arange(SIMS)[:, None], ids), 1)
                for method in ("open", "quote"):
                    values = {}
                    for k in ("all_07", "all_pairRisk6", "cap5", "eq5"):
                        y = np.array([r.krw[lo:hi] for r in series[k, method]]).T
                        values[k] = np.exp(freq @ np.log1p(y)).mean(axis=1)
                    for ref in ("all_07", "all_pairRisk6", "eq5"):
                        delta = values["cap5"] - values[ref]
                        rows.append(
                            dict(
                                window=win,
                                method=method,
                                reference=ref,
                                seed=seed,
                                length=length,
                                draws=SIMS,
                                low=np.quantile(delta, 0.025),
                                high=np.quantile(delta, 0.975),
                                positive=(delta > 0).mean(),
                            )
                        )
    save("cap_uncertainty", rows)


def main():
    print(verify())
    p = setup()
    x = Features(p)
    b = Blended(x)
    attach(p)
    series = {}
    rows = []
    parts = []
    for name, src in scenarios(x, b).items():
        for method in ("open", "quote", "lag"):
            paths = realize(p, src, method, detail=True)
            series[name, method] = paths
            rows.extend(summarize(p, name, 0, [src], method, HOLD, [[a] for a in paths]))
            if method != "lag":
                concentration(p, name, method, paths, parts)
    save("cap_controls", rows)
    save("cap_parts", parts)
    exclusion(x)
    resample(p, series)
    print("5-stock ledger controls", len(rows), "contributions", len(parts))


if __name__ == "__main__":
    main()
