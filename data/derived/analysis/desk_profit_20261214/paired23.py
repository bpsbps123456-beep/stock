"""Paired moving blocks. Recompound each clock separately and adjust the diagnostic for the sweep."""

from __future__ import annotations
import source23 as src
import numpy as np
import pandas as pd
from review23 import daily, CHECK
from sweep23 import command, MODES
from controls23 import seal
from uncertainty20 import draws
from rules23 import RULES
from itertools import product

LOCK = src.HERE / "resample_manifest.json"


def lock(create=False):
    if not create and not LOCK.exists():
        raise FileNotFoundError(LOCK)
    seal()
    inputs = {
        src.BASE,
        src.HERE / "controls_manifest.json",
        src.PREV / "uncertainty20.py",
        src.HERE / "review23.py",
    }
    inputs.update(
        src.HERE / (c + "_" + m + ".csv") for c, m in product(("defense", "fresh", "grid"), MODES)
    )
    return src.h.seal(
        LOCK,
        inputs,
        "Paired 3, 5 and 10 session blocks from the frozen daily paths and common 12,000 bootstrap draws. No re-selection.",
    )


def paired(mode, period):
    rows = daily("fresh" if period == "new11" else "defense", mode)
    t = rows[rows.day >= ("2026-10-01" if period == "Q4" else "2026-11-02")]
    n = len(t) // 3
    assert n == (51 if period == "Q4" else 29)
    assert list(t.columns[2:]) == [model + "__" + k for model, k in product(src.SPECS, RULES)]
    logs = np.log1p(t.iloc[:, 2:].to_numpy().reshape((3, n, 3, 149)))
    spreads = logs.mean(axis=0)
    spreads = (spreads - spreads[:, :, :1]).reshape((n, -1))
    sd = spreads.std(axis=0, ddof=1)
    live = sd > 1e-10
    normalized = np.divide(spreads, sd, out=np.zeros_like(spreads), where=live)
    obs = normalized.mean(axis=0) * np.sqrt(n)
    centered = normalized - normalized.mean(axis=0)
    names = [(model, rule) for model in src.SPECS for rule in CHECK[model]]
    ix = np.array([list(src.SPECS).index(m) * 149 + list(RULES).index(k) for m, k in names])
    iy = ix // 149 * 149
    focus = logs.reshape(3, n, -1)
    both = focus[:, :, np.r_[ix, iy]].transpose(1, 0, 2).reshape(n, -1)

    def edges(weights):
        z = np.expm1(weights @ both).reshape(len(weights), 3, 2, len(names)).mean(axis=1)
        return z[:, 0] - z[:, 1]

    expected = edges(np.ones((1, n)))[0]
    for block in (3, 5, 10):
        samples = draws(n, block)
        diffs = edges(samples)
        # Same resampled dates in all arms. Family correction uses the maximum
        # centered mean log spread (per-clock cross-sectional average) over
        # all nonconstant candidate spreads, with fixed original standardization.
        maximum = []
        for start in range(0, len(samples), 500):
            r = samples[start : start + 500] @ centered / np.sqrt(n)
            maximum.extend(r[:, live].max(axis=1))
        maximum = np.asarray(maximum)
        for k, (model, rule) in enumerate(names):
            a = diffs[:, k]
            col = ix[k]
            yield dict(
                model=model,
                rule=rule,
                mode=mode,
                period=period,
                block=block,
                n=n,
                comparisons=int(live.sum()),
                samples=len(samples),
                observed=expected[k],
                p05=np.quantile(a, 0.05),
                median=np.median(a),
                p95=np.quantile(a, 0.95),
                positive=float((a > 1e-10).mean()),
                stat=obs[col],
                max_exceed=(1 + int((maximum >= obs[col]).sum())) / (1 + len(samples))
                if live[col]
                else None,
            )


def build(root):
    print("resample", lock(root == src.HERE), flush=True)
    results = []
    for mode in MODES:
        ref = src.read("grid_" + mode)
        ref = ref[ref.case.isin(["defense", "fresh"])].set_index(["period", "model", "rule"])
        for period in ("Q4", "Nov+", "new11"):
            for x in paired(mode, period):
                i = period, x["model"]
                actual = ref.at[(*i, x["rule"]), "ret"] - ref.at[(*i, "hold"), "ret"]
                assert abs(actual - x["observed"]) < 1e-10
                results.append(x)
    t = src.save(root, "paired", pd.DataFrame(results))
    span = t.groupby(["model", "mode", "period", "rule"], as_index=False).agg(
        observed=("observed", "first"),
        min05=("p05", "min"),
        max95=("p95", "max"),
        least=("positive", "min"),
        most=("positive", "max"),
        min_exceed=("max_exceed", "min"),
        max_exceed=("max_exceed", "max"),
    )
    src.save(root, "paired_range", span)


if __name__ == "__main__":
    command(__doc__, build)
