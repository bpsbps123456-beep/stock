"""Exploratory paired moving-block diagnostic, conditional on fixed daily accounts."""

import numpy as np
import pandas as pd

import history as h
import largecap as c
import focus20 as f
from verify import close


def draws(n, block):
    """Same circular blocks for every candidate. Pool all four streams equally."""
    indices = []
    for seed in range(20261214, 20261218):
        rng = np.random.default_rng(seed)
        first = rng.integers(n, size=(3000, (n + block - 1) // block))
        ids = ((first[:, :, None] + np.arange(block)) % n).reshape(len(first), -1)[:, :n]
        indices.append(ids)
    index = np.concatenate(indices)
    counts = np.zeros((len(index), n))
    np.add.at(counts, (np.arange(len(index))[:, None], index), 1.0)
    assert np.all(counts.sum(axis=1) == n)
    return counts


def paired(frame, period, names):
    """Use log returns for exact compounding. Center once per design for the null."""
    logs = np.log1p(frame.to_numpy())
    ref = frame.columns.get_loc(c.A.name)
    n = len(frame)
    diff = logs - logs[:, [ref]]
    sd = diff.std(axis=0, ddof=1)
    usable = sd > 1e-10
    standardized = (diff[:, usable] - diff[:, usable].mean(axis=0)) / sd[usable]
    obs = np.divide(diff.mean(axis=0) * np.sqrt(n), sd, out=np.zeros_like(sd), where=usable)
    idx = np.array([frame.columns.get_loc(k) for k in names])
    close(np.expm1(logs.sum(axis=0)), (1 + frame).prod().to_numpy() - 1)
    for width in (3, 5, 10):
        draws_by_day = draws(n, width)
        max_t = np.zeros(len(draws_by_day))
        for start in range(0, len(max_t), 500):
            part = draws_by_day[start : start + 500]
            max_t[start : start + len(part)] = (part @ standardized).max(axis=1) / np.sqrt(n)
        base = np.exp(draws_by_day @ logs[:, ref])
        edges = np.exp(draws_by_day @ logs[:, idx]) - base[:, None]
        for j, (key, col) in enumerate(zip(names, idx, strict=True)):
            if not usable[col]:
                continue
            values = edges[:, j]
            yield dict(
                period=period,
                block=width,
                name=key,
                days=n,
                comparisons=int(usable.sum()),
                trials=len(values),
                observed=np.exp(logs[:, col].sum()) - np.exp(logs[:, ref].sum()),
                p05=np.quantile(values, 0.05),
                median=np.median(values),
                p95=np.quantile(values, 0.95),
                positive=float((values > 0).mean()),
                t=obs[col],
                max_exceed=(1 + int((max_t >= obs[col]).sum())) / (len(values) + 1),
            )


def run():
    h.lock(False)
    daily = h.read("daily").set_index("day")
    nov = h.read("fresh11").set_index("day")
    names = [a.name for a in f.shortlist() if a != c.A]
    rows = []
    for period, df in (("H2", daily), ("Q4", daily.loc["2026-10-01":]), ("new11", nov)):
        rows.extend(paired(df, period, names))
    z = pd.DataFrame(rows)
    h.save("resample", z)
    summary = z.groupby(["name", "period"], as_index=False).agg(
        observed=("observed", "first"),
        worst05=("p05", "min"),
        highest95=("p95", "max"),
        min_positive=("positive", "min"),
        max_positive=("positive", "max"),
        avg_exceed=("max_exceed", "mean"),
        worst_exceed=("max_exceed", "max"),
    )
    h.save("resample_range", summary)
    print("paired tests", len(z), len(summary), flush=True)


if __name__ == "__main__":
    run()
