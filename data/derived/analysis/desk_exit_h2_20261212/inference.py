"""Paired log-return inference. Diagnostic only, never a selector."""

from __future__ import annotations
import numpy as np
import pandas as pd

from market import HERE, Market
from run_study import save
from observations import attach
from starts import enrich

DRAWS = 3000
SEEDS = (17, 211, 911)
FOCUS = (
    "old|L1",
    "old|L2",
    "old|L2m",
    "old|L3",
    "old|L3m",
    "old|T3x1",
    "volume|L3",
    "volume|T3x1",
    "volume|S3",
    "daily|L5",
    "daily|T3x1",
    "daily|L3",
    "daily|B3x1",
    "daily|P3",
    "daily|S3",
)


def panel():
    combined = pd.DataFrame()
    for name in ("grid_daily", "challenge_daily", "remainder_daily"):
        df = pd.read_csv(HERE / (name + ".csv"), index_col=0)
        same = sorted(set(combined) & set(df))
        if same:
            assert np.max(np.abs(combined[same].values - df[same].values)) < 1e-9
        combined = pd.concat([combined, df.drop(columns=same)], axis=1)
    assert combined.shape == (115, 458)
    return combined


def controls(frame, method):
    results = {}
    for name in frame:
        base, rule = name.split("|")
        ref = base + "|" + ((rule.rsplit(".", 1)[0] + ".") if base == "attack" else "") + "hold"
        if name == ref:
            continue
        results[name] = np.log1p(frame[name]) - np.log1p(frame[ref])
    for kind in ("daily", "volume"):
        results[kind + "-old"] = np.log1p(frame[kind + "|hold"]) - np.log1p(frame["old|hold"])
    return pd.DataFrame(results)


def circular(x, width, seed):
    n = len(x)
    rg = np.random.default_rng(seed)
    starts = rg.integers(0, n, size=(DRAWS, (n + width - 1) // width))
    idx = ((starts[:, :, None] + np.arange(width)) % n).reshape(DRAWS, -1)[:, :n]
    count = np.zeros((DRAWS, n))
    np.add.at(count, (np.arange(DRAWS)[:, None], idx), 1)
    # Identical date weights for all exits, no independent sampling of instruments.
    return count @ x


def bootstrap(p):
    data = panel()
    raw = pd.read_csv(HERE / "paths.csv")
    q = raw[raw.method == "quote"].copy()
    q["key"] = q.name + "|" + q.rule
    quote = q.pivot(index="day", columns="key", values="krw")
    assert quote.index.equals(data.index)
    rows = []
    for how, frame in [("open", data), ("quote", quote)]:
        diffs = controls(frame, how)
        for w in ("H2", "Q4", "Nov+"):
            lo, hi = p.windows[w]
            x = diffs.iloc[lo - p.july : hi - p.july].to_numpy()
            total = x.sum(axis=0)
            for width in (3, 5, 10):
                sample = np.vstack([circular(x, width, k) for k in SEEDS])
                scale = sample.std(axis=0, ddof=1)
                ok = scale > 1e-9
                z = (sample[:, ok] - total[ok]) / scale[ok]
                peak = z.max(axis=1)
                for key in (*FOCUS, "volume-old", "daily-old"):
                    if key not in diffs:
                        continue
                    j = diffs.columns.get_loc(key)
                    low, high = np.expm1(np.quantile(sample[:, j], [0.025, 0.975]))
                    if ok[j]:
                        raw_p = (1 + (sample[:, j] - total[j] >= total[j]).sum()) / (1 + len(sample))
                        max_p = (1 + (peak >= total[j] / scale[j]).sum()) / (1 + len(sample))
                    else:
                        raw_p = max_p = 1.0
                    rows.append(
                        dict(
                            method=how,
                            id=key,
                            window=w,
                            length=width,
                            n=len(x),
                            paths=len(sample),
                            comparisons=ok.sum(),
                            relative=np.expm1(total[j]),
                            low=low,
                            high=high,
                            p_raw=raw_p,
                            p_adjusted=max_p,
                        )
                    )
    save(rows, "uncertainty")


if __name__ == "__main__":
    bootstrap(enrich(attach(Market())))
