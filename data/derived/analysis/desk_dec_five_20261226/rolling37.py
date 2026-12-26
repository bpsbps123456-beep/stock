"""Stress the overlapping transition comparisons, with no new rule search."""

import pandas as pd
import numpy as np
from common37 import (
    HERE,
    TIMES,
    STRESS,
    FIRST,
    verify_all,
    rolling_focus,
    ret,
    dd,
    save,
    average,
    weeks,
)
from carry37 import CarryBook
from stress37 import calc, get_proof


def shifted(period):
    stats = []
    for (case, method, h), grp in period.groupby(["rule", "method", "horizon"]):
        z = grp.sort_values("start").reset_index(drop=True)
        for group, df in [("all", z), ("Nov", z[z.start < FIRST]), ("Dec", z[z.start >= FIRST])]:
            if df.empty:
                continue
            means = []
            hit = []
            if h != "to_end":
                n = int(h[:-1])
                for step in range(min(n, len(df))):
                    subset = df.iloc[step::n]
                    assert all(b < a for b, a in zip(subset.end, subset.start.iloc[1:]))
                    means.append(subset.gap.mean())
                    hit.append((subset.gap > 1e-11).mean())
            stats.append(
                (
                    case,
                    method,
                    h,
                    group,
                    len(df),
                    int((df.gap > 1e-11).sum()),
                    int((df.gap < -1e-11).sum()),
                    df.gap.mean(),
                    df.gap.median(),
                    df.gap.min(),
                    df.gap.max(),
                    df.worst.min(),
                    df.worst.gt(1e-11).sum(),
                    len(means),
                    min(means, default=np.nan),
                    max(means, default=np.nan),
                    min(hit, default=np.nan),
                    max(hit, default=np.nan),
                )
            )
    return pd.DataFrame(
        stats,
        columns="rule method horizon month n wins losses mean median low high worst_delay all_delay_wins phases min_phase_mean max_phase_mean min_phase_wins max_phase_wins".split(),
    )


def main():
    print(verify_all(), flush=True)
    m = CarryBook()
    evidence = get_proof(rolling=True)
    seen = set()
    rows = []
    decomposition = []
    plans = rolling_focus(m)
    for method in STRESS:
        runs = {}
        for (t, key), plan in plans.items():
            legs = [calc(m, plan, j, method, evidence, seen, since=t).krw for j in TIMES]
            comp = average(legs)
            s = pd.concat([comp, *legs], axis=1).loc[t:]
            s.columns = ["combined", "m1", "m5", "m15"]
            if key == "0":
                runs[t] = s
                continue
            ref = runs[t]
            for h, n in [("5d", 5), ("10d", 10), ("to_end", len(s))]:
                if n > len(s):
                    continue
                left = s.iloc[:n]
                right = ref.iloc[:n]
                a = ret(left)
                b = ret(right)
                edge = a - b
                rows.append(
                    (
                        t,
                        left.index[-1],
                        key,
                        method,
                        h,
                        a.combined,
                        b.combined,
                        edge.combined,
                        dd(left.combined) - dd(right.combined),
                        *edge.iloc[1:],
                        edge.iloc[1:].min(),
                    )
                )
                if h == "10d":
                    gap = np.log1p(left.combined) - np.log1p(right.combined)
                    for day, v in gap.items():
                        decomposition.append((t, key, method, day, v))
        print(method, "tested", len(seen), flush=True)
    full = pd.DataFrame(
        rows, columns="start end rule method horizon own base gap ddgap m1 m5 m15 worst".split()
    )
    # Under the original trigger, every initial state has to match the earlier study.
    exact = pd.read_csv(HERE / "carry_starts.csv")
    keys = ["start", "rule", "horizon"]
    join = full[full.method == "usual"].merge(
        exact, on=keys, suffixes=("", "_earlier"), validate="1:1"
    )
    assert len(join) == 6 * (34 + 29 + 34)
    np.testing.assert_allclose(join.gap, join.gap_earlier, atol=1e-11, rtol=0)
    save(full, "rolling", False)
    save(shifted(full), "rolling_summary", False)
    z = pd.DataFrame(decomposition, columns="start rule method day gap".split())
    rows = []
    for (key, method), g in z.groupby(["rule", "method"]):
        a = g.pivot(index="start", columns="day", values="gap")
        total = a.sum(axis=1)
        for label, seg in (("day", a), ("week", a.T.groupby(weeks(a.T)).sum().T)):
            diff = seg.sum(axis=0) / len(total)
            top = diff.idxmax()
            rest = total - seg[top].fillna(0)
            rows.append(
                (
                    key,
                    method,
                    label,
                    top,
                    int((total > 1e-11).sum()),
                    int((rest > 1e-11).sum()),
                    total.mean(),
                    diff[top],
                    rest.mean(),
                    rest.median(),
                )
            )
    save(
        pd.DataFrame(
            rows,
            columns="rule method group best wins wins_ex log_gap log_part log_ex log_median_ex".split(),
        ),
        "rolling_influence",
        False,
    )


if __name__ == "__main__":
    main()
