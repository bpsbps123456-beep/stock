"""Calendar cuts, cash-aware walk-forward paths and paired uncertainty measures."""

from itertools import product

import numpy as np
import pandas as pd

from signals import START
from wallet import run, splice, ledger
from gbrc import overfit

BASE = "OPEN_F23"
T1 = "OPEN_T1"


def periods(dates):
    day = np.asarray(dates)
    idx = np.arange(len(day))
    return {
        "Jul+": idx >= 0,
        "trained": idx >= START,
        "Q4": day >= "2026-10",
        "Nov+": day >= "2026-11",
        "Nov": (day >= "2026-11") & (day < "2026-12"),
        "Dec": day >= "2026-12",
        "last5": idx >= len(day) - 5,
        "before_switch": (day >= "2026-11") & (day < "2026-12-07"),
        "after_switch": day >= "2026-12-07",
    }


def total(a):
    return np.prod(1 + np.asarray(a), axis=0) - 1


def dd(a):
    nav = np.cumprod(1 + np.asarray(a), axis=0)
    return (nav / np.maximum(1.0, np.maximum.accumulate(nav, axis=0)) - 1).min(axis=0)


def as_frame(menu, dates):
    d = pd.DataFrame({k: run(legs) for k, legs in menu.items()}, index=dates)
    assert np.isfinite(d.to_numpy()).all() and d.min().min() > -1
    return d


def groups(df):
    names = list(df)
    return {
        "entry": [s for s in names if s.endswith("_F23")],
        "pure": [s for s in names if s.endswith("_F23") and not s.startswith("M")],
        "exit": [s for s in names if s.startswith("OPEN_")],
        "joint": names,
    }


def scores(df):
    table = {}
    for label, mask in periods(df.index).items():
        r = df.loc[mask].to_numpy()
        table[label] = total(r)
        if label in ("Q4", "Nov+", "Dec"):
            table[label + "_mdd"] = dd(r)
            table[label + "_up"] = (r > 0).sum(axis=0)
    return pd.DataFrame(table, index=df.columns).rename_axis("strategy")


def pick(df, candidates, start, stop):
    # stop is exclusive, j-1 is still open before j. No ranking on unclosed P&L.
    assert START <= start < stop
    train = df.loc[:, candidates].iloc[start:stop]
    assert not train.empty
    return (1 + train).prod().idxmax()


def selections(df):
    days = df.index.to_numpy()
    nov, dec = [int(np.flatnonzero(days >= k)[0]) for k in ("2026-11", "2026-12")]
    assert (nov, dec) == (86, 106)
    records, paths = [], {}
    # Keep all five offsets. Seeding each path with the benchmark preserves the inherited position.
    for group, candidates in groups(df).items():
        for size in (0, 20, 40):
            for offset in range(1 if not size else 5):
                name = f"{group}-{size}-{offset}"
                seq = [BASE] * len(df)
                if not size:
                    cuts = [(START, nov, dec), (nov, dec, len(df))]
                else:
                    cuts = [
                        (j - size - 1, j, min(j + 5, len(df)))
                        for j in range(START + size + 1 + offset, len(df), 5)
                    ]
                for lo, j, end in cuts:
                    choice = pick(df, candidates, lo, j - 1)
                    seq[j:end] = [choice] * (end - j)
                    records.append(
                        dict(
                            path=name,
                            train_start=days[lo],
                            train_end=days[j - 2],
                            first=days[j],
                            last=days[end - 1],
                            choice=choice,
                        )
                    )
                paths[name] = seq
    return paths, pd.DataFrame(records)


def apply(menu, paths, dates):
    d = {}
    for name, seq in paths.items():
        legs = splice(menu, seq)
        d[name] = run(legs)
        np.testing.assert_allclose(d[name], ledger(legs), rtol=0, atol=1e-12)
    return pd.DataFrame(d, index=dates)


def forward_summary(data):
    rows = []
    for mode, d in data.items():
        for fam, size in product(("entry", "pure", "exit", "joint"), (0, 20, 40)):
            c = [s for s in d if s.startswith(f"{fam}-{size}-")]
            for label, mask in periods(d.index).items():
                if label not in ("Nov+", "Nov", "Dec", "last5"):
                    continue
                r = d.loc[mask, c].to_numpy()
                v = total(r)
                b = total(d.loc[mask, BASE])
                rows.append(
                    dict(
                        mode=mode,
                        family=fam,
                        train=size,
                        window=label,
                        mean=v.mean(),
                        worst=v.min(),
                        max_drawdown=dd(r).min(),
                        bench=b,
                        ahead=int((v > b + 1e-10).sum()),
                        paths=len(c),
                    )
                )
    return pd.DataFrame(rows)


def stats(grid):
    records = []
    for window in ("trained", "Nov+"):
        mask = periods(grid.index)[window]
        for family in ("entry", "pure", "joint"):
            cols = groups(grid)[family]
            for variant in ("raw", "vsF23"):
                d = grid.loc[mask, cols]
                choice = (1 + d).prod().idxmax()
                if variant != "raw":
                    d = np.log1p(d).sub(np.log1p(d[BASE]), axis=0)
                    d = d.loc[:, d.std() > 1e-10]
                    choice = d.sum().idxmax()
                args = d.to_numpy()
                if overfit.effective_trials(args) < 2:
                    line = "유효 시행 1 · DSR 정의 불가"
                else:
                    line = overfit.report_line(args, d.columns.get_loc(choice), generation=14)
                records.append(dict(window=window, family=family, metric=variant, best=choice, line=line))
    return pd.DataFrame(records)


def paired(d, labels, reps=20000):
    # Five-session circular blocks. Returns in each block stay paired across every rule.
    rng = np.random.default_rng(20261227)
    out, maxima = [], []
    for name in ("Nov+", "Nov", "Dec", "Q4"):
        mask = periods(d.index)[name]
        n = int(mask.sum())
        starts = rng.integers(0, n, size=(reps, (n + 4) // 5, 1))
        ids = ((starts + np.arange(5)) % n).reshape(reps, -1)[:, :n]
        counts = np.zeros((reps, n), np.int16)
        np.add.at(counts, (np.arange(reps)[:, None], ids), 1)
        w = counts.astype(float)
        assert np.all(w.sum(axis=1) == n)
        r = d.loc[mask]
        base = np.log1p(r[BASE].to_numpy())
        exact = np.expm1(w @ base)
        for s in labels:
            x = np.log1p(r[s].to_numpy())
            sim = np.expm1(w @ x) - exact
            ci = np.quantile(sim, [0.025, 0.5, 0.975])
            out.append(
                dict(
                    window=name,
                    name=s,
                    comparison=BASE,
                    n=n,
                    reps=reps,
                    actual=np.exp(x.sum()) - np.exp(base.sum()),
                    lo=ci[0],
                    med=ci[1],
                    hi=ci[2],
                )
            )
        if name in ("Nov+", "Dec"):
            for group in ("entry", "pure", "joint"):
                cols = groups(d)[group]
                # A paired, centered max-log test accounts for scanning this family, not prior generations.
                mat = np.log1p(r[cols].to_numpy()) - base[:, None]
                best = mat.sum(axis=0).max()
                mat -= mat.mean(axis=0)
                exceed = 0
                for lo in range(0, reps, 500):
                    exceed += ((w[lo : lo + 500] @ mat).max(axis=1) >= best - 1e-12).sum()
                maxima.append(
                    dict(
                        window=name,
                        group=group,
                        candidates=len(cols),
                        best_log=best,
                        block=5,
                        reps=reps,
                        p=(exceed + 1) / (1 + reps),
                    )
                )
    return pd.DataFrame(out), pd.DataFrame(maxima)


def attribution(d, a, labels):
    rows = []
    assert list(d.index) == list(a.e)
    for name in ("Nov+", "Nov", "Dec", "last5", "Q4"):
        mask = periods(d.index)[name]
        r = d.loc[mask, list(dict.fromkeys([BASE] + labels))]
        pnl = r * (1 + r).cumprod().shift(1, fill_value=1.0)
        symbols = a.ticker[mask].to_numpy()
        agg = pnl.groupby(symbols).sum()
        np.testing.assert_allclose(agg.sum(axis=0), total(r), atol=1e-12, rtol=0)
        for s in labels:
            for ticker, row in agg.iterrows():
                keep = symbols != ticker
                rows.append(
                    dict(
                        window=name,
                        strategy=s,
                        ticker=ticker,
                        days=int((~keep).sum()),
                        pp=row[s] * 100,
                        base_pp=row[BASE] * 100,
                        delta_pp=(row[s] - row[BASE]) * 100,
                        diff_without_pp=100 * (total(r[s][keep]) - total(r[BASE][keep])),
                    )
                )
    return pd.DataFrame(rows)
