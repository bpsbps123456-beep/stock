"""Window returns, drawdowns, held-out choices and equal-duration placebos."""
import numpy as np
import pandas as pd

from sources import START, END, FOCUS


PERIODS = {
    "year": (START, END), "h2": ("2026-07-01", END), "q3": ("2026-07-01", "2026-09-30"),
    "q4": ("2026-10-01", END), "nov": ("2026-11-02", END), "dec": ("2026-12-01", END),
    "extra": ("2026-12-09", END), "post_edit": ("2026-12-11", END),
    # Additional chronology check after reading the release log. Not a new selection criterion.
    "since_rule": ("2026-11-23", END),
}
MONTHS = ["2026-%02d" % m for m in range(7, 13)]
EPS = 1e-10


def grouped(x):
    yield "all", x
    for k, g in x.groupby("group"):
        yield k, g
    yield "focus3", x.loc[x.sym.isin(FOCUS[:3])]


def path(pos, o, c, l, fee=0.0):
    """Rows are symbols. Start at first open in the indicated state, carry gap on old position.
    Charge only changes inside the window. Price returns, zero yield on idle cash.
    """
    pos = np.asarray(pos, dtype=float)
    old = np.concatenate((pos[..., :1], pos[..., :-1]), axis=-1)
    gap = np.concatenate((np.ones_like(c[..., :1]), o[..., 1:] / c[..., :-1]), axis=-1)
    switches = np.abs(pos - old)
    at = (1 + old * (gap - 1)) * (1 - fee * switches)
    day = 1 + pos * (c/o - 1)
    equity = np.cumprod(at * day, axis=-1)
    prev = np.concatenate((np.ones_like(equity[..., :1]), equity[..., :-1]), axis=-1)
    peak = np.maximum.accumulate(prev, axis=-1)
    # Day low against peak through the previous close (including initial capital), not intraday high-to-low.
    low = prev * at * (1 + pos * (l/o - 1))
    return equity, peak, low, switches


def curve(pos, o, c, l, fee=0.0):
    equity, peak, low, switches = path(pos, o, c, l, fee)
    return dict(ret=equity[..., -1] - 1, dd=np.minimum(0, (equity/peak - 1).min(axis=-1)),
                lowdd=np.minimum(0, (low/peak - 1).min(axis=-1)), days=pos.sum(axis=-1),
                switches=switches.sum(axis=-1), invested=pos.mean(axis=-1))


def shifted(p, o, c, l, data, w, keep):
    """Shift every symbol by the same nonzero index. Keep all offsets, never select an offset."""
    arr = []
    for k in range(1, p.shape[1]):
        m = curve(np.roll(p, k, axis=1), o, c, l)
        arr.append(np.stack([m["ret"], m["dd"]]))
    x = np.asarray(arr)
    for i, met in enumerate(("ret", "dd")):
        values = x[:, i, :]
        actual = data["base_" + met].to_numpy()
        data["shift_" + met] = np.median(values, axis=0)
        data["shift_rank_" + met] = (values < actual - EPS).mean(axis=0)
        for group, g in grouped(data):
            # Percentage points relative to holding, paired by symbol. Preserve common market shocks.
            idx = g.index.to_numpy()
            benchmark = g["hold_" + met].to_numpy()
            med_actual = np.median(actual[idx] - benchmark)
            med_shifted = np.median(values[:, idx] - benchmark, axis=1)
            keep.append(dict(window=w, group=group, metric=met, alternative_offsets=len(arr),
                             actual=med_actual, shifted_median=np.median(med_shifted),
                             p10=np.quantile(med_shifted, .1), p90=np.quantile(med_shifted, .9),
                             shifted_strictly_worse=(med_shifted < med_actual - EPS).mean(),
                             tied=(np.abs(med_shifted - med_actual) <= EPS).mean()))


def frame(z, window, a, b, keep=None, selected=None, extras=True):
    m = z.loc[z.date.between(a, b)]
    names = m[["sym", "group"]].drop_duplicates().sort_values("sym").reset_index(drop=True)
    n = m.date.nunique()
    assert n > 0 and n * len(names) == len(m)
    def get(key):
        t = m.pivot(index="sym", columns="date", values=key).reindex(names.sym)
        return t.to_numpy(dtype=float)
    o, c, l, p, single = map(get, ("o", "c", "l", "pos", "single"))
    cols = {"window": window, "n": n, "out_first": p[:, 0] == 0}
    masks = {"hold": np.ones_like(p), "base": p, "ema20": single}
    if selected is not None:
        masks["prior"] = selected
    if extras:
        masks["pause"] = get("pause")
    for k, mask in masks.items():
        for field, val in curve(mask, o, c, l).items():
            cols[k + "_" + field] = val
    if extras:
        for fee in (.001, .0025):
            q = curve(p, o, c, l, fee)
            for key in ("ret", "dd"):
                cols["cost%d_" % (fee*10000) + key] = q[key]
        switch = np.diff(p, axis=1, prepend=p[:, :1]) != 0
        for minute, label in ((575, "0935"), (595, "0955")):
            px = get(f"p{minute}")
            # Missing delayed print on a switch: flag that ticker-window, never impute a fill.
            fill = np.where(switch, px, o)
            for key, val in curve(p, fill, c, l).items():
                if key in ("ret", "dd"):
                    cols["delay" + label + "_" + key] = val
        # Pine labels use the first eligible 5m open, which can differ from the daily print.
        alt = np.where(switch, get("first5"), o)
        alt_perf = curve(p, alt, c, l)
        for key in ("ret", "dd"):
            cols["chart_" + key] = alt_perf[key]
        same = (p == single).all(axis=1)
        cols["identical_to_single"] = same
    data = names.assign(**cols)
    if keep is not None:
        shifted(p, o, c, l, data, window, keep)
    return data


def score_windows(z, extras=True):
    keep, per = [], []
    for w, (a, b) in PERIODS.items():
        do_shift = w in ("year", "h2", "q3", "q4", "nov")
        per.append(frame(z, w, a, b, keep if do_shift else None, extras=extras))
    for k in MONTHS:
        days = z.loc[z.date.dt.strftime("%Y-%m").eq(k), "date"]
        per.append(frame(z, k, days.min(), days.max(), extras=extras))
    return pd.concat(per, ignore_index=True), pd.DataFrame(keep)


def summarize(per):
    result = []
    for w, window in per.groupby("window", sort=False):
        for group, g in grouped(window):
            row = dict(window=w, group=group, n=len(g), sessions=int(g.n.iloc[0]),
                       out_first=int(g.out_first.sum()), exposure=g.base_invested.median(),
                       switch_median=g.base_switches.median(), switch_sum=int(g.base_switches.sum()))
            for rule in ("hold", "ema20", "base", "shift", "pause", "cost10", "cost25",
                         "delay0935", "delay0955", "chart", "prior"):
                for key in ("ret", "dd", "lowdd"):
                    name = rule + "_" + key
                    if name not in g or g[name].isna().all():
                        continue
                    row[name] = g[name].median()
                    if rule == "base":
                        continue
                    diff = (g["base_" + key] - g[name]).dropna()
                    row["n_" + name] = len(diff)
                    row["vs_" + name] = diff.median()
                    row["better_" + name] = int((diff > EPS).sum())
                    row["worse_" + name] = int((diff < -EPS).sum())
            row["both_vs_hold"] = int(((g.base_dd - g.hold_dd > EPS) & (g.base_ret - g.hold_ret > EPS)).sum())
            result.append(row)
    return pd.DataFrame(result)


def forward(z):
    """Q3 selects Q4. Then re-select on trailing three complete months before every test month."""
    test, choices = [], []
    for k in (10, 11, 12):
        a, b = pd.Timestamp(2026, k-3, 1), pd.Timestamp(2026, k, 1)
        train = frame(z, f"train{k}", a, b - pd.Timedelta(days=1), extras=False)
        better = train.base_dd > train.ema20_dd + EPS
        tie = abs(train.base_dd - train.ema20_dd) <= EPS
        use = better | (tie & (train.base_ret > train.ema20_ret + EPS))
        train["selected"] = np.where(use, "base", "ema20")
        choices.append(train)
        chunk = z.loc[z.date.between(b, b + pd.offsets.MonthEnd())].copy()
        chunk["candidate"] = np.where(chunk.sym.map(dict(zip(train.sym, use))), chunk.pos, chunk.single)
        test.append(chunk)
    full = pd.concat(test, ignore_index=True)
    anchor = dict(zip(choices[0].sym, choices[0].selected))
    fixed = np.where(full.sym.map(anchor).eq("base"), full.pos, full.single)
    q4 = full.assign(candidate=fixed)
    cases = {"fixed_q4": q4, "rolling_q4": full}
    for k, m in enumerate(test, 10):
        cases[f"test{k}"] = m
    def join(key, table):
        matrix = table.pivot(index="sym", columns="date", values="candidate").sort_index().to_numpy()
        return frame(table, key, table.date.min(), table.date.max(), selected=matrix, extras=False)
    return pd.concat(choices, ignore_index=True), pd.concat([join(k, g) for k, g in cases.items()], ignore_index=True)
