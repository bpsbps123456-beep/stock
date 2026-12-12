"""py -B data/derived/analysis/soxs_five_20261212/review.py"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from inputs import HERE, ANALYSIS, ET, prepare

MIN = 60_000_000_000
OPEN = np.iinfo(np.int64).max
KST = "Asia/Seoul"
ORDER = dict(b50=["base", "c0", "sl5", "ema20"], r1=["base", "pm4", "pm6", "c0"],
             day=["base", "sma3", "sma7", "plus05"], gap=["base", "gap5", "late", "late5"],
             low=["base", "sma20", "kst", "both"])


def stamp(s):
    return pd.Timestamp("2026-" + s, tz=ET).value


JUL, OCT, END = map(stamp, ("07-01", "10-01", "12-11 20:00"))
WINDOWS = dict(h1=(stamp("01-02"), JUL), h2=(JUL, END), q3=(JUL, OCT),
               q4=(OCT, END), nov=(stamp("11-01"), END), recent=(stamp("11-20 16:00"), END),
               roll=(stamp("09-01"), END))


def prices(folder):
    paths = [ANALYSIS / "soxs_minute_run_20261211/cache/m1_SOXS.parquet",
             ANALYSIS / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet",
             folder / "SOXS.parquet"]
    d = pd.concat([pd.read_parquet(p, columns=["start", "close"]) for p in paths]).sort_values("start")
    ends = d.start.dt.as_unit("ns").astype("int64").to_numpy() + MIN
    assert np.all(np.diff(ends) > 0) and ends[-1] == END
    return ends, d.close.to_numpy()


def check(df):
    assert df.entry.ge(stamp("01-02")).all() and df.entry.lt(END).all() and (df.entry < df.exit).all()
    assert df.entry_px.gt(0).all() and (df.ret.isna() == df.exit.eq(OPEN)).all()
    assert (df.exit.le(END) | df.exit.eq(OPEN)).all()
    assert (df.exit.to_numpy()[:-1] <= df.entry.to_numpy()[1:]).all()
    assert pd.api.types.is_integer_dtype(df.exit)


def metrics(df, marks, cutoff=END):
    check(df)
    ends, close = marks
    final = close[ends.searchsorted(cutoff, side="right") - 1]
    nav = 1.
    path, returns = [np.ones(1)], []
    for tr in df.itertuples():
        a = ends.searchsorted(tr.entry, side="right")
        b = ends.searchsorted(min(cutoff, tr.exit), side="left")
        path.append(nav * close[a:b] / tr.entry_px)
        ret = tr.ret if tr.exit <= cutoff else final / tr.entry_px - 1
        returns.append(ret)
        nav *= 1 + ret
        path.append(np.array([nav]))
    p = np.concatenate(path)
    r = np.asarray(returns)
    closed = df.loc[df.exit <= cutoff]
    outside = (pd.to_datetime(df.entry, utc=True).dt.tz_convert(KST).dt.hour < 8).sum()
    return dict(n=len(df), pending=len(df) - len(closed), outside=int(outside),
                cum=nav - 1, mdd=(p / np.maximum.accumulate(p) - 1).min(),
                closed=(1 + closed.ret).prod() - 1, ex_best=nav / (1 + r.max()) - 1 if len(r) else 0.,
                cost25=nav * (.9975 / 1.0025)**len(df) - 1, worst=r.min() if len(r) else np.nan)


def choose(parts, a, b):
    scores = {}
    for key, df in parts.items():
        prior = df[(df.entry >= a) & (df.exit < b)]
        if len(prior) >= 5:
            scores[key] = (1 + prior.ret).prod() - 1
    return max(scores, key=scores.get) if scores else "base"


def subset(df, start, end):
    return df[(df.entry >= start) & (df.entry < end)]


def forward(parts, spans):
    chosen, rows = [], []
    free = -1
    for train, start, end in spans:
        key = choose(parts, train, start)
        chosen.append(key)
        trades = subset(parts[key], max(free, start), end)
        rows.append(trades)
        if len(trades):
            free = trades.exit.iloc[-1]
    return "/".join(chosen), pd.concat(rows)


def evaluate(folder, dest):
    marks = prices(folder)
    data = pd.concat([pd.read_csv(folder / (script + ".csv"), float_precision="round_trip")
                      for script in ("b50", "r1", "day_gap", "low")], ignore_index=True)
    assert data.groupby(["rule", "variant"]).ngroups == 21
    summary, tests = [], []
    for rule, keys in ORDER.items():
        parts = {}
        for key in keys + (["delay1"] if rule == "b50" else []):
            df = data[(data.rule == rule) & (data.variant == key)]
            assert len(df)
            check(df)
            if key in keys:
                parts[key] = df
            for window, (a, b) in WINDOWS.items():
                summary.append(dict(rule=rule, variant=key, window=window, **metrics(subset(df, a, b), marks, b)))
        months = [stamp(f"{i:02}-01") for i in range(7, 13)] + [END]
        for window, spans in [("q4", [(JUL, OCT, END)]),
                              ("roll", [(months[i-2], months[i], months[i+1]) for i in range(2, 6)])]:
            picks, trades = forward(parts, spans)
            base = metrics(subset(parts["base"], *WINDOWS[window]), marks)
            alt = metrics(trades, marks)
            tests.append(dict(rule=rule, window=window, picks=picks, n=alt["n"], base=base["cum"],
                              selected=alt["cum"], base_mdd=base["mdd"], selected_mdd=alt["mdd"],
                              better=alt["cum"] > base["cum"] + 1e-10 and alt["mdd"] >= base["mdd"] - 1e-10))
    for k in ("entry", "exit"):
        data[k + "_kst"] = pd.to_datetime(data[k].where(data[k] != OPEN, 0), utc=True).dt.tz_convert(KST).astype(str).where(data[k] != OPEN, "")
    data["mark_ret"] = data.ret.fillna(marks[1][-1] / data.entry_px - 1)
    dest.mkdir(exist_ok=True)
    for filename, result in [("metrics", pd.DataFrame(summary)), ("forward", pd.DataFrame(tests)), ("ledger", data)]:
        result.to_csv(dest / (filename + ".csv"), index=False, lineterminator="\n", float_format="%.12g")
    print(pd.DataFrame(tests).to_string(index=False))
    print("SOXS", marks[1][-1], data[(data.variant == "base") & data.ret.isna()].to_string(index=False))


def main():
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        prepare(folder)
        for script in ("b50", "r1", "day_gap", "low"):
            subprocess.run([sys.executable, "-B", str(HERE / (script + ".py")), name], check=True,
                           env=os.environ | {"NUMBA_CACHE_DIR": str(folder / "jit")})
        evaluate(folder, HERE / "results")


if __name__ == "__main__":
    main()
