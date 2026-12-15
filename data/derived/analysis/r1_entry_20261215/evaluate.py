"""Apply fixed entry masks to the unchanged R1 position and exit engine."""

from copy import copy
import numpy as np
import pandas as pd
from inputs import HERE, engine as e, verify, m
from features import GRID, CHECKS, features, directions, read_x

OCT = e.MONTH[10]


def save(df, name):
    df.to_csv(HERE / (name + ".csv"), index=False, float_format="%.12g", lineterminator="\n")


def run(b, f, start, end, policy, fee=0.0, delay=0):
    tape = copy(b)
    if isinstance(policy, str):
        mask = f[policy].to_numpy()
    else:
        mask = np.zeros(len(f), bool)
        for boundary, key in policy:
            rows = f.index >= boundary
            mask[rows] = f.loc[rows, key]
    tape.signals = f.index.to_numpy()[mask]
    return e.run(tape, start, end, e.BASE, fee, delay)


def select(b, f, start, end, label):
    rows = []
    for key in GRID:
        stats, _, _ = run(b, f, start, end, key)
        if key == "base":
            base = stats
        eligible = 2 * stats["n"] >= base["n"] and stats["mdd"] >= base["mdd"] - 1e-10
        rows.append(dict(train=label, key=key, eligible=eligible, **stats))
    best = max((r for r in rows if r["eligible"]), key=lambda r: round(r["ret"], 10))["key"]
    for r in rows:
        r["selected"] = r["key"] == best
    print(label, best)
    return best, rows


def outcomes(df, ref):
    left = ref[~ref.signal.isin(df.signal)]
    right = df[~df.signal.isin(ref.signal)]
    counts = {}
    for side, g in [("lost", left), ("new", right)]:
        for reason in ["TP", "SL", "LOC", "mark"]:
            counts[side + "_" + reason] = int((g.reason == reason).sum())
    return counts


def main():
    verify()
    b = e.load()
    e.check(b)
    x = read_x()
    f = features(x, b.signals)
    save(
        f.assign(signal_kst=f.index.map(e.kst), last_kst=f["last"].map(e.kst)).drop(
            columns=["last"]
        ),
        "features",
    )
    d = directions(x, f)
    save(d, "premarket")
    print(
        d.query("session >= '2026-10-01' and session < '2026-12-14'")
        .groupby("D")[["r30", "rday"]]
        .agg(["mean", "count", lambda v: (v < 0).sum()])
    )
    fixed, rows = select(b, f, e.START, OCT, "Q3")
    rolling = []
    for i in (10, 11, 12):
        pick, training = select(b, f, e.MONTH[i - 2], e.MONTH[i], str(i))
        rolling.append((e.MONTH[i], pick))
        rows += training
    save(pd.DataFrame(rows), "training")
    summary = []
    ledgers = []
    daily = {}
    for window, start, end in [
        ("Q3", e.START, OCT),
        ("Q4", OCT, e.CUT),
        ("Dec", e.MONTH[12], e.CUT),
        ("Q4plus", OCT, e.END),
        ("H2plus", e.START, e.END),
    ]:
        plans = {k: k for k in GRID + CHECKS}
        if window in ("Q4", "Q4plus"):
            plans.update(fixed=fixed, rolling=rolling)
        for test, fee, delay in [("main", 0, 0), ("cost", 0.001, 0), ("late", 0, 1)]:
            if test != "main" and window != "Q4":
                continue
            for key, policy in plans.items():
                stats, df, nav = run(b, f, start, end, policy, fee, delay)
                if key == "base":
                    ref = df
                if window == "Q4" and test == "main":
                    sd = b.sd[(b.t >= start) & (b.t < end)]
                    endvals = nav[1:][np.r_[np.diff(sd) != 0, True]]
                    daily[key] = endvals / np.r_[1.0, endvals[:-1]]
                    stats["min_ex_day_pp"] = (
                        100
                        * (
                            daily[key].prod() / daily[key] - daily["base"].prod() / daily["base"]
                        ).min()
                    )
                    stats.update(outcomes(df, ref))
                if test == "main" and window in ("Q4", "H2plus"):
                    ledgers.append(df.drop(columns="rule").assign(window=window, key=key))
                summary.append(
                    dict(
                        window=window,
                        test=test,
                        key=key,
                        TP=(df.reason == "TP").sum(),
                        SL=(df.reason == "SL").sum(),
                        **stats,
                    )
                )
    result = pd.DataFrame(summary)
    save(result, "summary")
    save(pd.DataFrame(daily).sub(1).assign(session=m.DAYS[np.unique(sd)]), "daily")
    ledger = pd.concat(ledgers, ignore_index=True)
    for col in ["signal", "entry", "exit"]:
        ledger[col] = ledger[col].map(e.kst)
    save(ledger, "ledger")
    print(
        result.query("window=='Q4' and test=='main'")[
            [
                "key",
                "n",
                "ret",
                "mdd",
                "TP",
                "SL",
                "lost_TP",
                "lost_SL",
                "new_TP",
                "new_SL",
                "min_ex_day_pp",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(result.query("test=='main'").pivot(index="key", columns="window", values="ret").round(4))


if __name__ == "__main__":
    main()
