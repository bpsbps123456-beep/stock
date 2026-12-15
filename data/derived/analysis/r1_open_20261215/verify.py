"""Independent result checks plus boundary tests for simulated stop orders."""

from types import SimpleNamespace
import numpy as np
import pandas as pd
from study import load, run, resolve, HERE, MONTH, CUT, BASE, P, GRID, EXTRA, manifest, CACHE


def synthetic():
    a = np.array
    b = SimpleNamespace(
        t=a([0, P, 2 * P]),
        o=a([100.0, 100.0, 93.0]),
        l=a([85.0, 94.0, 92.0]),
        h=a([110.0, 101.0, 95.0]),
        c=a([100.0, 94.0, 94.0]),
        deadline=a([9 * P] * 3),
        wall=a([565, 570, 575]),
        morning=a([False, True, True]),
        night=a([False] * 3),
    )
    assert resolve(b, 0, 3, "SS")[2:] == (95.0, "SL")
    assert resolve(b, 0, 3, "SC") == (2, 2 * P, 93.0, "confirm")
    b.c[1] = 96
    b.l[2] = 92.5
    assert resolve(b, 0, 3, "SC")[-1] == "mark"
    b.l[1], b.h[1] = 90.0, 106.0
    assert resolve(b, 0, 3, "SC")[2:] == (92.0, "hard")
    b.o[1] = 88.0
    assert resolve(b, 0, 3, "SC")[2:] == (88.0, "hard")
    b.wall[1] = 565
    assert resolve(b, 0, 3, "SF")[2:] == (88.0, "flat")


def main():
    synthetic()
    b = load()
    manifest.verify(HERE / "ticks_manifest.json", CACHE)
    df = pd.read_csv(HERE / "ledger.csv")
    metrics = pd.read_csv(HERE / "summary.csv")
    day = pd.read_csv(HERE / "daily.csv")
    assert len(day) == 51
    for (window, key), g in df.groupby(["window", "policy"]):
        row = metrics.query("window==@window and policy==@key and test=='base'").iloc[0]
        assert len(g) == row.n and (g.entry < g.exit).all()
        assert (g.exit.to_numpy()[:-1] <= g.entry.to_numpy()[1:]).all()
        assert (pd.to_datetime(g.entry).dt.hour >= 8).all()
        assert abs((g.sold / g.entry_px).prod() - 1 - row.ret) < 1e-7
        if window == "Q4":
            assert abs((day[key] + 1).prod() - 1 - row.ret) < 1e-7
    # Prices after a selection cutoff cannot affect any training outcome.
    for end in (MONTH[10], CUT):
        trial = SimpleNamespace(**vars(b))
        for name in "ohlc":
            setattr(trial, name, np.where(b.t >= end, -999, getattr(b, name)))
        for rule in set(GRID + EXTRA):
            assert run(b, MONTH[7], end, rule)[0] == run(trial, MONTH[7], end, rule)[0]
    # Independent audit of the opening losses that changed with close confirmation.
    q = df.query("window=='Q4'")
    pairs = q[q.policy == BASE].merge(q.query("policy=='SC'"), on="entry")
    delta = pairs.ret_y - pairs.ret_x
    assert len(pairs) == 80 and (delta > 1e-8).sum() == 0 and (delta < -1e-8).sum() == 3
    print(
        "OK: stop priority, next open, gaps, time cutoffs, ledger and daily compounding, paired exits"
    )


if __name__ == "__main__":
    main()
