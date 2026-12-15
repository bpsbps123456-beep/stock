"""Use only completed SOXL bars at each R1 decision. Separate ex-post path labels."""

from itertools import combinations
import pandas as pd
import numpy as np
from inputs import m, engine as e, TAPE

GRID = ["base"] + ["".join(c) for n in range(1, 5) for c in combinations("ABCD", n)]
CHECKS = ["A1", "A2", "B05", "B15", "C075", "C125", "Dopen", "Dboth"]


def features(x, signals):
    key = x.t - (x.wall % 40) * m.MIN
    z = x.groupby(key).agg(
        o=("o", "first"),
        h=("h", "max"),
        l=("l", "min"),
        c=("c", "last"),
        last=("t", "last"),
        sd=("sd", "last"),
    )
    z.index += 40 * m.MIN
    prev = z.c.shift()
    tr = np.maximum(z.h, prev) - np.minimum(z.l, prev)
    z["typical"] = tr.shift().rolling(14).mean()
    z["size"] = (z.o - z.c) / z.typical
    # Equal decimal body and wick (e.g. 114.50/114.35/114.20) must fail '<'.
    z["wick"] = ((z.c - z.l) / (z.o - z.c)).round(10)
    z["drop"] = 1 - z.c / z.o
    z["prior"] = z["drop"].shift()
    z["before"] = z["drop"].shift(2)
    f = z.loc[signals].copy()
    assert (f["last"] + m.P5 <= f.index).all()
    assert ((f.prior > 0) & (f["drop"] > 0) & (f.before <= 0)).all()
    f["accel"] = f["drop"] / f.prior
    times = pd.to_datetime(f.index, unit="ns", utc=True).tz_convert(m.ET)
    wall = times.hour * 60 + times.minute
    f["pre"] = (wall > 240) & (wall < 570)
    closes = x[x.t + m.P5 == x.market_close].set_index("sd").c
    first = x[x.wall == 240].set_index("sd").c
    a = f[f.pre]
    f["gap"] = a.c / (a.sd - 1).map(closes) - 1
    f["since_open"] = a.c / a.sd.map(first) - 1
    assert np.isfinite(f.loc[f.pre, ["gap", "since_open"]]).all().all()
    assert np.isfinite(f[["size", "wick", "accel"]]).all().all()
    f["A"] = f["size"] <= 1.5
    f["B"] = f.wick < 1
    f["C"] = f.accel > 1
    f["D"] = ~f.pre | (f.gap < 0)
    f["A1"] = f["size"] <= 1
    f["A2"] = f["size"] <= 2
    f["B05"] = f.wick < 0.5
    f["B15"] = f.wick < 1.5
    f["C075"] = f.accel > 0.75
    f["C125"] = f.accel > 1.25
    f["Dopen"] = ~f.pre | (f.since_open < 0)
    f["Dboth"] = f.D & f.Dopen
    f["base"] = True
    for name in GRID[5:]:
        f[name] = f[list(name)].all(axis=1)
    f.index.name = "signal"
    return f


def directions(x, f):
    # One observation per session, even on days featuring several candidate signals.
    d = f[f.pre].groupby("sd").tail(1).reset_index().set_index("sd")

    def at(mask, col="c"):
        return x[mask].set_index("sd")[col].reindex(d.index)

    op = at(x.t == x.market_open, "o")
    pc = x[x.t + m.P5 == x.market_close].set_index("sd").c
    d["pre925"] = at(x.wall == 560).to_numpy() / pc.reindex(d.index - 1).to_numpy() - 1
    d["from405"] = at(x.wall == 560) / at(x.wall == 240) - 1
    d["r30"] = at(x.wall == 595) / op - 1
    d["rday"] = pc.reindex(d.index) / op - 1
    d["session"] = m.DAYS[d.index.to_numpy()]
    d["signal_kst"] = d.signal.map(e.kst)
    out = d[["session", "signal_kst", "D", "Dopen", "gap", "pre925", "from405", "r30", "rday"]]
    assert not out.isna().any().any()
    return out


def read_x():
    return pd.read_csv(TAPE, float_precision="round_trip")
