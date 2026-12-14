"""Post-selection diagnostic. Did the pullback happen in a single rolling minute?"""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from signals31 import TEMP, END, HERE, LOCK, s, seal, read, unpack, first_hit
from ledger31 import Tape, NOW
from checks31 import paths, BOTH, CASES
from study31 import portfolio, periods, stats, metric

LOCK2 = HERE / "speed_manifest.json"
BARS = ("Hp100", "Hv50")
REVIEW = [k + "_" + str(f) for k in BARS for f in (25, 50, 100)]
assert len(REVIEW) == 6


def previous_minute(times, bid):
    # Collapse equal timestamps so none can use another simultaneous update.
    t, start = np.unique(times, return_index=True)
    highest = np.maximum.reduceat(bid, start)
    series = pd.Series(highest, index=pd.to_timedelta(t, unit="ns"))
    peak = series.rolling("60s", closed="left").max().fillna(0).to_numpy()
    return np.repeat(peak, np.diff(np.r_[start, len(times)])) / 1e4


def ticks(root):
    rows = []
    snapshot = read("books")
    index = {(r.i, r.j, r.lag, r.key): r for r in read("hits").itertuples() if r.key in BARS}
    for day, daygroup in read("coverage").query("buy == 1").groupby("day"):
        with np.load(TEMP / (day + ".npz")) as tape:
            for r in daygroup.itertuples():
                t, bid, ask = unpack(tape[r.sym])
                valid = (t >= r.printed) & (t < END)
                t, bid, ask = t[valid], bid[valid], ask[valid]
                rolling = previous_minute(t, bid)
                for key, factor in zip(BARS, (0.99, 1 - 0.5 * r.risk), strict=True):
                    levels = np.floor(rolling * (factor * 100) + 1e-9).astype(np.int64)
                    books = snapshot[(snapshot.i == r.i) & (snapshot.j == r.j)]
                    assert len(books) == 6
                    for b in books.itertuples():
                        hit = first_hit(t, ask, levels, b.start)
                        if hit:
                            # Every rapid dip must also satisfy the since-open drawdown.
                            prior = index[r.i, r.j, b.lag, key]
                            assert prior.ns <= hit["ns"] < END
                            rows.append(dict(i=r.i, j=r.j, lag=b.lag, key=key, **hit))
    s.src.save(root, "fast_hits", rows)


def lock(create=False):
    if not create and not LOCK2.exists():
        raise FileNotFoundError(LOCK2)
    return s.src.h.seal(
        LOCK2,
        {
            LOCK,
            *[
                HERE / n
                for n in (
                    "fast_hits.csv",
                    "speed31.py",
                    "ledger31.py",
                    "study31.py",
                    "checks31.py",
                    "grid.csv",
                    "daily_open.csv",
                    "daily_manual.csv",
                )
            ],
        },
        "Post hoc impact of requiring the 1% or 0.5 daily volatility drawdown within the prior 60 seconds.",
    )


def audit(root):
    tape = Tape(s.Environment())
    p = tape.p
    table = read("fast_hits")
    tape.hits = {(r.lag, r.i, r.j, r.key): r for r in table.itertuples()}
    assert len(tape.hits) == len(table)
    out = []
    bias = {}
    for mode in BOTH:
        panel = read("daily_" + mode).set_index("day")
        for case in CASES:
            for name in [NOW, *REVIEW]:
                for delay in (0, 15) if name != NOW else (0,):
                    z = paths(tape, name, mode, case, slow=delay, audit=True)
                    if case == "carry" and delay == 0 and name != NOW:
                        panel["fast_" + name] = portfolio(z, p.july, p.t)
                    for period, (lo, hi) in periods(p).items():
                        if case != "carry" and lo < p.nov:
                            continue
                        events = [o for w in z for o in w.orders if lo <= o.i < hi and o.filled]
                        above = sum(o.limit > o.px + 1e-8 for o in events)
                        out.append(
                            dict(
                                mode=mode,
                                case=case,
                                name=name,
                                delay=delay,
                                period=period,
                                above=above / 3,
                                **stats(z, lo, hi),
                            )
                        )
        assert panel.shape == (115, 159)
        bias[mode] = dict(
            h2=metric(panel, "fast_Hv50_25"), recent=metric(panel.loc[p.days[p.nov] :], "fast_Hv50_25")
        )
    s.src.save(root, "speed", out)
    s.src.dump(root, "speed_bias", bias)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    assert seal() == "df00bb1e5483"
    collect = "--ticks" in sys.argv
    write = "--write" in sys.argv
    if not collect or LOCK2.exists():
        print("inputs", lock())
    with TemporaryDirectory(prefix="gbrc_speed31_") as d:
        root = Path(d)
        if collect:
            ticks(root)
        else:
            audit(root)
        for f in root.iterdir():
            target = HERE / f.name
            if write and not (collect and LOCK2.exists()):
                target.write_bytes(f.read_bytes())
            else:
                assert target.read_bytes() == f.read_bytes()
    print("ticks" if collect else "results", lock(write))


if __name__ == "__main__":
    main()
