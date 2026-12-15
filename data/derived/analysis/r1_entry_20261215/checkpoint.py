"""Post-hoc only: reuse the R1 flat-at-09:25 exit conditionally on the latest SOXL bar."""

from copy import copy
import numpy as np
import pandas as pd
from inputs import engine as e, verify, m
from evaluate import save, OCT
from features import read_x


def conditional(b, x, lag=False):
    ref = x[x.wall == 240].set_index("sd").c
    closed = x[x.wall == 560].set_index("sd")
    assert (closed.t + m.P5 == closed.market_open - m.P5).all()
    direction = closed.c / ref.reindex(closed.index) - 1
    assert direction.notna().all()
    flat = direction.index[direction >= 0]
    # SF in the original engine exits when wall==565 and blocks 565..599.
    # R1 has no normal fill between 09:25 and 10:00, verified below.
    # Remove that marker on hold days. Delay only the exit marker in the lag test.
    tape = copy(b)
    tape.wall = b.wall.copy()
    tape.wall[b.wall == 565] = 564
    trigger = (b.wall == (570 if lag else 565)) & np.isin(b.sd, flat)
    tape.wall[trigger] = 565
    assert set(b.sd[trigger]) == set(flat).intersection(b.sd)
    assert m.kst_open(b.t[trigger]).all()
    for _, j in e.entries(b, e.START, e.END, 0):
        assert not 565 <= b.wall[j] < 600
    return tape


def main():
    verify()
    b = e.load()
    x = read_x()
    cond = conditional(b, x)
    slower = conditional(b, x, True)
    results = []
    book = []
    for window, a, z in [
        ("Q3", e.START, OCT),
        ("Q4", OCT, e.CUT),
        ("Dec", e.MONTH[12], e.CUT),
        ("H2plus", e.START, e.END),
    ]:
        for label, tape, mode, fee in [
            ("base", b, "SS", 0),
            ("review", cond, "SF", 0),
            ("later", slower, "SF", 0),
            ("cost", cond, "SF", 0.001),
        ]:
            stats, df, nav = e.run(tape, a, z, mode, fee=fee)
            if window == "Q4":
                sd = b.sd[(b.t >= a) & (b.t < z)]
                vals = nav[1:][np.r_[sd[:-1] != sd[1:], True]]
                daily = vals / np.r_[1.0, vals[:-1]]
                if label == "base":
                    ref = daily
                stats["min_ex_day_pp"] = 100 * (daily.prod() / daily - ref.prod() / ref).min()
            results.append(
                dict(window=window, policy=label, flat=(df.reason == "flat").sum(), **stats)
            )
            if label == "review":
                book.append(df.drop(columns="rule").assign(window=window))
    d = pd.DataFrame(results)
    print(d.round(5).to_string(index=False))
    save(d, "checkpoint")
    trades = pd.concat(book)
    for c in ["signal", "entry", "exit"]:
        trades[c] = trades[c].map(e.kst)
    print(trades.tail(2))
    save(trades, "checkpoint_trades")


if __name__ == "__main__":
    main()
