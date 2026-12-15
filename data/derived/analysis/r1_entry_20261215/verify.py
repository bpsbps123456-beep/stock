"""Independently reconstruct decimal candle tests and check portfolios and forward cutoffs."""

from decimal import Decimal as D
import pandas as pd
from inputs import HERE, verify, engine as e, m
from features import read_x, features, GRID, CHECKS
from evaluate import run, OCT


def candles(x, f):
    z = {}
    for r in x.itertuples():
        key = r.t + (40 - r.wall % 40) * m.MIN
        op, hi, lo, cl = map(lambda a: D(str(a)), (r.o, r.h, r.l, r.c))
        a = z.setdefault(key, [op, hi, lo, cl])
        a[1:] = [max(a[1], hi), min(a[2], lo), cl]
    keys = list(z)
    for t, r in f.iterrows():
        i = keys.index(t)
        o, _, low, c = z[t]
        p, _, _, last = z[keys[i - 1]]
        tr = D(0)
        for j in range(i - 14, i):
            _, hi, lo, _ = z[keys[j]]
            prev = z[keys[j - 1]][3]
            tr += max(hi, prev) - min(lo, prev)
        assert r.A == ((o - c) * 14 <= tr * D("1.5"))
        assert r.B == (c - low < o - c)
        assert r.C == ((o - c) * p > (p - last) * o)
        known = x[(x.t + m.P5 <= t) & (x.sd == r.sd)]
        assert known.iloc[-1].c == r.c
        if r.pre:
            pc = x.loc[x.t + m.P5 == m.CLOSES[r.sd - 1], "c"].item()
            assert r.D == (r.c < pc)
            assert r.Dopen == (r.c < known.loc[known.wall == 240, "c"].item())
        else:
            assert r.D and r.Dopen


def main():
    verify()
    b = e.load()
    x = read_x()
    f = features(x, b.signals)
    candles(x, f)
    keys = GRID + CHECKS
    assert len(set(keys)) == 24
    for cut in [OCT, e.MONTH[11], e.MONTH[12], e.CUT]:
        prior = features(x[x.t < cut], b.signals[b.signals < cut])
        pd.testing.assert_frame_equal(f.loc[f.index < cut, keys], prior[keys])
    s = pd.read_csv(HERE / "summary.csv").query("test=='main'").set_index(["window", "key"])
    book = pd.read_csv(HERE / "ledger.csv")
    daily = pd.read_csv(HERE / "daily.csv")
    assert len(daily) == 51
    for (window, key), g in book.groupby(["window", "key"]):
        row = s.loc[(window, key)]
        assert len(g) == row.n and (g.signal <= g.entry).all() and (g.entry < g.exit).all()
        assert (g.exit.values[:-1] <= g.entry.values[1:]).all()
        assert pd.to_datetime(g.entry).dt.hour.ge(8).all()
        assert abs((g.sold / g.entry_px).prod() - 1 - row.ret) < 1e-8
        if window == "Q4":
            assert abs((1 + daily[key]).prod() - 1 - row.ret) < 1e-8
            # Reconstruct every filtered book from the independently frozen outcome of each raw signal.
            if key in keys:
                pool = e.read("raw")
                pool = pool[(pool.signal >= OCT) & pool.signal.isin(f.index[f[key]])]
                free = 0
                expected = []
                for r in pool.itertuples():
                    if r.entry >= free:
                        expected.append(e.kst(r.entry))
                        free = r.exit
                assert expected == list(g.entry), key
    for key in keys:
        assert run(b, f, OCT, e.CUT, key)[0]["n"] == s.loc[("Q4", key)].n
    c = pd.read_csv(HERE / "checkpoint_trades.csv")
    stats = pd.read_csv(HERE / "checkpoint.csv").query("policy=='review'").set_index("window")
    for win, g in c.groupby("window"):
        assert abs((1 + g.ret).prod() - 1 - stats.at[win, "ret"]) < 1e-8
    times = (
        pd.to_datetime(c.loc[c.reason == "flat", "exit"])
        .dt.tz_localize("Asia/Seoul")
        .dt.tz_convert(m.ET)
    )
    assert (times.dt.hour == 9).all() and (times.dt.minute == 25).all()
    print(
        "PASS",
        len(f),
        "signals, decimal candle checks, 4 prefix cutoffs, 24 Q4 entry books, daily and ledger returns, 09:25 exits",
    )


if __name__ == "__main__":
    main()
