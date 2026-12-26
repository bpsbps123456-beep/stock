"""Independent sanity checks for clocks, capital, labels and reported results."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from prices import D, SRC, DAY, PRE, NY, aligned, book, kst, quotes, read, read_inputs
from signals import predict, feature_pair
from wallet import ledger, grid, splice
from performance import as_frame, groups, periods, selections, total
from neighbors import LOCK2
from rank_books import RANKS
from capture import manifest


def dates_check(a, op):
    # A US trading date D starts the previous calendar evening, even after holidays.
    for e in a.e.unique():
        us = date.fromisoformat(e)
        for clock in DAY + PRE + ("0930", "0954", "0959"):
            ts = kst(e, clock)
            expected = us - timedelta(days=int(int(clock[:2]) >= 20))
            assert ts.tz_convert(NY).date() == expected
            assert ts.tz_convert(NY).strftime("%H%M") == clock
            assert ts.date() == us and 8 <= ts.hour < 24
    assert kst("2026-10-30", "0405").strftime("%H:%M") == "17:05"
    assert kst("2026-11-02", "0405").strftime("%H:%M") == "18:05"
    assert kst("2026-12-07", "2100").strftime("%H:%M") == "11:00"
    assert aligned(op, a)[0].notna().sum() == 368


def delayed_training(a, op, cl, signals):
    # Change unseen exit labels and prices strictly after each boundary.
    for day in ["2026-08-28", "2026-11-02", "2026-12-01", "2026-12-23"]:
        alt = a.copy()
        t = a.t[a.e == day].iloc[0]
        alt.loc[a.exit > t, "next"] *= 1.5
        alt.loc[a.e > day, "s2"] *= -5.0
        scan = predict(alt, op, cl, windows=(5, 20, 25, 27))
        keys = [c for c in scan if c.startswith(("F", "J"))]
        np.testing.assert_allclose(
            scan.loc[a.e <= day, keys], signals.loc[a.e <= day, keys], atol=1e-12, rtol=0, equal_nan=True
        )
        from desk.accel_flow import train, features

        selected = alt.e.eq(day)
        model = train(alt, t)
        np.testing.assert_allclose(
            model.predict(features(alt[selected]).to_numpy()),
            signals.loc[selected, "F23"],
            atol=1e-12,
            rtol=0,
        )


def future_bars(a, op, cl, signals):
    """No bar after the stated decision may change its predictors or its sign."""
    for n in (20, 23):
        cols = [f"iex{k}" for k in range(n + 1, 30)]
        cols += [f"c{k}" for k in (23, 25, 30) if k > n] + ["o24", "next"]
        alt, later = a.copy(), cl.copy()
        alt.loc[:, cols] *= 1.75
        later.loc[:, n:] *= 1.75
        for original, changed in zip(
            feature_pair(a, aligned(cl, a), n), feature_pair(alt, aligned(later, alt), n)
        ):
            np.testing.assert_allclose(original, changed, rtol=0, atol=0, equal_nan=True)
        # The first bar past the decision starts at offset n, including labels and exit prices.
        for date_ in ("2026-11-05", "2026-12-09", "2026-12-18", "2026-12-23"):
            test, co, cp = a.copy(), op.copy(), cl.copy()
            affected = a.e.eq(date_)
            test.loc[affected, cols] *= 1.75
            for frame in (co, cp):
                frame.loc[frame.index.get_level_values("e") == date_, n:] *= 1.75
            new = predict(test.loc[test.e <= date_], co, cp, windows=(n,))
            keys = [f"F{n}", f"J{n}"]
            np.testing.assert_allclose(
                signals.loc[affected, keys], new.loc[new.e == date_, keys], atol=1e-12, rtol=0, equal_nan=True
            )


def independent(s, q):
    # Direct per-trade recomputation from the raw price table for the focal F23 variants.
    q = q.set_index(["e", "ticker", "clock"])
    src = read(SRC / "input.csv")
    prev = read(SRC / "flow23/rank1_daily.csv").set_index("entry")
    daily = read(D / "daily.csv").set_index("e")
    entries = pd.read_csv(D / "entries.csv", dtype={"clock": str}, float_precision="round_trip")
    count = 0
    for c in ("0405", "0500", "0830", "2100", "0000"):
        detail = entries[entries.clock.eq(c)].set_index("e")
        for r in src[(src["rank"] == 1) & (src.e >= "2026-10-01")].to_dict("records"):
            e, tic = r["e"], r["ticker"]
            shot = q.loc[(e, tic, c)]
            row = detail.loc[e]
            assert tic == row.ticker
            # Determine free capital solely from yesterday's already decided early exit.
            free = bool(prev.at[r["t"], "early"])
            assert abs(row.open_free - float(free)) < 1e-10
            b, a = shot.bid2, shot.ask2
            ok = a >= b > 0 and min(shot.bs2, shot.as2) > 0 and (a - b) * 2 <= (b + a) * 0.01
            ts = s.loc[s.e == e, "locked"].iloc[0]
            allow = pd.isna(ts) or pd.Timestamp(ts) <= pd.Timestamp(row.kst)
            did = bool(ok and allow and free)
            assert did == (row.state == "advanced")
            u = 8 if tic == "SNDK" and e < "2026-11-20" else 1
            px = (b + a) / 2 / u if did else r["open"]
            contra = a / u if did else r["open"]
            sale = r["o24"] if prev.at[e, "early"] else r["next"]
            np.testing.assert_allclose(
                [row.ret, row.ask_ret, daily.at[e, "C" + c + "_F23"]],
                [sale / px - 1, sale / contra - 1, sale / px - 1],
                atol=1e-9,
                rtol=0,
            )
            count += 1
    return count


def finalists(a, signals):
    """Rebuild the 20 and delayed 23 minute exits without wallet, grid or sales helpers."""
    s = signals.loc[signals["rank"] == 1].set_index("e")
    q = pd.read_csv(D / "quotes.csv", dtype={"clock": str}).set_index(["e", "ticker", "clock"])
    bars = read(D / "trades.csv").set_index(["e", "ticker", "m"])
    daily = read(D / "daily.csv").set_index("e")
    lat = pd.read_csv(D / "check_again.csv", dtype={"clock": str})
    obs = lat[lat.clock.eq("0405")].set_index("e")
    assert len(obs) == 37
    count = 0
    for row in a[a.e >= "2026-11"].itertuples():
        dt, name = row.e, row.ticker
        r = q.loc[dt, name, "0405"]
        if pd.notna(row.locked):
            assert pd.Timestamp(row.locked) < kst(dt, "0405")
        else:
            assert kst(dt, "0405") > pd.Timestamp(row.t + " 20:16", tz=NY)
        denom = (r.ask2 + r.bid2) / 2
        valid = r.ask2 >= r.bid2 > 0 and min(r.bs2, r.as2) > 0 and r.ask2 - r.bid2 <= 0.01 * denom
        unit = 8 if name == "SNDK" and dt < "2026-11-20" else 1
        for f, m, suffix in (("F20", 21, "F20"), ("F23", 24, "F23"), ("F23", 27, "F23at27")):
            available = s.at[row.t, f] > 0
            px = denom / unit if available and valid else row.open
            sale = bars.at[(dt, name, m), "open"] / unit if s.at[dt, f] > 0 else row.next
            expected = daily.at[dt, "C0405_" + suffix]
            np.testing.assert_allclose(sale / px - 1, expected, rtol=0, atol=2e-9)
            count += 1
            if suffix == "F23":
                later = obs.loc[dt]
                assert bool(later.available) == bool(available and valid)
                for col, fill in [("repeat", later.later_available), ("limit", later.within_limit)]:
                    paid = later.later_ask if fill else row.open
                    np.testing.assert_allclose(sale / paid - 1, later[col], rtol=0, atol=2e-9)
    return count


def main():
    manifest.verify(LOCK2)
    manifest.verify(RANKS)
    a, op, cl = read_inputs()
    dates_check(a, op)
    f = predict(a, op, cl)
    delayed_training(a, op, cl, f)
    future_bars(a, op, cl, f)
    b = book(a, op, cl, quotes())
    m, _ = grid(b, f[f["rank"] == 1].reset_index(drop=True))
    d = as_frame(m, b.a.e)
    plans, cuts = selections(d)
    walks = pd.read_csv(D / "walk_daily.csv", index_col=0)
    for name, plan in plans.items():
        np.testing.assert_allclose(ledger(splice(m, plan)), walks[name], atol=1e-10, rtol=0)
    for row in cuts.itertuples():
        first = list(b.a.e).index(row.first)
        assert row.train_end == b.a.e.iloc[first - 2]
        assert b.a.exit.iloc[first - 2] <= b.a.t.iloc[first]
        cand = groups(d)[row.path.split("-")[0]]
        v = np.log1p(d.loc[row.train_start : row.train_end, cand]).sum()
        assert abs(v.max() - v[row.choice]) < 1e-10
    assert not b.ready["2100"][-1] and not b.ready["2200"][-1] and b.ready["2300"][-1]
    table = pd.read_csv(D / "grid.csv", index_col=0)
    for w, mask in periods(d.index).items():
        np.testing.assert_allclose(total(d.loc[mask]), table.loc[list(d), w], atol=2e-9, rtol=0)
    assert len(d.columns) == 1547 and len(groups(d)["entry"]) == 79
    raw = pd.read_csv(D / "quotes.csv", dtype={"clock": str})
    count = independent(b.a, raw)
    n_final = finalists(b.a, f)
    print(
        "focal rows",
        count,
        "finalist rows",
        n_final,
        "strategy windows",
        len(table) * len(periods(d.index)),
        "selection dates",
        len(cuts),
        "paths",
        len(plans),
        "SIP and IEX forecasts",
        f.F23.count(),
    )
    print("OK")


if __name__ == "__main__":
    main()
