"""After inspecting timing results, check manual delay and fresh quotes. No re-selection."""

import numpy as np
import pandas as pd

from prices import D, SRC, LOCK, PATH, aligned, kst, manifest, output, quotes, read
from neighbors import NEAR, LOCK2
from fill_data import STAMP
from performance import periods, total, dd


def partial(a, locks, x, y):
    """F20/F23 stress at 04:05 only. The remaining amount waits for the open."""
    signals = read(D / "signals.csv")
    prior = signals.loc[signals["rank"] == 1].set_index("e").loc[a.t]
    daily = read(D / "daily.csv").set_index("e").loc[a.e]
    checks = pd.read_csv(D / "exit_grid.csv", dtype={"clock": str})
    checks = checks.loc[checks.clock.eq("0405")].set_index(["rule", "window"])
    tests = []
    for name in ("F20", "F23", "F23at27"):
        scores = prior[name[:3]]
        assert scores.notna().all()
        available = scores.gt(0).to_numpy() & x.gap2.le(0.01).to_numpy()
        ref = daily["OPEN_" + name].to_numpy()
        second = available & y.gap2.le(0.01).to_numpy()
        for policy, take, px, fraction in (
            ("now", available, x.ask2, 1.0),
            ("quarter", available, x.ask2, 0.25),
            ("half", available, x.ask2, 0.50),
            ("fresh5", available & x.age2.le(5).to_numpy(), x.ask2, 1.0),
            ("repeat", second, y.ask2, 1.0),
            ("limit", second & (y.ask2 <= x.ask2).to_numpy(), y.ask2, 1.0),
        ):
            price = np.where(take, px, a.open)
            value = (1 + ref) * (1 - fraction + fraction * a.open.to_numpy() / price) - 1
            for label, mask in periods(a.e).items():
                if label not in ("Nov+", "Nov", "Dec", "last5"):
                    continue
                r, b = total(value[mask]), total(ref[mask])
                if policy == "now":
                    np.testing.assert_allclose(r, checks.at[(name, label), "ask"], rtol=0, atol=2e-9)
                tests.append(
                    dict(
                        rule=name,
                        window=label,
                        policy=policy,
                        fraction=fraction,
                        days=int(take[mask].sum()),
                        dated_locks=int((take & mask & locks.locked.notna().to_numpy()).sum()),
                        ret=r,
                        baseline=b,
                        diff_pp=100 * (r - b),
                    )
                )
    return pd.DataFrame(tests)


def main():
    for file in (LOCK, LOCK2, PATH, STAMP):
        manifest.verify(file)
    a = read(SRC / "input.csv")
    a = a[(a["rank"] == 1) & (a.e >= "2026-11")].reset_index(drop=True)
    locks = aligned(read(D / "context.csv").set_index(["e", "ticker"]), a)
    prior = read(SRC / "flow23/rank1_daily.csv").set_index("entry")
    prior_sell = prior.loc[a.t, "early"].to_numpy(dtype=bool)
    base = prior.loc[a.e, "model"].to_numpy()
    actual = pd.read_csv(D / "entries.csv", dtype={"clock": str})
    raw = pd.concat([quotes(), quotes(D / "neighbors.csv", NEAR)]).sort_index()
    out, summary = [], []
    for clock, later in (("0405", "0406"), ("0500", "0501"), ("0830", "0831")):
        x, y = [aligned(raw.xs(c, level="clock"), a) for c in (clock, later)]
        ready = []
        for e, t, ts in zip(a.e, a.t, locks.locked):
            stamp = kst(e, clock)
            ready.append(
                stamp >= pd.Timestamp(ts)
                if pd.notna(ts)
                else stamp > pd.Timestamp(t + " 20:16", tz="America/New_York")
            )
            assert (kst(e, later) - stamp).total_seconds() == 60
        assert all(ready) and x.feed.eq("sip").all() and y.feed.eq("sip").all()
        if clock == "0405":
            output(partial(a, locks, x, y), "partial")
        attempt = prior_sell & ready & x.gap2.le(0.01).to_numpy()
        old = actual[actual.clock.eq(clock) & actual.e.ge("2026-11")]
        np.testing.assert_array_equal(attempt, old.state.eq("advanced").to_numpy())
        repeat = attempt & y.gap2.le(0.01).to_numpy()
        checked = repeat & (y.ask2 <= x.ask2).to_numpy()
        book = pd.DataFrame(
            dict(
                e=a.e,
                ticker=a.ticker,
                clock=clock,
                next_clock=later,
                cash=prior_sell,
                timestamp=x.time2,
                ask=x.ask2,
                spread=x.gap2,
                age_s=x.age2,
                available=attempt,
                later_timestamp=y.time2,
                later_ask=y.ask2,
                later_spread=y.gap2,
                later_available=repeat,
                within_limit=checked,
                open=a.open,
                reference=base,
                exit=(1 + base) * a.open,
            )
        )
        for policy, valid, px in (
            ("now", attempt, x.ask2),
            ("fresh10", attempt & x.age2.le(10).to_numpy(), x.ask2),
            ("fresh5", attempt & x.age2.le(5).to_numpy(), x.ask2),
            ("repeat", repeat, y.ask2),
            ("limit", checked, y.ask2),
            ("no_cap", prior_sell & x.gap2.notna().to_numpy(), x.mid2),
        ):
            # A snapshot is a price proxy, not a record of fills during the intervening minute.
            gain = (1 + base) * a.open.to_numpy() / np.where(valid, px, a.open) - 1
            if policy == "now":
                np.testing.assert_allclose(gain, old.ask_ret, atol=2e-10, rtol=0)
            book[policy] = gain
            for w, mask in periods(a.e).items():
                if w not in ("Nov+", "Nov", "Dec", "last5"):
                    continue
                ret, ref = total(gain[mask]), total(base[mask])
                summary.append(
                    dict(
                        clock=clock,
                        policy=policy,
                        window=w,
                        attempts=int(attempt[mask].sum()) if policy != "no_cap" else int(valid[mask].sum()),
                        buys=int(valid[mask].sum()),
                        ret=ret,
                        mdd=dd(gain[mask]),
                        benchmark=ref,
                        diff_pp=100 * (ret - ref),
                        better=int((gain[mask] > base[mask] + 1e-10).sum()),
                        worse=int((gain[mask] < base[mask] - 1e-10).sum()),
                    )
                )
        out.append(book)
    output(pd.concat(out, ignore_index=True), "check_again")
    results = pd.DataFrame(summary)
    output(results, "latency")
    print(results[results.window.eq("Nov+")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
