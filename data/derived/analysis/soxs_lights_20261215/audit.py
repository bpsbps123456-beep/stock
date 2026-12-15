"""Verify closed bars, decisions, position accounting and output files independently."""

from math import isclose
import numpy as np
import pandas as pd
from base import HERE, CACHE, ET, MIN, read, tapes, verify


def check(a, b):
    assert isclose(a, b, rel_tol=1e-9, abs_tol=1e-9), (a, b)


def t(s):
    return pd.Timestamp(s, tz="Asia/Seoul").value


def flags():
    lights = read(HERE / "lights.csv")
    px = read(CACHE / "entry_soxl.csv").set_index("t")
    assert px.index.is_unique
    for r in lights.itertuples():
        dt = pd.Timestamp(r.date, tz=ET)
        yesterday = (dt - pd.DateOffset(days=1)).strftime("%Y-%m-%d")
        h = "21:00" if r.date >= "2026-12-07" else "20:00"
        start = pd.Timestamp(yesterday + " " + h, tz=ET).value
        assert t(r.check_kst) == r.check == dt.value + 565 * MIN == r.opening - 5 * MIN

        def quote(clock):
            at = dt.value + clock * MIN
            assert at + 5 * MIN <= r.check
            return px.at[at, "c"]

        check(quote(560) / quote(240) - 1, r.pre)
        if start in px.index and dt.value + 235 * MIN in px.index:
            check(quote(235) / px.at[start, "c"] - 1, r.day)
        else:
            assert np.isnan(r.day)
        expected = (
            "green" if r.pre < 0 else "red" if r.day < 0 else "yellow" if r.day >= 0 else "gray"
        )
        assert r.color == expected
    return lights


def audit():
    verify()
    flag = flags()
    m, _, _ = tapes()
    trades, changes, nav, results, choose = [
        read(HERE / (x + ".csv")) for x in ("ledger", "changes", "daily", "results", "training")
    ]
    summaries = results.set_index(["rule", "window", "test", "policy"])
    paths = nav.groupby(["rule", "window", "test", "policy"]).ret.agg(lambda a: (1 + a).prod() - 1)
    assert len(paths) == len(results[results.window != "Dec"]) == 130
    np.testing.assert_allclose(paths, summaries.loc[paths.index, "cum"], rtol=0, atol=1e-9)
    best = {}
    for (rule, method, cut), d in choose.groupby(["rule", "method", "cut"]):
        ref = d[d.policy == "base"].iloc[0]
        ok = d[(d.policy == "base") | ((d.changed >= 5) & (d.mdd >= ref.mdd - 1e-10))]
        winner = ok.loc[ok["cum"].round(10).idxmax(), "policy"]
        assert list(d[d.chosen].policy) == [winner]
        best[(rule, method, cut[:7])] = winner
    assert len(best) == 20
    groups = {
        k: list(d.itertuples())
        for k, d in changes.groupby(["rule", "window", "policy", "plan_kst"])
    }
    count = 0
    for (rule, win, policy), d in trades.groupby(["rule", "window", "policy"]):
        summary = summaries.loc[(rule, win, "main", policy)]
        path = [1.0]
        adjusted = 0
        for r in d.itertuples():
            a, b = t(r.entry_kst), t(r.original_end_kst)
            sale = r.paid * (1 + r.raw_ret)
            assert t(r.plan_kst) <= a < b and 8 <= int(r.entry_kst[11:13]) < 24
            changes_in = groups.get((rule, win, policy, r.plan_kst), [])
            count += len(changes_in)
            adjusted += bool(changes_in)
            proceeds = 0
            multiplier = 1
            start = path[-1]
            left = a
            for c in changes_in:
                stamp = t(c.time_kst)
                f = flag.loc[flag.date == c.date].iloc[0]
                assert c.color == f.color and c.check_kst == f.check_kst
                spec = policy
                if policy == "fixed":
                    spec = best[rule, "fixed", "2026-10"]
                elif policy == "moving":
                    spec = best[rule, "rolling", c.date[:7]]
                assert spec == c.choice
                if c.color == "red" or (spec == "pre" and f.pre >= 0):
                    cap = 0
                else:
                    assert spec == "grade" and c.color == "yellow"
                    cap = 0.5
                check(c.units, multiplier - cap)
                assert a <= stamp < b
                if c.kind == "held":
                    assert a <= f.check and stamp == f.check + MIN
                    check(c.at_px, m.o[m.t.searchsorted(stamp)])
                else:
                    assert stamp == a and f.check <= a and t(r.plan_kst) < f.close
                    check(c.at_px, r.paid)
                marks = m.c[m.ends.searchsorted(left, "right") : m.ends.searchsorted(stamp)]
                path.extend(start * (proceeds + multiplier * marks / r.paid))
                proceeds += c.units * c.at_px / r.paid
                multiplier = cap
                path.append(start * (proceeds + multiplier * c.at_px / r.paid))
                left = stamp
                check(c.original_exit, sale)
                check(c.remaining, sale / c.at_px - 1)
            marks = m.c[m.ends.searchsorted(left, "right") : m.ends.searchsorted(b)]
            path.extend(start * (proceeds + multiplier * marks / r.paid))
            path.append(start * (proceeds + multiplier * sale / r.paid))
            check(multiplier, r.final)
            check(r.equity, path[-1])
            check(r.ret, r.raw_ret + sum(c.avoided for c in changes_in))
        check(summary.cum, path[-1] - 1)
        check(summary.mdd, min(path / np.maximum.accumulate(path)) - 1)
        check(summary.changed, adjusted)
    assert count == len(changes)
    print(
        len(flag),
        "dates,",
        len(best),
        "choices,",
        len(paths),
        "return paths,",
        len(trades),
        "ledger rows,",
        count,
        "actions. All checks passed.",
    )


if __name__ == "__main__":
    audit()
