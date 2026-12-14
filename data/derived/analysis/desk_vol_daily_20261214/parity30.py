"""Compare the actual desk functions to the frozen research model without any writes to the desk."""

from __future__ import annotations
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd

import study30 as s
from desk import daily_defense as d, daily_settlement, sim_account


def history(p, i):
    roster = d.members(p.days[i - 1])
    data = {}
    for key in roster:
        j = p.id[key]
        at = slice(i - 64, i)
        c = p.cl[at, j]
        v = p.vol[at, j]
        if np.isfinite(c).all() and np.isfinite(v).all():
            data[key] = list(zip(c, v, p.dollars[at, j], p.raw[at, j], strict=True))
    return roster, data


def signals(e):
    p = e.p
    plan = e.plan("pair5", "defense")
    previous = None
    changes, checks, names = [], 0, 0
    raw = {}
    for i in range(p.july, p.t):
        if not p.off[i]:
            previous = None
            continue
        raw[i] = u, h = history(p, i)
        got = d.propose(u, h, previous)
        expected = [p.tickers[j] for j in e.select.orders["pair"][i - 1]]
        assert expected == list(d.rank_panel(u, h))
        names += len(expected)
        assert got["changed"] == (i in plan)
        if got["changed"]:
            changes.append(i)
            assert {p.tickers[j] for j in plan[i]} == {r["ticker"] for r in got["names"]}
        for r in got["names"]:
            j = p.id[r["ticker"]]
            np.testing.assert_allclose(r["weight"], plan[changes[-1]][j], rtol=0, atol=1e-11)
            np.testing.assert_allclose(r["volatility"], e.select.x.risk[i - 1, j], rtol=0, atol=1e-11)
        previous = got
        checks += 1
    assert checks == 62 and len(changes) == 56
    return raw, dict(days=checks, all_ranks=names, targets=checks * 5, rotations=len(changes),
                     nov=sum(bool(i >= p.nov) for i in changes))


def prices(e):
    p = e.p
    out = {}
    for mode in ("open", "quote"):
        n = 0
        for book in s.paths(e, "pair5", "defense", "V1", mode, audit=True):
            for f in book.fills:
                assert f.role == "limit"
                scale = p.scale[f.date, f.j]
                risk = e.select.x.risk[f.date - 1, f.j]
                limit = d.limit_price(f.basis / scale, risk)
                assert abs(f.target / scale - limit) < 1e-8
                assert abs(f.price / scale - limit) < 1e-8
                n += 1
        out[mode] = n
    return out


def account(e, data):
    # Test-only in-memory cutover. Never write retroactive journals or actual records.
    p = e.p
    signals, previous = {}, None
    for i in range(p.nov, p.t):
        row = d.propose(*data[i], previous)
        previous = row
        signals[p.days[i]] = dict(row, session=p.days[i], late=False, signal_date=p.days[i - 1])
    assert len(signals) == 29 and p.off[p.nov:].all()
    def bars(rec):
        i = p.days.get_loc(rec["session"])
        out = {}
        for r in rec["names"]:
            key = r["ticker"]
            j = p.id[key]
            assert abs(p.scale[i, j] - 1) < 1e-8, (rec["session"], key)
            high = e.tape[i, j, daily_settlement.START_MINUTES].high
            out[key] = dict(high=high, last=p.cl[i, j])
        return out
    ref = s.paths(e, "pair5", p.nov, "V1", "open", audit=True)[1]
    book = SimpleNamespace(days=p.days.tolist(), fx=p.fx, names={}, ticker={},
                           opn=pd.DataFrame(p.op, index=p.days, columns=p.tickers),
                           cls=pd.DataFrame(p.cl, index=p.days, columns=p.tickers))
    with patch.object(d, "RULE", replace(d.RULE, effective=p.days[p.nov])):
        z = sim_account.dashboard(book, SimpleNamespace(), names={}, seed_krw=7e7,
                                 start="2026-11-01", load_daily=signals.get, settle_daily=bars)
    assert z and not z["paused"]
    got = np.array(z["history"]["krw"]) / z["seed_krw"]
    want = np.r_[1, np.cumprod(1 + ref.krw[p.nov:])]
    np.testing.assert_allclose(got, want, atol=1e-10, rtol=0)
    actual = sorted((x["date"], x["ticker"], x["price"]) for x in z["events"] if x.get("kind") == "profit")
    expected = sorted((p.days[x.date], p.tickers[x.j], round(x.price, 2)) for x in ref.fills)
    assert actual == expected
    s.register()
    comp = z["exit_comparison"]
    assert comp["sessions"] == comp["defense"] == 29
    assert comp["skipped"] == 0 and comp["pending"] is None and len(comp["rows"]) == 4
    checked = {}
    for row in comp["rows"]:
        rule = "V" + format(row["multiple"], "g") if row["multiple"] else "hold"
        alt = s.paths(e, "pair5", p.nov, rule, "open", audit=True)[1]
        curve = np.r_[1, np.cumprod(1 + alt.krw[p.nov:])]
        dd = float((curve / np.maximum.accumulate(curve) - 1).min())
        np.testing.assert_allclose([row["gain"], row["drawdown"]], [curve[-1] - 1, dd],
                                   atol=1e-10, rtol=0)
        assert row["exits"] == len(alt.fills) and row["active"] == (rule == "V1")
        checked[rule] = row
    return dict(days=len(got) - 1, profit_fills=len(actual), peak_error=float(max(abs(got - want))),
                comparison=checked,
                krw=float(got[-1]-1), mode="open", minutes=daily_settlement.START_MINUTES)


def build(root):
    e = s.Environment()
    data, result = signals(e)
    result["fill_checks"] = prices(e)
    result["simulated_new_start"] = account(e, data)
    print(result)
    s.src.dump(root, "parity", result)


if __name__ == "__main__":
    s.run(build)
