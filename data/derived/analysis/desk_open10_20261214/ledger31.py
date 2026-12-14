"""Replay the desk's existing target weights, splitting only incremental purchases."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np

from signals31 import s, read, BASIS, LAGS, MANUAL, NS, END
from exits import rebalance
from engine import PathResult

SHARES = (25, 50, 75, 100)
TESTS = {key + "_" + str(n): (key, n) for key in BASIS for n in SHARES}
CONTROLS = {key + "_" + str(n): (key, n) for key in ("cash", "time") for n in SHARES}
NOW = "now"
GRID = {NOW: (NOW, 0)} | TESTS | CONTROLS
PRIMARY = ["Op100_" + str(n) for n in SHARES]
assert len(GRID) == 153


@dataclass(frozen=True)
class Purchase:
    i: int
    j: int
    rule: str
    lag: int
    planned: float
    reserved: float
    filled: float
    px: float
    limit: float
    seconds: float
    old: float
    mark: float


class Tape:
    def __init__(self, env):
        self.env = env
        p = self.p = env.p
        self.coverage = {(r.i, r.j): r for r in read("coverage").itertuples(index=False)}
        self.books = {}
        self.hits = {}
        self.quotes = {lag: defaultdict(dict) for lag in MANUAL}
        for r in read("books").itertuples(index=False):
            c = self.coverage[r.i, r.j]
            scale = p.scale[r.i, r.j]
            assert abs(c.scale - scale) < 1e-10 and c.ticker == p.tickers[r.j]
            assert c.day == p.days[r.i] and p.off[r.i] and 0 < r.bid <= r.ask
            if r.lag in MANUAL:
                self.quotes[r.lag][r.i][r.j] = (r.bid * scale, r.ask * scale)
            else:
                assert abs(r.ask * scale - p.op[r.i, r.j]) < 1e-7
            if c.buy:
                assert abs(c.prior * scale - p.cl[r.i - 1, r.j]) < 1e-7
                assert abs(c.risk - env.select.x.risk[r.i - 1, r.j]) < 1e-10
                assert c.printed < r.start < END <= r.ten and r.ten_ask > 0
                self.books[r.lag, r.i, r.j] = r
        for r in read("hits").itertuples(index=False):
            assert self.books[r.lag, r.i, r.j].start <= r.ns < END
            assert r.ask <= r.limit - 0.01 + 1e-10
            k = r.lag, r.i, r.j, r.key
            assert k not in self.hits
            self.hits[k] = r

    def price(self, lag, i, j, key, slow):
        snap = self.books[lag, i, j]
        if key == "time":
            return snap.ten_ask, snap.ten / NS
        hit = self.hits.get((lag, i, j, key))
        if hit is None or (slow and not getattr(hit, "slow" + str(slow))):
            return 0.0, -1.0
        return hit.limit, hit.ns / NS + slow


def replacement(old, basis, budget, px, fraction, strike):
    """Spend the waiting portion once at the limit, or retain it as cash."""
    wait = budget * fraction
    used = wait if strike else 0.0
    shares = old + (budget - wait) / px + (used / strike if strike else 0.0)
    cost = old * basis + (budget - wait) + used
    return shares, cost / shares if shares else 0.0, wait - used


def play(
    tape,
    name=NOW,
    lag=15,
    *,
    scenario="defense",
    schedule=None,
    strict=False,
    slow=0,
    audit=False,
    bypass=None,
    stop=None,
    minute_bar=False,
):
    e, p = tape.env, tape.p
    assert name in GRID and lag in LAGS + MANUAL and slow in (0, 5, 15)
    if minute_bar:
        assert GRID[name][0] == "Op100" and lag in MANUAL and not schedule
    plan = e.plan("pair5", scenario)
    rule = s.RULES["V1"]
    cash = prev = 1.0
    wallet = {}
    usd, turn, count, exposure, budgets, reserved, deployed = np.zeros((7, p.t))
    trades, exits, eligible, waits, bought = np.zeros((5, p.t), dtype=int)
    history, events, profits = {}, [], {}
    for i in range(min(plan), stop or p.t):
        if schedule and i in schedule:
            name = schedule[i]
        active = i >= p.july and bool(p.off[i])
        key, percent = GRID[name] if active else (NOW, 0)
        order = plan.get(i)
        settled = p.terminal.get(i, {})
        cl = p.cl[i]
        if audit:
            parts = {j: -b.qty * p.cl[i - 1, j] for j, b in wallet.items()}
        for j, px in settled.items():
            if j in wallet:
                paid = wallet.pop(j).qty * px
                cash += paid
                if audit:
                    parts[j] += paid
        if order is not None:
            quotes = tape.quotes[lag] if active and lag in MANUAL else None
            before = {j: (lot.qty, lot.basis) for j, lot in wallet.items()}
            old_cash = cash
            if quotes is not None:
                assert (wallet.keys() | order.keys()) <= quotes[i].keys()
            cash, volume, skipped, _, total = rebalance(
                p, i, wallet, cash, order, {}, {}, settled, quotes=quotes
            )
            assert not skipped
            spent = 0.0
            for j in sorted(before.keys() | wallet.keys()):
                qty, basis = before.get(j, (0.0, 0.0))
                change = (wallet[j].qty if j in wallet else 0.0) - qty
                px = quotes[i][j][int(change > 0)] if quotes is not None else p.op[i, j]
                amount = change * px
                significant = abs(amount) / total > 1e-10
                trades[i] += int(significant)
                if active and amount > 0 and significant:
                    scale = p.scale[i, j]
                    eligible[i] += 1
                    budgets[i] += amount / total
                    portion = 0.0 if bypass is not None and bypass(i, j) else percent / 100
                    strike, seconds = 0.0, -1.0
                    held_back = amount * portion
                    if portion:
                        waits[i] += 1
                        strike, seconds = tape.price(lag, i, j, "Mp100" if minute_bar else key, slow)
                        reserved[i] += held_back / total
                        if strike:
                            deployed[i] += held_back / total
                            bought[i] += 1
                        size, avg, unfilled = replacement(qty, basis, amount, px, portion, strike * scale)
                        if size:
                            lot = wallet[j]
                            lot.qty, lot.basis, lot.peak = size, avg, avg
                        else:
                            del wallet[j]
                        cash += unfilled
                        volume -= unfilled / total
                        trades[i] += int(bool(strike)) - int(portion == 1)
                    if audit:
                        events.append(
                            Purchase(
                                i,
                                j,
                                name,
                                lag,
                                amount / total,
                                held_back / total,
                                (held_back if strike else 0.0) / total,
                                px / scale,
                                strike,
                                seconds,
                                qty * px / total,
                                cl[j] / scale,
                            )
                        )
                    if not strike:
                        amount -= held_back
                if audit:
                    spent += amount
                    parts[j] = parts.get(j, 0.0) - amount
            if audit:
                assert abs(old_cash - spent - cash) < 2e-9 * prev
            assert cash >= -2e-9 * total and volume >= -1e-10
            turn[i] = max(0.0, volume)
        if active:
            for j, lot in list(wallet.items()):
                w = e.tape[i, j, 15]
                scale = p.scale[i, j]
                limit, frac = rule.terms(
                    lot.basis, scale, p.cl[i - 1, j], e.select.x.risk[i - 1, j], i - lot.first, 0
                )
                assert frac == 1 and limit > 0 and lot.qty > 0
                high = w.confirmed if strict else w.high
                if high >= limit + 0.01 - 1e-9:
                    proceeds = lot.qty * (limit * scale)
                    if audit:
                        parts[j] = parts.get(j, 0.0) + proceeds
                        profits[i, j] = limit
                    cash += proceeds
                    turn[i] += proceeds / prev
                    trades[i] += 1
                    exits[i] += 1
                    del wallet[j]
        cur = cash + sum(lot.qty * cl[j] for j, lot in wallet.items())
        assert isfinite(cur) and cur > 0 and -1e-8 <= cash / cur <= 1 + 1e-8
        if audit:
            for j, lot in wallet.items():
                parts[j] = parts.get(j, 0.0) + lot.qty * cl[j]
            assert abs(sum(parts.values()) - cur + prev) < 2e-9 * prev
            history[i] = {j: part / prev for j, part in parts.items()}
        usd[i] = cur / prev - 1.0
        count[i] = len(wallet)
        exposure[i] = 1 - cash / cur
        prev = cur
    path = PathResult(usd, (1 + usd) * (1 + p.fx_ret) - 1, turn, count, exposure, [], history, {})
    path.trades, path.exits = trades, exits
    path.budgets, path.reserved, path.deployed = budgets, reserved, deployed
    path.eligible, path.waits, path.bought = eligible, waits, bought
    path.orders, path.profits = events, profits
    return path


def group(tape, name=NOW, manual=False, **kw):
    return [play(tape, name, lag, **kw) for lag in (MANUAL if manual else LAGS)]


def validate(tape):
    """Daily returns, turnover, exposure and fills must match the unchanged desk."""
    p = tape.p
    for start in ("defense", p.nov, p.dec):
        ref = s.paths(tape.env, "pair5", start, "V1", "open")[1]
        out = play(tape, scenario=start, audit=True)
        for attr in ("usd", "krw", "exposure", "turn", "count", "exits", "trades"):
            np.testing.assert_allclose(getattr(ref, attr), getattr(out, attr), atol=1e-11, rtol=0)
        assert not ref.events
        if start == "defense":
            old = s.read("daily_open").set_index("day")
            np.testing.assert_allclose(old["pair5__V1_15"], out.krw[p.july :], atol=1e-11, rtol=0)
        else:
            assert p.off[start:].all()
        print("Parity", start, len(out.orders), sum(out.exits), flush=True)
