"""Exit overlay on prescribed order dates. Use existing rebalance, cost and NAV conventions."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import json
import numpy as np
import source23 as src
from rules23 import LIMIT, RULES
from engine import PathResult
from exits import rebalance
from evaluate import executable


@dataclass(frozen=True)
class Window:
    when: int
    px: float
    high: float
    confirmed: float
    lows: tuple

    def stop(self, level):
        """Never execute at a future stop level or at the low which triggered it."""
        if self.px <= level:
            return self.px, self.when, "gap"
        for t, low, nxt, px in self.lows:
            if low <= level:
                return px, nxt, "next" if px is not None else "defer"
        return None, None, "none"


@dataclass(frozen=True)
class Fill:
    date: int
    j: int
    rule: str
    entered: int
    basis: float
    price: float
    size: float
    previous: float
    role: str
    minute: int
    target: float
    stage: int


class Environment:
    def __init__(self):
        self.digest = src.lock()
        assert self.digest == "7497e87e67a8"
        p = self.p = src.h.market()
        self.select = src.c.Research(p)
        self.specs = src.selectors()
        self.lookup = {}
        self.cache = {}
        self.tape = {}
        sessions = src.read("sessions")
        self.first = {
            (p.days.get_loc(r.day), p.id[r.symbol]): r.first for r in sessions.itertuples()
        }
        lows = {
            (p.days.get_loc(a.day), p.id[a.symbol], a.minute): tuple(json.loads(a.records))
            for m in ["open", "quote"]
            for a in src.read("lows_" + m).itertuples()
        }
        for r in src.read("windows").itertuples():
            k = p.days.get_loc(r.day), p.id[r.symbol], r.minute
            w = Window(r.at, r.px, r.high, r.settled, lows.pop(k))
            assert w.when >= r.minute and w.high >= max(w.px, w.confirmed) and w.lows
            self.tape[k] = w
        assert not lows and len(self.tape) == 6 * len(self.first)
        # Populate the legacy engine's cross-check arrays from the same observations.
        for (i, j, m), w in self.tape.items():
            p.first_trade[i, j] = self.first[i, j]
            p.intra[m]["high"][i, j] = w.high
            p.intra[m]["px"][i, j] = w.px

    def plan(self, model, scenario):
        label = model, scenario
        if label not in self.lookup:
            p = self.p
            a = self.specs[model]
            if scenario in ("defense", "enable"):
                plan = self.select.plan(a, switch=True)
            elif scenario == "always":
                plan = self.select.plan(a)
            else:
                start = p.days.get_loc(scenario) if isinstance(scenario, str) else int(scenario)
                plan = self.select.plan(a, start=start)
            self.lookup[label] = plan
        return self.lookup[label]

    def orders(self, model, scenario, q):
        label = model, scenario, q
        if label not in self.cache:
            plan = self.plan(model, scenario)
            self.cache[label] = executable(self.p, plan, q) if q else (plan, [])
        return self.cache[label]


def play(
    env,
    model,
    scenario,
    choice,
    clock,
    mode="open",
    *,
    schedule=None,
    audit=False,
    omit=None,
    stop=None,
    proof=None,
):
    """Charge a matched opening spread once. Liquidate intraday fills into USD."""
    p = env.p
    is_quote = mode in ("quote", "qstrict", "qbetter", "qproof")
    strict = mode in ("strict", "qstrict")
    better = mode in ("better", "qbetter")
    assert mode in {"open", "quote", "strict", "better", "qstrict", "qbetter", "proof", "qproof"}
    assert clock in src.CLOCKS
    q = clock if is_quote else None
    activation = clock + 4 if is_quote else clock
    plan, missed = env.orders(model, scenario, q)
    use_gate = scenario in ("defense", "enable")
    earliest = p.nov if scenario == "enable" else p.july
    quote = p.quotes[q] if is_quote else None
    usd, turn, counts, exposure = np.zeros((4, p.t))
    trades, exits, atloss, late = np.zeros((4, p.t), dtype=int)
    sold_usd, sold_cost = np.zeros((2, p.t))
    cash = prev = anchor = 1.0
    wallet, pending, locks, done = {}, {}, {}, {}
    attr, holds = {}, {}
    events = list(missed)
    fills = []
    cycle_taken = False
    rule = RULES[choice]
    last = stop or p.t
    for i in range(min(plan), last):
        if schedule and i in schedule and schedule[i] != rule.name:
            rule = RULES[schedule[i]]
            # Repricing never restores already sold shares. A prior close signal still executes.
            locks.clear()
            done.clear()
            for lot in wallet.values():
                lot.done = False
        order = plan.get(i)
        active = (i >= earliest) and (not use_gate or p.off[i])
        if not active:
            pending.clear()
            locks.clear()
            done.clear()
        cl = p.cl[i]
        settled = p.terminal.get(i, {})
        if audit:
            parts = {j: -b.qty * p.cl[i - 1, j] / prev for j, b in wallet.items()}
        for j, price in settled.items():
            pending.pop(j, None)
            if j in wallet:
                paid = wallet.pop(j).qty * price
                cash += paid
                if audit:
                    parts[j] += paid / prev
                events.append((i, j, "settled"))
        if order is not None:
            locks = {j: v for j, v in locks.items() if j in order}
            done = {j: 1 for j in locks}
            cycle_taken = False
            pending = {j: x for j, x in pending.items() if x[0].kind != "W"}
        if i == earliest:
            anchor = prev
        if order is not None or pending:
            if is_quote:
                absent = wallet.keys() - quote[i].keys()
                assert not absent, ("unavailable bid", i, q, absent)
            before = {j: lot.qty for j, lot in wallet.items()}
            old_cash = cash
            cash, volume, skipped, action, total = rebalance(
                p, i, wallet, cash, order, pending, locks, settled, quotes=quote
            )
            if order is not None:
                anchor = total
            turn[i] = volume
            events.extend((i, j, "unfilled") for j in skipped)
            spent = 0.0
            for j in sorted(before.keys() | wallet.keys()):
                delta = (wallet[j].qty if j in wallet else 0.0) - before.get(j, 0.0)
                if not delta:
                    continue
                px = quote[i][j][int(delta > 0)] if is_quote else p.op[i, j]
                if abs(delta * px / total) > 1e-10:
                    trades[i] += 1
                if audit:
                    spent += delta * px
                    parts[j] = parts.get(j, 0.0) - delta * px / prev
            if audit:
                assert abs(old_cash - spent - cash) < 2e-9 * prev
            for j, (cause, signal, size, px, lot) in action.items():
                if size * px / prev < 1e-12:
                    continue
                exits[i] += 1
                sold_usd[i] += size * px / prev
                sold_cost[i] += size * lot.basis / prev
                atloss[i] += int(px < lot.basis)
                if audit:
                    fills.append(
                        Fill(
                            i,
                            j,
                            cause.name,
                            lot.first,
                            lot.basis,
                            px,
                            size,
                            prev,
                            "next_open",
                            q or 0,
                            signal,
                            1,
                        )
                    )
        pending = {}
        for j in list(wallet):
            lot = wallet[j]
            k = rule.kind
            enabled = (
                active and k != "H" and (not omit or ((i, j) not in omit and (-1, j) not in omit))
            )
            need = enabled and (
                (k in LIMIT and done.get(j, 0) < rule.stages) or (k == "P" and lot.first < i)
            )
            if need:
                m = activation
                if not is_quote and order is not None and env.first[i, j] >= clock:
                    m = next(n for n in src.CLOCKS if n > env.first[i, j])
                w = env.tape[i, j, m]
                scale = p.scale[i, j]
                assert isfinite(scale) and scale > 0
                while done.get(j, 0) < rule.stages:
                    step = done.get(j, 0)
                    if k == "P":
                        raw = rule.protection(lot, scale)
                        if raw <= 0:
                            break
                        price, t, side = w.stop(raw)
                        if side == "defer":
                            pending[j] = (rule, raw * scale)
                            late[i] += 1
                        if price is None:
                            break
                        fraction = 1.0
                    else:
                        raw, fraction = rule.terms(
                            lot.basis,
                            scale,
                            p.cl[i - 1, j],
                            env.select.x.risk[i - 1, j],
                            i - lot.first,
                            step,
                        )
                        high = w.confirmed if strict else w.high
                        if high < raw + 0.01 - 1e-9:
                            break
                        if proof is not None and not proof(i, j, m, raw):
                            break
                        price = max(raw, w.px) if better else raw
                        side, t = "limit", m
                    px = price * scale
                    quantity = lot.qty * fraction
                    proceeds = px * quantity
                    if audit:
                        fills.append(
                            Fill(
                                i,
                                j,
                                rule.name,
                                lot.first,
                                lot.basis,
                                px,
                                quantity,
                                prev,
                                side,
                                t,
                                raw * scale,
                                step + 1,
                            )
                        )
                        parts[j] = parts.get(j, 0.0) + proceeds / prev
                    cash += proceeds
                    turn[i] += proceeds / prev
                    trades[i] += 1
                    exits[i] += 1
                    sold_usd[i] += proceeds / prev
                    sold_cost[i] += lot.basis * quantity / prev
                    atloss[i] += int(px < lot.basis)
                    lot.qty -= quantity
                    lot.done = True
                    done[j] = step + 1
                    if k == "K":
                        locks[j] = lot.qty
                    if lot.qty <= 0:
                        del wallet[j]
                        break
                if j not in wallet:
                    continue
            lot.peak = max(lot.peak, cl[j])
            if enabled and rule.close_signal(lot, cl[j], i):
                pending[j] = (rule, cl[j])
        cur = cash + sum(lot.qty * cl[j] for j, lot in wallet.items())
        assert isfinite(cur) and cur > 0 and cash >= -1e-8 * cur
        if (
            active
            and rule.kind == "W"
            and not cycle_taken
            and cur >= anchor * (1 + rule.level / 100)
        ):
            pending = {j: (rule, cl[j]) for j in wallet}
            cycle_taken = True
        if audit:
            for j, lot in wallet.items():
                parts[j] = parts.get(j, 0.0) + lot.qty * cl[j] / prev
            assert abs(sum(parts.values()) - (cur / prev - 1)) < 2e-9
            attr[i] = parts
            holds[i] = {j: lot.qty * cl[j] / cur for j, lot in wallet.items()}
        usd[i] = cur / prev - 1
        counts[i] = len(wallet)
        exposure[i] = 1 - cash / cur
        prev = cur
    path = PathResult(
        usd, (1 + usd) * (1 + p.fx_ret) - 1, turn, counts, exposure, events, attr, holds
    )
    path.fills = fills
    path.exits = exits
    path.sold = sold_usd
    path.pnl = sold_usd - sold_cost
    path.atloss = atloss
    path.deferred = late
    path.trades = trades
    return path


def paths(env, model, scenario, choice, mode="open", **kw):
    if not kw.get("schedule") and mode == "open" and RULES[choice].kind not in LIMIT | {"P"}:
        return [play(env, model, scenario, choice, 15, mode, **kw)] * 3
    return [play(env, model, scenario, choice, m, mode, **kw) for m in src.CLOCKS]
