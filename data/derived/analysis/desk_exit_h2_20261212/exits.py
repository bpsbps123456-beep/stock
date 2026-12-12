"""Share/cash ledger for pre-staged take profits and next-open exits. No live orders."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, ceil, floor
from itertools import product
import numpy as np

from market import MINUTES
from engine import PathResult, run, stats


@dataclass(frozen=True)
class Rule:
    kind: str = "hold"
    level: int = 0
    fraction: float = 1.0
    giveback: int = 0
    block: bool = False
    scope: str = "both"
    tail: str = ""

    @property
    def label(self):
        if self.kind == "hold":
            return "hold"
        return (
            self.kind
            + str(self.level)
            + (f"x{self.giveback}" if self.giveback else "")
            + ("h" if self.fraction == 0.5 else "")
            + ("b" if self.block else "")
            + {"both": "", "defense": ".D", "attack": ".A"}[self.scope]
            + self.tail
        )

    def allowed(self, risk_off):
        return self.scope == "both" or ((self.scope == "defense") == risk_off)


HOLD = Rule()
LEVELS = (1, 2, 3, 4, 5, 6, 8, 10)
ATTACK_RULES = (HOLD, Rule("L", 3, 0.5), Rule("L", 3), Rule("L", 5))


def grid():
    rules = [HOLD]
    rules += [Rule(k, x, f) for k, x, f in product(("L", "C"), LEVELS, (0.5, 1.0))]
    rules += [Rule("T", x, giveback=y) for x, y in product((2, 3, 5, 8), (1, 2, 3))]
    rules += [Rule("S", x) for x in (2, 3, 5, 8, 10)]
    rules += [Rule("N", x) for x in (1, 2, 3, 5, 10)]
    rules += [Rule("L", x, f, block=True) for x, f in product((2, 3, 5), (0.5, 1.0))]
    rules += [
        Rule("L", x, f, scope=s) for s, x, f in product(("defense", "attack"), (2, 3, 5), (0.5, 1.0))
    ]
    table = {r.label: r for r in rules}
    assert len(table) == len(rules)
    return table


def limit_price(avg, percent, scale):
    # Prices are adjusted only inside the book. Place orders in unadjusted cents.
    return ceil(avg * (100 + percent) / scale - 1e-8) * 0.01


@dataclass
class Lot:
    qty: float
    basis: float
    first: int
    peak: float
    done: bool = False


@dataclass
class Event:
    date: int
    j: int
    cause: str
    first: int
    qty: float
    basis: float
    price: float
    prev: float
    seen: float
    raw_target: float = np.nan
    open_price: float = np.nan


def next_close_action(rule, lot, cl, i):
    if lot.done:
        return False
    x = rule.level
    if rule.kind == "C":
        return cl >= lot.basis * (1 + x / 100)
    if rule.kind == "S":
        return cl <= lot.basis * (1 - x / 100)
    if rule.kind == "N":
        return i - lot.first + 1 >= x
    if rule.kind == "B" and cl <= lot.basis * 0.97:
        return True
    if rule.kind in ("T", "B"):
        return lot.peak >= lot.basis * (1 + x / 100) and cl <= lot.peak * (1 - rule.giveback / 100)
    return False


def protection(rule, lot, scale):
    # Peak is carried from completed closes, diluted only on a same-open addition.
    bound = lot.basis * 0.97 if rule.kind in ("F", "R") else 0.0
    if rule.kind in ("F", "P") and lot.peak >= lot.basis * (1 + rule.level / 100):
        bound = max(bound, lot.peak * 0.99)
    return floor(bound * 100 / scale + 1e-8) / 100


def stop_quote(p, i, j, minute, bound):
    # Never infer a fill at the trigger. A final-minute breach is marked pending.
    info = p.records.get((i, j, minute))
    if info is None:
        return "missing", None
    first = p.intra[minute]["px"][i, j]
    if first <= bound:
        return "active", first
    for when, low, op in info:
        if low <= bound:
            return ("next", op) if op is not None else ("carry", None)
    return "none", None


def rebalance(p, i, book, cash, weights, pend, locked, settle, *, quotes=None):
    """Sell and buy once per name. For quote stress, balance the signed trade exactly."""
    op = p.op[i]
    weights = dict(weights) if weights is not None else None
    skipped = []
    qr = quotes[i] if quotes is not None else None

    def mark(j):
        if qr is None:
            return op[j]
        return (qr[j][0] + qr[j][1]) / 2

    total = cash + sum(pos.qty * mark(j) for j, pos in book.items())
    assert total > 0 and isfinite(total)
    if weights is not None:
        for j in list(weights):
            if j in settle or not isfinite(op[j]) or (qr is not None and j not in qr):
                skipped.append(j)
                del weights[j]
        assert sum(weights.values()) <= 1 + 1e-10
    pre = {j: lot.qty for j, lot in book.items()}
    docs = {}

    def amounts(nav):
        if weights is None:
            sizes = pre.copy()
        else:
            sizes = {j: w * nav / mark(j) for j, w in weights.items() if w > 0}
        for j, cap in locked.items():
            if j in sizes:
                sizes[j] = min(sizes[j], cap)
        for j, (rule, _) in pend.items():
            if j in sizes:
                sizes[j] = min(sizes[j], pre[j] * (1 - rule.fraction))
        return {j: q for j, q in sizes.items() if q > 0}

    nav = total
    if qr is not None:
        for _ in range(24):
            q = amounts(nav)
            fee = sum(
                abs(q.get(j, 0) - pre.get(j, 0)) * (qr[j][1] - qr[j][0]) / 2 for j in q.keys() | pre.keys()
            )
            if abs(nav - (total - fee)) < 1e-13 * total:
                break
            nav = total - fee
        else:
            raise ValueError("Quote accounting did not converge")
    q = amounts(nav)
    traded = 0.0
    for j in sorted(q.keys() | pre.keys()):
        old = pre.get(j, 0.0)
        size = q.get(j, 0.0)
        change = size - old
        px = mark(j) if qr is None else qr[j][int(change > 0)]
        cash -= change * px
        traded += abs(change) * px
        if j in pend and old > size and (weights is None or weights.get(j, 0) > 0):
            r, signal = pend[j]
            natural = old if weights is None else min(old, weights[j] * nav / mark(j))
            marginal = natural - size
            if marginal > 0:
                docs[j] = (r, signal, marginal, px, book[j])
        if size == 0.0:
            del book[j]
        elif old == 0.0:
            book[j] = Lot(size, px, i, px)
        else:
            lot = book[j]
            if change > 0:
                lot.basis = (old * lot.basis + change * px) / size
                # Do not attribute gains on existing shares to newly purchased ones.
                lot.peak = (old * lot.peak + change * px) / size
            lot.qty = size
            if weights is not None:
                lot.done = j in locked
            if j in pend:
                lot.done = True
    assert cash >= -2e-10 * total and abs(nav - cash - sum(q[j] * mark(j) for j in q)) < 2e-10 * total
    return cash, traded / total, skipped, docs, total


def simulate(
    p,
    plan,
    rule=HOLD,
    minute=15,
    *,
    start_exit=None,
    detail=False,
    qualify="high",
    barrier=0.01,
    improve=False,
    lag=0,
    quotes=None,
    schedule=None,
    ignore=(),
):
    """Limit fills capped at the stated price. Closing signals take effect next session.

    `schedule` maps session to a replacement Rule, applied before that open. Pending
    instructions from a completed close keep priority unless their regime has ended.
    """
    assert not (quotes is not None and lag)
    assert barrier > 0 and minute in p.intra
    start_exit = p.july if start_exit is None else start_exit
    usd, turn, count, exposure, opening, missing = np.zeros((6, p.t))
    fills, events, attrib, holdings = [], [], {}, {}
    cash = prev = 1.0
    book, pend, locked = {}, {}, {}
    anchor, cycle, sold_count = 1.0, 0, 0
    observed = p.intra[minute][qualify]
    begin = min(plan, default=p.july) + lag
    for i in range(begin, p.t):
        if schedule is not None and i in schedule:
            rule = schedule[i]
            locked.clear()
        orders = plan.get(i - lag)
        if orders is not None or i == start_exit:
            cycle, sold_count, anchor = i, 0, prev
        if orders is not None:
            pend = {j: a for j, a in pend.items() if not a[0].tail and a[0].kind != "W"}
        op, cl, settle = p.op[i], p.cl[i], p.terminal.get(i, {})
        if detail:
            attribution = {j: -lot.qty * p.cl[i - 1, j] / prev for j, lot in book.items()}
        for j, price in settle.items():
            pend.pop(j, None)
            if j in book:
                raised = book.pop(j).qty * price
                if detail:
                    attribution[j] += raised / prev
                cash += raised
                events.append((i, j, "settled"))
        if orders is not None:
            locked = {j: v for j, v in locked.items() if j in orders}
        pend = {j: a for j, a in pend.items() if a[0].allowed(p.off[i])}
        if orders is not None or pend:
            oldcash = cash
            if detail:
                before = {j: lot.qty for j, lot in book.items()}
            cash, t, skipped, action, gross = rebalance(
                p, i, book, cash, orders, pend, locked, settle, quotes=quotes
            )
            if orders is not None:
                anchor = gross
            turn[i] = t
            events.extend((i, j, "unfilled") for j in skipped)
            for j, (why, signal, sold, px, lot) in action.items():
                if why.block:
                    locked[j] = book[j].qty if j in book else 0.0
                if detail:
                    fills.append(Event(i, j, why.label, lot.first, sold, lot.basis, px, prev, signal))
            if detail:
                delta = 0.0
                for j in book.keys() | before.keys():
                    change = (book[j].qty if j in book else 0.0) - before.get(j, 0.0)
                    if change == 0:
                        continue
                    price = op[j] if quotes is None else quotes[i][j][int(change > 0)]
                    attribution[j] = attribution.get(j, 0.0) - change * price / prev
                    delta += change * price
                assert abs(oldcash - cash - delta) < 1e-9 * prev
        pend = {}
        opening[i] = 1 - cash / (cash + sum(x.qty * op[j] for j, x in book.items()))
        allow = i >= start_exit and rule.allowed(p.off[i])
        for j in list(book):
            lot = book[j]
            # One thinly traded retained slot had its opening print in minute 5.
            # Delay that day's protection until the next measured window.
            activation = minute
            if orders is not None and quotes is None and p.first_trade[i, j] >= minute:
                later = [k for k in MINUTES if k > p.first_trade[i, j]]
                activation = min(later) if later else None
            if allow and rule.kind in ("P", "F", "R") and (i, j) not in ignore:
                scale = p.scale[i, j]
                bound = protection(rule, lot, scale)
                if bound > 0:
                    status, fill = stop_quote(p, i, j, activation, bound)
                    if status == "missing":
                        missing[i] += 1
                    elif status == "carry":
                        pend[j] = (rule, bound * scale)
                        events.append((i, j, "carry"))
                    elif fill is not None:
                        price = fill * scale
                        turn[i] += lot.qty * price / prev
                        cash += lot.qty * price
                        if detail:
                            fills.append(
                                Event(
                                    i,
                                    j,
                                    rule.label,
                                    lot.first,
                                    lot.qty,
                                    lot.basis,
                                    price,
                                    prev,
                                    bound * scale,
                                    bound,
                                    p.intra[activation]["px"][i, j],
                                )
                            )
                            attribution[j] = attribution.get(j, 0.0) + lot.qty * price / prev
                        del book[j]
                        continue
            if allow and rule.kind == "L" and not lot.done and (i, j) not in ignore:
                scale = p.scale[i, j]
                px = limit_price(lot.basis, rule.level, scale)
                high = observed[i, j]
                if activation != minute:
                    high = p.intra[activation][qualify][i, j] if activation else np.nan
                if not isfinite(high):
                    missing[i] += 1
                if high >= px + barrier - 1e-9:
                    px0 = p.intra[activation]["px"][i, j]
                    fill = max(px, px0) if improve else px
                    qty = lot.qty * rule.fraction
                    price = fill * scale
                    turn[i] += price * qty / prev
                    cash += price * qty
                    if detail:
                        fills.append(
                            Event(i, j, rule.label, lot.first, qty, lot.basis, price, prev, high, px, px0)
                        )
                        attribution[j] = attribution.get(j, 0.0) + qty * price / prev
                    lot.qty -= qty
                    lot.done = True
                    if rule.block:
                        locked[j] = lot.qty
                    if lot.qty <= 0:
                        del book[j]
                        sold_count += 1
                        continue
            lot.peak = max(lot.peak, cl[j])
            if allow and next_close_action(rule, lot, cl[j], i) and (i + 1, j) not in ignore:
                pend[j] = (rule, cl[j])
        cur = cash + sum(x.qty * cl[j] for j, x in book.items())
        assert isfinite(cur) and cur > 0, (p.days[i], book.keys())
        if allow and (rule.tail or rule.kind == "W"):
            whole = (
                (rule.kind == "W" and cur >= anchor * (1 + rule.level / 100))
                or (rule.tail in ("m", "a") and sold_count >= 4)
                or (rule.tail == "d" and i - cycle >= 2)
            )
            for j, lot in book.items():
                if whole or (rule.tail in ("s", "a") and cl[j] <= lot.basis * 0.97):
                    pend[j] = (rule, cl[j])
        if detail:
            for j, lot in book.items():
                attribution[j] = attribution.get(j, 0.0) + lot.qty * cl[j] / prev
            assert abs(sum(attribution.values()) - (cur / prev - 1)) < 1e-9
            attrib[i] = attribution
            holdings[i] = {j: lot.qty * cl[j] / cur for j, lot in book.items()}
        exposure[i] = 1 - cash / cur
        count[i] = len(book)
        usd[i] = cur / prev - 1
        prev = cur
    krw = (1 + usd) * (1 + p.fx_ret) - 1
    out = PathResult(usd, krw, turn, count, exposure, events, attrib, holdings)
    out.fills, out.missing, out.opening = fills, missing, opening
    return out


def paths(p, plan, rule, **kw):
    if rule.kind in ("L", "P", "F", "R") or kw.get("schedule"):
        return [simulate(p, plan, rule, m, **kw) for m in MINUTES]
    return [simulate(p, plan, rule, **kw)] * len(MINUTES)


def check(p):
    for plan in (p.old, p.volplan, p.fresh("old", p.nov), p.fresh("volume", p.nov)):
        for lag in (0, 1):
            verify = run(p, plan, lag=lag, detail=True)
            test = simulate(p, plan, lag=lag, detail=True)
            for k in ("krw", "usd", "turn", "count", "exposure"):
                err = np.max(np.abs(getattr(verify, k) - getattr(test, k)))
                assert err < 1e-9, (k, err)


if __name__ == "__main__":
    from market import Market

    p = Market()
    check(p)
    rules = grid()
    print("grid", len(rules))
    for k, orders in p.both.items():
        for r in ("hold", "L1", "L2", "L3", "L3h", "L5", "C3", "S3", "T3x2"):
            a = simulate(p, orders, rules[r], detail=True)
            print(
                k,
                r,
                len(a.fills),
                round(a.missing.sum()),
                " ".join(f"{stats(a.krw[lo:hi])[0]:.2%}" for lo, hi in list(p.windows.values())[:5]),
            )
