"""One unlevered account. Previous cash and stock are two sources of buying power."""

from dataclasses import dataclass, fields

import numpy as np

from prices import DAY, PRE, REG, ZONES, minute
from signals import at_open, exits


@dataclass
class Purchase:
    free: np.ndarray  # Units per dollar if cash was already available.
    locked: np.ndarray  # Units per dollar if proceeds are still pending.
    advance: np.ndarray  # Fraction of free cash sent to pre-open market.
    sale: np.ndarray  # Sale price of yesterday's stock, indexed by yesterday.
    moved: np.ndarray  # Whether that sale precedes this morning's purchase.
    latest: int
    idle: np.ndarray | None = None


@dataclass
class Legs:
    free: np.ndarray
    locked: np.ndarray
    advance: np.ndarray
    part: np.ndarray
    sell: np.ndarray
    sale: np.ndarray
    moved: np.ndarray
    idle: np.ndarray


def combine(buy, sell):
    if buy.latest >= sell.earliest:
        raise ValueError("exit cannot precede entry")
    idle = np.zeros_like(buy.free) if buy.idle is None else buy.idle
    # Only post-open purchases can miss. Any skipped slice is identical for both cash sources.
    assert np.all((idle == 0) | (buy.free == buy.locked))
    return Legs(buy.free, buy.locked, buy.advance, sell.fraction, sell.price, buy.sale, buy.moved, idle)


def splice(menu, sequence):
    """At a switch we inherit yesterday's actual holdings, not a second simulated account."""
    n = len(sequence)

    def select(key):
        # The still-held lot from j exits according to the entry policy chosen for j+1.
        # The last exit keeps the last policy, since the sample ends after that liquidation.
        seq = sequence[1:] + sequence[-1:] if key in ("sale", "moved") else sequence
        return np.array([getattr(menu[s], key)[i] for i, s in enumerate(seq)])

    result = Legs(*(select(f.name) for f in fields(Legs)))
    assert result.free.shape == (n,)
    return result


def run(leg, detail=False):
    # The two fractions are ex-post attribution, never inputs to a pre-open decision.
    first = leg.part * leg.sell
    late = (1 - leg.part) * leg.sale
    proceeds = first + late
    released = (first + late * leg.moved) / proceeds
    idle = leg.idle > 0
    if idle.any():
        q, cash = leg.free[idle], leg.idle[idle]
        released[idle] = (q * (first + late * leg.moved)[idle] + cash) / (q * proceeds[idle] + cash)
    available = np.r_[1.0, released[:-1]]
    units = available * leg.free + (1 - available) * leg.locked
    r = units * proceeds + leg.idle - 1
    if detail:
        assert np.isfinite(r).all() and (r > -1).all()
        assert (available >= -1e-10).all() and (available <= 1 + 1e-10).all()
        return dict(
            ret=r,
            open_free=available,
            early_buy=available * leg.advance,
            moved_next=(1 - leg.part) * leg.moved,
            buy=np.divide(1 - leg.idle, units, out=np.full_like(units, np.nan), where=units > 0),
            early_fraction=leg.part,
            early_price=leg.sell,
            residual_price=leg.sale,
            blended_exit=proceeds,
        )
    return r


def ledger(leg):
    """Direct share/dollar recursion independent of run's implied average price."""
    cash, qty, previous = 1.0, 0.0, 1.0
    track = []
    for i in range(len(leg.free)):
        old = qty * leg.sale[i - 1] if i else 0.0
        if i and leg.moved[i - 1]:
            cash, old = cash + old, 0.0
        assert cash >= 0 and old >= 0
        # First allocate free cash, then the old position if it exits at the open.
        unspent = (cash + old) * leg.idle[i]
        qty = cash * leg.free[i] + old * leg.locked[i]
        cash, qty = unspent + qty * leg.part[i] * leg.sell[i], qty * (1 - leg.part[i])
        value = cash + qty * leg.sale[i]
        track.append(value / previous - 1)
        previous = value
    return np.array(track)


def usable(frame, shot, cap):
    return frame[f"gap{shot}"].le(cap).to_numpy()


def open_and_exit(b, cross):
    op = b.a.open.to_numpy()
    nx = b.a["next"].to_numpy()
    if not cross:
        return op, nx

    # Crossing stress. No quote is replaced by a price from before an order:
    # when the exact open book is missing, use the next completed price proxy.
    def price(q, side, shot, fallback):
        return np.where(q["gap" + shot].notna(), q[side + shot], fallback)

    entry = price(b.x["0930"], "ask", "2", at_open(b.op, 1))
    exit_book = b.y["0930"]
    # When the old stock has no executable bid at +2 s, allow a full minute after its sale.
    late = np.r_[False, exit_book.gap1.isna().to_numpy()[:-1]]
    entry = np.where(late, at_open(b.op, 2), entry)
    return entry, price(exit_book, "bid", "1", at_open(b.old_op, 1))


def entry_menu(b, mode="mid", cap=0.01):
    cross = mode == "cross"
    a = b.a
    opo, nx = open_and_exit(b, cross)
    zeros = np.zeros(len(a))
    no = zeros.astype(bool)
    late_open = opo
    if mode == "settle":
        same = np.r_[False, a.ticker.to_numpy()[1:] == a.ticker.to_numpy()[:-1]]
        late_open = np.where(same, opo, at_open(b.op, 1))
    out = {"OPEN": Purchase(1 / opo, 1 / late_open, zeros, nx, no, 0)}
    used = {}
    for c in DAY + PRE:
        x, y = b.x[c], b.y[c]
        valid = usable(x, "2", cap)
        can_sell = usable(y, "1", cap)
        buy = x["mid2" if mode in ("mid", "settle") else "ask2"].to_numpy()
        old = y["mid1" if mode in ("mid", "settle") else "bid1"].to_numpy()
        offer = x.ask2.to_numpy()
        if mode == "print":
            buy = b.op[minute(c)].to_numpy()
            offer = buy.copy()
            old = b.old_op[minute(c)].to_numpy()
            valid, can_sell = np.isfinite(buy), np.isfinite(old)
        if mode == "delay":
            # Decide at +10s, pay the next (+20s) offer, even if the spread has widened.
            valid = usable(x, "1", cap) & x.gap2.notna().to_numpy()
        valid = valid & b.ready[c]
        can_sell = can_sell & b.ready_next[c]
        if mode == "print":
            # A trade at an unknown second in the same minute cannot fund a new order at its open.
            lag = b.op[minute(c) + 1].to_numpy()
            roll_ok = np.isfinite(lag) & b.ready[c]
            roll_buy = np.where(roll_ok, lag, opo)
        else:
            roll_ok = valid
            roll_buy = np.where(valid, buy, opo)
        main = np.where(valid, buy, opo)
        used[c] = (valid, buy, offer)
        out["C" + c] = Purchase(1 / main, 1 / late_open, valid * 1.0, nx, no, -1)
        out["M" + c] = Purchase(
            1 / roll_buy, 1 / late_open, roll_ok * 1.0, np.where(can_sell, old, nx), can_sell, -1
        )
    for c in REG[1:]:
        k = minute(c)
        px = b.op[k].to_numpy()
        if cross:
            q = b.x[c]
            px = q.ask2.where(q.gap2.notna()).to_numpy()
        # No acquisition after this minute. A missing quote cannot trigger a late buy at the exit price.
        units = np.where(np.isfinite(px), 1 / px, 0.0)
        out["R" + c] = Purchase(units, units, zeros, nx, no, k, (~np.isfinite(px)) * 1.0)
    for zone, clocks in ZONES.items():
        lots = [out[("R" if c in REG else "C") + c] for c in clocks]

        def mean(field):
            return np.mean([getattr(leg, field) for leg in lots], axis=0)

        out["Z" + zone] = Purchase(
            mean("free"),
            mean("locked"),
            mean("advance"),
            nx,
            no,
            max(leg.latest for leg in lots),
            mean("idle") if clocks[0] in REG else None,
        )
    # A standing price ceiling can be set using the prior close alone.
    for group, cs in (("D", DAY), ("P", PRE), ("A", DAY + PRE)):
        for ceiling in (None, 0, 1, 2):
            price, done = opo.copy(), no.copy()
            for c in cs:
                valid, buy, offer = used[c]
                fill = valid & ~done
                if ceiling is not None:
                    fill &= offer <= a.prev.to_numpy() * (1 - ceiling / 100)
                price[fill] = buy[fill]
                done |= fill
            key = "L" + group + ("first" if ceiling is None else str(ceiling))
            out[key] = Purchase(1 / price, 1 / late_open, done * 1.0, nx, no, -1)
    return out


def grid(b, signals, *, mode="mid", live=False, cap=0.01):
    buy = entry_menu(b, mode=mode, cap=cap)

    def cross(k, raw):
        c = f"09{30 + k}" if k < 30 else "1000"
        q = b.x[c]
        backup = at_open(b.op, k + 1) if k < 29 else np.full(len(q), np.nan)
        return np.where(q.gap1.notna(), q.bid1, np.where(np.isfinite(backup), backup, np.nan))

    sell = exits(b.a, b.op, signals, live, cross if mode == "cross" else None)
    items = {
        f"{x}_{y}": combine(v, s) for x, v in buy.items() for y, s in sell.items() if v.latest < s.earliest
    }
    return items, sell
