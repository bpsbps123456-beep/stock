"""Reprice the frozen selection through the existing cash/quote engines.

Execution prices may change quantities in keep mode. They never change membership.
"""

from __future__ import annotations

import numpy as np

import turnover as t
from evaluate import average, executable, LATER, quantities
from engine import run
from exits import rebalance, simulate


def allocate(survivors, fresh, risk, nav):
    """Preserve current quantities up to one quarter each and fund additions."""
    w = {j: min(0.25, amount / nav) for j, amount in survivors.items()}
    left = 1 - sum(w.values())
    assert left >= -1e-10
    if left >= len(fresh) * 0.25:
        w.update({j: 0.25 for j in fresh})
    elif fresh:
        # Same capped inverse-risk routine, specialized for this smaller budget.
        remain = list(fresh)
        while remain:
            unit = left / sum(risk[j] for j in remain)
            clipped = [j for j in remain if risk[j] * unit > 0.25]
            if not clipped:
                w.update({j: risk[j] * unit for j in remain})
                break
            for j in clipped:
                w[j] = 0.25
                left -= 0.25
                remain.remove(j)
    assert 0 < min(w.values()) and max(w.values()) <= 0.25 + 1e-12 and sum(w.values()) <= 1 + 1e-10
    return w


def adapt(v, src, keep, minute, lag):
    """Translate quantity retention into execution-time weights for the old ledgers."""
    if not keep:
        return src
    p = v.p
    book, cash, orders = {}, 1.0, {}
    qr = p.quotes[minute] if minute else None
    for i in sorted(src.keys() | p.terminal.keys()):
        settle = p.terminal.get(i, {})
        for j, price in settle.items():
            if j in book:
                cash += price * book.pop(j).qty
        if i not in src:
            continue
        target = src[i]
        if i in keep and book.keys() & target.keys():
            # Value the retained shares even if a different name is unfillable.
            ids = book.keys() | target.keys()
            if qr is None:
                mid = {j: p.op[i, j] for j in ids}
            else:
                mid = {j: sum(qr[i][j]) / 2 for j in ids if j in qr[i] and np.isfinite(p.op[i, j])}
            old = {j: b.qty * mid[j] for j, b in book.items()}
            retained = {j: old[j] for j in target if j in book}
            fresh = tuple(j for j in target if j not in book)
            risk = {j: 1 / v.x.risk[i - lag - 1, j] for j in fresh}
            nav = total = cash + sum(old.values())
            if qr is not None:
                spread = {j: (qr[i][j][1] - qr[i][j][0]) / (2 * mid[j]) for j in sorted(mid)}
            for _ in range(40):
                target = allocate(retained, fresh, risk, nav)
                if qr is None:
                    break
                fee = sum(
                    abs(target.get(j, 0.0) * nav - old.get(j, 0.0)) * h for j, h in spread.items()
                )
                if abs(nav - (total - fee)) < 1e-14 * total:
                    break
                nav = total - fee
            else:
                raise ValueError("Retention weights did not converge")
        cash, _, _, _, _ = rebalance(p, i, book, cash, target, {}, {}, settle, quotes=qr)
        orders[i] = target
    return orders


def changes(p, path, i):
    """Signed share changes, valued at close / prior NAV, for counting only."""
    before = path.holdings.get(i - 1, {})
    after = path.holdings[i]
    for j in sorted(before.keys() | after.keys()):
        if j in p.terminal.get(i, {}):
            continue
        value = after.get(j, 0.0) * (1 + path.usd[i])
        if j in before:
            value -= before[j] * p.cl[i, j] / p.cl[i - 1, j]
        if abs(value) > t.TOL:
            yield j, value, (j in before and j in after)


def tag(p, path, orders):
    buys, sells, resize = np.zeros((3, p.t), dtype=int)
    for i in orders:
        for j, delta, stay in changes(p, path, i):
            buys[i] += delta > 0
            sells[i] += delta < 0
            resize[i] += stay
    path.buys, path.sells, path.resize = buys, sells, resize
    path.trades = buys + sells
    assert np.array_equal(path.turn > 1e-9, path.trades > 0)
    path.targets = orders
    return path


def play(v, src, keep=(), minute=None, lag=0, audit=False):
    p = v.p
    assert not (lag and minute)
    if lag:
        src = {i + lag: w for i, w in src.items() if i + lag < p.t}
        keep = {i + lag for i in keep}
    if minute:
        src, skipped = executable(p, src, minute)
    src = adapt(v, src, keep, minute, lag)
    if minute:
        r = simulate(p, src, minute=LATER[minute], detail=True, quotes=p.quotes[minute])
        r.events.extend(skipped)
    else:
        r = run(p, src, detail=True)
    if audit:
        krw, turn = t.pair.independent_ledger(p, src, minute)
        t.pair.close(krw, r.krw)
        t.pair.close(turn, r.turn)
    return tag(p, r, src)


def models(v, spec, start=None, stop=None, switch=False):
    result = []
    for phase in range(spec.phases):
        src = v.plan(spec, phase, start, stop, switch)
        keep = {
            i
            for i in src
            if spec.weight == "keep" and (not switch or (v.p.off[i] and v.p.off[i - 1]))
        }
        result.append((src, keep))
    return result


def paths(v, groups, mode, audit=False):
    assert mode in ("open", "lag", "quote")
    clocks = t.CLOCKS if mode == "quote" else (None,)
    return [
        play(v, src, keep, m, int(mode == "lag"), audit) for src, keep in groups for m in clocks
    ]


def stat(paths, lo, hi, include=True):
    z = slice(lo, hi)
    row = average(paths, lo, hi)
    for key in ("missing_high", "fills"):
        assert row.pop(key) == 0
    cost = np.array([r.trades[z].sum() for r in paths])
    row["trades"] = float(cost.mean())
    row["resize"] = float(np.mean([r.resize[z].sum() for r in paths]))
    score = []
    for r in paths:
        nav = np.cumprod(1 + r.krw[z])
        dd = np.min(nav / np.maximum(np.maximum.accumulate(nav), 1) - 1)
        score.append(nav[-1] - 1 + dd)
    row["score"] = 0.5 * float(np.mean(score)) + 0.5 * float(min(score))
    if include:
        row.update(quantities([q.targets for q in paths], lo, hi))
        row["buys"] = float(np.mean([r.buys[z].sum() for r in paths]))
        row["sells"] = row["trades"] - row["buys"]
        row["win_days"] = float(np.mean([(r.krw[z] > 0).sum() for r in paths]))
    return row


def mixed(paths, lo, hi):
    wealth = np.array([np.cumprod(1 + r.krw[lo:hi]) for r in paths]).mean(axis=0)
    return wealth / np.r_[1.0, wealth[:-1]] - 1
