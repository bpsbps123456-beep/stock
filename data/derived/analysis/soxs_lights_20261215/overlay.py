"""One passive overlay per existing alert stream. No new alerts after an early exit."""

from dataclasses import dataclass
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

from base import ET, MIN, JUL, OCT, END, kst, stamp, tradable
from account import numbers, interval

DEC = pd.Timestamp("2026-12-01", tz=ET).value
WINS = {"Q3": (JUL, OCT), "Q4": (OCT, END), "Dec": (DEC, END)}
OPTIONS = ("base", "red", "grade", "pre")
FEES = np.array([0.0, 0.001, 0.0025])


@dataclass(frozen=True)
class Point:
    date: str
    check: int
    at: int
    price: float
    kind: str
    color: str
    pre: float
    alternate: str
    stop30: bool
    target30: bool


def level(name, p):
    if name == "base":
        return 1.0
    if name == "pre":
        return 0.0 if p.pre >= 0 else 1.0
    if name == "red":
        return float(p.color != "red")
    assert name == "grade"
    return dict(red=0.0, yellow=0.5, green=1.0, gray=1.0)[p.color]


class Study:
    def __init__(self, m, reg):
        self.m = m
        self.reg = list(reg.itertuples(index=False))
        self.times = reg.check.to_numpy()
        self.flat = np.array([pd.Timestamp(r.date + " 20:00", tz=ET).value for r in self.reg])
        self.cache = {}

    def points(self, x, test="main"):
        """Only the first already announced position or signal is eligible at a checkpoint."""
        key = (x, test)
        if key in self.cache:
            return self.cache[key]
        m = self.m
        points = []
        for k in range(max(0, self.times.searchsorted(x.plan, "right") - 1), len(self.times)):
            r = self.reg[k]
            check = r.check
            if check >= x.exit:
                break
            stop_new = (r.opening + 30 * MIN) if test == "first30" else r.close
            if check <= x.plan < stop_new or (x.plan < check < x.entry):
                kind = "new"
                at, price = x.entry, x.paid
                if test == "hold":
                    continue
            elif x.entry <= check:
                if test == "new":
                    continue
                kind = "held"
                at = check + (5 if test == "late" else 1) * MIN
                if at >= x.exit:
                    continue
                j = m.first_open(at)
                assert j >= 0 and m.t[j] == at and tradable(at)
                price = m.o[j]
                # A prior protective order already crossed at that open has precedence.
                if (
                    x.exit == at + MIN
                    and x.why in ("stop", "target")
                    and (
                        (x.why == "stop" and price <= x.sold)
                        or (x.why == "target" and price >= x.sold)
                    )
                ):
                    continue
            else:
                continue
            assert x.entry <= at < x.exit and check <= at
            morning = r.opening < x.exit <= r.opening + 30 * MIN
            color = r.alternate if test == "first" else r.color
            points.append(
                Point(
                    r.date,
                    check,
                    at,
                    price,
                    kind,
                    color,
                    r.pre,
                    r.alternate,
                    morning and x.why == "stop",
                    morning and x.why == "target",
                )
            )
        self.cache[key] = points
        return points

    def run(self, xs, start, end, policy, test="main", *, detail=False):
        """Unit invested in SOXS or cash. Cash proceeds are never reinvested until a new alert."""
        m = self.m
        source = interval(xs, start, end)
        stats = Counter(
            {k: 0 for k in "changed better worse n skipped wins pending stops targets".split()}
        )
        nav = np.ones(len(FEES))
        peak, worst = 1.0, 0.0
        ledger, changes, stamps, values = [], [], [start], [1.0]
        prev = start
        for q in source:
            assert prev <= q.entry < min(end, q.exit)
            prev = min(q.exit, end)
            sell = q.sold if q.exit <= end else m.mark(end)
            ret = sell / q.paid - 1
            w, init, cash, moved = 1.0, 1.0, 0.0, False
            pieces = []
            for p in self.points(q, test):
                if p.at >= end or w == 0:
                    break
                choice = policy if isinstance(policy, str) else policy[p.date[:7]]
                cap = level(choice, p)
                if cap >= w:
                    continue
                weight = w - cap
                if p.kind == "new":
                    init = cap
                else:
                    pieces.append((p.at, p.price, weight))
                moved = True
                w = cap
                if detail:
                    changes.append(
                        dict(
                            date=p.date,
                            check_kst=kst(p.check),
                            plan_kst=kst(q.plan),
                            time_kst=kst(p.at),
                            choice=choice,
                            color=p.color,
                            kind=p.kind,
                            units=weight,
                            at_px=p.price,
                            original_exit=sell,
                            original_reason=q.why if q.exit <= end else "mark",
                            stop30=p.stop30 and q.exit <= end,
                            target30=p.target30 and q.exit <= end,
                            remaining=sell / p.price - 1,
                            avoided=weight * (p.price - sell) / q.paid,
                        )
                    )
            cash = 1 - init
            held = init
            entry_nav = nav[0]
            t0 = q.entry
            for t1, price, amount in pieces + [(prev, sell, w)]:
                if held > 0:
                    left = m.ends.searchsorted(t0, "right")
                    right = m.ends.searchsorted(t1, "left")
                    path = entry_nav * (cash + held * np.r_[m.c[left:right], price] / q.paid)
                    tops = np.maximum(peak, np.maximum.accumulate(path))
                    peak = tops[-1]
                    worst = min(worst, (path / tops).min() - 1)
                    if detail:
                        stamps.extend(m.ends[left:right])
                        stamps.append(t1)
                        values.extend(path)
                cash += amount * price / q.paid
                held -= amount
                t0 = t1
            assert held == 0 and cash > 0 and np.isfinite(cash)
            # Same proportional fee on each executed amount. No fee on idle cash.
            nav *= (1 - init) + (cash - 1 + init) * (1 - FEES) / (1 + FEES)
            better = cash - 1 - ret
            stats["changed"] += int(moved)
            stats["better"] += int(better > 1e-10)
            stats["worse"] += int(better < -1e-10)
            stats["n"] += int(init > 0)
            stats["skipped"] += int(init == 0)
            stats["wins"] += int(cash > 1 + 1e-10 and (q.exit <= end or w == 0))
            stats["pending"] += int(q.exit > end and w > 0)
            stats["stops"] += int(w > 0 and q.exit <= end and q.why == "stop")
            stats["targets"] += int(w > 0 and q.exit <= end and q.why == "target")
            if detail:
                ledger.append(
                    dict(
                        plan_kst=kst(q.plan),
                        entry_kst=kst(q.entry),
                        original_end_kst=kst(prev),
                        paid=q.paid,
                        original_reason=q.why if q.exit <= end else "mark",
                        initial=init,
                        final=w,
                        reduced=len(pieces),
                        raw_ret=ret,
                        ret=cash - 1,
                        changed=moved,
                        difference=better,
                        equity=nav[0],
                    )
                )
        s = dict(**stats, cum=nav[0] - 1, mdd=worst, cost10=nav[1] - 1, cost25=nav[2] - 1)
        if policy == "base":
            ref = numbers(source, m, start, end)
            for k in ("cum", "mdd", "cost10", "cost25"):
                assert abs(s[k] - ref[k]) < 1e-9, (k, s[k], ref[k])
        daily = {}
        if detail:
            assert np.all(np.diff(stamps) > 0)
            assert np.isclose(values[-1], nav[0])
            a = (self.flat > start) & (self.flat <= end)
            cuts = self.flat[a].copy()
            if len(cuts):
                # At the quarter boundary include any last evening trades after 20:00.
                cuts[-1] = end
            ix = np.searchsorted(stamps, cuts, "right") - 1
            path = np.r_[1, np.asarray(values)[ix]]
            daily = {self.reg[j].date: r for j, r in zip(np.where(a)[0], path[1:] / path[:-1] - 1)}
            if daily:
                assert abs(path[-1] - nav[0]) < 1e-9
        return SimpleNamespace(metrics=s, ledger=ledger, changes=changes, daily=daily)


def fit(study, xs, a, b, rule, label, history):
    metrics = {q: study.run(xs, a, b, q).metrics for q in OPTIONS}
    eligible = [
        q
        for q in OPTIONS
        if q == "base"
        or (
            metrics[q].get("changed", 0) >= 5
            and metrics[q]["mdd"] >= metrics["base"]["mdd"] - 1e-10
        )
    ]
    chosen = max(eligible, key=lambda q: round(metrics[q]["cum"], 12))
    for k, s in metrics.items():
        history.append(
            dict(
                rule=rule,
                method=label,
                start=stamp(a),
                cut=stamp(b),
                policy=k,
                eligible=k in eligible,
                chosen=k == chosen,
                **s,
            )
        )
    return chosen


def select(study, xs, rule, history):
    fixed = fit(study, xs, JUL, OCT, rule, "fixed", history)
    rolling = {}
    for mo in (10, 11, 12):
        b = pd.Timestamp(f"2026-{mo:02}-01", tz=ET)
        a = b - pd.DateOffset(months=2)
        rolling[b.strftime("%Y-%m")] = fit(study, xs, a.value, b.value, rule, "rolling", history)
    return fixed, rolling
