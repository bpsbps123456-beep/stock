"""One signal clock. Execution and accounting come from the original 15m replay."""

from dataclasses import dataclass
from itertools import product
from functools import lru_cache
from typing import NamedTuple
import numpy as np
from market import (
    JUL,
    OCT,
    END,
    MIN,
    INF,
    PARTS,
    WIN,
    dates,
    tradable,
    numbers,
    interval,
    prior,
    visible,
    chart,
    kst,
)

EQUAL = (20,) * 5
ALTERNATIVES = (EQUAL,) + tuple(tuple(40 if i == k else 15 for i in range(5)) for k in range(5))
LEVELS = (
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
    2.25,
    2.5,
    2.75,
    3.0,
    3.25,
    3.5,
    3.75,
    4.0,
    4.5,
    5.0,
    6.0,
    8.0,
    0.0,
)
GOALS = tuple(i / 2 for i in range(1, 19)) + (10.0, 12.0, 15.0)
JOINT_FILTER = ("all", "strong", "clear", "htf", "either60")


@dataclass(frozen=True)
class Spec:
    weights: tuple = EQUAL
    threshold: int = 70
    sl: float = 1.5
    tp: float = 4.5
    gate: str = "all"

    @property
    def tag(self):
        w = "-".join(map(str, self.weights))
        return f"{w}_{self.threshold}_{self.sl:g}_{self.tp:g}_{self.gate}"

    @classmethod
    def parse(cls, tag):
        w, k, a, b, g = tag.split("_", 4)
        return cls(tuple(map(int, w.split("-"))), int(k), float(a), float(b), g)


BASE = Spec()


class Trigger(NamedTuple):
    t: int
    i: int
    j: int
    risk: float
    close: float


def after(t, points, minutes):
    """Only arrivals at or before each decision; no symmetric windows."""
    k = points.searchsorted(t, side="right") - 1
    return (k >= 0) & (t - points[k] <= minutes * MIN)


def within(t, frame):
    k = frame.signal.values.searchsorted(t, side="right") - 1
    return (k >= 0) & (t < frame.ready.values[k])


def gates(z):
    out = {"all": np.ones(len(z), dtype=bool)}
    c = z.close
    out.update(
        htf=z.bias > 0,
        green=c > z.o,
        upper=z["loc"] >= 0.75,
        body=z.body >= 0.5,
        strong=(z["loc"] >= 0.7) & (z.body > 0),
        wick=(z.wick <= 0.2) & (c > z.o),
        rising=(c > c.shift()) & (c.shift() > c.shift(2)),
        pop=c > z.h.shift(),
        sequence=((c > z.o).rolling(5).sum() >= 3) & (c > c.shift(4)),
        volup=z.rv >= 1,
        swingbreak=(c > z.piv) & (c.shift() <= z.piv),
        boxbreak=c > z.ceiling20,
    )
    ratios = []
    for col in ("pdh", "piv", "ceiling20"):
        gap = (z[col] - c) / z.atr
        above = gap.where(gap > 0, np.inf)
        ratios.append(above)
        out[col] = above >= 2.25
    clear = np.minimum(*ratios[:2])
    out["clear"] = clear >= 2.25
    out["room1"] = clear >= 1
    out["room3"] = clear >= 3
    out["allclear"] = np.minimum(clear, ratios[2]) >= 2.25
    out["near"] = clear < 2.25
    out["prompt"] = out["clear"] & out["htf"] & out["strong"]
    out["room_wick"] = out["wick"] & out["clear"]
    out["room_seq"] = out["sequence"] & out["clear"]
    out["htf_strong"] = out["strong"] & out["htf"]
    out["htf_room"] = out["clear"] & out["htf"]
    out["wick_vol"] = out["wick"] & out["volup"]
    return {k: np.asarray(v, dtype=bool) for k, v in out.items()}


def overlaps(times, alerts):
    out = {}
    for period in (0, 5, 15, 30, 60, 120, "active"):
        a, b = [
            within(times, alerts[k])
            if period == "active"
            else after(times, alerts[k].signal.values, period)
            for k in ("r1", "b50")
        ]
        for name, mask in (
            ("r1", a),
            ("b50", b),
            ("either", a | b),
            ("both", a & b),
            ("alone", ~a & ~b),
        ):
            out[name + str(period)] = mask
    return out


def designs():
    w = list(product(range(0, 41, 10), repeat=5))
    weight = [Spec(weights=v) for v in w if sum(v) == 100]
    threshold = [Spec(threshold=t) for t in range(50, 101)]
    atr = [Spec(sl=a, tp=b) for a, b in product(LEVELS, GOALS)]
    cross = [
        Spec(gate=f"{k}{n}")
        for n in (0, 5, 15, 30, 60, 120, "active")
        for k in ("r1", "b50", "either", "both", "alone")
    ]
    filters = [Spec(gate=k) for k in gates_names()]
    joint = [
        Spec(*args)
        for args in product(
            ALTERNATIVES,
            range(55, 86, 5),
            (1.0, 1.5, 2.5, 4.0, 0.0),
            (1.5, 3.0, 4.5, 7.5, 12.0),
            JOINT_FILTER,
        )
    ]
    return {
        name: list(dict.fromkeys([BASE] + ls))
        for name, ls in zip(
            ("weight", "threshold", "atr", "overlap", "candle", "joint"),
            (weight, threshold, atr, cross, filters, joint),
        )
    }


def gates_names():
    return "htf green upper body strong wick rising pop sequence volup swingbreak boxbreak pdh piv ceiling20 clear room1 room3 allclear near prompt room_wick room_seq htf_strong htf_room wick_vol".split()


class Engine:
    def __init__(self, m, *, peers=True, end=END):
        self.m = m
        self.end = end
        self.z = z = chart(m)
        self.t = z.index.values
        self.long = z[["long_" + k for k in PARTS]].values.astype("int32")
        self.short = z[["short_" + k for k in PARTS]].values.astype("int32")
        self.gate = gates(z)
        assert set(self.gate) == set(["all", *gates_names()])
        if peers:
            self.alerts = visible()
            self.gate.update(overlaps(self.t, self.alerts))
        self.horizons = dates() + 1200 * MIN
        self.look = m.mark(self.horizons)
        self.plans = (self.t >= JUL) & (self.t < end) & tradable(self.t)

    @lru_cache(maxsize=60)
    def scores(self, w):
        assert sum(w) == 100 and min(w) >= 0
        return self.long @ np.asarray(w, dtype="int32"), self.short @ np.asarray(w, dtype="int32")

    @lru_cache(maxsize=512)
    def cache(self, w, threshold, delay):
        ls, ss = self.scores(w)

        def rising(score):
            return (score >= threshold * 20) & (np.r_[0, score[:-1]] < threshold * 20)

        b = rising(ls) & self.z.long_ok.values
        s = rising(ss) & self.z.short_ok.values
        m = self.m
        cuts = self.t[s & ~b]
        indices = np.flatnonzero(b & ~s & self.plans)
        if not len(indices):
            return []
        plans = self.t[indices]
        first = m.t.searchsorted(plans + delay * MIN)
        good = np.flatnonzero(m.ok)
        first = np.r_[good, m.n][good.searchsorted(first)]
        next_opp = np.r_[cuts, INF][cuts.searchsorted(plans, side="right")]
        ahead = np.minimum(next_opp, self.end) + delay * MIN
        final = np.r_[m.available, m.n][m.available.searchsorted(m.t.searchsorted(ahead))]
        arrival = np.r_[m.t, INF][first]
        take = (
            (arrival < plans + (delay + 5) * MIN)
            & tradable(arrival)
            & (arrival < next_opp)
            & (arrival < self.end)
        )
        return [
            (k, Trigger(t, i, j, atr, c))
            for k, t, i, j, atr, c in zip(
                indices[take],
                plans[take],
                first[take],
                final[take],
                self.z.atr.values[indices[take]],
                self.z.close.values[indices[take]],
            )
        ]

    def candidates(self, spec, delay=1):
        gate = self.gate[spec.gate]
        return [v for k, v in self.cache(spec.weights, spec.threshold, delay) if gate[k]]

    def simulate(
        self,
        spec,
        *,
        delay=1,
        regular=False,
        force=None,
        manage=None,
        price=None,
        lo=JUL,
        hi=None,
        label=None,
        late=False,
    ):
        """Entry filters see only a signal timestamp. Pre-scheduled exits are kept as separate events."""
        if hi is None:
            hi = self.end
        m = self.m
        events = []
        for event in self.candidates(spec, delay):
            t, i, j, r, close = event
            if t < lo or t >= hi:
                continue
            sl, tp = spec.sl, spec.tp
            if manage is not None:
                action = manage(t)
                if action is None:
                    continue
                sl, tp = action
            if force is not None:
                # A daily exit signal in the future can only end an earlier position at its own fill.
                k = force.searchsorted(i, side="right")
                if k < len(force):
                    j = min(j, force[k])
            start = m.o[i] if price is None else price(t, i, close)
            if not np.isfinite(start):
                continue
            stop = start - sl * r if sl > 0 else -np.inf
            goal = start + tp * r
            if stop < m.o[i] < goal:
                events.append((t, i, j, stop, goal))
        return prior.fill(m, events, "15m_late" if late else label or spec.tag, regular)

    def daily(self, trades):
        """Exact zero-fee marked NAV, vectorised across close timestamps."""
        if not trades:
            return np.zeros(len(self.look))
        entered, exited, paid, sold = map(
            np.asarray, zip(*((x.entry, x.exit, x.paid, x.sold) for x in trades))
        )
        ii = exited.searchsorted(self.horizons, side="right")
        nav = np.r_[1, np.cumprod(np.where(exited == INF, 1.0, sold / paid))][ii]
        held = np.r_[entered, INF][ii] < self.horizons
        nav[held] *= self.look[held] / paid[ii[held]]
        return nav / np.r_[1, nav[:-1]] - 1


def metrics(m, trades, lo, hi):
    return numbers(interval(trades, lo, hi), m, lo, hi)


def windows(m, trades, group, key, forward=False):
    for name, (a, b) in WIN.items():
        if forward and a < OCT:
            continue
        yield dict(group=group, rule=key, window=name, **metrics(m, trades, a, b))


def rows(m, xs, label):
    for x in xs:
        yield dict(
            book=label,
            rule=x.rule,
            plan=x.plan,
            entry=x.entry,
            exit=x.exit,
            plan_kst=kst(x.plan),
            entry_kst=kst(x.entry),
            exit_kst=kst(x.exit),
            paid=x.paid,
            sold=x.sold,
            reason=x.why,
            ret=x.ret(m),
            tie=x.tie,
        )


def schedule(engine, choices, *, lo=OCT, **opts):
    """Apply entry rules for that month; carry the actual position with its original exits."""
    book = []
    for start, end, c in choices:
        free = max(lo, start, book[-1].exit if book else start)
        if free < end:
            book.extend(engine.simulate(c, lo=free, hi=end, **opts))
    return book


def join(*books):
    """A single funded slot, using only observable entry alerts from constituent paths."""
    taken = []
    for _, x in sorted(
        ((k, x) for k, xs in enumerate(books) for x in xs), key=lambda p: (p[1].plan, p[0])
    ):
        if not taken or x.plan >= taken[-1].exit:
            taken.append(x)
    return taken
