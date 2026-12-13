"""Replay B50 exits from timestamped, completed SOXX bars and the fixed SOXS tape."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "soxs_b50_down60_20261214"))
# Re-export the previous study's input, clock and risk definitions for all scripts here.
from audit import PRIOR as PRIOR, from_bars as from_bars, pin as pin
from backtest import (
    Clock,
    END,
    ET as ET,
    INF,
    JUL,
    MIN,
    OCT as OCT,
    ROOT as ROOT,
    Tape as Tape,
    Trade,
    WINDOWS as WINDOWS,
    inputs as inputs,
    kst as kst,
    summarize as summarize,
    tradable,
)
from option import confirmed as confirmed
from stop_grid import days as days

HERE = Path(__file__).resolve().parent

# Order within each tuple is the prespecified tiebreaker. Thresholds are in basis points.
LEVELS = (0, 25, 50, 100, 150, 200)
CONFIRMS = (1, 5, 15)
STEPS = ((30, 120), (60, 240), (180, 480), (360, 720), (720, 1440))
FAMILIES = ("turn", "time", "turn8", "both")
MODES = (
    "main",
    "all_hours",
    "count_bars",
    "turn1",
    "turn5",
    "entry1",
    "entry_turn1",
    "regular_stop",
    "regular_both",
    "asof5",
)
EPS = 1e-10


@dataclass(frozen=True)
class Stop:
    initial: float
    mid: float = 0.0
    final: float = 0.0
    first: int = 0
    second: int = 0

    @property
    def name(self):
        if not self.first:
            return "F" + f"{self.initial:g}".replace(".", "p")
        return f"T{self.initial:g}{'a' if self.mid == self.initial * 0.75 else 'b'}{self.first}"

    def width(self, step):
        return (self.initial, self.mid, self.final)[step]


@dataclass(frozen=True)
class Rule:
    family: str
    stop: Stop
    bp: int = -1
    hold: int = 0

    @property
    def name(self):
        if self.bp < 0:
            return self.stop.name
        return f"R{self.bp}x{self.hold}" + ("_" + self.stop.name if self.stop.initial else "")


FIXED = tuple(Stop(n) for n in (0, 6, 8, 8.1, 10, 12))
TURNS = tuple((b, h) for b in LEVELS for h in CONFIRMS)
TAPERS = tuple(
    Stop(w, w * m, w * f, j, k)
    for w in (6, 8, 10, 12)
    for m, f in ((0.75, 0.5), (0.5, 0.25))
    for j, k in STEPS
)
GRID = (
    *(Rule("fixed", s) for s in FIXED),
    *(Rule("turn", FIXED[0], *r) for r in TURNS),
    *(Rule("time", s) for s in TAPERS),
    *(Rule("turn8", FIXED[2], *r) for r in TURNS),
    *(Rule("both", s, *r) for r in TURNS for s in TAPERS),
)
RULE = {p.name: p for p in GRID}
REFERENCE = ("F0", "F6", "F8", "F8p1", "F10", "F12", "R0x1", "T8a60", "R0x1_F8", "R0x1_T8a60")
assert len(RULE) == len(GRID) == 802 and set(REFERENCE) <= RULE.keys()


@dataclass(frozen=True)
class Deal(Trade):
    bar: int = -1  # SOXS index of hit or turn fill. -1 for open or deadline.
    at_open: bool = False  # Open already through the limit/stop, or an open reversal.
    level: int = 0  # Last applied sell-stop stage
    width: float = 0.0
    decided: int = INF  # Effective SOXX decision clock for turn exits only
    move: float = np.nan


def completed_returns(x):
    """At each fresh SOXX close, find its 60-min anchor. Never shift through missing time."""
    then = x.ends - 60 * MIN
    a = x.ends.searchsorted(then, "right") - 1
    valid = (a >= 0) & (then - x.ends[a] <= 5 * MIN)
    ret = np.full(len(a), np.nan)
    ret[valid] = x.c[valid] / x.c[a[valid]] - 1.0
    return ret


def consecutive(ends, predicate):
    """Number of successive completed true minutes. A missing bar resets the streak."""
    idx = np.arange(len(ends))
    restart = np.r_[True, np.diff(ends) != MIN]
    before = np.maximum.accumulate(np.where(~predicate, idx, np.where(restart, idx - 1, -1)))
    return idx - before


def asof_returns(x, times):
    """Separate sensitivity only. A last close may be used for up to five minutes."""
    then = times - 60 * MIN
    a, b = (x.ends.searchsorted(v, "right") - 1 for v in (then, times))
    valid = (a >= 0) & (then - x.ends[a] <= 5 * MIN) & (times - x.ends[b] <= 5 * MIN)
    ret = np.full(len(a), np.nan)
    ret[valid] = x.c[b[valid]] / x.c[a[valid]] - 1.0
    return ret


class Reversals:
    """Only indexes with a fresh SOXX close and executable SOXS open can trigger in the main run."""

    def __init__(self, m, x, allow_stale=False):
        ends = np.arange(JUL - 60 * MIN, END + MIN, MIN) if allow_stale else x.ends
        ret = asof_returns(x, ends) if allow_stale else completed_returns(x)
        soxs_i = m.t.searchsorted(ends)
        good = soxs_i < m.n
        good[good] &= (m.t[soxs_i[good]] == ends[good]) & m.ok[soxs_i[good]]
        self.ret = np.full(m.n, np.nan)
        self.ret[soxs_i[good]] = ret[good]
        self.indexes = {}
        for bp in LEVELS:
            streak = consecutive(ends, ret > bp / 10000 + 1e-12)
            for n in CONFIRMS:
                self.indexes[bp, n] = soxs_i[good & (streak >= n)]
        self.m = m
        self.cache = {}

    def events(self, bp, minutes, lag, all_hours):
        key = bp, minutes, lag, all_hours
        if key not in self.cache:
            m = self.m
            decisions = self.indexes[bp, minutes]
            if not all_hours:
                decisions = decisions[tradable(m.t[decisions])]
            fills = decisions
            if lag:
                earliest = m.t[decisions] + lag * MIN
                valid = np.flatnonzero(m.ok)
                pos = m.t[valid].searchsorted(earliest)
                keep = pos < len(valid)
                decisions, earliest = decisions[keep], earliest[keep]
                fills = valid[pos[keep]]
                keep = m.t[fills] < earliest + 5 * MIN
                if not all_hours:
                    keep &= tradable(m.t[fills])
                decisions, fills = decisions[keep], fills[keep]
            self.cache[key] = (decisions, fills)
        return self.cache[key]


def phases(elapsed, can_update, s):
    """Freeze the standing stop when a manual amendment is unavailable."""
    if not s.first:
        return np.zeros(len(elapsed), dtype=np.int8)
    desired = (elapsed >= s.first).astype(np.int8) + (elapsed >= s.second).astype(np.int8)
    return np.maximum.accumulate(np.where(can_update, desired, 0))


class Position:
    """A potential entry can be shared across the grid without sharing any future holdings."""

    def __init__(self, m, reversals, event, i, mode):
        self.m, self.rev, self.i, self.mode = m, reversals, i, mode
        self.start = int(m.t[i])
        self.paid = m.o[i]
        self.ident = (event.id, "b50", event.signal, self.start)
        self.deadline = int(m.closes[m.closes.searchsorted(self.start, "right") + 1])
        self.b = int(m.t.searchsorted(self.deadline))
        self.j = i + int(mode in ("entry1", "entry_turn1"))
        self.prices, self.reversals = {}, {}
        self.sl = slice(self.j, self.b)
        self.target = self.paid * 1.02
        self.touch = self.target * 1.0002
        t = m.t[self.sl]
        self.elapsed = (
            np.arange(self.j - i, self.b - i) if mode == "count_bars" else (t - self.start) // MIN
        )
        self.can_update = m.ok[self.sl] & ((mode == "all_hours") | tradable(t))
        self.live = m.rth[self.sl] if mode in ("regular_stop", "regular_both") else True
        self.tp = m.h[self.sl] >= self.touch
        if mode == "regular_both":
            self.tp &= m.rth[self.sl]

    def price_exit(self, spec):
        m = self.m
        step = phases(self.elapsed, self.can_update, spec)
        lines = self.paid * (1 - np.array([spec.initial, spec.mid, spec.final]) / 100.0)
        stop = (m.l[self.sl] <= lines[step]) & self.live if spec.initial else np.zeros_like(self.tp)
        hits = np.flatnonzero(stop | self.tp)
        if hits.size:
            k = int(hits[0])
            j, level = k + self.j, int(step[k])
            width, line = spec.width(level), lines[level]
            gap_tp = bool(self.tp[k] and m.o[j] >= self.touch)
            is_stop = bool(stop[k] and not gap_tp)
            gap = gap_tp or (is_stop and m.o[j] <= line)
            return Deal(
                *self.ident,
                int(m.ends[j]),
                self.paid,
                min(line, m.o[j]) if is_stop else self.target,
                "stop" if is_stop else "target",
                bool(stop[k] and self.tp[k]),
                j,
                bool(gap),
                level,
                width,
            )
        if self.deadline >= END:
            return Deal(*self.ident, INF, self.paid, np.nan, "open")
        return Deal(*self.ident, self.deadline, self.paid, m.auction_px(self.deadline), "close")

    def reversal_exit(self, bp, minutes):
        m = self.m
        lag = {"turn1": 1, "turn5": 5, "entry_turn1": 1}.get(self.mode, 0)
        decisions, fills = self.rev.events(bp, minutes, lag, self.mode == "all_hours")
        first = m.t.searchsorted(self.start + minutes * MIN)
        p = decisions.searchsorted(first)
        if p == len(decisions) or fills[p] >= self.b:
            return None
        d, j = int(decisions[p]), int(fills[p])
        return Deal(
            *self.ident,
            int(m.t[j]),
            self.paid,
            m.o[j],
            "turn",
            False,
            j,
            True,
            decided=int(m.t[d]),
            move=float(self.rev.ret[d]),
        )

    def resolve(self, rule):
        if rule.stop not in self.prices:
            self.prices[rule.stop] = self.price_exit(rule.stop)
        price = self.prices[rule.stop]
        if rule.bp < 0:
            return price
        key = rule.bp, rule.hold
        if key not in self.reversals:
            self.reversals[key] = self.reversal_exit(*key)
        r = self.reversals[key]
        if r is None:
            return price
        if price.bar < 0 or r.bar < price.bar or (r.bar == price.bar and not price.at_open):
            return r
        return price


def ready(q):
    return q.exit + int(q.why in ("turn", "close"))


class Experiment:
    def __init__(self, m, x, signals):
        self.tape, self.signals = m, signals
        self.soxx = x
        self.clock, self.rev = Clock(m), Reversals(m, x)
        self.positions = {}
        self.pool = {}

    def candidates(self, mode, code):
        if mode not in MODES:
            raise ValueError(mode)
        if mode not in self.positions:
            m = self.tape
            self.positions[mode] = {}
            reversals = Reversals(m, self.soxx, True) if mode == "asof5" else self.rev
            for r in self.signals:
                delayed = mode in ("entry1", "entry_turn1")
                i = m.first_open(r.entry + MIN) if delayed else int(m.t.searchsorted(r.entry))
                if i >= 0 and tradable(m.t[i]):
                    self.positions[mode][r.id] = Position(m, reversals, r, i, mode)
        if (mode, code) not in self.pool:
            rule = RULE[code]
            self.pool[mode, code] = {k: p.resolve(rule) for k, p in self.positions[mode].items()}
        return self.pool[mode, code]

    def run(self, plan, mode="main", start=JUL, end=END):
        """A policy change only affects subsequent entries, including in the rolling test."""
        if isinstance(plan, str):
            plan = [(start, end, plan)]
        delay = mode in ("entry1", "entry_turn1")
        visible = {q.id: q.exit for q in self.run(plan, "main", start, end)} if delay else {}
        result, free = [], start
        for a, b, code in plan:
            for q in self.candidates(mode, code).values():
                if not max(a, free) <= q.plan < min(end, b) or q.entry >= end:
                    continue
                if delay and (q.id not in visible or q.entry >= visible[q.id]):
                    continue
                result.append(q)
                free = ready(q)
        return result
