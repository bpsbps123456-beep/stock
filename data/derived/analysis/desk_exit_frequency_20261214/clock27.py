"""Enumerate review dates. No signal on a day can see that day's returns."""

from __future__ import annotations
from dataclasses import dataclass
from itertools import product
import source27 as f
import pandas as pd


def compact(seq):
    active = "hold"
    out = []
    for i, s in seq:
        if s != active:
            out.append((i, s))
            active = s
    return tuple(out)


@dataclass(frozen=True)
class Plan:
    model: str
    pool: str
    look: str
    every: str
    phase: int
    observations: tuple

    @property
    def code(self):
        return ".".join([self.model, self.pool, self.look, self.every])

    @property
    def program(self):
        return compact(self.observations)

    @property
    def pid(self):
        return self.code + "." + str(self.phase)

    def record(self, p):
        visits = [i for i, _ in self.observations]
        kinds = [s for _, s in self.observations]
        changes = [i for j, i in enumerate(visits) if j and kinds[j] != kinds[j - 1]]
        row = dict(
            code=self.code,
            model=self.model,
            pool=self.pool,
            look=self.look,
            every=self.every,
            phase=self.phase,
            visits=" ".join(p.days[i] for i in visits),
            rules=" ".join(kinds),
        )
        for key in ("Q4", "Nov+", "Dec"):
            lo, hi = p.windows[key]
            tag = {"Q4": "q4", "Nov+": "nov", "Dec": "dec"}[key]
            row[tag + "_visits"] = sum(lo <= i < hi for i in visits) if self.pool != "fixed" else 0
            row[tag + "_changes"] = sum(lo <= i < hi for i in changes)
        return row


class Calendar:
    def __init__(self, p):
        self.p = p
        self.dates = pd.to_datetime(p.days)
        self.map = {day: i for i, day in enumerate(p.days)}
        z = f.read("fit")
        assert (z["last"] < z.date).all()
        self.table = {
            (r.model, r.pool, r.look, self.map[r.date]): (r.top, r.off) for r in z.itertuples()
        }
        assert len(self.table) == len(z)
        self.days = {}

    def regular(self, kind, phase, start):
        k = (kind, phase, start)
        if k not in self.days:
            self.days[k] = tuple(self._days(kind, phase, start))
        return self.days[k]

    def _days(self, kind, phase, start):
        yield start
        if kind.startswith("s"):
            step = int(kind[1:])
            assert 0 <= phase < step
            yield from range(start + (phase or step), self.p.t, step)
            return
        assert 0 <= phase < f.N_PHASES[kind]
        dates = self.dates
        ref = pd.Timestamp("2026-08-31")
        current = start
        for d in pd.date_range(dates[start] + pd.Timedelta(days=1), dates[-1]):
            if kind == "month":
                use = d.day == 1 + phase
            elif kind == "fortnight":
                use = d.weekday() == phase % 5 and ((d - ref).days // 7) % 2 == phase // 5
            else:
                assert kind in ("week", "confirm")
                use = d.weekday() == phase
            if use:
                i = int(dates.searchsorted(d))
                if i > current:
                    assert dates[i - 1] < d <= dates[i]
                    yield i
                    current = i

    def choose(self, m, g, look, kind, phase, times):
        active = last = None
        obs = []
        for i in times:
            best, off = self.table[m, g, look, i]
            if active is None:
                active = best if off else "hold"
            elif off and (kind != "confirm" or last == best):
                active = best
            if off:
                last = best
            else:
                last = None
            obs.append((i, active))
        return Plan(m, g, look, kind, phase, tuple(obs))

    def calendar(self, start=None, groups=None):
        start = start or self.p.first[9]
        for (m, g), k in product(groups or f.GROUPS, f.CAL):
            for phase in range(f.N_PHASES[k]):
                yield self.choose(m, g, "cal", k, phase, self.regular(k, phase, start))

    def periodic(self):
        for (m, g), n, s in product(f.GROUPS, f.BACK, f.STEPS):
            kind = "s" + str(s)
            for phase in range(s):
                yield self.choose(
                    m, g, "d" + str(n), kind, phase, self.regular(kind, phase, self.p.oct)
                )

    def fixed(self, start=None):
        for m, r in product(f.MODELS, f.FIXED):
            yield Plan(m, "fixed", "fixed", r, 0, ((start or self.p.july, r),))

    def once(self):
        for (m, g), (title, look, day) in product(
            f.GROUPS,
            [
                ("Q3", "quarter", self.p.oct),
                ("OctEnd", "cal", self.p.nov),
                ("AugEnd", "cal", self.p.first[9]),
            ],
        ):
            yield self.choose(m, g, look, title, 0, (day,))

    def all(self):
        yield from self.fixed()
        yield from self.calendar()
        yield from self.periodic()
        yield from self.once()

    def restore(self, table):
        for a in table.itertuples():
            obs = tuple(
                (self.map[d], r) for d, r in zip(a.visits.split(), a.rules.split(), strict=True)
            )
            obj = Plan(a.model, a.pool, a.look, a.every, a.phase, obs)
            assert obj.code == a.code
            yield obj
