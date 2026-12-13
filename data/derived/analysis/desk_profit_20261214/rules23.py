"""Precommitted, side-effect-free sell rules. Positions are adjusted only by the common book."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import floor, isfinite
import source23 as src
from exits import limit_price, next_close_action

LABELS = {
    "H": "익절 없음",
    "L": "지정가",
    "K": "재매수 제한",
    "D": "두 단계",
    "C": "종가 확인",
    "T": "종가 되밀림",
    "P": "전일 기준 스탑",
    "V": "변동성",
    "R": "전일 종가 반영",
    "A": "기간 단축",
    "W": "계좌 목표",
}
SINGLE = (0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12)
FRACTIONS = (0.5, 1.0)
TWO = (
    (1, 2),
    (1, 3),
    (1, 5),
    (2, 4),
    (2, 6),
    (2, 8),
    (3, 5),
    (3, 6),
    (3, 9),
    (4, 8),
    (5, 10),
    (6, 12),
)
LIMIT = set("LKDVRA")


@dataclass(frozen=True)
class Exit:
    kind: str = "H"
    level: float = 0.0
    fraction: float = 1.0
    giveback: float = 0.0

    @property
    def name(self):
        if self.kind == "H":
            return "hold"
        more = f"_{self.giveback:g}" if self.giveback else ""
        amt = "" if self.fraction == 1 else {0.5: "h", 0.25: "q"}[self.fraction]
        return f"{self.kind}{self.level:g}{more}{amt}"

    @property
    def label(self):
        if self.kind == "H":
            return LABELS["H"]
        amt = {1: "전량", 0.5: "절반", 0.25: "25%"}[self.fraction]
        level = f"+{self.level:g}%"
        if self.kind == "V":
            level = f"{self.level:g}배"
        if self.kind in {"T", "P"}:
            level += f" 후 −{self.giveback:g}%"
        if self.kind == "D":
            return f"{level}·+{self.giveback:g}% 절반씩"
        if self.kind == "A":
            level += f" → +{self.giveback:g}%"
        return f"{LABELS[self.kind]} {level} {amt}"

    @property
    def stages(self):
        return 2 if self.kind == "D" else 1

    def terms(self, basis, scale, prev, risk, age, done):
        assert self.kind in LIMIT and done < self.stages
        anchor = basis
        level = self.level
        if self.kind == "V":
            assert isfinite(risk) and risk > 0
            level = max(1.0, min(12.0, 100 * risk * self.level))
        elif self.kind == "R" and isfinite(prev):
            anchor = max(basis, prev)
        elif (self.kind == "D" and done) or (self.kind == "A" and age > 0):
            level = self.giveback
        amount = (1.0 if done else 0.5) if self.kind == "D" else self.fraction
        return limit_price(anchor, level, scale), amount

    def close_signal(self, lot, price, day):
        return self.kind in ("C", "T") and next_close_action(self, lot, price, day)

    def protection(self, lot, scale):
        if lot.peak < lot.basis * (1 + self.level / 100):
            return 0.0
        return floor(lot.peak * (1 - self.giveback / 100) * 100 / scale + 1e-8) / 100

    def describe(self):
        return dict(
            rule=self.name,
            kind=self.kind,
            family=LABELS[self.kind],
            label=self.label,
            level=self.level,
            second=self.giveback,
            fraction=self.fraction,
        )


def grid():
    yield Exit()
    for level, f in product(SINGLE, (0.25, 0.5, 1.0)):
        yield Exit("L", level, f)
    for level, f in product((1, 2, 3, 5, 8), FRACTIONS):
        yield Exit("K", level, f)
    for a, b in TWO:
        yield Exit("D", a, 0.5, b)
    for a, f in product((1, 2, 3, 4, 5, 6, 8, 10), FRACTIONS):
        yield Exit("C", a, f)
    for k in ("T", "P"):
        for x, y, f in product((2, 3, 5, 8), (1, 2, 3), FRACTIONS if k == "T" else (1.0,)):
            yield Exit(k, x, f, y)
    for level, f in product((0.5, 0.75, 1, 1.25, 1.5, 2), FRACTIONS):
        yield Exit("V", level, f)
    for level, f in product((1, 2, 3, 5, 8), FRACTIONS):
        yield Exit("R", level, f)
    for (a, b), f in product(((3, 1), (4, 2), (5, 2), (8, 3)), FRACTIONS):
        yield Exit("A", a, f, b)
    for level, f in product((1, 2, 3, 5), FRACTIONS):
        yield Exit("W", level, f)


RULES = {x.name: x for x in grid()}
BENCH = "hold"
MAIN = "L3h"
FIXED = (
    "hold",
    "L1",
    "L2",
    "L3h",
    "L3",
    "L5",
    "L8",
    "D2_4h",
    "C3",
    "T3_1",
    "P3_1",
    "V1",
    "A5_2",
    "R3",
    "K3",
    "W3",
)
assert len(RULES) == len(list(grid())) == 149 and set(FIXED) <= RULES.keys()
assert len(src.SPECS) == 3
