"""Generation 17. Membership is determined strictly from completed sessions."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import json
import sys

import pandas as pd

OUT = Path(__file__).resolve().parent
PAIR = OUT.parent / "desk_time_volume_5_20261213"
PRIOR = OUT.parent / "desk_selection_h2_20261212"
sys.path[:0] = [str(PAIR), str(PRIOR)]
import compare as pair  # noqa: E402
from selection import ROOT, manifest, seal, cap_budget  # noqa: E402

BANDS = (15, 25, 35, 50, 75)
LIMITS = (1, 2, 3, 5)
POLICIES = (
    "day",
    "step2",
    "step3",
    "step5",
    "batch2",
    "batch3",
    "batch4",
    "miss2",
    "age2",
    "age3",
    "up",
    "down",
)
WEIGHTS = ("inv", "eq", "keep")
CLOCKS = pair.CLOCKS
LOCK = OUT / "inputs_manifest.json"
CORE = OUT / "core_manifest.json"
EXTRA = OUT / "extra_quotes.csv"
TOL = 1e-9


def save(key, rows):
    f = pd.DataFrame(rows)
    f.to_csv(OUT / f"{key}.csv", index=False, lineterminator="\n", float_format="%.12g")
    return f


def table(key):
    return pd.read_csv(OUT / f"{key}.csv", float_precision="round_trip")


def dump(key, obj):
    (OUT / f"{key}.json").write_bytes(
        (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    )


def read(key):
    return json.loads((OUT / f"{key}.json").read_bytes())


def core_lock(create=False):
    if not CORE.exists() and not create:
        raise FileNotFoundError(CORE)
    assert pair.lock() == "c270fe9e6176"
    files = {ROOT / r["path"] for r in manifest.verify(pair.LOCK)["files"]}
    files.update(
        [
            pair.LOCK,
            EXTRA,
            OUT / "BRIEF.md",
            PRIOR / "cap_daily.csv",
            PRIOR / "forward.py",
            PRIOR / "secondary.py",
        ]
    )
    files.update(PAIR / name for name in ("compare.py", "summary.csv", "paths.csv", "ledger.csv"))
    return seal(
        CORE,
        files,
        "2026 H2. Frozen ranking, daily US bars, corporate actions, FX, prior ledgers, SIP bid/ask and additional non-overlapping observations for 720 turnover variants.",
    )


def lock(create=False):
    if not LOCK.exists() and not create:
        raise FileNotFoundError(LOCK)
    assert core_lock() == "95e6e81c0f29"
    files = {ROOT / item["path"] for item in manifest.verify(CORE)["files"]}
    return seal(
        LOCK,
        files | {CORE, OUT / "after_cancel.csv"},
        "Core and delayed sales on July 30 after July 23 quote cancellation. All missing prior quotes preserved.",
    )


def panel():
    lock()
    p = pair.load_market()
    extra = pd.concat([table("extra_quotes"), table("after_cancel")], ignore_index=True)
    assert not extra.duplicated(["day", "symbol", "minute"]).any()
    for r in extra.itertuples():
        i, j, m = p.days.get_loc(r.day), p.id[r.symbol], r.minute
        assert m in CLOCKS and j not in p.quotes[m][i] and (i, j) not in p.blank[m]
        if pd.isna(r.bid):
            assert pd.isna(r.ask) and pd.isna(r.delay)
            p.blank[m].add((i, j))
        else:
            assert 0 < r.bid <= r.ask and 0 <= r.delay < 240 and p.scale[i, j] > 0
            p.quotes[m][i][j] = (r.bid * p.scale[i, j], r.ask * p.scale[i, j])
    return p


@dataclass(frozen=True)
class Spec:
    policy: str = "day"
    band: int = 25
    limit: int = 5
    weight: str = "inv"

    def __post_init__(self):
        assert (
            self.policy in POLICIES
            and self.band in BANDS
            and self.limit in LIMITS
            and self.weight in WEIGHTS
        )

    @property
    def phases(self):
        return int(self.policy[-1]) if self.policy.startswith("step") else 1

    @property
    def name(self):
        return f"{self.policy}.{self.band}.{self.limit}.{self.weight}"

    @classmethod
    def parse(cls, s):
        policy, band, limit, weight = s.split(".")
        return cls(policy, int(band), int(limit), weight)


BASE = Spec()
MAIN = Spec(limit=2)
KEEP = Spec(limit=2, weight="keep")


def grid(weights=WEIGHTS):
    return [Spec(*c) for c in product(POLICIES, BANDS, LIMITS, weights)]


class Selector:
    def __init__(self, x, exclude=()):
        self.x = x
        self.p = x.p
        self.exclude = set(exclude)
        records = x.ordered["large", "rv"]
        self.orders = [
            [j for j in row if j not in self.exclude] if row is not None else [] for row in records
        ]
        self.ranks = [{j: k for k, j in enumerate(row, 1)} for row in self.orders]
        self.cache = {}

    def step(self, a, i, entered):
        """Return a sorted target set for session i, including never-filled names."""
        k, x = i - 1, self.x
        ranks = self.ranks[k]
        pin = set()
        if entered:
            valid = sorted(entered.keys() & ranks.keys(), key=ranks.__getitem__)
            pin = {j for j in valid if ranks[j] <= a.band}
            rule = a.policy
            if rule.startswith("batch"):
                trigger = getattr(a, "trigger", a.band)
                outside = len(entered) - sum(ranks[j] <= trigger for j in valid)
                if outside < int(rule[-1]):
                    pin.update(valid)
            elif rule.startswith("age"):
                pin.update(j for j in valid if i - entered[j] < int(rule[-1]))
            elif rule == "miss2":
                pin.update(j for j in valid if self.ranks[k - 1].get(j, 10**6) <= a.band)
            elif rule in ("up", "down"):
                sign = 1 if rule == "up" else -1
                pin.update(j for j in valid if sign * (self.p.cl[k, j] - self.p.cl[k - 1, j]) > 0)
            for j in valid:
                if len(pin) >= 5 - a.limit:
                    break
                pin.add(j)
        if len(pin) < 5:
            issuers = {x.issuers[j] for j in pin}
            sectors = [x.sectors[j] for j in pin]
            for j in self.orders[k]:
                if x.issuers[j] in issuers or sectors.count(x.sectors[j]) >= 2:
                    continue
                sectors.append(x.sectors[j])
                issuers.add(x.issuers[j])
                pin.add(j)
                if len(pin) == 5:
                    break
        assert len(pin) == 5
        return tuple(sorted(pin))

    def members(self, a, phase=0, start=None, stop=None, switch=False):
        p = self.p
        first = p.july if start is None else start
        assert 0 <= phase < a.phases
        orders, entered = {}, {}
        for i in range(first, p.t if stop is None else stop):
            if switch and not p.off[i]:
                entered = {}
                continue
            if entered and (i - p.july) % a.phases != phase:
                continue
            new = self.step(a, i, entered)
            if tuple(entered) != new:
                orders[i] = new
                entered = {j: entered.get(j, i) for j in new}
        return orders

    def budget(self, i, names, style="inv"):
        key = (i, names, style == "eq")
        if key not in self.cache:
            z = (
                {j: 1 / 5 for j in names}
                if style == "eq"
                else cap_budget(names, 1 / self.x.risk[i - 1, list(names)], 0.25)
            )
            self.cache[key] = z
        return self.cache[key]

    def plan(self, a, phase=0, start=None, stop=None, switch=False):
        assert not switch or start is None
        orders = self.p.attack.copy() if switch else {}
        for i, row in self.members(a, phase, start, stop, switch).items():
            orders[i] = self.budget(i, row, a.weight)
        return dict(sorted(orders.items()))
