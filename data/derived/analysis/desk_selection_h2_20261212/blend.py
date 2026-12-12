"""Generation 15. Rank fusion, breadth and explicit replacement budgets."""

from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from itertools import product
from collections import Counter
import sys

import numpy as np
import pandas as pd

from selection import HERE, LOCK, Features, cap_budget, dump, load, save, seal, setup, table
from experiment import summary, spans, ROLL, independent, splice
from gbrc import overfit
from engine import run

FOLLOW = HERE / "follow_manifest.json"
ROLES = ("all", "switch")
N = (5, 6, 7, 8, 9, 10, 12, 14)
COMBOS = ("alternate", "pair", "triple", "vote", "multi")
GEN = 15


def lock(create=False):
    if not create and not FOLLOW.exists():
        raise FileNotFoundError(FOLLOW)
    return seal(
        FOLLOW,
        [
            LOCK,
            HERE / "FOLLOWUP.md",
            HERE / "daily.csv",
            HERE / "grid.csv",
            HERE / "picks.json",
            HERE / "selection.py",
            HERE / "experiment.py",
        ],
        "Generation 15. Follow-up chosen with knowledge of the Gen 14 results, no new test period.",
    )


@dataclass(frozen=True)
class Blend:
    role: str = "all"
    method: str = "alternate"
    limit: int = 2
    n: int = 7
    style: str = "eq"

    @property
    def name(self):
        return ".".join(map(str, (self.role, self.method, self.limit, self.n, self.style)))

    @staticmethod
    def parse(k):
        role, method, limit, n, style = k.split(".")
        return Blend(role, method, int(limit), int(n), style)

    @property
    def neighbors(self):
        i = N.index(self.n)
        return [replace(self, n=h).name for h in N[i - 1 : i + 2]]


def grid():
    return (Blend(*z) for z in product(ROLES, COMBOS, (0, 1, 2), (*N, 0), ("eq", "risk")))


def fuse(lists):
    """Interleave taking the next unseen name from each list. All ties by symbol."""
    left, right = iter(lists[0]), iter(lists[2])
    seen = set()
    out = []
    for i in range(len(lists[0])):
        v = next(k for k in (left if i % 2 == 0 else right) if k not in seen)
        seen.add(v)
        out.append(v)
    ranks = np.empty((5, len(out)), int)
    ids = np.array(sorted(out))
    for row, a in zip(ranks, lists):
        assert set(a) == seen
        row[np.searchsorted(ids, a)] = np.arange(1, len(ids) + 1)
    points = 1.0 / (7 + ranks)

    def order(score):
        return ids[np.argsort(-np.round(score, 12), kind="stable")].tolist()

    return dict(
        alternate=out,
        pair=order(points[:2].sum(axis=0)),
        triple=order(points[:3].sum(axis=0)),
        vote=order(-np.sort(ranks[:3], axis=0)[1]),
        multi=order(points.sum(axis=0)),
    )


class Blended:
    def __init__(self, x):
        self.x, self.p = x, x.p
        p = x.p
        self.orders = {}
        self.inverse = {}
        self.size = {}
        rates = []
        self.breadth = []
        for i in range(p.july - 1, p.t):
            signals = [
                x.ordered["large", k][i] for k in ("rv", "pulse", "repeat", "surprise", "unique")
            ]
            f = fuse(signals)
            for k, z in f.items():
                self.orders[k, i] = z
                self.inverse[k, i] = {j: r for r, j in enumerate(z, 1)}
            rate = float(np.mean(x.rv[i, signals[0]] >= 2))
            baseline = float(np.median(rates[-20:])) if len(rates) >= 20 else None
            size = 7
            if baseline:
                size = 5 if rate < 0.75 * baseline else 10 if rate >= 1.5 * baseline else 7
            self.size[i] = size
            self.breadth.append(
                dict(
                    signal=p.days[i],
                    fraction=rate,
                    reference=baseline,
                    n=size,
                    eligible=len(signals[0]),
                )
            )
            rates.append(rate)

    def fill(self, i, a, held):
        x = self.x
        n = a.n or self.size[i]
        cap = (n + 3) // 4
        rank = self.inverse[a.method, i]
        selected, groups, issuers = [], Counter(), set()

        def add(j):
            sector = x.sectors[j]
            issuer = x.issuers[j]
            if issuer not in issuers and groups[sector] < cap:
                selected.append(j)
                groups[sector] += 1
                issuers.add(issuer)

        floor = max(0, min(len(held), n) - a.limit) if a.limit else 0
        for j in sorted((j for j in held if j in rank), key=rank.get):
            if len(selected) == n or (rank[j] > 35 and len(selected) >= floor):
                break
            add(j)
        if len(selected) < n:
            for j in self.orders[a.method, i]:
                add(j)
                if len(selected) == n:
                    break
        assert len(selected) == n
        return tuple(sorted(selected))

    def plan(self, a, start=None):
        p, x = self.p, self.x
        gate = a.role == "switch"
        first = p.july if start is None else start
        out = {}
        if gate:
            out = {i: w for i, w in p.attack.items() if start is None or i >= first}
            if start is not None and first not in out and not p.off[first]:
                out[first] = run(p, p.attack, detail=True).holdings[first - 1]
        held = ()
        for i in range(first, p.t):
            if gate and not p.off[i]:
                held = ()
                continue
            next_set = self.fill(i - 1, a, held)
            if held == next_set:
                continue
            n = len(next_set)
            w = {j: 1 / n for j in next_set}
            if a.style == "risk":
                w = cap_budget(
                    next_set, 1 / x.risk[i - 1, list(next_set)], min(0.25, 0.5 / ((n + 3) // 4))
                )
            assert max(w.values()) <= 0.25 + 1e-10
            if a.style == "risk":
                assert (
                    max(
                        sum(w[j] for j in w if x.sectors[j] == s) for s in {x.sectors[k] for k in w}
                    )
                    <= 0.5 + 1e-10
                )
            out[i] = w
            held = next_set
        return out


def choose(frame, k):
    s = frame[k + "_score"].to_dict()
    t = frame[k + "_turn"].to_dict()
    peers = {key: a.neighbors for key in s if (a := Blend.parse(key)).n in N[1:-1]}

    def criterion(a):
        return (-round(min(s[b] for b in peers[a]), 12), round(t[a], 12), a)

    win = min(peers, key=criterion)
    raw = min(s, key=lambda a: (-round(s[a], 12), round(t[a], 12), a))
    return dict(
        chosen=win,
        neighbors=peers[win],
        score=min(s[b] for b in peers[win]),
        values=[s[b] for b in peers[win]],
        eligible=len(peers),
        raw=raw,
    )


def strategies():
    picks = load("blend_picks")
    result = {}
    for role in ROLES:
        for n in (*N, 0):
            result[f"{role}_alt{n}"] = Blend(role, n=n)
        for n in (5, 6, 7, 8, 0):
            result[f"{role}_altRisk{n}"] = Blend(role, n=n, style="risk")
        for k in (0, 1):
            result[f"{role}_limit{k}"] = Blend(role, limit=k)
        for k in COMBOS[1:]:
            result[f"{role}_{k}"] = Blend(role, k)
        result[role + "_bq3"] = Blend.parse(picks[role]["Q3"]["chosen"])
        # Diagnostic only. These configurations became interesting after the grid.
        for n in (*N, 0):
            result[f"{role}_pairRisk{n}"] = Blend(role, "pair", 2, n, "risk")
        result[role + "_pairEq6"] = Blend(role, "pair", 2, 6, "eq")
        result[role + "_pairOne6"] = Blend(role, "pair", 1, 6, "risk")
        result[role + "_pairFree6"] = Blend(role, "pair", 0, 6, "risk")
        result[role + "_tripleFree5"] = Blend(role, "triple", 0, 5, "risk")
        result[role + "_tripleFree6"] = Blend(role, "triple", 0, 6, "risk")
    return result


def focused(b, with_starts=False):
    lock()
    p = b.p
    picks = load("blend_picks")
    plans = {}
    for tag, a in strategies().items():
        plans[tag, 0, 0] = b.plan(a)
        if with_starts and tag in (
            "all_alt5",
            "all_alt6",
            "all_alt7",
            "all_alt8",
            "all_alt0",
            "all_altRisk7",
            "all_bq3",
            "switch_bq3",
            "switch_alt7",
            "all_pair",
            "all_triple",
            "all_vote",
            "all_multi",
            "all_pairRisk5",
            "all_pairRisk6",
            "all_pairRisk7",
            "all_pairRisk8",
            "all_pairRisk0",
            "all_pairEq6",
            "all_pairOne6",
            "all_pairFree6",
            "all_tripleFree5",
            "all_tripleFree6",
        ):
            for start in independent(p):
                plans[tag, start, 0] = b.plan(a, start=start)
    for role in ROLES:
        schedule = {}
        for m in ROLL:
            a = Blend.parse(picks[role][f"fit{m}"]["chosen"])
            schedule[m] = (a.name, b.plan(a))
        plans[role + "_broll", 0, 0] = splice(p, schedule)
    return plans


def experiment(b):
    p = b.p
    rows, series = [], {}
    for a in grid():
        row = dict(name=a.name, **asdict(a))
        series[a.name] = summary(row, [run(p, b.plan(a))], p, [])
        rows.append(row)
    assert len(series) == len(rows) == 540
    daily = pd.DataFrame(series, index=p.days[p.july :])
    common = table("daily").set_index("day")
    assert common.index.equals(daily.index)
    frame = pd.DataFrame(rows).set_index("name")
    picks = {}
    for k in ROLES:
        picks[k] = {
            m: choose(frame[frame.role == k], m)
            for m in spans(p)
            if m.startswith("fit") or m in ("Q3", "Q4")
        }
        print(k, [z["chosen"] for m, z in picks[k].items() if m != "Q4"])
    checks = {}
    for label, data in {
        "total": pd.concat([common, daily], axis=1),
        "blend": daily,
        **{k: daily.loc[:, frame.index[frame.role == k]] for k in ROLES},
    }.items():
        role = "switch" if label == "switch" else "all"
        for policy, name in [
            ("primary", Blend(role).name),
            ("selected", picks[role]["Q3"]["chosen"]),
        ]:
            matrix = data.to_numpy()
            if overfit.effective_trials(matrix) == 1:
                c = overfit.cscv_pbo(matrix)
                report = (
                    f"PBO {c['pbo']:.0%}(표본 밖 백분위 중앙 {c['median_oos_percentile']:.0%}, "
                    f"조합 {c['splits']}) · 유효 시행 1/{matrix.shape[1]} · DSR 산출 불가 · "
                    f"같은 창 탐색 {GEN}세대"
                )
                defense = matrix[p.off[p.july :]]
                if overfit.effective_trials(defense) > 1:
                    checks[label + "_off_" + policy] = dict(
                        name=name,
                        report=overfit.report_line(defense, data.columns.get_loc(name), GEN),
                    )
            else:
                report = overfit.report_line(matrix, data.columns.get_loc(name), GEN)
            checks[label + "_" + policy] = dict(name=name, report=report)
            print(label, policy, name, report, flush=True)
    save("blend", rows)
    save("blend_daily", daily.rename_axis("day").reset_index())
    save("breadth", b.breadth)
    dump("blend_picks", picks)
    dump("blend_bias", checks)


if __name__ == "__main__":
    p = setup()
    print("locked", lock(create="--lock" in sys.argv))
    experiment(Blended(Features(p)))
