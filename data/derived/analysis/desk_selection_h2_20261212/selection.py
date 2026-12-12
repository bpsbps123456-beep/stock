"""Only prior-session information enters a ranking. No production configuration is changed."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PREV = HERE.parent / "defense_h2_20261212"
EXIT = HERE.parent / "desk_exit_h2_20261212"
WORK = Path(tempfile.gettempdir()) / "gbrc_selection_h2_20261212"
sys.path[:0] = [str(ROOT), str(EXIT), str(PREV)]

from gbrc import manifest  # noqa: E402
from market import Market, Attack, FUNDS  # noqa: E402
from collect import S, config  # noqa: E402
from engine import run  # noqa: E402
from scores import Liquid, industry, row_rank, rank_order, make_plan  # noqa: E402

LOCK = HERE / "inputs_manifest.json"
GEN = 14
NAMES = (
    "rv",
    "pulse",
    "surprise",
    "repeat",
    "strong",
    "dip",
    "recover",
    "sleep",
    "liquid",
    "snap",
    "unique",
    "trend",
    "shield",
    "learn",
)
POOLS = ("large", "broad")
SIZES = (*range(1, 13), 14, 15, 20, 21, 25, 28, 35, 40)
FUND_SIZES = (3, 5, 7, 10, 12)
CORE = ("reset", "buffer", "five")
EXTRA = ("fixed", "free", "risk", "decor")
FUND_SIGNALS = ("res60", "vol63", "down60", "quiet20", "rev5")
BOOKS = ("all", "switch", "fund")
PERIODS = ("H2", "Q3", "Q4", "Nov+", "Dec")
WINDOWS = (*PERIODS, "Jul", "Aug", "Sep", "Oct", "Nov", "Sep+", "Oct13", "Nov20", "Dec8+")


def save(name, rows):
    f = pd.DataFrame(rows)
    f.to_csv(HERE / (name + ".csv"), index=False, lineterminator="\n", float_format="%.11g")
    return f


def dump(name, obj):
    (HERE / (name + ".json")).write_bytes(
        (json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1) + "\n").encode()
    )


def table(name):
    return pd.read_csv(HERE / (name + ".csv"), float_precision="round_trip")


def load(name):
    return json.loads((HERE / (name + ".json")).read_text(encoding="utf8"))


def seal(file, paths, provider):
    if not file.exists():
        for item in paths:
            assert item.resolve().is_relative_to(ROOT)
        manifest.write(file, paths, provider=provider)
        file.write_bytes(file.read_bytes().replace(b"\r\n", b"\n"))
    data = manifest.verify(file)
    assert {str((ROOT / e["path"]).resolve()) for e in data["files"]} == {
        str(p.resolve()) for p in paths
    }
    return manifest.sha12(data)


def lock(create=False):
    if not create and not LOCK.exists():
        raise FileNotFoundError(LOCK)
    inputs = [
        HERE / "BRIEF.md",
        PREV / "engine.py",
        PREV / "scores.py",
        EXIT / "market.py",
        EXIT / "collect.py",
        PREV / "inputs_manifest.json",
        EXIT / "daily_manifest.json",
        EXIT / "stress.csv",
        PREV / "paper" / "2026-12-14" / "observation.json",
    ]
    for child in [PREV / "inputs_manifest.json", EXIT / "daily_manifest.json"]:
        for f in manifest.verify(child)["files"]:
            inputs.append(ROOT / f["path"])
    return seal(
        LOCK,
        inputs,
        "H2 2026 US selection. Frozen June constituents, daily SIP prices, FX, pre-open fund holdings and previous benchmarks.",
    )


def setup():
    digest = lock()
    assert config.RULE == dict(
        score="res", lookback=60, n=7, buffer=5, stock_cap=0.25, sector_cap=0.6, semis_cap=0.5
    )
    p = Market(daily_only=True)
    assert (p.n, int(p.large.sum()), p.t - p.july) == (897, 503, 115)
    assert p.days[p.july] == "2026-07-01" and p.days[-1] == "2026-12-11"
    p.digest = digest
    p.windows.update({k: p.months[m] for m, k in enumerate(("Jul", "Aug", "Sep", "Oct", "Nov"), 7)})
    p.windows["Oct13"] = (p.days.get_loc("2026-10-13"), p.t)
    p.windows["Nov20"] = (p.days.get_loc("2026-11-20"), p.t)
    return p


@dataclass(frozen=True)
class Spec:
    role: str
    pool: str
    score: str
    rule: str
    n: int
    style: str = "eq"

    @property
    def name(self):
        return ".".join([self.role, self.pool, self.score, self.rule, str(self.n), self.style])

    @property
    def family(self):
        return ".".join([self.role, self.pool, self.score, self.rule, self.style])

    @property
    def phases(self):
        return 5 if self.rule in ("five", "weekly") else 1

    def resize(self, n):
        return Spec(self.role, self.pool, self.score, self.rule, n, self.style)

    def key(self):
        if self.rule == "fixed":
            if self.n == 7:
                return Spec(self.role, self.pool, self.score, "buffer", self.n)
            if self.n >= 35:
                return Spec(self.role, self.pool, self.score, "reset", self.n)
        return self

    @staticmethod
    def parse(label):
        a, b, c, d, e, f = label.split(".")
        return Spec(a, b, c, d, int(e), f)


def configs():
    for k in product(BOOKS[:2], POOLS, NAMES, CORE, SIZES):
        yield Spec(*k)
    for role, kind, n in product(BOOKS[:2], EXTRA, SIZES):
        a = Spec(role, "large", "rv", kind, n)
        if a.key() == a:
            yield a
    for f, k, r, n, w in product(
        FUNDS, FUND_SIGNALS, ("daily", "weekly"), FUND_SIZES, ("eq", "nav")
    ):
        yield Spec("fund", f, k, r, n, w)


def volumes(n=7, role="all", rule="fixed"):
    return Spec(role, "large", "rv", rule, n).key()


def online(p, features, ok):
    """Cross-sectional ridge. Features at close s, labels observable at open s+2 at the earliest."""
    x = np.stack(features, axis=2)
    out = np.full((p.t, p.n), np.nan)
    coef = np.zeros((p.t, len(features)))
    stats_x, stats_y = [], []
    for i in range(p.july - 1, p.t):
        s = i - 2
        if s >= p.july - 1:
            valid = ok[s]
            chosen = np.flatnonzero(valid)
            op = p.op[s + 1, chosen]
            mat = p.maturity[s + 2, chosen]
            # An unavailable purchase retains USD. No label can depend on subsequent days.
            y = np.zeros(len(chosen))
            trade = np.isfinite(op)
            assert np.isfinite(mat[trade]).all()
            y[trade] = mat[trade] / op[trade] - 1
            y = pd.Series(np.round(y, 11)).rank(pct=True).to_numpy()
            y = y - y.mean()
            design = x[s, valid]
            design = design - design.mean(axis=0)
            stats_x.append(design.T @ design / len(design))
            stats_y.append(design.T @ y / len(design))
        if len(stats_x) < 10:
            coef[i, 0] = 1.0
        else:
            cov = np.mean(stats_x[-40:], axis=0)
            coef[i] = np.linalg.solve(
                cov + 0.05 * np.eye(len(features)), np.mean(stats_y[-40:], axis=0)
            )
        out[i, ok[i]] = x[i, ok[i]] @ coef[i]
    return row_rank(out, ok), coef


class Features(Liquid):
    def __init__(self, p):
        super().__init__(p)
        c, r, v = self.price, self.ret, self.volume
        op = pd.DataFrame(p.op[:, : p.n])
        gap = op / c.shift() - 1
        session = c / op - 1
        r5 = c / c.shift(5) - 1
        spy = pd.Series(p.cl[:, p.id["SPY"]]).pct_change(fill_method=None)
        # Data before July warm indicators only. No learned return labels before July.
        pulse = v.rolling(3).mean() / v.shift(3).rolling(60).mean()
        lv = np.log(v.where(v > 0))
        log_sd = lv.shift().rolling(63).std().clip(lower=0.05)
        surprise = (lv - lv.shift().rolling(63).mean()) / log_sd
        worst_gap = (gap.clip(upper=0) ** 2).rolling(20).mean() ** 0.5
        down = (r.clip(upper=0) ** 2).rolling(60).mean() ** 0.5
        down_excess = r.sub(spy, axis=0).mul(spy.lt(0), axis=0).rolling(60).sum()
        trend = np.log(c.shift(5) / c.shift(60)) / r.shift(5).rolling(55).std().clip(lower=0.001)
        self.scores = {}
        self.weights = {}
        self.orders = {}
        self.z = np.zeros((p.t, p.n, 60))
        history = np.lib.stride_tricks.sliding_window_view(r.to_numpy(), 60, axis=0)
        history = history - history.mean(axis=2, keepdims=True)
        self.z[59:] = history / np.maximum(1e-12, np.linalg.norm(history, axis=2, keepdims=True))
        for pool in POOLS:
            mask = (
                (p.raw[:, : p.n] >= 10)
                & (self.med20 >= 50_000_000)
                & (self.risk >= 0.006)
                & r.rolling(60).count().eq(60).to_numpy()
                & np.isfinite(self.rv)
            )
            if pool == "large":
                mask &= p.large
            ok = self.valid & mask

            def q(y):
                return row_rank(y, ok)

            rv = q(self.rv)
            sr = industry(r5.to_numpy(), mask, p.sector) - r5.to_numpy()
            rel = np.log(np.where(mask, self.rv, np.nan))
            vs = rel - industry(rel, mask, p.sector)
            repeat = (
                pd.DataFrame(row_rank(self.rv, mask)).rolling(3, min_periods=1).median().to_numpy()
            )
            # Rare zero-transaction prior volume can make the log score unavailable.
            raw = {
                "rv": rv,
                "pulse": q(pulse),
                "surprise": q(surprise),
                "repeat": q(repeat),
                "strong": q(2 * rv + q(session)),
                "dip": q(2 * rv + q(-session)),
                "recover": q(2 * rv + (q(-gap) + q(session)) / 2),
                "sleep": q(2 * rv + q(-worst_gap)),
                "liquid": q(2 * rv + (q(self.med20) + q(-self.risk)) / 2),
                "snap": q(sr),
                "unique": q(vs),
                "trend": q(trend),
                "shield": q(q(down_excess) + q(-down)),
            }
            for k, z in raw.items():
                if not np.isfinite(z[ok]).all():
                    raise ValueError((pool, k, int((~np.isfinite(z[ok])).sum())))
            raw["learn"], self.weights[pool] = online(p, list(raw.values()), ok)
            assert tuple(raw) == NAMES
            for k, z in raw.items():
                self.scores[pool, k] = z
                self.orders[pool, k] = rank_order(z).astype(np.int32)
        np.testing.assert_allclose(
            self.scores["large", "rv"], p.scores, atol=0, rtol=0, equal_nan=True
        )
        self.sectors = p.sector.tolist()
        self.issuers = p.issuer.tolist()
        self.ordered = {
            (f, k): [
                row[np.isfinite(arr[i, row])].tolist() for i, row in enumerate(self.orders[f, k])
            ]
            for (f, k), arr in self.scores.items()
        }
        self.independent = {}
        self.attack = None
        self.fund_cache = {}
        self.correlations = {}

    def fill(self, i, spec, held):
        order = self.ordered[spec.pool, spec.score][i]
        n = spec.n
        cap = n if spec.rule == "free" else (n + 3) // 4
        buffer = (
            35
            if spec.rule == "fixed" and n < 35
            else 5 * n
            if spec.rule in ("buffer", "risk", "decor")
            else 0
        )
        sel, counts, issuers = [], defaultdict(int), set()

        def add(j):
            fund = self.issuers[j]
            sector = self.sectors[j]
            if fund in issuers or counts[sector] >= cap:
                return False
            issuers.add(fund)
            counts[sector] += 1
            sel.append(j)
            return True

        if held and buffer:
            old = set(held)
            for j in order[:buffer]:
                if j in old:
                    add(j)
                if len(sel) == n:
                    break
        pending = []
        if len(sel) < n:
            for j in order:
                if self.issuers[j] in issuers or counts[self.sectors[j]] >= cap:
                    continue
                if spec.rule == "decor" and sel and self.correlated(i, j, sel):
                    pending.append(j)
                    continue
                add(j)
                if len(sel) == n:
                    break
        if len(sel) < n:
            for j in pending:
                add(j)
                if len(sel) == n:
                    break
        assert len(sel) == n
        return tuple(sorted(sel))

    def correlated(self, i, j, sel):
        cache = self.correlations.setdefault(i, {})
        for k in sel:
            label = (min(j, k), max(j, k))
            if label not in cache:
                cache[label] = bool(self.z[i, j] @ self.z[i, k] > 0.65)
            if cache[label]:
                return True
        return False

    def allocation(self, t, names, spec):
        n = len(names)
        if spec.rule != "risk":
            return {j: 1 / n for j in names}
        weights = 1 / self.risk[t, list(names)]
        return cap_budget(names, weights, 2 / n)

    def plan(self, spec, phase=0, start=None):
        p = self.p
        if spec.role == "fund":
            return self.fund_plan(spec, phase, start)
        assert 0 <= phase < spec.phases
        switched = spec.role == "switch"
        orders = p.attack.copy() if switched and start is None else {}
        start = p.july if start is None else start
        if switched and not orders:
            orders = {i: w for i, w in p.attack.items() if i >= start}
            if not p.off[start] and start not in orders:
                carry = run(p, p.attack, detail=True)
                orders[start] = carry.holdings[start - 1]
        held = ()
        for i in range(start, p.t):
            if switched and not p.off[i]:
                held = ()
                continue
            if held and spec.rule == "five" and (i - p.july) % 5 != phase:
                continue
            selected = self.fill(i - 1, spec, held)
            if selected != held or spec.rule == "five":
                orders[i] = self.allocation(i - 1, selected, spec)
            held = selected
        return orders

    def fund_plan(self, spec, phase, start=None):
        p = self.p
        if self.attack is None:
            self.attack = Attack(p)
            assert self.attack.check()[0] == 504
        a = self.attack
        assert 0 <= phase < spec.phases
        f, score, n = spec.pool, spec.score, spec.n
        carry = score == "res60" and n == 7 and start is None
        start = p.initial if start is None else start
        sel = a.inherited[f].copy() if carry else set()
        orders = {}
        for i in range(start, p.t):
            if i != start and spec.rule == "weekly" and a.phase[i] != phase:
                continue
            ranked = a.ranked(f, score, i)
            order = [z["key"] for z in ranked]
            keep = [k for k in order[: n + 5] if k in sel][:n]
            full = keep + [k for k in order if k not in keep]
            chosen = full[:n]
            if n == 7:
                assert chosen == S.select(ranked, set(sel))
            assert len(chosen) == n
            names = frozenset(chosen)
            if spec.rule == "weekly" or sel != names or not orders:
                cache = (i, f, tuple(chosen), spec.style)
                if cache not in self.fund_cache:
                    weights = {k: a.nav[f, i][k] if spec.style == "nav" else 1.0 for k in chosen}
                    total = sum(weights.values())
                    w = S.project_caps({k: v / total for k, v in weights.items()}, a.sector)
                    self.fund_cache[cache] = {p.id[a.key[k]]: round(v, 14) for k, v in w.items()}
                orders[i] = self.fund_cache[cache]
            sel = names
        return orders


def cap_budget(names, weights, bound):
    w = np.array(weights, float)
    fixed = np.zeros_like(w, dtype=bool)
    for _ in names:
        w[~fixed] *= (1 - w[fixed].sum()) / w[~fixed].sum()
        if np.max(w) <= bound + 1e-12:
            break
        fixed |= w > bound
        w[fixed] = bound
    assert abs(w.sum() - 1) < 1e-10 and max(w) <= bound + 1e-10
    return dict(zip(names, w.tolist()))


if __name__ == "__main__":
    print("locked", lock(create="--lock" in sys.argv), flush=True)
    p = setup()
    x = Features(p)
    assert len(set(configs())) == 3814
    for role in BOOKS[:2]:
        baseline = make_plan(p, p.scores, switched=role == "switch")
        assert x.plan(volumes(7, role)) == baseline
    w = x.fund_plan(Spec("fund", "TIME", "res60", "weekly", 7, "nav"), 0)
    control = x.attack.plan("TIME.res60.nav")
    assert w.keys() == control.keys()
    print(
        "fund maximum difference", max(abs(w[t][j] - v) for t in w for j, v in control[t].items())
    )
    print("prior timing and 7-name selections match")
