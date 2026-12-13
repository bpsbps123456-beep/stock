"""Fixed universe ablation using the existing 5-name selection and account engines."""

from __future__ import annotations

from copy import copy
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
V = OUT.parent / "desk_volume_turnover_20261213"
sys.path.insert(0, str(V))
import turnover as t  # noqa: E402
import split as h  # noqa: E402
from robust import A as FOUR, KEYS  # noqa: E402
from selection import S, config, EXIT, cap_budget, ROOT, manifest, seal  # noqa: E402
from scores import Liquid  # noqa: E402
from gbrc.etf.flows import quantity_flows, BUY_KINDS  # noqa: E402

SNAPS = ROOT / "data/normalized/etf_holdings"
FUNDS = {"TIME": "456600", "KoAct": "2ETFQ1"}
BASELOCK = OUT / "core_manifest.json"
LOCK = OUT / "inputs_manifest.json"
PRIOR = {"base": t.BASE, "A": KEYS[1], "B": FOUR}
RULES = {
    **PRIOR,
    "reset": SimpleNamespace(policy="day", band=0, limit=5, weight="eq", phases=1),
    "down": SimpleNamespace(policy="day", band=10, limit=5, weight="eq", phases=1),
}


def save(label, rows):
    z = pd.DataFrame(rows)
    z.to_csv(OUT / (label + ".csv"), index=False, lineterminator="\n", float_format="%.12g")
    return z


def read(label):
    return pd.read_csv(OUT / (label + ".csv"), float_precision="round_trip")


def snapshots():
    return {
        fund: {
            p.name[:10]: p
            for p in sorted(SNAPS.glob("2026-*_" + code + ".json"))
            if "2026-06-01" <= p.name[:10] < "2026-12-11"
        }
        for fund, code in FUNDS.items()
    }


def core(create=False):
    if not BASELOCK.exists() and not create:
        raise FileNotFoundError(BASELOCK)
    assert h.lock() == "7426e2d1988f"
    files = {ROOT / a["path"] for a in manifest.verify(h.LOCK)["files"]}
    files.update(p for docs in snapshots().values() for p in docs.values())
    files.update(
        [
            h.LOCK,
            OUT / "BRIEF.md",
            EXIT / "membership.csv",
            EXIT / "signal_closes.csv",
            ROOT / "gbrc/etf/flows.py",
            ROOT / "gbrc/etf/market.py",
            ROOT / "desk/strategies.py",
            ROOT / "desk/config.py",
            ROOT / "watchlist.py",
        ]
    )
    files.update(
        V / k
        for k in [
            "turnover.py",
            "split.py",
            "ledger.py",
            "robust.py",
            "evidence.py",
            "sweep.py",
            "split_open.csv",
            "split_quote.csv",
            "split_lag.csv",
            "detail.csv",
        ]
    )
    return seal(
        BASELOCK,
        files,
        "19th H2 2026 diagnostic. Earlier daily locks, fund holdings and retrieval times, daily bars, FX and prior quotes. No choice by test returns.",
    )


def lock(create=False):
    if not LOCK.exists() and not create:
        raise FileNotFoundError(LOCK)
    core()
    files = {ROOT / a["path"] for a in manifest.verify(BASELOCK)["files"]}
    files.update([BASELOCK, OUT / "supplement.csv"])
    return seal(
        LOCK,
        files,
        "Same prior 503 US large caps, actual fund membership and two named funds. Plus missing historical two-sided SIP quotes at 5/15/25 minutes.",
    )


def fund_book(p):
    docs = {
        f: {d: json.loads(path.read_bytes()) for d, path in group.items()}
        for f, group in snapshots().items()
    }
    dates = list(docs["TIME"])
    assert dates == list(docs["KoAct"])
    for f in docs:
        assert all(x["fund_id"] == FUNDS[f] and x["as_of_date"] == d for d, x in docs[f].items())
    seen = [
        max(pd.Timestamp(docs[f][d]["retrieved_at"]).tz_convert("UTC") for f in FUNDS)
        for d in dates
    ]
    clock = config.market_calendar()
    prior = pd.read_csv(EXIT / "membership.csv")
    prior_sets = {(d, f): set(z.symbol) for (d, f), z in prior.groupby(["day", "fund"])}
    prior_dates = prior.groupby("day").pdf.first().to_dict()
    holdings = {}
    buys = {}

    def held(k, f):
        if (k, f) not in holdings:
            holdings[k, f] = {
                S.yahoo_ticker(key) for key, w in S.us_weights(docs[f][dates[k]]).items() if w > 0
            }
        return holdings[k, f]

    def added(k, span):
        if (k, span) not in buys:
            group = set()
            for f in FUNDS:
                z = quantity_flows([docs[f][d] for d in dates[k - span : k + 1]])
                assert z.common_estimated
                names = {
                    S.yahoo_ticker(S.research_key(e.code))
                    for e in z.flows.values()
                    if e.kind in BUY_KINDS
                }
                group.update(names & held(k, f))
            buys[k, span] = group
        return buys[k, span]

    books = {}
    logs = []
    for i in range(p.july, p.t):
        day = p.days[i]
        opening = clock.session_open(day)
        dated = max(k for k, d in enumerate(dates) if d < day)
        assert dates[dated] == prior_dates[day]
        for f in FUNDS:
            assert held(dated, f) == prior_sets[day, f], (
                day,
                f,
                held(dated, f) ^ prior_sets[day, f],
            )
        known = max((k for k in range(dated + 1) if seen[k] < opening), default=None)
        for clock_name, k in (("known", known), ("dated", dated)):
            if k is None:
                assert day == "2026-07-01" and clock_name == "known"
                continue
            assert dates[k] < day and (clock_name == "dated" or seen[k] < opening)
            z = {f: held(k, f) for f in FUNDS}
            z["fund"] = z["TIME"] | z["KoAct"]
            assert not z["fund"] - set(p.id), (day, z["fund"] - set(p.id))
            info = dict(
                clock=clock_name,
                day=day,
                pdf=dates[k],
                reference=dates[dated],
                stored=seen[k].isoformat(),
                opening=opening.isoformat(),
                earlier=k != dated,
            )
            for span in (5, 20):
                assert k >= span
                ok = max(seen[k - span : k + 1]) < opening
                info[f"valid{span}"] = ok
                info[f"from{span}"] = dates[k - span]
                if clock_name == "known" and ok:
                    z[f"buy{span}"] = added(k, span)
            books[clock_name, i] = {a: {p.id[s] for s in b} for a, b in z.items()}
            logs.append(info)
    assert all(
        "buy20" in books["known", i] and "buy5" in books["known", i] for i in range(p.first[9], p.t)
    )
    return books, logs


def designs():
    for clock in ("known", "dated"):
        for rule in PRIOR:
            for pool in ("large", "inside", "outside"):
                yield clock, "sector", pool, rule
        for rule in RULES:
            for pool in (
                ("fund", "plus", "TIME", "KoAct", "large", "buy5", "buy20")
                if clock == "known"
                else ("fund", "plus")
            ):
                yield clock, "plain", pool, rule
        if clock == "known":
            for rule in PRIOR:
                for pool in ("inside", "fund"):
                    yield clock, "global", pool, rule


class Basket(t.Selector):
    """Use Selector.step as-is. Unfilled slots are ignored and their budgets stay in USD."""

    def __init__(self, x, rank_rows):
        super().__init__(x)
        if rank_rows is not None:
            self.ranks = [
                {j: r for r, j in enumerate(all_ids, 1) if j in inside}
                for all_ids, inside in zip(rank_rows, self.ranks)
            ]
        # Filler IDs follow every real security and never enter future ranks or targets.
        self.last = len(x.p.tickers)
        for row in self.orders:
            row.extend(range(self.last, self.last + 5))

    def step(self, a, i, entered):
        picked = super().step(a, i, entered)
        return tuple(j for j in picked if j < self.last)

    def budget(self, i, names, style="inv"):
        if not names:
            return {}
        if len(names) == 5:
            return super().budget(i, names, style)
        money = len(names) / 5
        if style == "eq":
            return {j: 0.2 for j in names}
        z = cap_budget(names, 1 / self.x.risk[i - 1, list(names)], min(1, 0.25 / money))
        return {j: money * q for j, q in z.items()}

    def plan_for(self, rule, start, stop=None):
        a = RULES[rule]
        plan = self.plan(a, start=start, stop=stop)
        if start not in plan:
            plan = {start: {}, **plan}
        return plan


class Study:
    def __init__(self, quotes=False):
        if quotes:
            lock()
        else:
            core()
        p = self.p = t.panel()
        h.attach(p)
        if quotes:
            attach(p)
        self.books, self.logs = fund_book(p)
        self.large = set(np.flatnonzero(p.large).tolist())
        self.issuer = list(p.issuer) + list(range(p.n, len(p.tickers) + 5))
        self.industries = list(p.sector) + list(range(2000, 2005 + len(p.tickers) - p.n))
        self.free = list(range(len(p.tickers) + 5))
        # Extend the existing price, turnover, history and risk screen over every observed symbol.
        market = copy(p)
        market.n = len(p.tickers)
        x = self.signal = Liquid(market)
        ret = x.ret
        qqq = ret[p.id["QQQ"]]
        self.down = ret.sub(qqq, axis=0).mul(qqq.lt(0), axis=0).rolling(60).sum().to_numpy()
        self.ranks = {}
        self.groups = {}
        self.counts = []
        self.cache = {}
        for (clock, i), group in self.books.items():
            included = {self.issuer[j] for j in group["fund"]}
            inside = {j for j in self.large if self.issuer[j] in included}
            raw = {
                **group,
                "large": self.large,
                "inside": inside,
                "outside": self.large - inside,
                "plus": self.large | group["fund"],
            }
            ok = set(np.flatnonzero(x.valid[i - 1]).tolist())
            elig = {k: ids & ok for k, ids in raw.items()}
            self.groups[clock, i] = elig
            for pool, ids in raw.items():
                filtered = elig[pool]
                self.counts.append(
                    dict(
                        clock=clock,
                        day=p.days[i],
                        pool=pool,
                        raw=len(ids),
                        eligible=len(filtered),
                        companies=len({self.issuer[j] for j in filtered}),
                    )
                )
            for signal, values in [("rv", x.rv), ("down", self.down)]:
                assert all(np.isfinite(values[i - 1, j]) for j in elig["plus"])
                rank = sorted(
                    elig["plus"], key=lambda j: (-round(values[i - 1, j], 11), p.tickers[j])
                )
                for pool, ids in elig.items():
                    self.ranks[clock, i, signal, pool] = [j for j in rank if j in ids]
                    assert len(self.ranks[clock, i, signal, pool]) == len(ids)
        assert len(self.large) == 503

    def first(self, clock, pool):
        if pool in ("buy5", "buy20"):
            return self.p.first[9]
        return self.p.july + (clock == "known")

    def basket(self, clock, cap, pool, rule):
        sig = "down" if rule == "down" else "rv"
        key = clock, cap, pool, sig
        if key not in self.cache:

            def rows(tag):
                return [self.ranks.get((clock, k + 1, sig, tag), []) for k in range(self.p.t)]

            grouped = cap == "sector" or (cap == "global" and pool == "inside")
            feat = SimpleNamespace(
                p=self.p,
                ordered={("large", "rv"): rows(pool)},
                issuers=self.issuer,
                sectors=self.industries if grouped else self.free,
                risk=self.signal.risk,
            )
            fixed = rows("large" if pool == "inside" else "plus") if cap == "global" else None
            self.cache[key] = Basket(feat, fixed)
        return self.cache[key]

    def plan(self, key, start=None, stop=None):
        clock, cap, pool, rule = key
        first = self.first(clock, pool)
        start = first if start is None else start
        assert start >= first
        return self.basket(*key).plan_for(rule, start, stop)


def attach(p):
    z = read("supplement")
    assert not z.duplicated(["day", "symbol", "minute"]).any()
    for row in z.itertuples():
        i, j, m = p.days.get_loc(row.day), p.id[row.symbol], row.minute
        assert j not in p.quotes[m][i] and (i, j) not in p.blank[m]
        if pd.isna(row.bid):
            assert pd.isna(row.ask) and pd.isna(row.delay)
            p.blank[m].add((i, j))
        else:
            assert 0 < row.bid <= row.ask and 0 <= row.delay < 240 and p.scale[i, j] > 0
            p.quotes[m][i][j] = row.bid * p.scale[i, j], row.ask * p.scale[i, j]
