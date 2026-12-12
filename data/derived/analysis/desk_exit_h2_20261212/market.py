"""Frozen point-in-time selection, plus intraday decision windows for research."""

from __future__ import annotations
from itertools import product

import numpy as np
import pandas as pd

from collect import HERE, MINUTES, S, manifest, verify_replay
from engine import Panel, run
from scores import Liquid, make_plan

FUNDS = ("TIME", "KoAct", "Union")
FACTORS = ("res60", "ret120", "res20", "rev5", "pullback", "quiet20", "down60", "vol63")
CURRENT = "TIME.res60.nav"


def read(name):
    return pd.read_csv(HERE / (name + ".csv"), float_precision="round_trip")


class Market(Panel):
    def __init__(self, *, daily_only=False):
        super().__init__()
        self.daily_digest = manifest.sha12(manifest.verify(HERE / "daily_manifest.json"))
        extra = read("extra_daily")
        names = pd.Index(sorted(extra.symbol.unique()))
        assert not set(names) & set(self.tickers)
        self.tickers = self.tickers.append(names)
        self.id = dict(zip(self.tickers, range(len(self.tickers))))
        for k, col in [("op", "op"), ("cl", "cl"), ("raw", "cl"), ("vol", "vol"), ("maturity", "op")]:
            x = extra.pivot(index="day", columns="symbol", values=col).reindex(
                index=self.days, columns=names
            )
            setattr(self, k, np.column_stack([getattr(self, k), x.values]))
        self.dollars = self.raw * self.vol
        self.scale = self.cl / self.raw
        self.scores = Liquid(self).volume_scores()
        self.late = self.days.get_loc("2026-12-08")
        self.old = self.control("20s", True)
        self.volplan = make_plan(self, self.scores, switched=True)
        self.both = {"old": self.old, "volume": self.volplan}
        self.months = {m: (self.first[m], self.first.get(m + 1, self.t)) for m in range(7, 13)}
        self.windows = {
            "H2": (self.july, self.t),
            "Q3": (self.july, self.oct),
            "Q4": (self.oct, self.t),
            "Nov+": (self.nov, self.t),
            "Dec": (self.dec, self.t),
            "Aug+": (self.first[8], self.t),
            "Sep+": (self.first[9], self.t),
            "Dec8+": (self.late, self.t),
        }
        self.windows.update({str(m): ij for m, ij in self.months.items()})
        if not daily_only:
            self.digest = manifest.sha12(verify_replay())
            self.load_minutes()

    def load_minutes(self):
        z = read("intraday")
        self.nb = int(z.n.sum())
        self.nd = len(z)
        self.intra = {
            m: {
                f: np.full(self.cl.shape, np.nan)
                for f in ("high", "low", "close", "second", "px", "first", "highminute")
            }
            for m in MINUTES
        }
        oldnames = {r.raw: r.Index for r in self.roster.itertuples() if pd.notna(r.rename_date)}
        ii = self.days.get_indexer(z.day)
        jj = self.tickers.get_indexer(z.symbol.replace(oldnames))
        assert (ii >= 0).all() and (jj >= 0).all()
        assert len(set(zip(ii, jj))) == len(z)
        self.first_trade = np.full(self.cl.shape, np.nan)
        self.first_trade[ii, jj] = z["first"]
        for m, data in self.intra.items():
            for key, arr in data.items():
                arr[ii, jj] = z[key + str(m)]
        for i, j, raw in zip(ii, jj, z.symbol):
            if self.tickers[j] != raw:
                assert self.symbol_at(j, i) == raw

    def fresh(self, name, start):
        if name == "volume":
            return make_plan(self, self.scores, start=start)
        if name == "late":
            return {**self.control("keep", start=start), **self.control("20s", start=self.late)}
        return self.control({"old": "20s"}.get(name, name), start=start)


class Attack:
    """Use the desk's selection, industry budgets and ranking definition verbatim."""

    def __init__(self, p):
        self.p = p
        membership = read("membership")
        assert (membership.pdf < membership.day).all()
        assert set(membership.day) == set(p.days[p.initial :])
        self.key = membership.groupby("key").symbol.first().to_dict()
        self.sector = membership.groupby("key").sector.first().to_dict()
        self.nav = {}
        for d, z in membership.groupby("day"):
            i = p.days.get_loc(d)
            for fund in FUNDS:
                src = z if fund == "Union" else z[z.fund == fund]
                self.nav[fund, i] = src.groupby("key").nav.sum().to_dict()
        self.inherited = {f: set(group.key) for f, group in read("inherited").groupby("fund")}
        dates = pd.to_datetime(p.days)
        iso = dates.strftime("%G-%V")
        self.phase = pd.Series(iso).groupby(iso).cumcount().to_numpy()
        self.scores = self.factor_scores()
        self.rankings = {}
        self.cache = {}

    def factor_scores(self):
        p = self.p
        price = read("signal_closes").set_index("day")
        assert price.index.equals(p.days)
        qqq = price.QQQ.to_numpy()
        weekly = price[list(sorted(self.key.values()))]
        volume = pd.DataFrame(
            p.vol[:, p.tickers.get_indexer(weekly.columns)], index=p.days, columns=weekly.columns
        )
        r = weekly.pct_change(fill_method=None)
        neg = price.QQQ.pct_change(fill_method=None) < 0
        score = {
            "ret120": weekly / weekly.shift(120) - 1,
            "rev5": 1 - weekly / weekly.shift(5),
            "pullback": np.log(weekly.shift(5) / weekly.shift(60)) - np.log(weekly / weekly.shift(5)),
            "quiet20": -r.rolling(20).std(),
            "down60": r.sub(price.QQQ.pct_change(fill_method=None), axis=0)
            .mul(neg, axis=0)
            .rolling(60)
            .sum(),
            "vol63": volume / volume.shift().rolling(63).mean(),
        }
        # Row i is the information available BEFORE open i.
        out = {key: v.shift().to_numpy() for key, v in score.items()}
        self.index = {k: weekly.columns.get_loc(v) for k, v in self.key.items()}
        for h in (20, 60):
            x = np.full(weekly.shape, np.nan)
            values = weekly.to_numpy()
            for i in range(p.initial, p.t):
                for k in self.nav["Union", i]:
                    j = self.index[k]
                    x[i, j] = S.residual_momentum(values[:, j], qqq, i, h)
            out[f"res{h}"] = x
        assert set(out) == set(FACTORS)
        return out

    def ranked(self, fund, score, i):
        ref = (fund, score, i)
        if ref not in self.rankings:
            row = self.scores[score][i]
            opts = [(k, row[self.index[k]]) for k in sorted(self.nav[fund, i])]
            self.rankings[ref] = [
                {"key": k}
                for k, v in sorted([(k, v) for k, v in opts if np.isfinite(v)], key=lambda z: -z[1])
            ]
        return self.rankings[ref]

    def plan(self, name, phase=0):
        if (name, phase) in self.cache:
            return self.cache[name, phase]
        fund, score, method = name.split(".")
        assert method in ("nav", "eq") and 0 <= phase <= 4
        p, target = self.p, {}
        selected = self.inherited[fund].copy() if score == "res60" else set()
        for i in range(p.initial, p.t):
            if i != p.initial and self.phase[i] != phase:
                continue
            ranked = self.ranked(fund, score, i)
            sel = S.select(ranked, selected)
            assert len(sel) == 7, (name, p.days[i], len(sel))
            w = {k: self.nav[fund, i][k] if method == "nav" else 1.0 for k in sel}
            raw = {k: v / sum(w.values()) for k, v in w.items()}
            order = S.project_caps(raw, self.sector)
            target[i] = {p.id[self.key[k]]: v for k, v in order.items()}
            selected = set(sel)
        self.cache[name, phase] = target
        return target

    def check(self):
        p = self.p
        ref = read("weekly_check")
        errors = []
        for f in FUNDS:
            plan = self.plan(f + ".res60.nav")
            assert set(plan) == set(p.days.get_indexer(ref[ref.fund == f].day))
            for day, g in ref[ref.fund == f].groupby("day"):
                weights = plan[p.days.get_loc(day)]
                assert {p.tickers[j] for j in weights} == set(g.symbol)
                errors.extend(abs(weights[p.id[x.symbol]] - x.weight) for x in g.itertuples())
        assert max(errors) < 1e-10
        return len(errors), max(errors)

    def switched(self, defense, name, phase=0, *, strict=True):
        p = self.p
        if name == CURRENT and not phase and strict:
            return p.both[defense]
        path = self.plan(name, phase)
        h = run(p, path, detail=True).holdings
        orders = {i: w for i, w in p.both[defense].items() if p.off[i]}
        for i in range(p.initial, p.t):
            if not p.off[i]:
                if i in path:
                    orders[i] = path[i]
                elif p.off[i - 1]:
                    orders[i] = h[i - 1]
        return orders

    @staticmethod
    def names():
        return [".".join(z) for z in product(FUNDS, FACTORS, ("nav", "eq"))]


if __name__ == "__main__":
    p = Market(daily_only=True)
    print(p.initial, p.t, len(p.id))
    a = Attack(p)
    print("check", a.check())
    for name in a.names():
        for phase in range(5):
            a.plan(name, phase)
    alt = a.switched("old", CURRENT, strict=False)
    src = run(p, p.old)
    print("plans", len(a.cache), "difference", np.abs(src.krw - run(p, alt).krw).max())
