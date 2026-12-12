"""One research ledger for the 2H26 study. All plans use execution-day indices."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from gbrc import manifest


def load_lock():
    return manifest.sha12(manifest.verify(HERE / "inputs_manifest.json"))


class Panel:
    def __init__(self):
        self.digest = load_lock()
        self.roster = pd.read_csv(HERE / "stocks.csv", index_col=0)
        assert self.roster.index.is_unique and self.roster.index.is_monotonic_increasing
        self.n = len(self.roster)
        self.sector, self.sectors = pd.factorize(self.roster.sector, sort=True)
        self.issuer = pd.factorize(self.roster.cik, sort=True)[0]
        self.large = self.roster.source.eq("sp500").to_numpy()
        self.market = pd.read_csv(HERE / "market.csv", index_col=0)
        self.days = self.market.index
        self.t = len(self.days)
        self.month = np.array([int(x[5:7]) for x in self.days])
        self.first = {m: int(np.where(self.month == m)[0][0]) for m in range(1, 13)}
        self.fom = np.array([self.first[m] for m in self.month])
        self.july, self.oct, self.nov, self.dec = [self.first[m] for m in (7, 10, 11, 12)]
        self.initial = self.days.get_loc("2026-06-29")
        self.off = self.market.off.to_numpy(bool)
        self.fx = self.market.fx.to_numpy()
        self.fx_ret = np.r_[0, self.fx[1:] / self.fx[:-1] - 1]
        data = [pd.read_csv(HERE / (k+".csv"), index_col=0) for k in ("open", "close", "volume")]
        self.tickers = self.roster.index.append(data[0].columns.difference(self.roster.index))
        self.id = {t: j for j, t in enumerate(self.tickers)}
        for f in data:
            assert f.index.equals(self.days) and f.columns.equals(data[0].columns)
        self.op, self.cl, self.vol = [f[self.tickers].to_numpy(dtype=float, copy=True) for f in data]
        assert np.array_equal(np.isnan(self.op), np.isnan(self.cl))
        assert np.nanmin(self.op) > 0 and np.nanmin(self.cl) > 0
        self.raw = self.cl.copy()
        self.dollars = self.raw * self.vol
        # Price ratios before an action are invariant to the later constant. Dollar filters
        # always use raw prints. Relative volume includes splits but no spin distributions.
        for e in pd.read_csv(HERE / "actions.csv").itertuples():
            i, j = self.days.get_loc(e.day), self.id[e.ticker]
            self.op[:i, j] /= e.factor
            self.cl[:i, j] /= e.factor
            if e.event == "split":
                self.vol[:i, j] *= e.factor
        soxx = pd.Series(self.cl[:, self.id["SOXX"]])
        gate = (soxx < soxx.rolling(100).mean()).shift()
        assert np.array_equal(self.off[self.july:], gate.iloc[self.july:].to_numpy(bool))
        self.terminal = {}
        self.events = pd.concat([pd.read_csv(HERE / fname) for fname in ("prior_events.csv", "terminals.csv")])
        for e in self.events.itertuples():
            i, j = self.days.get_loc(e.from_date), self.id[e.ticker]
            assert np.isfinite(self.cl[i-1, j]) and np.isnan(self.cl[i:, j]).all()
            value = e.cash_usd + (self.op[i, self.id[e.successor]] * e.shares if e.shares else 0)
            assert np.isfinite(value) and value > 0
            self.terminal.setdefault(i, {})[j] = value
        gaps = np.argwhere(np.isfinite(self.cl[self.july-1:-1, :self.n]) &
                           ~np.isfinite(self.cl[self.july:, :self.n]))
        assert {(i+self.july, j) for i, j in gaps} == {
            (i, j) for i, v in self.terminal.items() for j in v}
        self.maturity = self.op.copy()
        for i, exits in self.terminal.items():
            for j, v in exits.items():
                self.maturity[i:, j] = v
        self.attack = {self.days.get_loc(day): {self.id[t]: w for t, w in zip(g.ticker, g.weight)}
                       for day, g in pd.read_csv(HERE / "attack.csv").groupby("day")}
        assert all(not self.off[i] for i in self.attack)
        self.baskets = {(kind, int(month[-2:])): [self.id[t] for t in g.ticker]
                        for (kind, month), g in pd.read_csv(HERE / "baseline.csv").groupby(["kind", "month"])}
        self.prev = pd.read_csv(HERE / "control_check.csv", index_col=0)

    def symbol_at(self, j, i):
        tag = self.tickers[j]
        if j < self.n:
            row = self.roster.iloc[j]
            if pd.notna(row.rename_date) and self.days[i] < row.rename_date:
                return row.raw
        return tag

    def active(self, i, switched):
        return not switched or self.off[i]

    def entry(self, i, start, switched):
        return i == start or (switched and not self.off[i-1])

    def control(self, name, switched=False, start=None):
        start = self.july if start is None else start
        orders = self.attack.copy() if switched else {}
        for i in range(start, self.t):
            if not self.active(i, switched):
                continue
            new = self.entry(i, start, switched)
            if name == "cash" or name in ("SPY", "RSP", "USMV", "SPLV", "QQQ"):
                if new:
                    orders[i] = {} if name == "cash" else {self.id[name]: 1.}
                continue
            hold = name == "keep" and i >= self.dec
            if not new and (i != self.fom[i] or hold):
                continue
            first = self.nov if hold else self.fom[i]
            recipe = "20s" if name == "keep" else name
            names = self.baskets[recipe, self.month[first]]
            ratios = {j: 1. if first == i else self.cl[i-1, j]/self.op[first, j] for j in names}
            total = sum(ratios.values()) + 7 - len(names)
            orders[i] = {j: w/total for j, w in ratios.items()}
        return orders


@dataclass
class PathResult:
    usd: np.ndarray
    krw: np.ndarray
    turn: np.ndarray
    count: np.ndarray
    exposure: np.ndarray
    events: list
    attribution: dict
    holdings: dict

    def net(self, fee=0.):
        return (1+self.krw)*(1-fee*self.turn) - 1 if fee else self.krw


def run(p, plan, *, lag=0, detail=False):
    """Fractional shares, fills at next regular open. Closed positions settle before buys.

    A decision cannot observe a missing opening print. A failed slot stays in USD.
    Multiplying each day's gross return by (1 - fee * turnover) is exact for the
    study's proportional cost convention. No implicit daily reset to equal weights.
    """
    usd, turn, count, exposure = np.zeros((4, p.t))
    events, attrib, holdings = [], {}, {}
    cash, prev, shares = 1., 1., {}
    for i in range(min(plan, default=p.july), p.t):
        op, cl, prev_cl = p.op[i], p.cl[i], p.cl[i-1]
        settlement = p.terminal.get(i, {})
        if detail:
            parts = {j: q*((settlement[j] if j in settlement else op[j])-prev_cl[j])/prev
                     for j, q in shares.items()}
        for j, price in settlement.items():
            if j in shares:
                cash += shares.pop(j)*price
                events.append((i, j, "settled"))
        target = plan.get(i-lag)
        if target is not None:
            value = cash + sum(q*op[j] for j, q in shares.items())
            if not all(np.isfinite(op[j]) for j in target):
                for j in target:
                    if not np.isfinite(op[j]):
                        events.append((i, j, "unfilled"))
                target = {j: w for j, w in target.items() if np.isfinite(op[j])}
            assert sum(target.values()) <= 1+1e-10 and min(target.values(), default=0) >= 0
            turn[i] = sum(abs(shares.get(j, 0)*op[j]/value - target.get(j, 0))
                          for j in sorted(shares.keys() | target.keys()))
            cash = value * (1 - sum(target.values()))
            shares = {j: value * w / op[j] for j, w in target.items() if w}
        cur = cash + sum(q*cl[j] for j, q in shares.items())
        assert np.isfinite(cur) and cur > 0, (p.days[i], shares)
        usd[i], count[i], exposure[i] = cur/prev - 1, len(shares), 1 - cash/cur
        if detail:
            for j, q in shares.items():
                parts[j] = parts.get(j, 0.) + q*(cl[j]-op[j])/prev
            assert abs(sum(parts.values()) - usd[i]) < 1e-10
            attrib[i] = parts
            holdings[i] = {j: q*cl[j]/cur for j, q in shares.items()}
        prev = cur
    krw = (1 + usd) * (1 + p.fx_ret) - 1
    return PathResult(usd, krw, turn, count, exposure, events, attrib, holdings)


def stats(ret):
    nav = np.r_[1., np.cumprod(1 + ret)]
    return float(nav[-1]-1), float((nav/np.maximum.accumulate(nav)-1).min())


def contrib(p, path, lo, hi):
    """KRW percentage point accounting, FX separated before the day's USD returns."""
    total, wealth = {"FX": 0.}, 1.
    for i in range(lo, hi):
        total["FX"] += wealth*p.fx_ret[i]
        for j, r in path.attribution.get(i, {}).items():
            t = p.tickers[j]
            total[t] = total.get(t, 0.) + wealth*(1+p.fx_ret[i])*r
        wealth *= 1+path.krw[i]
    assert abs(sum(total.values()) - (wealth-1)) < 1e-9
    return total


def check(p):
    for k in ("20s", "30l", "cash"):
        r = run(p, p.control(k, True), detail=True)
        ref = p.prev["TIME_100_"+k].to_numpy()
        err = np.abs(np.cumprod(1+r.krw[p.july:]) - np.cumprod(1+ref))
        print(k, stats(r.krw[p.july:]), "max NAV error (bp)", err.max()*10000)
        assert err.max() < .001
    for k, tag in [("20s", "nov_nav"), ("keep", "keep_nav")]:
        x = run(p, p.control(k, start=p.nov))
        diff = np.abs(np.cumprod(1+x.krw[p.nov:]) - p.prev[tag].dropna().to_numpy())
        print(tag, stats(x.krw[p.nov:]), "max NAV error (bp)", diff.max()*10000)
        assert diff.max() < .001
    return True


if __name__ == "__main__":
    p = Panel()
    print(p.digest, p.t, p.n)
    check(p)
