"""Stream T engine: weekly 7-stock rule + SOXX<SMA100 switch into a monthly FINVIZ basket.

Reuses (unchanged):
  core_swing_20261208/code/core_topn/switch_path.py  (panel, soxx_gate, basket_plans, price semantics)
  core_swing_20261208/code/core_topn/engine.py       (frozen desk snapshot book, rule_walk = run_model)
  desk_defense_20261119/switch.py                    (switched_targets routing)
  finviz_rotation_20261119/compare.py                (close_terminated: no promotion, forced liquidation)
Inputs: finviz_smallcap_20261208 build stream (inputs_monthly.csv, daily_prices.parquet, terminal_status.csv).

Basket rule (prior finviz_recipes timing.targets): top 7 of the relative-volume ranking; a name that is
not executable at the trade open or is a second share class of an already chosen issuer stays USD cash
(no promotion). A held name whose price series ends is liquidated at the next session open at its
settlement value (terminal_status terms) or, when no terms were built, at its last close (assumption).
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
ANALYSIS = STUDY.parent
ROOT = ANALYSIS.parents[2]
sys.path[:0] = [str(ANALYSIS / "core_swing_20261208/code/core_topn"), str(STUDY / "code/build"),
                ]
import switch_path as SP  # noqa: E402
import engine as E  # noqa: E402
import inputs as I  # noqa: E402
from switch import switched_targets  # noqa: E402  (desk_defense_20261119, path added by switch_path)


def close_terminated(plan, opn, tradable):
    """Verbatim copy of finviz_rotation_20261119/compare.py close_terminated (importing compare.py
    clashes with the build stream's `inputs` module name)."""
    if tradable.all():
        return plan
    updated = {}
    shares = np.zeros(opn.shape[1])
    cash = 1.
    for i, allowed in enumerate(tradable):
        if i not in plan and not ((shares != 0) & ~allowed).any():
            continue
        o = opn[i]
        if not np.isfinite(o[shares != 0]).all():
            raise ValueError(f"Missing liquidation or adjustment mark on row {i}")
        held = shares * np.nan_to_num(o)
        net = held.sum()+cash
        w = np.where(allowed, plan.get(i, held/net), 0.)
        if not (o[w > 0] > 0).all():
            raise ValueError(f"Missing live execution on row {i}")
        updated[i] = w
        shares = np.divide(net*w, o, where=w > 0, out=np.zeros_like(w))
        cash = net*(1-w.sum())
    return updated


RESULTS = STUDY / "results" / "test"
CACHE = STUDY / "cache" / "test"
VARIANTS = [f"{s}{'' if f == 'tight' else 'o'}" for f in ("tight", "original") for s in ("S0", "S1", "S2", "S3")]
SPEC = {v: (v[:2], "original" if v.endswith("o") else "tight") for v in VARIANTS}
WINDOWS = {"Y26": ("2026-01-02", "2026-12-07"), "H1": ("2026-01-02", "2026-06-30"),
           "H2": ("2026-07-01", "2026-12-07"), "Q4": ("2026-10-01", "2026-12-07"),
           "Q1": ("2026-01-02", "2026-03-31"), "Q2": ("2026-04-01", "2026-06-30"),
           "Q3": ("2026-07-01", "2026-09-30"),
           "OPEN": ("2026-10-13", "2026-12-07")}


# ───────────────────────── loading ─────────────────────────
class World:
    """Everything the test needs, aligned on the switch-path calendar (book.days[k0:])."""

    def __init__(self, book=None):
        self.book = E.load_book() if book is None else book
        self.k0 = E.decision_days(self.book)
        self.days = list(self.book.days[self.k0:])
        self.gate = SP.soxx_gate(self.book, self.k0)
        fx = np.asarray(self.book.fx, float)
        self.fx = fx[self.k0:] / fx[self.k0 - 1]
        self.df = I.load_inputs_monthly()
        self.daily = I.load_daily()
        self.daily["date"] = pd.to_datetime(self.daily.date).dt.strftime("%Y-%m-%d")
        self.term = pd.read_csv(STUDY / "results/build/terminal_status.csv").set_index("symbol")
        self.trade_open = {s: g.trade_open.iloc[0] for s, g in self.df.groupby("signal_date")}
        src = self.df.groupby("symbol").source.agg(lambda x: set(x))
        self.smallcap = {s for s, v in src.items() if v == {"smallcap"}}

    def desk_targets(self, ranks=None):
        ranks = E.rankings(self.book, self.k0) if ranks is None else ranks
        dec = E.rule_walk(self.book, self.k0, ranks)
        return {k: d["target"] for k, d in dec.items()}, dec

    def ranked(self, signal, variant, live=False, drop=()):
        """Full relative-volume order of passing symbols (prior tie rule) with their CIK."""
        size, fin = SPEC[variant]
        df = self.df[self.df.source.ne("smallcap")] if live else self.df
        order = I.basket(df, signal, size, fin, n=10 ** 6)
        day = self.df[self.df.signal_date.eq(signal)].set_index("symbol")
        return [(s, day.at[s, "cik"]) for s in order if s not in drop]


class Panel:
    """Open/close arrays (split-adjusted) for desk keys + basket symbols, with termination marks."""

    def __init__(self, w: World, symbols):
        book, days = w.book, w.days
        xo = pd.read_csv(os.path.join(SP.EXTRA, "open.csv"), index_col=0)
        xc = pd.read_csv(os.path.join(SP.EXTRA, "close.csv"), index_col=0)
        xo.index = pd.to_datetime(xo.index).strftime("%Y-%m-%d")
        xc.index = pd.to_datetime(xc.index).strftime("%Y-%m-%d")
        bo = w.daily.pivot(index="date", columns="symbol", values="open")
        bc = w.daily.pivot(index="date", columns="symbol", values="close")
        desk = [book.ticker[k] for k in book.keys]
        self.syms = list(dict.fromkeys(desk + sorted(set(symbols) - set(desk))))
        self.loc = {s: i for i, s in enumerate(self.syms)}
        n, m = len(days), len(self.syms)
        o, c = np.full((n, m), np.nan), np.full((n, m), np.nan)
        self.source = {}
        for i, s in enumerate(self.syms):
            if s in book.opn.columns:
                o[:, i], c[:, i] = book.opn[s].reindex(days), book.cls[s].reindex(days)
                self.source[s] = "desk_book"
            elif s in xo.columns:
                o[:, i], c[:, i] = xo[s].reindex(days), xc[s].reindex(days)
                self.source[s] = "core_swing_extra"
            elif s in bo.columns:
                o[:, i], c[:, i] = bo[s].reindex(days), bc[s].reindex(days)
                self.source[s] = "build_daily"
            else:
                self.source[s] = "missing"
        self.tradable = np.isfinite(o) & (o > 0)
        self.settled = {}
        for s in sorted(set(symbols) - set(desk)):
            i = self.loc[s]
            fin = np.flatnonzero(np.isfinite(o[:, i]))
            if not len(fin) or fin[-1] == n - 1:
                continue
            last = fin[-1]
            row = last + 1
            mark, how = c[last, i], "last_close (no settlement terms; assumption)"
            if s in w.term.index and isinstance(w.term.at[s, "consideration"], str):
                t = w.term.loc[s]
                if t.settlement_open in days:
                    row = days.index(t.settlement_open)
                    m_ = re.match(r"cash ([\d.]+)(?: \+ ([\d.]+) x (\S+))?", t.consideration)
                    mark = float(m_.group(1))
                    if m_.group(2):
                        acq = m_.group(3)
                        px = (xo[acq].get(t.settlement_open) if acq in xo.columns else
                              book.opn[acq].get(t.settlement_open) if acq in book.opn.columns else
                              bo[acq].get(t.settlement_open) if acq in bo.columns else np.nan)
                        mark += float(m_.group(2)) * float(px)
                    how = f"terms: {t.consideration}"
            o[row, i] = mark
            self.tradable[row:, i] = False
            self.settled[s] = (days[row], float(mark), how)
        self.o, self.c = o, c
        self.days = days


def basket_plan(w: World, P: Panel, lists, signals=None, n=7):
    """lists: {signal: [(sym, cik), ...] ordered}. Top n, no promotion; blocked/duplicate issuer -> cash."""
    plan, held = {}, {}
    for sig in (signals or I.SIGNALS):
        if sig not in lists:
            continue
        j = w.days.index(w.trade_open[sig])
        wv = np.zeros(len(P.syms))
        used, names = set(), []
        for s, cik in lists[sig][:n]:
            if s in P.loc and P.tradable[j, P.loc[s]] and cik not in used:
                wv[P.loc[s]] = 1 / 7
                used.add(cik)
                names.append(s)
        plan[j] = wv
        held[sig] = names
    return plan, held


def fill_plan(w: World, P: Panel, lists, counts):
    """Exposure-matched control: the first counts[signal] executable unique issuers (promotion allowed)."""
    plan = {}
    for sig, k in counts.items():
        j = w.days.index(w.trade_open[sig])
        wv = np.zeros(len(P.syms))
        used = set()
        for s, cik in lists[sig]:
            if len(used) == k:
                break
            if s in P.loc and P.tradable[j, P.loc[s]] and cik not in used:
                wv[P.loc[s]] = 1 / 7
                used.add(cik)
        plan[j] = wv
    return plan


def finalize(P: Panel, plan):
    return close_terminated(plan, P.o, P.tradable)


def desk_vec(w: World, P: Panel, targets):
    out = {}
    for k, t in targets.items():
        wv = np.zeros(len(P.syms))
        for key, x in t.items():
            wv[P.loc[w.book.ticker[key]]] += x
        out[k - w.k0] = wv
    return out


# ───────────────────────── pricing ─────────────────────────
def price(P: Panel, schedule, cost):
    """switch_path.price with a per-name one-way cost vector (scalar allowed). Adds pre-trade open value
    and per-name open-to-open P&L (value units) for attribution."""
    o, c = P.o, P.c
    n, m = o.shape
    costv = np.broadcast_to(np.asarray(cost, float), (m,))
    with np.errstate(divide="ignore", invalid="ignore"):
        r_on = np.zeros_like(o)
        r_on[1:] = np.where(np.isfinite(o[1:]) & np.isfinite(o[:-1]) & (o[:-1] > 0), o[1:] / o[:-1] - 1, 0)
        r_id = np.where(np.isfinite(o) & np.isfinite(c) & (o > 0) & (c > 0), c / o - 1, 0)
    wv = np.zeros(m)
    v = 1.0
    val, pre, cl, inv, turn = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.zeros(n)
    W = np.zeros((n, m))
    pnl = np.zeros((n, m))
    for t in range(n):
        if t:
            r = r_on[t]
            if np.any((wv > 0) & ~np.isfinite(o[t])):
                raise ValueError(f"missing open for held name on {P.days[t]}")
            pnl[t] = v * wv * r
            tot = float(wv @ (1 + r)) + 1 - wv.sum()
            v *= 1 + float(wv @ r)
            wv = wv * (1 + r) / tot
        pre[t] = v
        if t in schedule:
            new = schedule[t]
            d = np.abs(new - wv)
            turn[t] = float(d.sum())
            v *= 1 - float(d @ costv)
            wv = new.copy()
        val[t], W[t], inv[t] = v, wv, wv.sum()
        cl[t] = v * (1 + float(wv @ r_id[t]))
    return {"value": val, "pre": pre, "close": cl, "invested": inv, "turnover": turn, "W": W, "pnl": pnl}


def window(days, sim, a, b, fx=None):
    d = np.asarray(days)
    idx = np.flatnonzero((d >= a) & (d <= b))
    i0, i1 = idx[0], idx[-1]
    curve = sim["close"] if fx is None else sim["close"] * fx
    start = (1.0 if fx is None else 1.0) if i0 == 0 else curve[i0 - 1]
    path = np.r_[start, curve[i0:i1 + 1]]
    return {"ret": float(path[-1] / path[0] - 1), "mdd": float((path / np.maximum.accumulate(path) - 1).min()),
            "avg_invested": float(sim["invested"][i0:i1 + 1].mean())}


def spells(days, gate):
    out, prev = [], True
    for i, g in enumerate(gate):
        if not g and prev:
            out.append([i, i])
        if not g:
            out[-1][1] = i
        prev = g
    return out


def episode_returns(days, gate, sim, fx=None):
    """Exit open (pre-trade) -> recovery open (after switch-back cost); an open spell ends at the last close."""
    f = np.ones(len(days)) if fx is None else fx
    rows = []
    for a, b in spells(days, gate):
        start = sim["pre"][a] * f[a]
        if b + 1 < len(days):
            end, end_day, status = sim["value"][b + 1] * f[b + 1], days[b + 1], "closed"
        else:
            end, end_day, status = sim["close"][b] * f[b], days[b], "open"
        rows.append({"exit_open": days[a], "last_off": days[b], "end_mark": end_day, "status": status,
                     "sessions_off": b - a + 1, "ret": float(end / start - 1)})
    return rows
