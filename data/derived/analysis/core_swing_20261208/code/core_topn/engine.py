"""Core top-N engine (stream A1 core_topn).

Replays desk.strategies.run_model exactly (USD open-to-open drift, close marks) but lets the
weekly target be replaced by a variant built from the same weekly decision. Prices come from a
snapshot of the desk price cache (cache/core_topn/desk_prices) so no download can shift results.
"""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
import common as C  # noqa: E402

from desk import config, marketdata  # noqa: E402
from desk import strategies as S  # noqa: E402

SNAP = os.path.join(C.CACHE, "core_topn", "desk_prices")
OUT = os.path.join(C.RESULTS, "core_topn")
THROUGH = "2026-12-07"
BASE_RULE = dict(config.RULE)
assert BASE_RULE == {"score": "res", "lookback": 60, "n": 7, "buffer": 5, "stock_cap": 0.25,
                     "sector_cap": 0.60, "semis_cap": 0.50}, BASE_RULE


def _snapshot_history(tickers, force=False):
    out = {}
    for f in marketdata.FIELDS:
        out[f] = pd.read_csv(os.path.join(SNAP, f"prices_{f.replace(' ', '_').lower()}.csv"),
                             index_col=0, parse_dates=True)
    missing = set(tickers) - set(out["Open"].columns)
    if missing:
        raise KeyError(f"snapshot lacks {sorted(missing)}")
    return out


def load_book():
    marketdata.history = _snapshot_history  # research process only: read the frozen snapshot
    return S.load_book(through=THROUGH)


# ───────────────────────── decisions ─────────────────────────
def decision_days(book, start=config.MODEL_START):
    """Indices where run_model evaluates a weekly decision (first day, new ISO week; every day until
    the first non-empty decision)."""
    days = [d for d in book.days if d >= start]
    k0 = book.days.index(days[0])
    return k0


def rankings(book, k0):
    """{k: (pdf, ranked rows)} for every day (only decision days are used)."""
    out = {}
    for k in range(k0, len(book.days)):
        out[k] = S.momentum_ranking(book, k, book.days[k])
    return out


def rule_walk(book, k0, ranks, n=7, buffer=5, drop=frozenset()):
    """Weekly decisions of the rule (select with n/buffer) -> list of dicts per rebalance index.
    drop: keys removed from the universe (re-ranked)."""
    saved = dict(config.RULE)
    config.RULE.update(n=n, buffer=buffer)
    try:
        decisions = {}
        selected, last = set(), None
        for k in range(k0, len(book.days)):
            day = book.days[k]
            if last is None or S.iso_week(day) != S.iso_week(book.days[k - 1]):
                pdf, ranked = ranks[k]
                if drop:
                    ranked = [dict(r) for r in ranked if r["key"] not in drop]
                    for i, r in enumerate(ranked, 1):
                        r["rank"] = i
                if ranked:
                    sel = S.select(ranked, selected)
                    tw = {r["key"]: r["time_weight"] for r in ranked}
                    total = sum(tw[key] for key in sel)
                    raw = {key: tw[key] / total for key in sel}
                    target = S.project_caps(raw, book.sector)
                    decisions[k] = {"day": day, "pdf": pdf, "ranked": ranked, "selected": sel,
                                    "raw": raw, "target": target,
                                    "rank": {r["key"]: r["rank"] for r in ranked}}
                    selected, last = set(sel), k
        return decisions
    finally:
        config.RULE.clear()
        config.RULE.update(saved)


# ───────────────────────── variant targets ─────────────────────────
def order_names(dec, order):
    sel = list(dec["selected"])
    if order == "R":
        return sorted(sel, key=lambda key: dec["rank"][key])
    if order == "W":
        return sorted(sel, key=lambda key: (-dec["target"].get(key, 0.0), dec["rank"][key]))
    raise ValueError(order)


def k_target(book, dec, n, order, sizing):
    names = order_names(dec, order)
    kept = names[:n]
    if sizing == "orig":
        tgt = {key: dec["target"][key] for key in kept if dec["target"].get(key, 0) > 0}
    elif sizing == "slot":
        tgt = {key: 1.0 / 7 for key in kept}
    elif sizing == "full":
        tot = sum(dec["raw"][key] for key in kept)
        tgt = S.project_caps({key: dec["raw"][key] / tot for key in kept}, book.sector)
    else:
        raise ValueError(sizing)
    return tgt, kept, [key for key in names if key not in kept]


def e_target(book, dec, n):
    top = [r["key"] for r in dec["ranked"][:n]]
    return S.project_caps({key: 1.0 / len(top) for key in top}, book.sector), top


# ───────────────────────── simulation ─────────────────────────
class Panel:
    """Open/close arrays for every key on book.days (NaN when missing)."""

    def __init__(self, book):
        self.keys = list(book.keys)
        self.idx = {k: i for i, k in enumerate(self.keys)}
        tk = [book.ticker[k] for k in self.keys]
        self.o = np.column_stack([book.opn[t].to_numpy(float) if t in book.opn.columns
                                  else np.full(len(book.days), np.nan) for t in tk])
        self.c = np.column_stack([book.cls[t].to_numpy(float) if t in book.cls.columns
                                  else np.full(len(book.days), np.nan) for t in tk])
        o, c = self.o, self.c
        with np.errstate(divide="ignore", invalid="ignore"):
            r_on = np.zeros_like(o)
            r_on[1:] = o[1:] / o[:-1] - 1
            ok = np.zeros_like(o, bool)
            ok[1:] = np.isfinite(o[1:]) & np.isfinite(o[:-1]) & (o[:-1] > 0)
            self.r_on = np.where(ok, r_on, 0.0)
            r_id = c / o - 1
            ok2 = np.isfinite(o) & np.isfinite(c) & (o != 0) & (c != 0)
            self.r_id = np.where(ok2, r_id, 0.0)


def simulate(book, panel, targets, k0, cost=0.0):
    """targets: {k: {key: weight}} applied at open k (after overnight drift), like run_model.
    Returns dict of arrays over days[k0:]: value (open), close, invested (after open trades),
    invested_close, turnover (one-way traded weight at that open), W (weights after trades)."""
    n_days = len(book.days) - k0
    nk = len(panel.keys)
    w = np.zeros(nk)
    value = np.empty(n_days)
    close = np.empty(n_days)
    inv = np.zeros(n_days)
    inv_close = np.zeros(n_days)
    turn = np.zeros(n_days)
    W = np.zeros((n_days, nk))
    v = 1.0
    for t, k in enumerate(range(k0, len(book.days))):
        if t > 0:
            r = panel.r_on[k]
            gross = float(w @ r)
            total = float(w @ (1 + r)) + (1.0 - w.sum())
            w = w * (1 + r) / total
            v = v * (1 + gross)
        if k in targets:
            new = np.zeros(nk)
            for key, x in targets[k].items():
                new[panel.idx[key]] = x
            tr = float(np.abs(new - w).sum())
            turn[t] = tr
            v = v * (1 - cost * tr)
            w = new
        value[t] = v
        W[t] = w
        inv[t] = w.sum()
        ri = panel.r_id[k]
        g = float(w @ ri)
        close[t] = v * (1 + g)
        tot = float(w @ (1 + ri)) + (1 - w.sum())
        inv_close[t] = float(w @ (1 + ri)) / tot if tot > 0 else 0.0
    return {"value": value, "close": close, "invested": inv, "invested_close": inv_close,
            "turnover": turn, "W": W}


def same_exposure(base, var, k0_days):
    """Baseline returns scaled by the variant's invested fraction (overnight: previous close's
    fraction, intraday: fraction after that open's trades). Start 1.0."""
    bv, bc = base["value"], base["close"]
    n = len(bv)
    out_v, out_c = np.empty(n), np.empty(n)
    v = 1.0
    for t in range(n):
        if t > 0:
            r_on = bv[t] / bc[t - 1] - 1
            v = v * (1 + var["invested_close"][t - 1] * r_on)
        out_v[t] = v
        r_id = bc[t] / bv[t] - 1
        out_c[t] = v * (1 + var["invested"][t] * r_id)
        v = out_c[t]
        # next overnight starts from close
    return {"value": out_v, "close": out_c}


# ───────────────────────── metrics ─────────────────────────
def window_metrics(days, sim, name):
    a, b = C.WINDOWS[name]
    d = np.asarray(days)
    idx = np.flatnonzero((d >= a) & (d <= b))
    if len(idx) == 0:
        return None
    i0, i1 = idx[0], idx[-1]
    start = 1.0 if i0 == 0 else sim["close"][i0 - 1]
    curve = np.r_[start, sim["close"][i0:i1 + 1]]
    ret = curve[-1] / curve[0] - 1
    mdd = float((curve / np.maximum.accumulate(curve) - 1).min())
    out = {"ret": float(ret), "mdd": mdd}
    if "invested" in sim:
        out["avg_invested"] = float(sim["invested"][i0:i1 + 1].mean())
        reb = sim.get("rebalance_mask")
        if reb is not None:
            m = reb[i0:i1 + 1]
            out["weekly_turnover"] = float(sim["turnover"][i0:i1 + 1][m].mean()) if m.any() else 0.0
        W = sim["W"][i0:i1 + 1]
        out["distinct_names"] = int((W > 1e-12).any(axis=0).sum())
    return out


def all_windows(days, sim):
    return {w: window_metrics(days, sim, w) for w in C.WINDOWS}


def perturbed_book(book, after="2026-09-01", seed=0):
    b = copy.copy(book)
    rng = np.random.default_rng(seed)
    mask = np.asarray(book.days) >= after
    for attr in ("adj", "opn", "cls"):
        df = getattr(book, attr).copy()
        f = rng.uniform(0.7, 1.3, size=(mask.sum(), df.shape[1]))
        df.iloc[np.flatnonzero(mask)] = df.iloc[np.flatnonzero(mask)].to_numpy() * f
        setattr(b, attr, df)
    b._w = {}
    return b
