"""Cash-slot study (2026-12-08): number of names N=1..12 and cash competing for slots.

Pre-declared definitions (written before looking at results):

Q1 weightings for the weekly rule run with n=N (selection = desk.strategies.select with n=N, buffer b):
  a  "cur"   TIME-weight raw renormalised over the N names + project_caps with the current caps
             (stock 25%, sector 60%, semis 50%). N=7, buffer 5 reproduces run_model.
  b  "scaled" same raw weights, caps raised only as far as whole 1/N names need:
             stock  = max(0.25, 1/N)
             sector = max(0.60, ceil(0.60*N)/N)   (the smallest whole number of 1/N names >= current share)
             semis  = max(0.50, ceil(0.50*N)/N)
             N=1: 1/1/1, N=2: .50/1.0/.50, N=3: .333/.667/.667, N=4: .25/.75/.50, N=5: .25/.60/.60,
             N=6: .25/.667/.50, N=7: .25/.714/.571, N=8: .25/.625/.50, N=9: .25/.667/.556 ...
             (full investment is possible whenever no sector holds more names than its rounded share)
  c  "eq"    no caps, 1/N each of the selected N.

Q2 cash flags on the rule's selected names at the decision close k-1 (information known before open k):
  C1  60-session residual score (the rule's own score) <= 0
  C2  raw 60-session adjusted return <= 0
  C3  raw 120-session adjusted return <= 0 (rows without 120 sessions of history are not flagged)
  C4  raw 60-session return <= +1%
  C5  adjusted close < its own 50-session SMA;  C5b  100-session SMA
  The flag is an overlay: the rule's buffer state keeps the flagged name (cash just takes its slot this week).
  sizing i   "keep": capped weight of the flagged name stays cash, others unchanged.
  sizing ii  "slot": each unflagged selected name 1/N (N=7 -> 1/7), flagged slots cash, no caps.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "core_topn"))
import engine as E  # noqa: E402
from desk import config  # noqa: E402
from desk import strategies as S  # noqa: E402

CUR_CAPS = {"stock_cap": 0.25, "sector_cap": 0.60, "semis_cap": 0.50}
FLAGS = ("C1", "C2", "C3", "C4", "C5", "C5b")


def scaled_caps(n: int) -> dict:
    up = lambda cur: max(cur, math.ceil(cur * n - 1e-9) / n)  # noqa: E731
    return {"stock_cap": max(0.25, 1.0 / n), "sector_cap": up(0.60), "semis_cap": up(0.50)}


def caps_target(raw: dict, sector: dict, caps: dict) -> dict:
    saved = dict(config.RULE)
    config.RULE.update(caps)
    try:
        return S.project_caps(raw, sector)
    finally:
        config.RULE.clear()
        config.RULE.update(saved)


def weighting_targets(book, decs: dict, n: int, weighting: str) -> dict:
    out = {}
    for k, d in decs.items():
        if weighting == "cur":
            out[k] = dict(d["target"])
        elif weighting == "scaled":
            out[k] = caps_target(d["raw"], book.sector, scaled_caps(n))
        elif weighting == "eq":
            out[k] = {key: 1.0 / n for key in d["selected"]}
        else:
            raise ValueError(weighting)
    return out


# ───────────────────────── Q2 flags ─────────────────────────
def _ret(px, k, lb):
    if k - 1 - lb < 0:
        return float("nan")
    a, b = px[k - 1], px[k - 1 - lb]
    return float(a / b - 1) if np.isfinite(a) and np.isfinite(b) and b > 0 else float("nan")


def _below_sma(px, k, lb):
    if k - lb < 0:
        return False
    seg = px[k - lb:k]
    if not np.isfinite(seg).all():
        return False
    return bool(px[k - 1] < seg.mean())


def flag_table(book, decs: dict) -> dict:
    """{k: {key: {flag: bool}}} for every selected name of every decision."""
    out = {}
    for k, d in decs.items():
        rows = {r["key"]: r for r in d["ranked"]}
        rec = {}
        for key in d["selected"]:
            px = book.adj[book.ticker[key]].to_numpy(float)
            r60 = _ret(px, k, 60)
            m120 = rows[key]["mom120"]
            rec[key] = {
                "C1": rows[key]["score"] <= 0,
                "C2": bool(np.isfinite(r60) and r60 <= 0),
                "C3": bool(m120 is not None and m120 <= 0),
                "C4": bool(np.isfinite(r60) and r60 <= 0.01),
                "C5": _below_sma(px, k, 50),
                "C5b": _below_sma(px, k, 100),
            }
        out[k] = rec
    return out


def cash_targets(decs: dict, base_targets: dict, cashed: dict, n: int, sizing: str) -> dict:
    """cashed: {k: set(keys sent to cash)}."""
    out = {}
    for k, d in decs.items():
        c = cashed.get(k, set())
        if sizing == "keep":
            out[k] = {key: w for key, w in base_targets[k].items() if key not in c}
        elif sizing == "slot":
            out[k] = {key: 1.0 / n for key in d["selected"] if key not in c}
        else:
            raise ValueError(sizing)
    return out


def cashed_by(flags: dict, rule: str) -> dict:
    return {k: {key for key, f in rec.items() if f[rule]} for k, rec in flags.items()}


def random_cashed(decs: dict, counts: dict, rng) -> dict:
    out = {}
    for k, d in decs.items():
        m = counts.get(k, 0)
        sel = list(d["selected"])
        out[k] = set(rng.choice(sel, size=m, replace=False).tolist()) if m else set()
    return out


def control(base, var):
    """Same-exposure control: base returns x (variant invested / base invested).
    Same as core_topn run.control except that a 0/0 exposure ratio counts as 1 (both flat), so the
    first entry cost of the 10bp book is not dropped (core_topn's version left it out: -0.1% offset)."""
    bv, bc = base["value"], base["close"]
    n = len(bv)

    def ratio(a, b):
        out = np.ones(n)
        np.divide(a, b, out=out, where=b > 0)
        out[(b <= 0) & (a > 0)] = 0.0
        return out

    fo, fi = ratio(var["invested_close"], base["invested_close"]), ratio(var["invested"], base["invested"])
    out_v, out_c = np.empty(n), np.empty(n)
    v = 1.0
    for t in range(n):
        if t > 0:
            v = v * (1 + fo[t - 1] * (bv[t] / bc[t - 1] - 1))
        out_v[t] = v
        out_c[t] = v * (1 + fi[t] * (bc[t] / bv[t] - 1))
        v = out_c[t]
    return {"value": out_v, "close": out_c}
