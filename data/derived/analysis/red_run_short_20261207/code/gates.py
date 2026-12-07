"""후보 관문(protocol.md §4.5)과 순차 성과 — 조합 설명(dict) 하나를 받아 겹치지 않는 거래로 다시 잰다.

combo = dict(pair, size, mode, red, entry, exec, k, filt('ALL' | 원자 | '원자 & 원자'), exit)
"""
import importlib
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # 여러 프로세스 동시 실행 때 BLAS 스레드 경합 방지(계열 에이전트 보고)

import numpy as np
import pandas as pd

import combine as C
import engine as E
import scan as S

_MODS = None


def mods():
    global _MODS
    if _MODS is None:
        _MODS = C.atom_modules()
    return _MODS


def set_offset(minutes):
    """봉 경계 이동(engine.set_bar_offset)과 함께 그 봉에 기대는 모든 캐시(scan.load, 원자 모듈 메모)를 비운다."""
    E.set_bar_offset(minutes)
    S.load.cache_clear()
    for m in mods() + [importlib.import_module("atoms_regime")] if (E.HERE / "atoms_regime.py").exists() else mods():
        for v in vars(m).values():
            if callable(getattr(v, "cache_clear", None)):
                v.cache_clear()
            elif isinstance(v, dict) and v is getattr(m, "_MEMO", None):
                v.clear()


def base_of(c):
    return (c["pair"], int(c["size"]), c["mode"], c["red"], c["entry"], c["exec"])


def mask_of(c, ev):
    """조합의 필터를 사건표 ev 에 계산한다."""
    if c["filt"] == "ALL":
        return np.ones(len(ev), bool)
    p, s, m, r, e, _ = base_of(c)
    A = C.union_atoms(E.Ctx(p, s, m, r, e, ev), mods())
    out = np.ones(len(ev), bool)
    for name in c["filt"].split(" & "):
        v = np.asarray(A[name])
        out &= np.where(np.isnan(v.astype(float)), False, v.astype(bool))
    return out


def evaluate(c, cost_mult=1.0):
    base = base_of(c)
    ev, R, XT = S.load(base)
    s = E.EXIT_NAMES.index(c["exit"])
    m = (ev["k"].to_numpy() == int(c["k"])) & mask_of(c, ev)
    sub = ev[m].reset_index(drop=True)
    r = R[m, s].copy()
    xt = XT[m, s]
    if cost_mult != 1.0:
        exe = E.PAIRS[c["pair"]][1]
        cost = E.load_costs()[exe]
        hs_in = np.array([cost[E.PHASES[p]] for p in sub["ph_entry"].to_numpy()])
        ph_out = E.phase_of_time(np.where(xt > 0, xt, sub["t_entry"].to_numpy()))
        hs_out = np.array([cost[E.PHASES[p]] for p in ph_out])
        r = (1 + r) * (1 - (cost_mult - 1) * hs_in) * (1 - (cost_mult - 1) * hs_out) - 1
    rep, take = E.strategy_report(sub, r, xt)
    ev_h2 = E.window_mask(sub["sd_entry"].to_numpy(), "h2")
    rep["h2_event"] = E.stats(r[ev_h2])
    trades = sub[take].assign(ret=r[take], t_exit=xt[take])
    return rep, trades


def neighbors(c):
    out = []
    i = E.SIZES.index(int(c["size"]))
    for j in (i - 1, i + 1):
        if 0 <= j < len(E.SIZES):
            out.append({**c, "size": E.SIZES[j]})
    for k in (int(c["k"]) - 1, int(c["k"]) + 1):
        if 2 <= k <= E.KMAX:
            out.append({**c, "k": k})
    return out


def gate(c):
    """protocol §4.5 관문 8개. 반환: (통과 여부, 세부 dict)."""
    rep, trades = evaluate(c)
    h2, q4 = rep["h2"], rep["q4"]
    d = {"h2_seq_compound": h2["compound"], "h2_seq_mean": h2["mean"], "h2_seq_n": h2["n"],
         "h2_event_t": rep["h2_event"]["t"], "q4_mean": q4["mean"], "q4_n": q4["n"]}
    g = {}
    g["h2_seq_positive"] = bool(h2["n"] > 0 and h2["compound"] > 0 and h2["mean"] > 0)
    g["h2_event_t>=1.5"] = bool(np.nan_to_num(rep["h2_event"]["t"], nan=-9) >= 1.5)
    g["q4_mean>0"] = bool(q4["n"] > 0 and q4["mean"] > 0)
    ev, R, XT = S.load(base_of(c))
    m = (ev["k"].to_numpy() == int(c["k"])) & mask_of(c, ev)
    bl = S.baseline(base_of(c), c["exit"], ev[m])
    d["anybar_h2"] = bl["h2"]
    d["h2_event_mean"] = rep["h2_event"]["mean"]
    g["beats_anybar_h2"] = bool(np.nan_to_num(rep["h2_event"]["mean"], nan=-9) > np.nan_to_num(bl["h2"], nan=9))
    nb = []
    for c2 in neighbors(c):
        try:
            r2, _ = evaluate(c2)
            nb.append(r2["h2_event"]["mean"])
        except Exception:  # noqa: BLE001 — 이웃 base 가 없으면 실패로 센다
            nb.append(np.nan)
    d["neighbors_h2_event_mean"] = nb
    g["neighbors_half_positive"] = bool(np.mean([np.nan_to_num(v, nan=-1) > 0 for v in nb]) >= 0.5) if nb else False
    months_h2 = {k: v for k, v in rep["monthly"].items() if k >= "2026-07"}
    d["months_h2"] = months_h2
    g["h2_months_60pct_positive"] = bool(len(months_h2) > 0 and np.mean([v > 0 for v in months_h2.values()]) >= 0.6)
    if c["exec"] == "free":
        rk, _ = evaluate({**c, "exec": "kst"})
        d["kst_h2_compound"] = rk["h2"]["compound"]
        g["kst_h2_positive"] = bool(rk["h2"]["n"] > 0 and rk["h2"]["compound"] > 0)
    else:
        g["kst_h2_positive"] = g["h2_seq_positive"]
    r2x, _ = evaluate(c, cost_mult=2.0)
    d["cost2x_h2_compound"] = r2x["h2"]["compound"]
    g["cost2x_h2_positive"] = bool(r2x["h2"]["n"] > 0 and r2x["h2"]["compound"] > 0)
    d["gates"] = g
    return all(g.values()), d, rep, trades
