"""탐색 도구(2026-12-07): 기본 사건 집합(base) 목록·로드, 원자 필터 선별(screen), 원자 개선폭(lift), 순차 성과(seq).

base = (pair, size, mode, red, entry, execmode). 한 base 안에 k = 2~6(연속 음봉 수)이 모두 들어 있다.
선별 통계는 사건 단위(겹침 허용) 평균이다 — 빠른 1차 거르기용. 최종 성과·월별·누적은 seq()의 겹치지 않는 순차 거래로 잰다.
"""
from functools import lru_cache
import itertools

import numpy as np
import pandas as pd

import engine as E

WIN = ("h1", "h2", "q4", "y2026", "aux2025")
KS = (2, 3, 4, 5, 6)
CANON_EXITS = ("C0", "C1", "H3", "K_END", "K_NEXT", "G|C1", "SL5TP5|C1", "SL3TP3|C0")


def base_list(pairs=None, sizes=None, modes=None, reds=None, entries=None, execs=None):
    out = []
    for p, s, m, r, e, x in itertools.product(pairs or tuple(E.PAIRS), sizes or E.SIZES, modes or E.MODES,
                                              reds or E.REDS, entries or E.ENTRIES, execs or E.EXECS):
        if E.PAIRS[p][0] in E.CRYPTO and m != "24h":
            continue
        out.append((p, s, m, r, e, x))
    return out


ALL_BASES = base_list()                                                   # 624
CORE = base_list(sizes=(30, 40, 60), modes=("24h",), reds=("co",))       # 60: 사용자 초점(24시간·빨간 봉)과 이웃 봉
FOCUS40 = base_list(sizes=(40,), modes=("24h",), reds=("co",))            # 20


def key(base):
    return "|".join(map(str, base))


@lru_cache(maxsize=96)
def load(base):
    """(ev, R, XT). R[n×118] 순수익률(실행 인버스 기준, 반 호가 반영), XT 청산 시각 ns."""
    return E.exit_matrix(*base)


def masks_for(atom_fn, base, ev=None):
    if ev is None:
        ev = load(base)[0]
    p, s, m, r, e, _ = base
    raw = atom_fn(E.Ctx(p, s, m, r, e, ev))
    names, cols = [], []
    for name, v in raw.items():
        v = np.asarray(v)
        if v.shape != (len(ev),):
            raise ValueError(f"{name}: 길이 {v.shape} ≠ {len(ev)}")
        if v.dtype != bool:
            v = np.where(np.isnan(v.astype(float)), False, v.astype(bool))
        names.append(name)
        cols.append(v)
    M = np.column_stack(cols) if cols else np.zeros((len(ev), 0), bool)
    return names, M


def _agg(M, R, wm):
    """M[n×F] bool, R[n×S], wm[n] → cnt, mean, t (F×S)."""
    V = ~np.isnan(R)
    Rz = np.where(V, R, 0.0)
    Mw = (M & wm[:, None]).astype(np.float64)
    cnt = Mw.T @ V.astype(np.float64)
    s1 = Mw.T @ Rz
    s2 = Mw.T @ (Rz * Rz)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = s1 / cnt
        var = (s2 - cnt * mean * mean) / (cnt - 1)
        t = mean / np.sqrt(var / cnt)
    return cnt, mean, t


def screen(atom_fn, bases=CORE, ks=KS, exits=None, min_n_h1=15, with_all=True):
    """원자마다(기본 'ALL' = 필터 없음 포함) base × k × 청산의 창별 사건 통계. n_h1 ≥ min_n_h1 행만 남긴다.
    반환 열: base 6열, k, atom, exit, {w}_n, {w}_mean, {w}_t (w ∈ WIN)."""
    ex_idx = [E.EXIT_NAMES.index(x) for x in (exits or E.EXIT_NAMES)]
    frames = []
    for base in bases:
        ev, R, _ = load(base)
        if len(ev) == 0:
            continue
        names, M = masks_for(atom_fn, base, ev)
        if with_all:
            names = ["ALL"] + names
            M = np.column_stack([np.ones(len(ev), bool), M])
        Rs = R[:, ex_idx]
        sd = ev["sd_entry"].to_numpy()
        kk = ev["k"].to_numpy()
        wms = {w: E.window_mask(sd, w) for w in WIN}
        for k in ks:
            km = kk == k
            if km.sum() < min_n_h1:
                continue
            res = {w: _agg(M, Rs, km & wms[w]) for w in WIN}
            keep = res["h1"][0] >= min_n_h1
            fi, si = np.nonzero(keep)
            if len(fi) == 0:
                continue
            d = {"pair": base[0], "size": base[1], "mode": base[2], "red": base[3], "entry": base[4], "exec": base[5],
                 "k": k, "atom": np.array(names)[fi], "exit": np.array(E.EXIT_NAMES)[np.array(ex_idx)[si]]}
            for w in WIN:
                cnt, mean, t = res[w]
                d[f"{w}_n"] = cnt[fi, si].astype(np.int32)
                d[f"{w}_mean"] = mean[fi, si].astype(np.float32)
                d[f"{w}_t"] = t[fi, si].astype(np.float32)
            frames.append(pd.DataFrame(d))
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    for c in ("pair", "mode", "red", "entry", "exec", "atom", "exit"):
        out[c] = out[c].astype("category")
    return out


def lift(df, exits=CANON_EXITS, ks=(3, 4), windows=("h1", "h2", "q4")):
    """원자별 개선폭: 같은 (base, k, 청산) 칸의 'ALL'(필터 없음) 평균 대비 차이. 칸들의 중앙값과 양(+) 비율.
    한 원자가 두 반기·최근 분기 모두에서 꾸준히 낫다면 median_h1·median_h2·median_q4 > 0, pos_* > 0.5 다."""
    d = df[df["exit"].isin(exits) & df["k"].isin(ks)].copy()
    cell = ["pair", "size", "mode", "red", "entry", "exec", "k", "exit"]
    base = d[d["atom"] == "ALL"].set_index(cell)
    d = d[d["atom"] != "ALL"]
    rows = []
    for atom, g in d.groupby("atom", observed=True):
        g = g.set_index(cell)
        r = {"atom": atom, "cells": len(g)}
        for w in windows:
            ok = g[f"{w}_n"] >= 5
            diff = (g.loc[ok, f"{w}_mean"] - base[f"{w}_mean"].reindex(g.index[ok])).dropna()
            r[f"median_{w}"] = float(diff.median()) if len(diff) else np.nan
            r[f"pos_{w}"] = float((diff > 0).mean()) if len(diff) else np.nan
            r[f"n_{w}"] = float(g.loc[ok, f"{w}_n"].median()) if ok.any() else 0
        rows.append(r)
    return pd.DataFrame(rows).sort_values("median_h1", ascending=False)


def seq(base, k, mask=None, exit_name="C1"):
    """겹치지 않는 순차 거래 성과(창별·2026 월별)와 거래 목록."""
    ev, R, XT = load(base)
    s = E.EXIT_NAMES.index(exit_name)
    m = (ev["k"].to_numpy() == k) if k is not None else np.ones(len(ev), bool)
    if mask is not None:
        m &= mask
    sub = ev[m].reset_index(drop=True)
    rep, take = E.strategy_report(sub, R[m, s], XT[m, s])
    trades = sub[take].assign(ret=R[m, s][take], t_exit=XT[m, s][take])
    return rep, trades


def baseline(base, exit_name, ev_sub):
    """'아무 봉' 대조: 같은 pair·size·mode·exec 의 모든 봉 종가 진입 중, ev_sub 와 같은 시간대(ph_entry)·한국시각
    시(hour) 분포로 가중한 평균 수익률. 반환: {window: 평균}."""
    p, s, m, r, e, x = base
    evA, RA, _ = load((p, s, m, r, "all", x))
    si = E.EXIT_NAMES.index(exit_name)
    hourA = ((evA["t_entry"].to_numpy() // E.NS_HOUR) % 24)
    hourS = ((ev_sub["t_entry"].to_numpy() // E.NS_HOUR) % 24)
    out = {}
    for w in WIN:
        wa = E.window_mask(evA["sd_entry"].to_numpy(), w)
        ws = E.window_mask(ev_sub["sd_entry"].to_numpy(), w)
        if ws.sum() == 0:
            out[w] = np.nan
            continue
        a = pd.DataFrame({"h": hourA[wa], "r": RA[wa, si]}).dropna().groupby("h")["r"].mean()
        wts = pd.Series(hourS[ws]).value_counts(normalize=True)
        common = wts.index.intersection(a.index)
        out[w] = float((a[common] * wts[common]).sum() / wts[common].sum()) if len(common) else np.nan
    return out
