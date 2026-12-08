"""40분봉 EMA 단타 검증 (갈래 A4 'ema40_validate', 2026-12-08).

A3(ema40) shortlist 25개 설정(사용자 규칙 reg/ext x X0/X1 포함)을 다음으로 검증한다. 엔진은 code/ema40/engine.py 그대로.
 (1) 무작위 대조 P1: 같은 종목·종목별 같은 거래 수·같은 보유 봉 수, 진입 봉은 같은 구간 안 같은 봉 종류
     (reg 설정은 정규장 봉, ext 설정은 프리/정규/애프터 봉 종류별)에서 균등 추출. 체결 규칙(X0/X1)·비용·손절 같음. 500회.
     P2(조건 맞춤): 진입 후보를 추세 조건이 성립하는 봉(B: 종가<EMA_L, BB: 종가·EMAF·EMAS<EMA_L, A: 종가>EMA_L)으로 제한.
     cond N은 조건이 없어 P2=P1(따로 돌리지 않음).
 (2) 체결·비용: +1봉 지연(진입·청산 신호를 한 봉 늦게 처리, 미리 건 손절은 그대로), 편도 0/0.05/0.10/0.20/0.30%
     (정규장 밖 +0.15%), X0 대 X1.
 (3) 이동 전방 검증: U_T 전체 그리드(12,800 설정)에서 매달(2~12월) 직전 3개월·1개월 t 1위(최소 20거래, 1개월은 10거래도)를
     그달에 쓴다. 고르기 재료는 경계 전에 청산된 거래만(A3 rolling_raw.npz).
 (4) 이웃 안정성: SEL 상위 5개(+사용자 규칙 reg X0) 설정의 한 칸 이웃 CONF 평균 분포(U_T 그리드).
 (5) 집중도: 상위 10거래의 순손익 비중, 상위 5거래 제외 평균.
 사전 합격선(PASS): SEL P1 p<0.05 AND X1·기본 비용 CONF 평균>0 AND X1·+1봉 지연 CONF 평균>0.
실행(저장소 루트): py -X utf8 data/derived/analysis/core_swing_20261208/code/ema40_validate/validate.py
결과: results/ema40_validate/summary.json + CSV
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CODE, "ema40"))
sys.path.insert(0, CODE)
import common as C  # noqa: E402
import engine as E  # noqa: E402
import run_grid as G  # noqa: E402
import analyze as A  # noqa: E402

OUT = os.path.join(C.RESULTS, "ema40_validate")
SRC = os.path.join(C.RESULTS, "ema40")
REPS = 500
PWINS = ("SEL", "CONF", "Q", "Y26")
RWINS = ("SEL", "CONF", "Q", "Y26", "JUL", "OCTNOV", "REB")
COSTS = (0.0, 0.0005, 0.0010, 0.0020, 0.0030)
EXT_ADD = 0.0015
WIN_ORD = {w: (G.day_ord(a), G.day_ord(b)) for w, (a, b) in C.WINDOWS.items()}

_MEM = None


def _init(mem):
    global _MEM
    _MEM = mem


# ───────────────────────── 거래 실행(지연 포함) ─────────────────────────
def shift(x: np.ndarray, k: int) -> np.ndarray:
    if k == 0:
        return x
    out = np.zeros_like(x)
    out[k:] = x[:-k]
    return out


def sym_trades(sym, cfg: E.Cfg, days, delay=0, M=None, B=None) -> pd.DataFrame:
    """engine.simulate_masks 그대로. delay>0이면 진입·청산·취소 신호 마스크를 delay봉 뒤로 민다
    (= 신호를 한 봉 늦게 알고 그 봉 완성 뒤 첫 허용 분에 체결)."""
    M = E.minute_arrays(sym) if M is None else M
    B = E.bar_arrays(sym, cfg.sess) if B is None else B
    if len(M["mts"]) == 0 or len(B["be"]) < 3:
        return pd.DataFrame(columns=E.COLUMNS)
    sig = E.signal_masks(B, cfg.F, cfg.S, cfg.L, cfg.cond)
    mem = np.isin(B["bday"], np.asarray(days, np.int64)) & (B["bday"] >= E.FIRST_DAY)
    ent = sig & mem
    exs = E.exit_mask(B, cfg.F, cfg.S, cfg.d)
    r = E.simulate_masks(M, B, shift(ent, delay), shift(exs, delay), shift(sig, delay), cfg)
    return E.to_frame(sym, M, B, r)


def all_trades(cfg: E.Cfg, delay=0) -> pd.DataFrame:
    parts = [sym_trades(s, cfg, _MEM[s], delay) for s in sorted(_MEM)]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=E.COLUMNS + ["day"])
    df = pd.concat(parts, ignore_index=True)
    df["day"] = (E._naive_et_ns(df["entry_fill"]) // E.NS_DAY).astype(np.int64)
    return df


def wmask(df, w):
    a, b = WIN_ORD[w]
    return ((df["day"] >= a) & (df["day"] <= b)).to_numpy()


def stats(v: np.ndarray) -> dict:
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": None}
    sd = v.std(ddof=1) if n > 1 else np.nan
    return {"n": n, "mean": round(float(v.mean()), 5), "median": round(float(np.median(v)), 5),
            "win": round(float((v > 0).mean()), 4), "sum": round(float(v.sum()), 4),
            "t": round(float(v.mean() / (sd / np.sqrt(n))), 3) if n > 1 and sd > 0 else None}


def table(df, col="net", wins=RWINS) -> dict:
    return {w: stats(df.loc[wmask(df, w), col].to_numpy()) for w in wins}


# ───────────────────────── 무작위 대조(numba) ─────────────────────────
@njit(cache=True)
def _placebo(tb, hh, be, mts, mop, mreg, nxt, tab, use_stop, stop, cost_reg, cost_ext):
    n = tb.size
    nb = be.size
    nm = mts.size
    out = np.full(n, np.nan)
    lv = tab.shape[0]
    for q in range(n):
        t = tb[q]
        if t < 0:
            continue
        m0 = np.searchsorted(mts, be[t])
        if m0 >= nm:
            continue
        mf = nxt[m0]
        if mf >= nm:
            continue
        k = np.searchsorted(be, mts[mf], side="right") + hh[q] - 1
        if k >= nb:
            continue
        mx0 = np.searchsorted(mts, be[k])
        if mx0 >= nm:
            continue
        mx = nxt[mx0]
        if mx >= nm:
            continue
        epx = mop[mf]
        xpx = mop[mx]
        xreg = mreg[mx]
        if use_stop:
            sp = epx * (1.0 - stop)
            a = mf + 1
            b = mx
            for l in range(lv - 1, -1, -1):
                w = 1 << l
                if a + w <= b and tab[l, a] > sp:
                    a += w
            if a < b:
                xpx = mop[a] if mop[a] < sp else sp
                xreg = True
        ce = cost_reg if mreg[mf] else cost_ext
        cx = cost_reg if xreg else cost_ext
        out[q] = xpx * (1.0 - cx) / (epx * (1.0 + ce)) - 1.0
    return out


@njit(cache=True)
def _placebo_exit(tb, be, nxt_exs, mts, mop, mcl, mreg, nxt, close_ts, mh, mtm_idx, tab, use_stop, stop,
                  cost_reg, cost_ext):
    """P3: 무작위 진입 + 전략 자신의 청산 규칙(EMA 청산 신호·손절·보유 한도·자료 끝 평가). 체결은 같은 규칙.
    engine._sim과 다른 점: 대기 주문 취소(진입 전 청산 신호, X1 청산 대기 중 재진입 신호)는 넣지 않는다."""
    n = tb.size
    nb = be.size
    nm = mts.size
    BIG = np.int64(2 ** 62)
    out = np.full(n, np.nan)
    hold = np.full(n, -1, np.int64)
    lv = tab.shape[0]
    for q in range(n):
        t = tb[q]
        if t < 0:
            continue
        m0 = np.searchsorted(mts, be[t])
        if m0 >= nm:
            continue
        mf = nxt[m0]
        if mf >= nm:
            continue
        tf = mts[mf]
        k = np.searchsorted(be, tf, side="right")
        if k <= t:
            k = t + 1
        tmh = BIG
        if mh > 0:
            c = np.searchsorted(close_ts, tf, side="right")
            if c + mh - 1 < close_ts.size:
                tmh = close_ts[c + mh - 1]
        ks = nxt_exs[k] if k < nb else nb
        tsig = be[ks] if ks < nb else BIG
        trig = tmh if tmh <= tsig else tsig
        mtm = trig >= BIG
        mx = -1
        if not mtm:
            mx0 = np.searchsorted(mts, trig)
            if mx0 >= nm:
                mtm = True
            else:
                mx = nxt[mx0]
                if mx >= nm:
                    mtm = True
        if mtm:
            mx = mtm_idx if mtm_idx > mf else nm - 1
            xpx = mcl[mx]
            lim = mx + 1
        else:
            xpx = mop[mx]
            lim = mx
        xreg = mreg[mx]
        if use_stop:
            sp = mop[mf] * (1.0 - stop)
            a = mf + 1
            b = lim
            for l in range(lv - 1, -1, -1):
                w = 1 << l
                if a + w <= b and tab[l, a] > sp:
                    a += w
            if a < b:
                xpx = mop[a] if mop[a] < sp else sp
                xreg = True
                mx = a
        ce = cost_reg if mreg[mf] else cost_ext
        cx = cost_reg if xreg else cost_ext
        out[q] = xpx * (1.0 - cx) / (mop[mf] * (1.0 + ce)) - 1.0
        hold[q] = np.searchsorted(be, mts[mx], side="right") - np.searchsorted(be, tf, side="right")
    return out, hold


def min_table(M) -> np.ndarray:
    lo = np.where(M["mreg"], M["mlo"], np.inf)
    n = len(lo)
    lv = max(1, int(np.ceil(np.log2(max(n, 2)))) + 1)
    tab = np.full((lv, n), np.inf)
    tab[0] = lo
    for l in range(1, lv):
        w = 1 << (l - 1)
        tab[l, : n - w] = np.minimum(tab[l - 1, : n - w], tab[l - 1, w:])
        tab[l, n - w:] = tab[l - 1, n - w:]   # 쓰지 않는 꼬리(a+2^l<=b 검사로 걸러짐)
    return tab


def bar_type(sym, sess) -> np.ndarray:
    b = C.bars(sym, 40, sess)
    mod = b.index.hour * 60 + b.index.minute
    return np.asarray(np.where(mod < C.REG_OPEN, 0, np.where(mod >= C.REG_CLOSE, 2, 1)), np.int64)


def cond_mask(B, cfg: E.Cfg) -> np.ndarray:
    c, el = B["close"], E.ema_of(B, cfg.L)
    if cfg.cond == "B":
        return c < el
    if cfg.cond == "BB":
        return (c < el) & (E.ema_of(B, cfg.F) < el) & (E.ema_of(B, cfg.S) < el)
    if cfg.cond == "A":
        return c > el
    return np.ones(len(c), bool)


def placebo(cfg: E.Cfg, tr: pd.DataFrame, kinds=("P1", "P2"), seed=20261208) -> dict:
    """반환 {kind: {win: 통계}}. 각 종목·구간·봉 종류별로 실제 거래 수만큼 진입 봉을 뽑는다(보유 봉 수는 실제 거래 값)."""
    rng = np.random.default_rng(seed)
    acc = {k: {w: [np.zeros(REPS), np.zeros(REPS)] for w in PWINS} for k in kinds}
    fallback = {k: 0 for k in kinds}
    empty = {k: 0 for k in kinds}
    hsum = {w: 0.0 for w in PWINS}
    hcnt = {w: 0 for w in PWINS}
    for sym, g in tr.groupby("symbol"):
        M = E.minute_arrays(sym)
        B = E.bar_arrays(sym, cfg.sess)
        be = B["be"]
        nb = len(be)
        btype = bar_type(sym, cfg.sess)
        mem = np.isin(B["bday"], np.asarray(_MEM[sym], np.int64)) & (B["bday"] >= E.FIRST_DAY)
        cm = cond_mask(B, cfg)
        nxt = M["nxt_x1"] if cfg.exe == "X1" else (M["nxt_reg"] if cfg.sess == "reg" else M["nxt_ext"])
        tab = min_table(M) if cfg.stop else np.full((1, 1), np.inf)
        nxt_exs = E._next_true(E.exit_mask(B, cfg.F, cfg.S, cfg.d))
        # 손절 청산 거래는 손절이 난 봉까지 포함해야 같은 노출 구간이 된다(실제 거래를 넣으면 순수익이 정확히 재현됨: kernel_check)
        h_all = np.maximum(g["bars_held"].to_numpy(np.int64), 1) + (g["reason"].to_numpy() == "stop")
        typ_all = btype[g["entry_bar"].to_numpy(np.int64)]
        for w in PWINS:
            a, b = WIN_ORD[w]
            wm = ((g["day"] >= a) & (g["day"] <= b)).to_numpy()
            if not wm.any():
                continue
            h, typ = h_all[wm], typ_all[wm]
            inwin = mem & (B["bday"] >= a) & (B["bday"] <= b)
            for kind in kinds:
                base = inwin & cm if kind == "P2" else inwin
                tb = np.full((REPS, len(h)), -1, np.int64)
                for j in range(len(h)):
                    cand = np.flatnonzero(base & (btype == typ[j]))
                    hj = 1 if kind == "P3" else h[j]
                    cand = cand[cand < nb - hj - 1]
                    if len(cand) == 0:
                        fallback[kind] += 1
                        cand = np.flatnonzero(base)
                        cand = cand[cand < nb - hj - 1]
                    if len(cand) == 0:
                        empty[kind] += 1
                        continue
                    tb[:, j] = cand[rng.integers(0, len(cand), REPS)]
                if kind == "P3":
                    net, hold = _placebo_exit(tb.ravel().copy(), be, nxt_exs, M["mts"], M["mop"], M["mcl"], M["mreg"],
                                              nxt, M["close_ts"], int(cfg.maxhold or 0), int(M["mtm_idx"][0]), tab,
                                              bool(cfg.stop), float(cfg.stop or 0.0), C.COST_REG, C.COST_EXT)
                    net = net.reshape(tb.shape)
                    acc[kind][w][0] += np.nansum(net, axis=1)
                    acc[kind][w][1] += np.isfinite(net).sum(axis=1)
                    hsum[w] += float(hold[hold >= 0].sum())
                    hcnt[w] += int((hold >= 0).sum())
                    continue
                hh = np.broadcast_to(h, tb.shape).ravel().copy()
                net = _placebo(tb.ravel().copy(), hh, be, M["mts"], M["mop"], M["mreg"], nxt, tab,
                               bool(cfg.stop), float(cfg.stop or 0.0), C.COST_REG, C.COST_EXT).reshape(tb.shape)
                acc[kind][w][0] += np.nansum(net, axis=1)
                acc[kind][w][1] += np.isfinite(net).sum(axis=1)
    out = {}
    for kind in kinds:
        out[kind] = {"fallback_any_bar_type": fallback[kind], "no_candidate": empty[kind]}
        for w in PWINS:
            m = wmask(tr, w)
            if not m.any():
                continue
            actual = float(tr.loc[m, "net"].mean())
            s, c = acc[kind][w]
            dist = s / np.maximum(c, 1)
            out[kind][w] = {"n": int(m.sum()), "actual": round(actual, 5), "rand_mean": round(float(dist.mean()), 5),
                            "rand_p05": round(float(np.percentile(dist, 5)), 5),
                            "rand_p95": round(float(np.percentile(dist, 95)), 5),
                            "pctile": round(float((dist < actual).mean()), 4),
                            "p": round(float((1 + (dist >= actual).sum()) / (REPS + 1)), 4),
                            "valid_share": round(float(c.mean() / m.sum()), 4)}
            if kind == "P3":
                out[kind][w]["rand_bars_held"] = round(hsum[w] / max(hcnt[w], 1), 1)
                out[kind][w]["actual_bars_held"] = round(float(tr.loc[m, "bars_held"].mean()), 1)
    return out


def kernel_check(cids) -> dict:
    """무작위 대조 계산식 확인: 실제 진입 봉·보유 봉 수를 넣으면 실제 순수익이 나와야 한다(신호·손절 청산 거래)."""
    out = {}
    for cid in cids:
        cfg = E.as_cfg(parse(cid))
        tr = all_trades(cfg)
        tr = tr[tr.reason.isin(["signal", "stop"]) & (tr.bars_held >= 1)]
        diffs = []
        for sym, g in tr.groupby("symbol"):
            M, B = E.minute_arrays(sym), E.bar_arrays(sym, cfg.sess)
            nxt = M["nxt_x1"] if cfg.exe == "X1" else (M["nxt_reg"] if cfg.sess == "reg" else M["nxt_ext"])
            tab = min_table(M) if cfg.stop else np.full((1, 1), np.inf)
            hh = g["bars_held"].to_numpy(np.int64) + (g["reason"].to_numpy() == "stop")
            net = _placebo(g["entry_bar"].to_numpy(np.int64), hh, B["be"], M["mts"],
                           M["mop"], M["mreg"], nxt, tab, bool(cfg.stop), float(cfg.stop or 0.0), C.COST_REG, C.COST_EXT)
            diffs.append(np.abs(net - g["net"].to_numpy()))
        d = np.concatenate(diffs)
        out[cid] = {"trades": int(len(d)), "exact_share": round(float((d < 1e-9).mean()), 4),
                    "max_abs_diff": round(float(np.nanmax(d)), 6)}
    return out


# ───────────────────────── 비용·집중도 ─────────────────────────
def cost_table(tr) -> dict:
    out = {}
    ee = tr["entry_ext"].to_numpy(bool)
    xe = tr["exit_ext"].to_numpy(bool)
    g = tr["gross"].to_numpy()
    for c in COSTS:
        net = (1 + g) * (1 - (c + EXT_ADD * xe)) / (1 + (c + EXT_ADD * ee)) - 1
        d = tr.assign(net_c=net)
        out[f"{c * 100:.2f}%"] = {w: stats(d.loc[wmask(d, w), "net_c"].to_numpy())["mean"] for w in PWINS}
    return out


def concentration(tr) -> dict:
    out = {}
    for w in ("SEL", "CONF", "Q", "Y26"):
        v = np.sort(tr.loc[wmask(tr, w), "net"].to_numpy())[::-1]
        if len(v) < 11:
            out[w] = {"n": len(v)}
            continue
        tot = v.sum()
        out[w] = {"n": len(v), "total_net_sum": round(float(tot), 4), "top10_sum": round(float(v[:10].sum()), 4),
                  "top10_share_of_total": round(float(v[:10].sum() / tot), 3) if tot != 0 else None,
                  "top10_share_of_gross_profit": round(float(v[:10].sum() / v[v > 0].sum()), 3) if (v > 0).any() else None,
                  "mean": round(float(v.mean()), 5), "mean_ex_top5": round(float(v[5:].mean()), 5),
                  "sum_ex_top10": round(float(v[10:].sum()), 4)}
    return out


# ───────────────────────── 설정 하나 처리(작업자) ─────────────────────────
def work(cid: str):
    t0 = time.time()
    cfg = E.as_cfg(parse(cid))
    tr = all_trades(cfg)
    tr1 = all_trades(cfg, delay=1)
    res = {"config_id": cid, "base": table(tr), "delay1": table(tr1), "cost": cost_table(tr),
           "concentration": concentration(tr),
           "placebo": placebo(cfg, tr, ("P1", "P3") if cfg.cond == "N" else ("P1", "P2", "P3")),
           "ext_fill_share": round(float((tr["entry_ext"].mean() + tr["exit_ext"].mean()) / 2), 4) if len(tr) else None,
           "delayed_share": round(float(tr["delayed"].mean()), 4) if len(tr) else None,
           "reasons": tr["reason"].value_counts().to_dict()}
    if cfg.cond == "N":
        res["placebo"]["P2"] = {"same_as": "P1 (cond N에는 추세 조건이 없다)"}
    res["runtime_s"] = round(time.time() - t0, 1)
    return cid, res, tr.assign(config_id=cid)


def parse(cid: str) -> dict:
    p = cid.split("_")
    f, s = p[2][1:].split("S")
    return {"sess": p[0], "L": int(p[1][1:]), "F": int(f), "S": int(s), "cond": p[3], "d": float(p[4][1:]),
            "stop": None if p[5] == "sNone" else float(p[5][1:]),
            "maxhold": None if p[6] == "mhNone" else int(p[6][2:]), "exe": p[7]}


def twin(cid: str) -> str:
    return cid[:-2] + ("X1" if cid.endswith("X0") else "X0")


# ───────────────────────── 이웃 안정성 ─────────────────────────
ORDERED = {"sess": list(G.SESS), "L": list(G.LS), "FS": list(G.FS), "d": list(G.DS), "stop": [0.0, 0.05],
           "maxhold": [0, 10], "exe": list(G.EXES)}


def neighbours(w: pd.DataFrame, cid: str) -> dict:
    r = w.loc[cid]
    base = {"sess": r.sess, "L": int(r.L), "FS": (int(r.F), int(r.S)), "cond": r.cond, "d": round(float(r.d), 6),
            "stop": round(float(r.stop), 6), "maxhold": int(r.maxhold), "exe": r.exe}
    keyix = {(x.sess, int(x.L), (int(x.F), int(x.S)), x.cond, round(float(x.d), 6), round(float(x.stop), 6),
              int(x.maxhold), x.exe): i for i, x in w.iterrows()}
    rows = []
    for p in ("sess", "L", "FS", "cond", "d", "stop", "maxhold", "exe"):
        if p == "cond":
            alts = [c for c in G.CONDS if c != base["cond"]]
        else:
            vals = [tuple(v) if isinstance(v, (list, tuple)) else (round(float(v), 6) if p in ("d", "stop") else v)
                    for v in ORDERED[p]]
            i = vals.index(base[p])
            alts = [vals[j] for j in (i - 1, i + 1) if 0 <= j < len(vals)]
        for v in alts:
            k = dict(base, **{p: v})
            nid = keyix.get((k["sess"], k["L"], k["FS"], k["cond"], k["d"], k["stop"], k["maxhold"], k["exe"]))
            if nid is None:
                continue
            x = w.loc[nid]
            rows.append({"center": cid, "param": p, "value": str(v), "neighbour": nid,
                         "identical_trades": bool(x.fp == r.fp),
                         "n_SEL": int(x.n_SEL), "mean_SEL": float(x.mean_SEL), "t_SEL": float(x.t_SEL),
                         "n_CONF": int(x.n_CONF), "mean_CONF": float(x.mean_CONF), "mean_Q": float(x.mean_Q)})
    df = pd.DataFrame(rows)
    dd = df[~df.identical_trades]
    v = dd["mean_CONF"].to_numpy()
    summ = {"center_SEL": round(float(r.mean_SEL), 5), "center_CONF": round(float(r.mean_CONF), 5),
            "center_Q": round(float(r.mean_Q), 5), "neighbours": int(len(df)), "distinct_neighbours": int(len(dd)),
            "CONF_min": round(float(v.min()), 5), "CONF_p25": round(float(np.percentile(v, 25)), 5),
            "CONF_median": round(float(np.median(v)), 5), "CONF_p75": round(float(np.percentile(v, 75)), 5),
            "CONF_max": round(float(v.max()), 5), "CONF_positive_share": round(float((v > 0).mean()), 4),
            "SEL_median": round(float(dd["mean_SEL"].median()), 5),
            "Q_median": round(float(dd["mean_Q"].median()), 5)}
    return {"summary": summ, "rows": df}


# ───────────────────────── 이동 전방 검증 ─────────────────────────
def rolling(variants) -> tuple[dict, pd.DataFrame]:
    z = np.load(G.ROLL_RAW)
    m = z["universe"] == "U_T"
    sel, ids, oosraw = z["sel"][m], z["config_id"][m], z["oos"][m]
    months = list(z["months"])
    out, rows, cache = {}, [], {}
    for lb, nmin in variants:
        li = {1: 0, 3: 1}[lb]
        parts = []
        for bi in range(sel.shape[1]):       # 경계 2월 1일 ~ 12월 1일
            n, s, ss = sel[:, bi, li, 0], sel[:, bi, li, 1], sel[:, bi, li, 2]
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = s / n
                var = (ss - n * mean ** 2) / (n - 1)
                t = mean / np.sqrt(var / n)
            t[(n < nmin) | ~np.isfinite(t)] = -np.inf
            if not np.isfinite(t).any():
                continue
            j = int(np.argmax(t))
            cid = str(ids[j])
            month = months[bi + 1][:7]
            if cid not in cache:
                cache[cid] = all_trades(E.as_cfg(parse(cid)))
            df = cache[cid]
            mo = pd.DatetimeIndex(df["entry_fill"]).tz_convert(C.ET).strftime("%Y-%m")
            part = df[mo == month]
            v = part["net"].to_numpy()
            raw = oosraw[j, bi + 1]
            rows.append({"lookback_m": lb, "min_trades": nmin, "month": month, "config_id": cid,
                         "sel_n": int(n[j]), "sel_mean": round(float(mean[j]), 5), "sel_t": round(float(t[j]), 3),
                         "oos_n": len(v), "oos_mean": round(float(v.mean()), 5) if len(v) else None,
                         "oos_sum": round(float(v.sum()), 4),
                         "matches_grid": bool(len(v) == raw[0] and abs(v.sum() - raw[1]) < 1e-6)})
            parts.append(part)
        oos = pd.concat(parts, ignore_index=True)
        mrows = [r for r in rows if r["lookback_m"] == lb and r["min_trades"] == nmin]
        mm = [r["oos_mean"] for r in mrows if r["oos_mean"] is not None]
        mq = [r["oos_mean"] for r in mrows if r["oos_mean"] is not None and r["month"] >= "2026-09"]
        out[f"lb{lb}m_min{nmin}"] = {
            "by_window": table(oos, wins=("Y26", "SEL", "CONF", "Q", "H2", "OCTNOV", "REB")),
            "chained_trade_mean_all": round(float(oos["net"].mean()), 5), "trades": int(len(oos)),
            "cum_monthly_equal_weight": round(float(np.prod([1 + x for x in mm]) - 1), 4),
            "cum_monthly_equal_weight_Sep_Dec": round(float(np.prod([1 + x for x in mq]) - 1), 4),
            "sum_of_trade_nets": round(float(oos["net"].sum()), 4),
            "months_positive": int(sum(x > 0 for x in mm)), "months_negative": int(sum(x <= 0 for x in mm)),
            "months_Sep_Dec_positive": int(sum(x > 0 for x in mq)), "months_Sep_Dec": len(mq),
            "distinct_configs_chosen": len({r["config_id"] for r in mrows}),
            "all_months_match_grid": all(r["matches_grid"] for r in mrows)}
    return out, pd.DataFrame(rows)


# ───────────────────────── 시점 확인(+1봉 지연 경로) ─────────────────────────
def lookahead_check() -> dict:
    import check_lookahead as CL
    rng = np.random.default_rng(1208)
    cfgs = [E.Cfg(sess=s, exe=x) for s in ("reg", "ext") for x in ("X0", "X1")]
    cfgs += [E.as_cfg(parse("reg_L40_F5S15_N_d0.015_s0.05_mhNone_X1")), E.as_cfg(parse("reg_L60_F5S15_B_d0.01_s0.05_mh10_X0"))]
    lo, hi = pd.Timestamp("2026-03-01", tz=C.ET).value, pd.Timestamp("2026-12-01", tz=C.ET).value
    cols = ["entry_fill", "entry_px", "exit_fill", "exit_px", "reason", "net"]
    res, bad, ncmp = [], 0, 0
    for sym in ("NVDA", "AAOI"):
        if sym not in _MEM:
            continue
        full = {c.cid: sym_trades(sym, c, _MEM[sym], 1) for c in cfgs}
        for _ in range(3):
            cut = pd.Timestamp(int(rng.integers(lo, hi)), unit="ns", tz="UTC").tz_convert(C.ET).floor("min")
            d, bars = CL.truncated(sym, cut)
            for c in cfgs:
                a = full[c.cid]
                a = a[(a["exit_fill"] < cut) & (a["reason"] != "mtm")].reset_index(drop=True)[cols]
                b = sym_trades(sym, c, _MEM[sym], 1, M=E.minute_arrays(sym, d), B=E.bar_arrays(sym, c.sess, bars[c.sess]))
                b = b[(b["exit_fill"] < cut) & (b["reason"] != "mtm")].reset_index(drop=True)[cols]
                ok = len(a) == len(b) and a.astype(str).equals(b.astype(str))
                bad += 0 if ok else 1
                ncmp += len(a)
            res.append({"symbol": sym, "cut": str(cut)})
    return {"configs": len(cfgs), "cuts": res, "trades_compared": ncmp, "mismatch_config_cuts": bad}


# ───────────────────────── 메인 ─────────────────────────
def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(SRC, "shortlist.json"), encoding="utf-8") as f:
        sl = json.load(f)
    short = sl["all"]
    members = G.build_universes()["members"]["U_T"]
    _init(members)
    todo = list(dict.fromkeys(short + [twin(c) for c in short]))
    # numba 미리 컴파일(작업자 동시 컴파일 방지)
    tr0 = all_trades(E.USER_RULE)
    placebo(E.USER_RULE, tr0.head(5), ("P1",))
    print("설정", len(todo), "개, 종목", len(members), flush=True)
    results, trades = {}, []
    with ProcessPoolExecutor(6, initializer=_init, initargs=(members,)) as ex:
        for cid, res, tr in ex.map(work, todo):
            results[cid] = res
            trades.append(tr)
            print(cid, res["runtime_s"], "s", round(time.time() - t0, 1), flush=True)
    alltr = pd.concat(trades, ignore_index=True)
    # 재현 확인: 지연 0 거래가 A3 trades_shortlist와 같은지
    ref = pd.read_parquet(os.path.join(SRC, "trades_shortlist.parquet"))
    rep = {}
    for cid in short:
        a = ref[ref.config_id == cid].sort_values(["symbol", "entry_fill"])["net"].to_numpy()
        b = alltr[alltr.config_id == cid].sort_values(["symbol", "entry_fill"])["net"].to_numpy()
        rep[cid] = bool(len(a) == len(b) and np.allclose(a, b))
    # PASS 표
    rows = []
    for cid in short:
        r, x1 = results[cid], results[cid if cid.endswith("X1") else twin(cid)]
        p1 = r["placebo"]["P1"].get("SEL", {})
        p2 = r["placebo"]["P2"]
        p2s = p2.get("SEL", {}) if "same_as" not in p2 else p1
        c1 = p1.get("p", 1) < 0.05
        c2 = (x1["base"]["CONF"]["mean"] or -1) > 0
        c3 = (x1["delay1"]["CONF"]["mean"] or -1) > 0
        rows.append({
            "config_id": cid, "group": "user_rule" if cid in sl["user_rule"] else ("top20" if cid in sl["top20"] else "best_cond"),
            "sel_rank": sl["top20"].index(cid) + 1 if cid in sl["top20"] else None,
            "SEL_n": r["base"]["SEL"]["n"], "SEL_mean": r["base"]["SEL"]["mean"], "SEL_t": r["base"]["SEL"]["t"],
            "CONF_mean": r["base"]["CONF"]["mean"], "Q_mean": r["base"]["Q"]["mean"], "Y26_mean": r["base"]["Y26"]["mean"],
            "P1_SEL_p": p1.get("p"), "P1_SEL_pctile": p1.get("pctile"), "P1_SEL_rand_mean": p1.get("rand_mean"),
            "P2_SEL_p": p2s.get("p"), "P2_SEL_pctile": p2s.get("pctile"), "P2_SEL_rand_mean": p2s.get("rand_mean"),
            "P3_SEL_p": r["placebo"]["P3"].get("SEL", {}).get("p"),
            "P3_SEL_pctile": r["placebo"]["P3"].get("SEL", {}).get("pctile"),
            "P3_SEL_rand_mean": r["placebo"]["P3"].get("SEL", {}).get("rand_mean"),
            "P3_CONF_pctile": r["placebo"]["P3"].get("CONF", {}).get("pctile"),
            "P3_Q_pctile": r["placebo"]["P3"].get("Q", {}).get("pctile"),
            "P1_CONF_pctile": r["placebo"]["P1"].get("CONF", {}).get("pctile"),
            "P1_Q_pctile": r["placebo"]["P1"].get("Q", {}).get("pctile"),
            "P1_Y26_p": r["placebo"]["P1"].get("Y26", {}).get("p"),
            "X1_CONF_mean": x1["base"]["CONF"]["mean"], "X1_Q_mean": x1["base"]["Q"]["mean"],
            "X1_delay1_CONF_mean": x1["delay1"]["CONF"]["mean"], "X1_delay1_Q_mean": x1["delay1"]["Q"]["mean"],
            "X0_delay1_CONF_mean": results[cid if cid.endswith("X0") else twin(cid)]["delay1"]["CONF"]["mean"],
            "own_delay1_SEL_mean": r["delay1"]["SEL"]["mean"],
            "own_cost0_CONF": r["cost"]["0.00%"]["CONF"], "own_cost030_CONF": r["cost"]["0.30%"]["CONF"],
            "SEL_mean_ex_top5": r["concentration"]["SEL"].get("mean_ex_top5"),
            "Y26_top10_share": r["concentration"]["Y26"].get("top10_share_of_total"),
            "c1_placebo_SEL": c1, "c2_X1_CONF_pos": c2, "c3_X1_delay_CONF_pos": c3,
            "PASS": bool(c1 and c2 and c3),
            "PASS_with_P2": bool(c1 and c2 and c3 and (p2s.get("p", 1) < 0.05)),
            "c1_robust_P1_and_P3": bool(c1 and r["placebo"]["P3"].get("SEL", {}).get("p", 1) < 0.05)})
    pas = pd.DataFrame(rows)
    pas.to_csv(os.path.join(OUT, "pass_table.csv"), index=False, encoding="utf-8-sig")
    # 긴 표들
    rob, plc, con = [], [], []
    for cid, r in results.items():
        for var in ("base", "delay1"):
            for w, s in r[var].items():
                rob.append({"config_id": cid, "variant": var, "cost": "base", "window": w, **s})
        for c, d in r["cost"].items():
            for w, m in d.items():
                rob.append({"config_id": cid, "variant": "base", "cost": c, "window": w, "mean": m})
        for k, d in r["placebo"].items():
            for w, s in d.items():
                if isinstance(s, dict):
                    plc.append({"config_id": cid, "placebo": k, "window": w, **s})
        for w, s in r["concentration"].items():
            con.append({"config_id": cid, "window": w, **s})
    pd.DataFrame(rob).to_csv(os.path.join(OUT, "robustness.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(plc).to_csv(os.path.join(OUT, "placebo.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(con).to_csv(os.path.join(OUT, "concentration.csv"), index=False, encoding="utf-8-sig")
    alltr.drop(columns=["day"]).to_parquet(os.path.join(C.CACHE, "ema40_validate", "trades_base.parquet"), index=False)
    print("검증 설정 끝", round(time.time() - t0, 1), flush=True)
    # 이웃
    g = pd.read_parquet(os.path.join(SRC, "grid.parquet"))
    for c in g.columns:
        if isinstance(g[c].dtype, pd.CategoricalDtype):
            g[c] = g[c].astype(str)
        elif g[c].dtype == "float32":
            g[c] = g[c].astype(float)
    g["d"] = g["d"].astype(float).round(6)
    g["stop"] = g["stop"].astype(float).round(6)
    w = A.wide(g[g.universe == "U_T"])
    w["fp"] = A.fingerprint(w)
    nb_sum, nb_rows = {}, []
    for cid in sl["top20"][:5] + ["reg_L60_F10S25_B_d0.005_sNone_mhNone_X0"]:
        nb = neighbours(w, cid)
        nb_sum[cid] = nb["summary"]
        nb_rows.append(nb["rows"])
    pd.concat(nb_rows).to_csv(os.path.join(OUT, "neighbours.csv"), index=False, encoding="utf-8-sig")
    # 이동 전방
    roll, rrows = rolling(((3, 20), (1, 20), (1, 10)))
    rrows.to_csv(os.path.join(OUT, "rolling_months.csv"), index=False, encoding="utf-8-sig")
    print("이동 전방 끝", round(time.time() - t0, 1), flush=True)
    la = lookahead_check()
    kc = kernel_check([c for c in short])
    summary = {
        "design": {"placebo_reps": REPS, "placebo_windows": PWINS,
                   "P1": "같은 종목·구간·봉 종류(ext는 프리/정규/애프터)에서 진입 봉 균등 추출, 종목별 거래 수·보유 봉 수 동일, 같은 체결(X0/X1)·비용·손절",
                   "P2": "P1 + 추세 조건 성립 봉만(B: 종가<EMA_L, BB: 셋 다 <EMA_L, A: 종가>EMA_L). N은 P1과 같음",
                   "P3": "같은 후보 봉에서 무작위 진입 + 전략 자신의 청산 규칙(EMA 청산·손절·보유 한도·자료 끝 평가), 보유 기간은 내생. 손절 설정의 P1·P2는 생존 편향(실제 긴 보유=손절 안 닿은 거래, 무작위는 같은 긴 보유에서 손절에 걸림)으로 전략에 유리하게 기울어 P3를 함께 본다",
                   "p": "단측 (1+#{무작위 평균>=실제})/(500+1)",
                   "delay": "진입·청산·취소 신호를 1봉 뒤로(그 봉 완성 뒤 첫 허용 분 시가), 미리 건 손절·보유 한도는 그대로",
                   "costs": "편도 c(정규장)·c+0.15%(정규장 밖), c in 0/0.05/0.10/0.20/0.30%; 기본 0.10/0.25%",
                   "pass_rule": "SEL P1 p<0.05 AND X1·기본 비용 CONF 평균>0 AND X1·+1봉 지연 CONF 평균>0",
                   "rolling": "U_T 그리드 12,800 설정(cond N은 L 무관 중복 포함), 경계 2/1~12/1 11개, 고르기 재료는 직전 L개월 진입·경계 전 청산 거래",
                   "neighbour": "한 칸 이웃: sess 바꿈, L·(F,S)·d 이웃 값, cond 다른 3개, stop·maxhold·exe 바꿈; 같은 거래 묶음 이웃은 분포에서 제외"},
        "configs_validated": len(short), "distinct_configs_run": len(todo),
        "reproduces_A3_trades": rep, "reproduces_A3_all": all(rep.values()),
        "pass_count": int(pas.PASS.sum()), "pass_with_P2_count": int(pas.PASS_with_P2.sum()),
        "criterion_counts": {"c1_robust_P1_and_P3": int(pas.c1_robust_P1_and_P3.sum()), "c1_placebo_SEL": int(pas.c1_placebo_SEL.sum()), "c2_X1_CONF_pos": int(pas.c2_X1_CONF_pos.sum()),
                             "c3_X1_delay_CONF_pos": int(pas.c3_X1_delay_CONF_pos.sum())},
        "pass_table": rows, "per_config": results, "neighbourhood": nb_sum, "rolling_forward": roll,
        "lookahead_delay_path": la, "placebo_kernel_check": kc, "runtime_s": round(time.time() - t0, 1)}
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=str)
    print(pas[["config_id", "SEL_mean", "P1_SEL_p", "P2_SEL_p", "P3_SEL_p", "X1_CONF_mean", "X1_delay1_CONF_mean", "PASS"]].to_string())
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "by_window"} for k, v in roll.items()}, ensure_ascii=False))
    print("시점 확인", la["trades_compared"], la["mismatch_config_cuts"], "총", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
