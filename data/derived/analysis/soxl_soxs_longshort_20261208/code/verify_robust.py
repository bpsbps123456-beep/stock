"""V3 반박 검증 — 체결 현실성·강건성·2025 (2026-12-08, protocol.md §6 G6·G7·G8). 단계 V3.

후보 42개(분할 A·B 상위 20 + 사용자 본안 2, ../results/candidates.json)마다 y2026·두 확인 창(A_conf·B_conf)·나머지 창을
아래 시나리오로 다시 잰다. 결합·순차는 longshort.py API(LS.combo_windows/simulate_combo) 그대로, 숏 다리 대체 표는
B2 의 short_events_{off10,off20,off30,stress}.parquet 그대로 쓴다.

시나리오
- base       : main 세계(era live, cutoff 2026-12-07 20:00 ET), 엔진 그대로(재현 확인용)
- G6 off10/off20/off30 : 숏 다리 신호 시간봉(SOXL 40분, J1 SOXX 30분) 경계 +10·+20·+30분(B2 표). 롱 다리는 5분봉이라 그대로
- G7 stress  : 두 다리 모두 신호 + 10분 뒤 진입(kst 확인도 미룬 시각) + 반 호가 3배(매수·손절·기한·뒤집기 청산; 목표 체결 문턱은 1배,
               verify3_fill 방식). 숏 = B2 stress 표, 롱 = LS.build_long_events(delay 10, mult 3)
- night_fill_premarket (주, 문자 그대로): 손절·목표·추적 손절이 야간(20:00~04:00 ET, 그리고 늦은 보고가 섞인 04:00 봉)에 걸리면
               거기서 체결되지 않고 첫 프리장 봉(04:05~)의 시가에 시장가로 판다(반 호가 차감). 그 봉이 기한 청산 봉보다 늦으면 기한 청산.
- night_inactive (보조): 야간 봉에서는 주문이 아예 꺼져 있다(걸리지도, 추적 고점을 올리지도 않는다). 프리장부터 엔진 판정 그대로.
- loc_none_all (주): LOC 불가 — 모든 Cn 종가 청산(C0·C1·C2·C4, 그리고 신호 청산의 상한 Cn)을 그 종가 뒤 첫 한국 허용 봉
               (= 다음 한국 08:00 = UTC 23:00 이후 첫 봉, 애프터장) 시가로 옮긴다(엔진 market(kst) 규칙, 그 봉 반 호가).
- loc_none_c0 (보조): C0 만 옮긴다(과제 문구 'C0 exits' 문자 그대로).
- worst      : G7 stress + night_fill_premarket + loc_none_all 동시
- G8 aux2025 : era 2025a, 기본 cutoff, 판정 창 2025-01-02~12-31(+ 월별, 자료가 드문 달 표시)

그 밖
- 진입 봉 달러 거래량(5분봉 volume × close): 종목(SOXL·SOXS) × 시간대, 중앙값·하위 10%·$25k/$100k/$250k 미만 비율
- 집중도: y2026·A_conf·B_conf 창 거래 중 수익 상위 3건과 그 3건을 뺀 복리(순차를 다시 돌리지 않고 곱에서만 뺀다)
- 재현 점검: 이 파일의 deadlines/simulate 복사본이 시나리오 끔 상태에서 엔진·LS 롱 행렬(108 청산)·B2 숏 표와 같은지

결과: ../results/verify_robust.json, ../results/verify_robust_table.csv
사용: py verify_robust.py
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import longshort as LS  # noqa: E402

E = LS.E
RES = LS.RES
ET = LS.ET
OVERNIGHT = E.OVERNIGHT
SPARSE_NIGHT_MEDIAN = 48          # 세션당 야간 5분봉 중앙값이 96개의 절반 미만이면 '드문 달'
DV_THRESH = (25_000, 100_000, 250_000)


# ---------------------------------------------------------------- 청산 기한(엔진 deadlines 복사 + LOC 불가 선택)
def _at_close(T, ej, ex):
    """engine.deadlines.at_close 복사."""
    t_ex, o, c, hs = ex["t"], ex["o"], ex["c"], ex["hs"]
    n_ex = len(t_ex)
    T = np.asarray(T, np.int64)
    jc = np.searchsorted(t_ex, T, side="left") - 1
    ok = (jc >= ej) & (T <= E.CUTOFF_NS) & (t_ex[np.clip(jc, 0, n_ex - 1)] >= T - 30 * E.NS_MIN)
    jc = np.clip(jc, 0, n_ex - 1)
    jn = np.clip(jc + 1, 0, n_ex - 1)
    at_t = (jc + 1 < n_ex) & (t_ex[jn] == T)
    px = np.where(at_t, o[jn], c[jc])
    fj = np.where(at_t, jn, jc)
    return (np.where(ok, jc, -1), np.where(ok, fj, -1), np.where(ok, px, np.nan),
            np.where(ok, hs[jc], np.nan), np.where(ok, T, -1))


def _market(T, ej, ex, execmode):
    """engine.deadlines.market 복사."""
    t_ex, o, hs = ex["t"], ex["o"], ex["hs"]
    n_ex = len(t_ex)
    T = np.asarray(T, dtype=np.int64)
    if execmode == "kst":
        T = E.next_kst_open(T)
    jm = np.searchsorted(t_ex, T, side="left")
    ok = (jm < n_ex) & (jm > ej) & (T <= E.CUTOFF_NS)
    jm_c = np.clip(jm, 0, n_ex - 1)
    if execmode == "kst":
        late = ~E.kst_open(t_ex[jm_c])
        T2 = E.next_kst_open(t_ex[jm_c])
        jm2 = np.searchsorted(t_ex, T2, side="left")
        jm = np.where(late, jm2, jm)
        ok &= jm < n_ex
        jm_c = np.clip(jm, 0, n_ex - 1)
    bump = (ex["wall"][jm_c] == 240) & (jm_c + 1 < n_ex)
    jm_c = np.where(bump, jm_c + 1, jm_c)
    return (np.where(ok, jm_c - 1, -1), np.where(ok, jm_c, -1), np.where(ok, o[jm_c], np.nan),
            np.where(ok, hs[jm_c], np.nan), np.where(ok, t_ex[jm_c], -1))


def _cap(T, ej, ex, execmode, n, loc_set):
    """Cn 종가 기한: LOC(엔진) 또는, n 이 loc_set 에 있으면 종가 뒤 첫 한국 허용 봉 시가(market kst)."""
    return _market(T, ej, ex, execmode) if n in loc_set else _at_close(T, ej, ex)


def deadlines_v(src, size, mode, entry, ev, ex, execmode, loc_set=frozenset()):
    """engine.deadlines 와 같다. loc_set 의 Cn 은 LOC 대신 종가 뒤 첫 한국 허용 봉(신호 청산의 상한 Cn 포함)."""
    t_ex, sd_ex, hs = ex["t"], ex["sd"], ex["hs"]
    _, _, closes, _ = E.calendar()
    ej = ev["ej"].to_numpy()
    n_ex = len(t_ex)
    t_entry = t_ex[ej]
    b = E.bars(src, size, mode)
    bend = b["end"].to_numpy()
    s0 = ev["i_bar"].to_numpy() + (0 if entry == "break" else 1)
    out = {}
    base_sd = sd_ex[ej] + (t_entry >= closes[np.clip(sd_ex[ej], 0, len(closes) - 1)] - 5 * E.NS_MIN)

    def capn(n):
        sdx = np.clip(base_sd + n, 0, len(closes) - 1)
        return _cap(closes[sdx], ej, ex, execmode, n, loc_set)

    for dl in E.DEADLINES:
        if dl.startswith("C") and dl[1:].isdigit():
            out[dl] = capn(int(dl[1:]))
        elif dl.startswith("H") and dl[1:].isdigit():
            idx = s0 + int(dl[1:]) - 1
            T = np.where(idx < len(bend), bend[np.clip(idx, 0, len(bend) - 1)], E.CUTOFF_NS + 1)
            out[dl] = _market(np.maximum(T, t_entry + 1), ej, ex, execmode)
        elif dl == "K_END":
            day0 = (t_entry // E.NS_DAY) * E.NS_DAY
            T = day0 + 15 * E.NS_HOUR
            T = np.where(T < t_entry + E.NS_HOUR, T + E.NS_DAY, T)
            res = _at_close(T, ej, ex)
            for _ in range(4):
                miss = (res[1] < 0) & (T + E.NS_DAY <= E.CUTOFF_NS)
                if not miss.any():
                    break
                T = np.where(miss, T + E.NS_DAY, T)
                res = _at_close(T, ej, ex)
            out[dl] = (res[0], res[1], res[2], np.where(res[1] >= 0, hs[np.clip(res[1], 0, n_ex - 1)], np.nan), res[4])
        elif dl == "K_NEXT":
            day0 = (t_entry // E.NS_DAY) * E.NS_DAY
            T = day0 + 23 * E.NS_HOUR
            T = np.where(T < t_entry + 4 * E.NS_HOUR, T + E.NS_DAY, T)
            out[dl] = _market(T, ej, ex, execmode)
        elif "|" in dl:
            kind, cap = dl.split("|")
            nxt = E._next_true(E._signal_exit_cond(src, size, mode, kind))
            m = nxt[np.clip(s0, 0, len(bend))]
            Tsig = np.where(m < len(bend), bend[np.clip(m, 0, len(bend) - 1)], np.iinfo(np.int64).max // 2)
            capd = out.get(cap) or capn(int(cap[1:]))
            mk = _market(np.minimum(np.maximum(Tsig, t_entry + 1), E.CUTOFF_NS + 1), ej, ex, execmode)
            use_sig = (mk[4] < capd[4]) & (mk[1] >= 0) & (capd[4] >= 0) & (Tsig <= E.CUTOFF_NS)
            use_sig |= (capd[4] < 0) & (mk[1] >= 0) & (Tsig <= E.CUTOFF_NS)
            out[dl] = tuple(np.where(use_sig, a, bb) for a, bb in zip(mk, capd))
        else:
            raise ValueError(dl)
    return out


# ---------------------------------------------------------------- 손절·목표 판정(엔진 _simulate + 야간 규칙)
@njit(cache=True)
def _sim_v(ej, epx, scan_end, fin_px, fin_hs, fin_t, sl, tp, tr, t, h, lo, o, hs_cost, hs_tp, night, nxt_day,
           night_mode, ret, xt):
    """night_mode 0 = 엔진, 1 = 야간에 걸리면 첫 프리장 봉 시가(시장가, 반 호가)에 체결, 2 = 야간에는 주문이 꺼져 있다.
    fin_hs 는 이미 비용 배수를 곱한 값. xt = 청산 시각(손절·목표 = 그 봉 끝, 프리장 대체 = 그 봉 시작, 기한 = fin_t)."""
    n_ev, n_s = ret.shape
    for e in range(n_ev):
        for s in range(n_s):
            se = scan_end[e, s]
            if se < 0 or np.isnan(fin_px[e, s]) or np.isnan(epx[e]):
                ret[e, s] = np.nan
                xt[e, s] = -1
                continue
            paid = epx[e]
            stop = paid * (1 - sl[s]) if sl[s] > 0 else -1.0
            tgt = paid * (1 + tp[s]) if tp[s] > 0 else np.inf
            peak = paid
            done = False
            for j in range(ej[e] + 1, se + 1):
                if night_mode == 2 and night[j]:
                    continue
                lvl = stop
                if tr[s] > 0:
                    tl = peak * (1 - tr[s])
                    if tl > lvl:
                        lvl = tl
                hit_sl = lvl > 0 and lo[j] <= lvl
                hit_tp = (not hit_sl) and tgt < np.inf and h[j] >= tgt * (1 + max(0.0002, hs_tp[j]))
                if hit_sl or hit_tp:
                    if night_mode == 1 and night[j]:
                        jp = nxt_day[j]
                        if jp <= se:
                            ret[e, s] = o[jp] * (1 - hs_cost[jp]) / paid - 1
                            xt[e, s] = t[jp]
                            done = True
                        break
                    if hit_sl:
                        ret[e, s] = min(o[j], lvl) * (1 - hs_cost[j]) / paid - 1
                    else:
                        ret[e, s] = max(o[j], tgt) / paid - 1
                    xt[e, s] = t[j] + 300_000_000_000
                    done = True
                    break
                if h[j] > peak:
                    peak = h[j]
            if not done:
                ret[e, s] = fin_px[e, s] * (1 - fin_hs[e, s]) / paid - 1
                xt[e, s] = fin_t[e, s]


_NCACHE = {}


def _night_arrays(ex):
    key = (LS._W["name"], len(ex["t"]), int(ex["t"][0]), int(ex["t"][-1]))
    if key not in _NCACHE:
        _NCACHE[key] = _night_arrays_build(ex)
    return _NCACHE[key]


def _night_arrays_build(ex):
    night = (ex["ph"] == OVERNIGHT) | (ex["wall"] == 240)
    n = len(night)
    nxt = np.full(n, n + 10**9, np.int64)
    nd = n + 10**9
    for j in range(n - 1, -1, -1):
        nxt[j] = nd
        if not night[j]:
            nd = j
    # nxt[j] = j 보다 뒤의 첫 비야간 봉
    return night, nxt


def run_sim(ej, epx, scan_end, fin_px, fin_hs, fin_t, sl, tp, tr, ex, mult, night_mode):
    n, S = scan_end.shape
    ret = np.empty((n, S))
    xt = np.empty((n, S), np.int64)
    night, nxt = _night_arrays(ex)
    _sim_v(ej, epx, scan_end, fin_px, fin_hs * mult, fin_t, sl, tp, tr, ex["t"], ex["h"], ex["l"], ex["o"],
           ex["hs"] * mult, ex["hs"], night, nxt, night_mode, ret, xt)
    return ret, xt


# ---------------------------------------------------------------- 롱 사건(LS._long_matrix_build 복사 + 시나리오)
_LCACHE = {}


def long_matrix_v(kind, rs, sym, mode, delay=0, mult=1.0, night_mode=0, loc_set=frozenset()):
    key = (LS._W["name"], kind, rs, sym, mode, delay, mult, night_mode, tuple(sorted(loc_set)))
    if key in _LCACHE:
        return _LCACHE[key]
    sig = LS._signal_table(kind, rs, sym, mode)
    b = E.bars(sym, 5, "24h")
    bend = b["end"].to_numpy()
    ib = np.searchsorted(bend, sig.t_sig.to_numpy(), side="left")
    ev = sig.assign(i_bar=ib, i_feat=ib, k=0, px_sig=np.nan)
    ev["t_sig_orig"] = ev["t_sig"]
    ev["t_sig"] = ev["t_sig"] + delay * E.NS_MIN
    ev = ev[ev.t_sig < E.CUTOFF_NS].reset_index(drop=True)
    att = E.attach_entry(ev, "SOXL", "kst")
    ex = E.exec_arrays("SOXL")
    S = len(LS.LONG_EXITS)
    n = len(att)
    R = np.full((n, S), np.nan)
    XT = np.full((n, S), -1, np.int64)
    if n:
        if mult != 1.0:
            att["epx"] = ex["o"][att.ej.to_numpy()] * (1 + mult * ex["hs"][att.ej.to_numpy()])
        LS._RL["mask"], _ = LS._warn_mask(sym, mode, bend)
        dls = deadlines_v(sym, 5, "24h", "close", att, ex, "kst", loc_set)
        LS._RL["mask"] = None
        scan_end = np.empty((n, S), np.int64)
        fin_px = np.empty((n, S))
        fin_hs = np.empty((n, S))
        fin_t = np.empty((n, S), np.int64)
        for s, e in enumerate(LS.LONG_EXITS):
            se, fj, fp, fh, ft = dls[e["dl"]]
            scan_end[:, s], fin_px[:, s], fin_hs[:, s], fin_t[:, s] = se, fp, fh, ft
        sl = np.array([e["sl"] for e in LS.LONG_EXITS])
        tp = np.array([e["tp"] for e in LS.LONG_EXITS])
        tr = np.array([e["tr"] for e in LS.LONG_EXITS])
        R, XT = run_sim(att.ej.to_numpy(), att.epx.to_numpy(), scan_end, fin_px, fin_hs, fin_t, sl, tp, tr, ex,
                        mult, night_mode)
        XT = np.where(np.isnan(R), -1, XT)
    att["cost_mult"] = mult
    att["delay_min"] = delay
    _LCACHE[key] = (att, R, XT)
    return _LCACHE[key]


def long_events_v(lspec, delay=0, mult=1.0, night_mode=0, loc_set=frozenset()):
    if lspec["kind"] == "LH":           # 시장가 매매(세션 첫 봉)만: 야간·LOC 규칙과 무관
        return LS.build_long_events("LH", lspec["rs"], lspec["sym"], lspec["mode"], entry_delay_min=delay,
                                    half_spread_mult=mult)
    att, R, XT = long_matrix_v(lspec["kind"], lspec["rs"], lspec["sym"], lspec["mode"], delay, mult, night_mode, loc_set)
    s = LS.LONG_EXIT_NAMES.index(lspec["exit"])
    ev = att.copy()
    ev["ret"] = R[:, s]
    ev["t_exit"] = XT[:, s]
    ev["exit_rule"] = lspec["exit"]
    ev["t_sig_eff"] = ev["t_sig"]
    ev["t_sig"] = ev["t_sig_orig"]
    return ev


# ---------------------------------------------------------------- 숏 표 재시뮬레이션
def short_table_v(table, night_mode=0, loc_set=frozenset()):
    """B2 숏 사건표의 청산만 다시: 손절·목표(SLxTPy) + Cn 기한(t_deadline). 진입(ej·epx·cost_mult)은 표 그대로."""
    ex = E.exec_arrays("SOXS")
    out = table.copy().reset_index(drop=True)
    newr = np.full(len(out), np.nan)
    newx = np.full(len(out), -1, np.int64)
    for rule_exit, g in out.groupby("exit_rule"):
        e = E.EXITS[E.EXIT_NAMES.index(rule_exit)]
        n = int(e["dl"][1:])
        idx = g.index.to_numpy()
        ej = g.ej.to_numpy().astype(np.int64)
        for cm in np.unique(g.cost_mult.to_numpy()):
            sub = g.cost_mult.to_numpy() == cm
            ii, ej_s = idx[sub], ej[sub]
            se, fj, fp, fh, ft = _cap(g.t_deadline.to_numpy()[sub].astype(np.int64), ej_s, ex, "kst", n, loc_set)
            r, x = run_sim(ej_s, g.epx.to_numpy()[sub].astype(float), se[:, None], fp[:, None], fh[:, None], ft[:, None],
                           np.array([e["sl"]]), np.array([e["tp"]]), np.array([e["tr"]]), ex, float(cm), night_mode)
            newr[ii] = r[:, 0]
            newx[ii] = np.where(np.isnan(r[:, 0]), -1, x[:, 0])
    out["ret"] = newr
    out["t_exit"] = newx
    return out


# ---------------------------------------------------------------- 점검
def check_long_repro(settings):
    """시나리오 끔: long_matrix_v == LS._long_matrix (R·XT, 108 청산)."""
    out = {}
    for kind, rs, sym, mode in settings:
        att, R, XT = long_matrix_v(kind, rs, sym, mode)
        m = LS._long_matrix(kind, rs, sym, mode)
        same_ev = len(att) == len(m["ev"]) and np.array_equal(att.t_entry.to_numpy(), m["ev"].t_entry.to_numpy())
        d = {"events": int(len(att)), "same_events": bool(same_ev)}
        if same_ev and len(att):
            d["max_abs_ret_diff"] = float(np.nanmax(np.abs(R - m["R"])))
            d["same_nan"] = bool(np.array_equal(np.isnan(R), np.isnan(m["R"])))
            d["same_t_exit"] = bool(np.array_equal(XT, m["XT"]))
        # G7 판단: LS 가 만든 지연·3배 행렬과도 같은지
        att3, R3, XT3 = long_matrix_v(kind, rs, sym, mode, 10, 3.0)
        m3 = LS._long_matrix(kind, rs, sym, mode, 10, 3.0)
        d["stress_same"] = bool(len(att3) == len(m3["ev"]) and np.array_equal(np.isnan(R3), np.isnan(m3["R"]))
                                and (not len(att3) or float(np.nanmax(np.abs(R3 - m3["R"]))) < 1e-12)
                                and np.array_equal(XT3, m3["XT"]))
        d["ok"] = bool(same_ev and d.get("max_abs_ret_diff", 0.0) < 1e-12 and d.get("same_nan", True)
                       and d.get("same_t_exit", True) and d["stress_same"])
        out[f"{kind}|{rs}|{sym}|{mode}"] = d
    return out


def check_short_repro(variant):
    t = LS.load_short_table(variant)
    v = short_table_v(t)
    ok_r = np.array_equal(np.isnan(t.ret.to_numpy()), np.isnan(v.ret.to_numpy()))
    res = ~np.isnan(t.ret.to_numpy())
    d = float(np.max(np.abs(t.ret.to_numpy()[res] - v.ret.to_numpy()[res]))) if res.any() else 0.0
    same_t = bool(np.array_equal(t.t_exit.to_numpy()[res], v.t_exit.to_numpy()[res]))
    ex = E.exec_arrays("SOXS")
    same_open = bool(np.allclose(ex["o"][t.ej.to_numpy()], t.entry_open.to_numpy(), rtol=0, atol=1e-12))
    return {"rows": int(len(t)), "same_nan": bool(ok_r), "max_abs_ret_diff": d, "same_t_exit": same_t,
            "ej_points_to_same_open": same_open, "ok": bool(ok_r and d < 1e-12 and same_t and same_open)}


def check_engine_deadlines():
    """deadlines_v(loc 없음) == engine.deadlines(같은 사건)."""
    att = LS._long_matrix("LB", "RS2", "QQQ", "full")["ev"]
    ex = E.exec_arrays("SOXL")
    bend = E.bars("QQQ", 5, "24h")["end"].to_numpy()
    LS._RL["mask"], _ = LS._warn_mask("QQQ", "full", bend)
    a = E.deadlines("QQQ", 5, "24h", "close", att, ex, "kst")
    b = deadlines_v("QQQ", 5, "24h", "close", att, ex, "kst")
    LS._RL["mask"] = None
    bad = []
    for k in a:
        for x, y in zip(a[k], b[k]):
            if not np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True):
                bad.append(k)
                break
    return {"deadlines": len(a), "mismatch": bad, "ok": not bad}


def check_causality_trades(tr):
    """진입 ≥ 원래 신호 시각, 청산 ≥ 진입, 겹침 없음."""
    if not len(tr):
        return True
    te, tx = tr.t_entry.to_numpy(), tr.t_exit.to_numpy()
    return bool((te >= tr.t_sig.to_numpy()).all() and (tx >= te).all() and (te[1:] >= tx[:-1]).all())


# ---------------------------------------------------------------- 보조 측정
def dollar_volume(tr):
    out = {}
    for sym in ("SOXL", "SOXS"):
        ex = E.exec_arrays(sym)
        t = tr[tr.symbol == sym]
        if not len(t):
            continue
        j = np.searchsorted(ex["t"], t.t_entry.to_numpy())
        assert np.array_equal(ex["t"][j], t.t_entry.to_numpy())
        dv = ex["v"][j] * ex["c"][j]
        ph = ex["ph"][j]
        for p in range(4):
            m = ph == p
            if not m.any():
                continue
            x = dv[m]
            out[f"{sym}|{E.PHASES[p]}"] = {"n": int(m.sum()), "median_usd": float(np.median(x)),
                                           "p10_usd": float(np.percentile(x, 10)), "min_usd": float(x.min()),
                                           **{f"share_lt_{k // 1000}k": float((x < k).mean()) for k in DV_THRESH}}
    return out


def concentration(tr):
    r = tr.ret.to_numpy()
    if not len(r):
        return {"n": 0}
    o = np.argsort(-r)[:3]
    keep = np.ones(len(r), bool)
    keep[o] = False
    top = [{"entry_et": tr.entry_et.iat[i], "direction": tr.direction.iat[i], "ret": float(r[i]),
            "exit_how": tr.exit_how.iat[i], "exit_et": tr.exit_et.iat[i]} for i in o if r[i] > 0]
    return {"n": int(len(r)), "compound": float(np.prod(1 + r) - 1), "top3_wins": top,
            "compound_without_top3": float(np.prod(1 + r[keep]) - 1),
            "top3_share_of_sumlog": float(np.log1p(r[o]).sum() / np.log1p(r).sum()) if np.log1p(r).sum() != 0 else None}


def sparse_months_aux():
    """2025 각 달: 신호 종목(SOXX·QQQ) full 모드 원장의 세션당 야간 봉 중앙값, 실행 종목(SOXL·SOXS) 세션당 야간 봉 중앙값."""
    led = LS.ledger()
    led = led.assign(m=pd.to_datetime(led.date).dt.strftime("%Y-%m"))
    out = {}
    for sym in ("SOXX", "QQQ"):
        g = led[(led.symbol == sym) & (led["mode"] == "full")]
        for y in ("2025", "2026"):
            gg = g[g.m.str.startswith(y)]
            agg = gg.groupby("m").agg(night_bars_median=("night_bars", "median"), night_bars_min=("night_bars", "min"),
                                      sessions=("date", "size"), available=("available", "sum"))
            out[f"{sym}_full_{y}"] = {m: {**{k: float(v) for k, v in r.items()},
                                          "sparse": bool(r.night_bars_median < SPARSE_NIGHT_MEDIAN)}
                                      for m, r in agg.iterrows()}
    LS.set_world("aux")
    for sym in ("SOXL", "SOXS"):
        ex = E.exec_arrays(sym)
        lo, hi = LS.win_bounds("2025-01-02", "2025-12-31")
        m = (ex["sd"] >= lo) & (ex["sd"] <= hi) & (ex["ph"] == OVERNIGHT)
        cnt = pd.Series(ex["sd"][m]).value_counts()
        allsd = np.arange(lo, hi + 1)
        per = pd.Series([int(cnt.get(s, 0)) for s in allsd], index=allsd)
        mon = E.month_of(allsd)
        g = per.groupby(mon)
        out[f"{sym}_exec_aux2025"] = {k: {"night_bars_median": float(v.median()), "night_bars_min": int(v.min()),
                                          "sparse": bool(v.median() < SPARSE_NIGHT_MEDIAN)} for k, v in g}
    LS.set_world("main")
    return out


# ---------------------------------------------------------------- 본 실행
SCEN = {   # 이름: (숏 표 변형, 롱 지연, 배수, 야간 모드, LOC 집합)
    "base": ("main", 0, 1.0, 0, frozenset()),
    "G6_off10": ("off10", 0, 1.0, 0, frozenset()),
    "G6_off20": ("off20", 0, 1.0, 0, frozenset()),
    "G6_off30": ("off30", 0, 1.0, 0, frozenset()),
    "G7_delay10_hs3x": ("stress", 10, 3.0, 0, frozenset()),
    "night_fill_premarket": ("main", 0, 1.0, 1, frozenset()),
    "night_inactive": ("main", 0, 1.0, 2, frozenset()),
    "loc_none_all": ("main", 0, 1.0, 0, frozenset({0, 1, 2, 4})),
    "loc_none_c0": ("main", 0, 1.0, 0, frozenset({0})),
    "worst_G7_night_loc": ("stress", 10, 3.0, 1, frozenset({0, 1, 2, 4})),
}
WIN_KEYS = [w for w, _, _ in LS.MAIN_WINDOWS]


def main():
    t0 = time.time()
    LS.set_world("main")
    cj = json.loads((RES / "candidates.json").read_text(encoding="utf-8"))
    cands = cj["candidates"]
    print("후보", len(cands), flush=True)

    # 숏 표(시나리오별)
    short_tabs = {}
    for name, (var, dl, cm, nm, ls) in SCEN.items():
        t = LS.load_short_table(var)
        if nm or ls:
            t = short_table_v(t, nm, ls)
        short_tabs[name] = t

    checks = {}
    settings = sorted({(c["spec"]["long"]["kind"], c["spec"]["long"]["rs"], c["spec"]["long"]["sym"], c["spec"]["long"]["mode"])
                       for c in cands if c["spec"]["long"] and c["spec"]["long"]["kind"] != "LH"})
    checks["engine_deadlines_copy"] = check_engine_deadlines()
    checks["long_matrix_copy_vs_LS"] = check_long_repro(settings)
    checks["short_resim_vs_B2"] = {v: check_short_repro(v) for v in ("main", "stress", "off10")}
    print("재현 점검", round(time.time() - t0), "s", checks["engine_deadlines_copy"]["ok"],
          all(v["ok"] for v in checks["long_matrix_copy_vs_LS"].values()),
          {k: v["ok"] for k, v in checks["short_resim_vs_B2"].items()}, flush=True)

    rows, per = [], {}
    caus_ok, caus_n = True, 0
    grid_match = []
    for c in cands:
        spec = c["spec"]
        cid = c["id"]
        res = {}
        for name, (var, dl, cm, nm, ls) in SCEN.items():
            le = long_events_v(spec["long"], dl, cm, nm, ls) if spec["long"] else None
            st = short_tabs[name] if spec["short"] else None
            w = LS.combo_windows(spec, short_table=st, long_events=le, half_spread_mult=cm)
            res[name] = w
            tr = LS.simulate_combo(spec, short_table=st, long_events=le, half_spread_mult=cm)
            ok = check_causality_trades(tr)
            caus_ok &= ok
            caus_n += 1
            for wn, v in w.items():
                rows.append({"id": cid, "label": c["label"], "scenario": name, "window": wn, **v})
        # base 재현: candidates.json 창 값(격자 float32)과
        grid_match.append(all(abs(res["base"][wn]["compound"] - c["windows"][wn]["ret"]) < 1e-5 and
                              res["base"][wn]["n"] == c["windows"][wn]["n"] for wn in WIN_KEYS))
        # 집중도·달러 거래량(base)
        conc = {}
        trb = LS.simulate_combo(spec, short_table=short_tabs["base"])
        conc["y2026"] = concentration(trb)
        for wn in ("A_conf", "B_conf"):
            a, b = [x for x in LS.MAIN_WINDOWS if x[0] == wn][0][1:]
            conc[wn] = concentration(LS.simulate_combo(spec, short_table=short_tabs["base"], window=(a, b)))
        dv = dollar_volume(trb)
        per[cid] = {"label": c["label"], "why": c["why"], "res": res, "conc": conc, "dv": dv,
                    "has_short": bool(spec["short"]), "long": spec["long"], "gates_prev": c["gates"]}
        print(cid, c["label"], {k: round(v["y2026"]["compound"], 3) for k, v in res.items()},
              round(time.time() - t0), "s", flush=True)

    # G8 aux(세계 전환은 한 번만)
    LS.set_world("aux")
    for c in cands:
        spec, cid = c["spec"], c["id"]
        aw = LS.combo_windows(spec)
        tra = LS.simulate_combo(spec, window=("2025-01-02", "2025-12-31"))
        caus_ok &= check_causality_trades(tra)
        caus_n += 1
        tra_m = tra.assign(m=tra.session_date.str[:7])
        per[cid]["aux"] = aw["aux2025"]
        per[cid]["aux_months"] = {m: {"n": int(len(g)), "ret": float(np.prod(1 + g.ret) - 1)} for m, g in tra_m.groupby("m")}
        per[cid]["aux_trades"] = tra
        per[cid]["aux_matches_candidates_json"] = bool(aw["aux2025"]["n"] == c["windows"]["aux2025"]["n"] and
                                                       abs(aw["aux2025"]["compound"] - c["windows"]["aux2025"]["ret"]) < 1e-5)
        rows.append({"id": cid, "label": c["label"], "scenario": "G8_aux2025", "window": "aux2025", **aw["aux2025"]})
    LS.set_world("main")
    print("aux", round(time.time() - t0), "s", flush=True)

    checks["base_equals_candidates_json"] = {"combos": len(grid_match), "all_ok": bool(all(grid_match)),
                                             "bad": [cands[i]["id"] for i, g in enumerate(grid_match) if not g]}
    # 시나리오가 실제로 바꾼 사건 수(같은 진입 표끼리만 비교: main 대 night/loc)
    eff = {}
    base_t = short_tabs["base"]
    for name in ("night_fill_premarket", "night_inactive", "loc_none_all", "loc_none_c0"):
        t = short_tabs[name]
        d = {}
        for r in LS.SHORT_RULES:
            m = (base_t.rule == r).to_numpy()
            a, b = base_t.ret.to_numpy()[m], t.ret.to_numpy()[m]
            d[f"short_{r}"] = [int((~np.isclose(a, b, equal_nan=True)).sum()), int(m.sum())]
        for c in cands:
            lg = c["spec"]["long"]
            if not lg or lg["kind"] == "LH":
                continue
            k = f"long_{lg['kind']}|{lg['rs']}|{lg['sym']}|{lg['mode']}|{lg['exit']}"
            if k in d:
                continue
            _, nm, ls = SCEN[name][2], SCEN[name][3], SCEN[name][4]
            a = long_events_v(lg).ret.to_numpy()
            b = long_events_v(lg, 0, 1.0, nm, ls).ret.to_numpy()
            d[k] = [int((~np.isclose(a, b, equal_nan=True)).sum()), int(len(a))]
        eff[name] = d
    checks["scenario_changed_events_[changed,total]"] = eff
    checks["aux_equals_candidates_json"] = {"all_ok": bool(all(per[c["id"]]["aux_matches_candidates_json"] for c in cands)),
                                            "bad": [c["id"] for c in cands if not per[c["id"]]["aux_matches_candidates_json"]]}
    checks["causality_no_overlap_all_scenarios"] = {"runs": caus_n, "all_ok": bool(caus_ok)}

    # J1 off30 퇴화 확인(30분봉 + 30분 이동 = 같은 경계)
    m0, m30 = LS.load_short_table("main"), LS.load_short_table("off30")
    j0, j30 = m0[m0.rule == "J1"], m30[m30.rule == "J1"]
    checks["J1_off30_equals_main"] = bool(len(j0) == len(j30) and np.array_equal(j0.t_entry.to_numpy(), j30.t_entry.to_numpy()))

    sparse = sparse_months_aux()

    # 판정
    out_c = []
    for c in cands:
        cid = c["id"]
        p = per[cid]
        res = p["res"]
        y = {k: res[k]["y2026"]["compound"] for k in res}
        g6 = all(y[k] > 0 for k in ("G6_off10", "G6_off20", "G6_off30"))
        g7 = y["G7_delay10_hs3x"] > 0
        g8 = (p["aux"]["compound"] >= -0.30) if p["aux"]["n"] > 0 else True
        lg = p["long"]
        rel = []
        if lg and lg["mode"] == "full":
            rel = [m for m, v in sparse[f"{lg['sym']}_full_2025"].items() if v["sparse"]]
        exec_sparse = sorted({m for s in ("SOXL", "SOXS") for m, v in sparse[f"{s}_exec_aux2025"].items() if v["sparse"]})
        dense = [m for m in p["aux_months"] if m not in rel]
        aux_dense = float(np.prod([1 + p["aux_months"][m]["ret"] for m in dense]) - 1) if dense else None
        prev = {sp: bool(c["gates"][sp]["passed_so_far"]) for sp in ("A", "B")}
        win_tab = {sc: {wn: {"n": v[wn]["n"], "ret": round(v[wn]["compound"], 6), "mdd": round(v[wn]["mdd"], 6)}
                        for wn in WIN_KEYS} for sc, v in res.items()}
        out_c.append({
            "id": cid, "label": c["label"], "why": c["why"],
            "gates": {"G6_bar_shift_y2026_pos": bool(g6), "G7_delay10_hs3x_y2026_pos": bool(g7),
                      "G8_aux2025_ge_-30pct": bool(g8),
                      "G6_note": None if p["has_short"] else "숏 다리 없음: 이동이 결과를 바꾸지 않아 base y2026 과 같다",
                      "G6_G7_G8_all": bool(g6 and g7 and g8),
                      "prior_gates_passed_so_far(G1,G2,G3,G5,G8)": prev},
            "y2026_by_scenario": {k: round(v, 6) for k, v in y.items()},
            "confirm_by_scenario": {k: {"A_conf": round(res[k]["A_conf"]["compound"], 6),
                                        "B_conf": round(res[k]["B_conf"]["compound"], 6)} for k in res},
            "windows_by_scenario": win_tab,
            "aux2025": {"n": p["aux"]["n"], "ret": round(p["aux"]["compound"], 6), "mdd": round(p["aux"]["mdd"], 6),
                        "months": p["aux_months"], "signal_sparse_months_relevant": rel,
                        "aux2025_excluding_signal_sparse_months": aux_dense,
                        "exec_overnight_sparse_months": exec_sparse},
            "concentration": p["conc"],
            "entry_dollar_volume": p["dv"],
        })

    # 요약
    summ = {"G6_pass": [x["id"] for x in out_c if x["gates"]["G6_bar_shift_y2026_pos"]],
            "G7_pass": [x["id"] for x in out_c if x["gates"]["G7_delay10_hs3x_y2026_pos"]],
            "G8_pass": [x["id"] for x in out_c if x["gates"]["G8_aux2025_ge_-30pct"]],
            "G6_G7_G8_all_pass": [x["id"] for x in out_c if x["gates"]["G6_G7_G8_all"]],
            "G6_G7_G8_and_prior_A": [x["id"] for x in out_c if x["gates"]["G6_G7_G8_all"]
                                     and x["gates"]["prior_gates_passed_so_far(G1,G2,G3,G5,G8)"]["A"]],
            "G6_G7_G8_and_prior_B": [x["id"] for x in out_c if x["gates"]["G6_G7_G8_all"]
                                     and x["gates"]["prior_gates_passed_so_far(G1,G2,G3,G5,G8)"]["B"]]}
    summ["scenario_y2026_pos_counts"] = {k: int(sum(x["y2026_by_scenario"][k] > 0 for x in out_c)) for k in SCEN}
    summ["scenario_y2026_median"] = {k: float(np.median([x["y2026_by_scenario"][k] for x in out_c])) for k in SCEN}
    summ["scenario_conf_pos_counts"] = {k: {w: int(sum(x["confirm_by_scenario"][k][w] > 0 for x in out_c))
                                            for w in ("A_conf", "B_conf")} for k in SCEN}
    # 전체 진입 달러 거래량(후보 전부 y2026 거래 합침)
    alltr = []
    for c in cands:
        alltr.append(LS.simulate_combo(c["spec"], short_table=short_tabs["base"]).assign(id=c["id"]))
    alltr = pd.concat(alltr, ignore_index=True).drop_duplicates(["symbol", "t_entry"])
    summ["entry_dollar_volume_all_candidates_unique_entries"] = dollar_volume(alltr)

    notes = [
        "G6 = 숏 다리 신호 시간봉 경계 +10·+20·+30분 세 경우 모두 y2026 > 0(B2 off 표). 롱 다리는 5분봉이라 경계 이동이 없다. 숏 다리 없는 조합은 base 와 같다(G6_note).",
        "J1 은 30분봉이라 +30분 이동 = 경계 0(checks.J1_off30_equals_main). J1 조합의 G6 은 사실상 +10·+20 두 경우다.",
        "G7 = 두 다리 신호 +10분 뒤 첫 봉 진입(kst 확인도 미룬 시각, 15분 안 봉 없으면 미체결) + 반 호가 3배(매수·손절·기한·뒤집기 청산, 목표 체결 문턱 1배 = verify3_fill 방식). 숏 = B2 stress 표, 롱 = LS 지연·배수 행렬(이 파일 복사본과 같음, checks.long_matrix_copy_vs_LS.stress_same).",
        "야간 규칙의 '야간' = 20:00~04:00 ET 봉과 04:00 ET 첫 봉(엔진이 늦은 보고 때문에 가격을 직전 종가로 바꾼 봉). night_fill_premarket(주, 과제 문구 문자 그대로): 야간 봉에서 손절·목표·추적 손절이 걸리면 첫 비야간 봉(보통 04:05 ET) 시가에 시장가(그 봉 반 호가 × 배수)로 판다. 목표도 같은 시장가로 본다(지정가였다면 시가가 목표 아래일 때 안 팔렸을 것). 그 봉이 기한 청산 봉 뒤면 기한 청산. night_inactive(보조): 야간 봉을 건너뛴다(걸리지도, 추적 고점을 올리지도 않음).",
        "LOC 불가: loc_none_all(주) = 모든 Cn 종가 기한(C0·C1·C2·C4, 신호 청산·RL 의 상한 Cn 포함)을 그 종가 뒤 첫 한국 허용 봉(다음 UTC 23:00 = 뉴욕 18:00 EST / 19:00 EDT 애프터장) 시가로 옮김(엔진 market kst, 그 봉 반 호가). 손절·목표는 그 봉 직전까지 계속 본다. loc_none_c0(보조) = 과제 문구대로 C0 만. K_END(한국 24:00 기한, 엔진은 그 시각 봉 시가)는 LOC 가 아니라 바꾸지 않았다. LH 는 세션 첫 봉 시장가 매매라 야간·LOC 규칙과 무관.",
        "worst = G7 + night_fill_premarket + loc_none_all 동시(숏은 stress 표를 그 규칙으로 다시 청산).",
        "G8 = era 2025a, 판정 창 2025-01-02~12-31 창 안 순차 ≥ −30%(거래 0건이면 통과로 둔다, candidates.json 과 같은 관례). '드문 달' = 그 달 세션당 야간 5분봉 중앙값 < 48(96의 절반). 신호 쪽은 원장 night_bars(full 모드에서만 의미; pre 모드 조합은 해당 없음), 실행 쪽은 SOXL·SOXS 야간 봉 수. aux2025_excluding_signal_sparse_months = 드문 달 진입 거래를 빼고 곱한 값(순차 재실행 아님).",
        "드문 달은 2025 만의 문제가 아니다: SOXX full 원장 야간 봉 중앙값이 2026-02(34)·03(35)도 48 미만(sparse_months.SOXX_full_2026).",
        "달러 거래량 = 진입 5분봉 volume × close(그 봉 하나, Alpaca BOATS 야간·SIP 그 밖). 같은 진입이 여러 후보에 겹치면 요약은 (종목, 진입 시각) 하나로 셌다.",
        "집중도 = 창 안 순차 거래 중 수익 상위 3건을 곱에서 뺀 복리. 뺀 자리에서 다른 신호를 다시 잡는 순차 재실행은 하지 않았다(그 경우 남은 결과는 더 나빠지거나 나아질 수 있다).",
        "base 시나리오는 candidates.json 창 값(격자 float32)과 n·복리(1e-5)로 맞춘다(checks.base_equals_candidates_json).",
    ]
    out = {"protocol": "protocol.md §6 G6·G7·G8 + 체결 현실성(야간 손절·목표, LOC 불가), 집중도, 진입 봉 달러 거래량",
           "scenarios": {k: {"short_table": v[0], "long_delay_min": v[1], "half_spread_mult": v[2],
                             "night_mode": ["engine", "fill_at_first_premarket_open", "inactive_overnight"][v[3]],
                             "loc_moved_caps": sorted(v[4])} for k, v in SCEN.items()},
           "summary": summ, "candidates": out_c, "sparse_months": sparse, "checks": checks, "notes": notes,
           "runtime_seconds": round(time.time() - t0)}
    json.dump(out, open(RES / "verify_robust.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: float(o) if isinstance(o, np.floating) else int(o) if isinstance(o, np.integer)
              else bool(o) if isinstance(o, np.bool_) else str(o))
    pd.DataFrame(rows).to_csv(RES / "verify_robust_table.csv", index=False, float_format="%.6f")
    print("끝", round(time.time() - t0), "s", flush=True)
    print(json.dumps(summ, ensure_ascii=False, default=float)[:4000])


if __name__ == "__main__":
    main()
