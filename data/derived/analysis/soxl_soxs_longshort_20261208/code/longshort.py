"""SOXL·SOXS 롱숏 결합 엔진·격자·선택 (2026-12-08, protocol.md §3·§5·§6). 단계 E1.

입력
- ../results/resilience_days.parquet (resilience_signals.py, B1): 세션 × 종목(SOXX·QQQ) × 모드(pre·full) 회복탄력성 원장
- ../results/short_events_{main,aux2025,off10,off20,off30,stress}.parquet (short_leg.py, B2): 숏 다리 사건표
- 연속 음봉 숏 엔진 red_run_short_20261207/code/engine.py (import 만, 파일은 고치지 않는다)

롱 다리(SOXL, 실행 모드 kst)
- LC: RS 세션에서 confirmed_at(절반 회복, 봉 끝) 뒤 첫 SOXL 5분봉 시가 + 반 호가(엔진 attach_entry, 15분 안 봉 없으면 미체결)
- LB: RS 세션에서 dip_at(첫 하락, 봉 끝) 뒤 첫 SOXL 5분봉 시가
- 청산: engine.EXITS 중 숏용 신호 청산(G·GH·E10·E20·RS30 계열과 G+SL 계열)을 뺀 106개 + RL|C1·RL|C2 = 108개.
  엔진 deadlines()/_simulate() 그대로. deadlines()가 요구하는 '신호 시간봉'은 신호 종목(SOXX/QQQ)의 5분봉 24h
  (bars(sym, 5, '24h'))이고 i_bar = 끝 시각이 신호 시각인 5분봉(따라서 H{n} = 신호 뒤 n개 5분봉).
  RL|Cn: 같은 신호 종목·모드의 warn_at(원장 열, 연구 정의대로 RS2 세션에서만 존재) 중 신호 봉 뒤 첫 경고의 봉 끝 이후
  첫 SOXL 봉 시가(kst 미룸 포함, 엔진의 신호 청산과 같은 '|' 경로: engine._signal_exit_cond 를 'RL' 종류에 한해 바꿔 끼움),
  그 시각이 Cn(LOC) 기한보다 늦거나 경고가 없으면 Cn.
- LH: RS 세션마다 그 세션 첫 SOXL 봉(뉴욕 전날 20:00 이후 첫 봉) 시가 + 반 호가에 사고, 뒤따르는 첫 비 RS 세션의 첫 봉 시가
  − 반 호가에 판다(세션마다 신호 하나, 보유 중 같은 방향 신호는 무시되므로 롱만이면 RS 연속 구간당 한 거래).
- SOXL 반 호가: engine costs.json 에 SOXL 이 없어 SOXS 의 실측 값(시간대·월별)을 그대로 쓴다(대리값, notes 참조).

숏 다리(SOXS): B2 사건표 그대로(R1·U3_C0_kst·U4_C0_kst·J1). 거르기 S0 없음, S1 = 롱 변형의 RS(같은 RS·종목·모드)가
켜진 세션(신호 봉이 속한 세션)의 숏 신호를 버린다.

결합(한 번에 한 포지션, 수익은 거래당 복리, 현금 0)
- F: 포지션이 있는 동안 모든 새 신호 무시(엔진 sequential 과 같다).
- X: 반대 방향 신호가 오면 그 신호의 진입 봉 시각 T 에 기존 포지션을 닫는다: 기존 종목에 T 에 시작하는 5분봉이 있으면 그 시가,
  없으면 T 직전 봉 종가(engine at_close 와 같은 대체), 그 봉의 반 호가 × 기존 다리의 비용 배수를 뺀다. 그리고 반대로 들어간다.
  같은 방향 신호는 무시. 열린 포지션은 그 밖에는 자기 다리의 청산 규칙을 따른다.
- 같은 진입 시각이면 신호 시각이 이른 쪽, 그래도 같으면 롱 먼저. 청산 기한이 자료 끝 뒤(ret NaN)인 사건은 엔진처럼 건너뛴다.
- 창 성과는 '창 안 순차'(창 첫날 빈손, 진입 세션이 창 안인 신호만, 창 끝을 넘는 거래도 자기 청산까지): short_leg.seq_window(local)와 같다.
  월별(mXX)은 y2026 순차를 진입 월로 자른 값, 월 국소(Mxx)·직전 3개월(Txx)·누적(Xxx)은 이동 전방용 창 안 순차.

공개 API (검증 에이전트용)
    import longshort as LS
    LS.set_world('main')                       # era live, cutoff 2026-12-07 20:00 ET ('aux' = era 2025a, 기본 cutoff)
    spec = dict(long=dict(kind='LC', rs='RS1', sym='SOXX', mode='full', exit='K_END'),   # 또는 None
                short='U3_C0_kst',              # 또는 None
                filt='S0', policy='X')          # filt S0|S1, policy F|X
    tr = LS.simulate_combo(spec, short_table=None, long_events=None, half_spread_mult=1.0, entry_delay_min=0,
                           window=('2026-01-02', '2026-12-07'))   # -> 거래 DataFrame(창 안 순차)
    LS.combo_windows(spec, ...)                # 같은 인자로 모든 판정 창 성과 dict
    LS.build_long_events(kind, rs, sym, mode, exit=None, entry_delay_min=0, half_spread_mult=1.0)
                                               # 롱 사건표(LC/LB: exit 하나 또는 None=108개 행렬, LH: exit 무시)
    LS.load_short_table(variant='main'|'aux2025'|'off10'|'off20'|'off30'|'stress')
  - short_table: B2 형식 숏 사건표(예: load_short_table('stress')). None 이면 세계에 맞는 main/aux2025.
    숏 다리의 지연·비용 배수는 그 표에 이미 들어 있다(stress = 10분 지연 + 반 호가 3배, cost_mult 열).
  - long_events: build_long_events 결과(롱 한 변형). None 이면 entry_delay_min·half_spread_mult 로 다시 만든다.
  - half_spread_mult: 롱 다리 재구성(매수·손절·기한·LH 청산 반 호가 ×배수, 목표 체결 문턱은 엔진 1배 = verify3_fill 방식)과
    X 뒤집기 청산의 롱 쪽 반 호가에 쓴다(숏 쪽 뒤집기 청산은 숏 표의 cost_mult).
  - entry_delay_min: 롱 신호 시각 + 분(진입·kst 확인 모두 미룬 시각, verify3_fill.attach 와 같다). LH 는 사고·파는 시각 모두.

사용: py longshort.py            # 격자·선택·기준선·이동 전방·점검 → ../results/
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RES = STUDY / "results"
CACHE = STUDY / "cache"
RR = STUDY.parent / "red_run_short_20261207" / "code"
sys.path.insert(0, str(RR))

import engine as E  # noqa: E402

ET = E.ET
MAIN_CUTOFF = pd.Timestamp("2026-12-07 20:00", tz=ET)
RS_SETTINGS = [(rs, sym, mode) for rs in ("RS1", "RS2") for sym in ("SOXX", "QQQ") for mode in ("pre", "full")]
ENTRIES = ("LC", "LB")
SHORT_RULES = ("R1", "U3_C0_kst", "U4_C0_kst", "J1")
FILTS = ("S0", "S1")
POLICIES = ("F", "X")
SHORT_SPECIFIC = ("G", "GH", "E10", "E20", "RS30")
USER_BASE_LONG = dict(kind="LC", rs="RS1", sym="SOXX", mode="full", exit="K_END")

MAIN_WINDOWS = [("y2026", "2026-01-02", "2026-12-07"), ("A_sel", "2026-01-02", "2026-06-30"),
                ("A_conf", "2026-07-01", "2026-12-07"), ("B_sel", "2026-07-01", "2026-09-30"),
                ("B_conf", "2026-10-01", "2026-12-07"), ("recent_q", "2026-09-08", "2026-12-07")]
AUX_WINDOWS = [("aux2025", "2025-01-02", "2025-12-31")]
SPLITS = {"A": ("A_sel", "A_conf"), "B": ("B_sel", "B_conf")}
ROLL_MONTHS = list(range(4, 13))
MIN_TRADES = 10


# ---------------------------------------------------------------- 세계
def _is_short_specific(name):
    return name.split("|")[0] in SHORT_SPECIFIC or name.startswith("G+SL")


LONG_EXITS = [e for e in E.EXITS if not _is_short_specific(e["name"])] + [
    dict(name="RL|C1", dl="RL|C1", sl=0.0, tp=0.0, tr=0.0), dict(name="RL|C2", dl="RL|C2", sl=0.0, tp=0.0, tr=0.0)]
LONG_EXIT_NAMES = [e["name"] for e in LONG_EXITS]

_ORIG = {"load_costs": E.load_costs, "load_monthly_costs": E.load_monthly_costs,
         "sig": E._signal_exit_cond, "DEADLINES": list(E.DEADLINES)}
_RL = {"mask": None}
_W = {"name": None}


def _costs_with_soxl():
    c = dict(_ORIG["load_costs"]())
    c["SOXL"] = dict(c["SOXS"])          # 대리값: SOXL 실측 반 호가 없음 → SOXS 실측
    return c


def _monthly_with_soxl():
    m = dict(_ORIG["load_monthly_costs"]())
    if "SOXS" in m:
        m["SOXL"] = m["SOXS"]
    return m


def _sig_cond(src, size, mode, kind):
    if kind == "RL":
        return _RL["mask"]
    return _ORIG["sig"](src, size, mode, kind)


def _patch():
    E.load_costs = _costs_with_soxl
    E.load_monthly_costs = _monthly_with_soxl
    E._signal_exit_cond = _sig_cond
    E.DEADLINES = sorted(set(_ORIG["DEADLINES"]) | {"RL|C1", "RL|C2"})


def set_world(name):
    """'main' = era live, cutoff 2026-12-07 20:00 ET (12/7 세션 끝). 'aux' = era 2025a, 기본 cutoff."""
    _patch()
    if _W["name"] == name:
        return
    E.set_bar_offset(0)
    if name == "main":
        E.set_era("live")
        E.set_cutoff(MAIN_CUTOFF)
    elif name == "aux":
        E.set_era("2025a")
        E.set_cutoff(None)
    else:
        raise ValueError(name)
    E.exec_arrays.cache_clear()
    _W["name"] = name
    _long_matrix.cache_clear()
    _lh_cached.cache_clear()
    _short_cached.cache_clear()


def days():
    return E.calendar()[0]


def sidx(a, side="left"):
    return int(np.searchsorted(days(), np.datetime64(pd.Timestamp(a).date(), "D"), side=side))


def win_bounds(a, b):
    """세션 번호 [lo, hi] (a 이상 첫 세션 ~ b 이하 마지막 세션)."""
    return sidx(a, "left"), sidx(b, "right") - 1


def sd_of_signal(t):
    """신호 시각(봉 끝)의 세션 = 그 봉(t−1ns)이 속한 세션."""
    return E._sd_of_time(np.asarray(t, np.int64) - 1)


# ---------------------------------------------------------------- 원장
@lru_cache(None)
def ledger():
    led = pd.read_parquet(RES / "resilience_days.parquet")
    led["sd"] = np.searchsorted(days(), led["date"].to_numpy().astype("datetime64[D]")).astype(np.int64)
    assert (days()[led.sd.to_numpy()] == led["date"].to_numpy().astype("datetime64[D]")).all()
    return led


@lru_cache(None)
def rs_on(rs, sym, mode):
    """세션 번호 → RS 켜짐(bool 배열, 달력 길이). 원장에 없는 세션은 False."""
    led = ledger()
    g = led[(led.symbol == sym) & (led["mode"] == mode)]
    on = (g.rs1.to_numpy() == "strong") if rs == "RS1" else g.rs2.to_numpy().astype(bool)
    arr = np.zeros(len(days()), bool)
    arr[g.sd.to_numpy()[on]] = True
    return arr


def _ns(s):
    return pd.DatetimeIndex(s).as_unit("ns").asi8


# ---------------------------------------------------------------- 롱 사건
def _sim_cm(ej, epx, scan_end, fin_px, fin_hs, sl, tp, tr, h, lo, o, hs, mult):
    """engine._simulate 와 같은 판정. mult != 1 이면 손절·기한 청산 반 호가 ×mult, 목표 체결 문턱은 엔진 1배."""
    n, S = scan_end.shape
    ret = np.empty((n, S))
    xj = np.empty((n, S), np.int64)
    if mult == 1.0:
        E._simulate(ej, epx, scan_end, fin_px, fin_hs, sl, tp, tr, h, lo, o, hs, ret, xj)
    else:
        _simulate_cm(ej, epx, scan_end, fin_px, fin_hs * mult, sl, tp, tr, h, lo, o, hs * mult, hs, ret, xj)
    return ret, xj


@njit(cache=True)
def _simulate_cm(ej, epx, scan_end, fin_px, fin_hs, sl, tp, tr, h, lo, o, hs_cost, hs_tp, ret, xj):
    n_ev, n_s = ret.shape
    for e in range(n_ev):
        for s in range(n_s):
            se = scan_end[e, s]
            if se < 0 or np.isnan(fin_px[e, s]) or np.isnan(epx[e]):
                ret[e, s] = np.nan
                xj[e, s] = -1
                continue
            paid = epx[e]
            stop = paid * (1 - sl[s]) if sl[s] > 0 else -1.0
            tgt = paid * (1 + tp[s]) if tp[s] > 0 else np.inf
            peak = paid
            done = False
            for j in range(ej[e] + 1, se + 1):
                lvl = stop
                if tr[s] > 0:
                    tl = peak * (1 - tr[s])
                    if tl > lvl:
                        lvl = tl
                if lvl > 0 and lo[j] <= lvl:
                    ret[e, s] = min(o[j], lvl) * (1 - hs_cost[j]) / paid - 1
                    xj[e, s] = j
                    done = True
                    break
                if tgt < np.inf and h[j] >= tgt * (1 + max(0.0002, hs_tp[j])):
                    ret[e, s] = max(o[j], tgt) / paid - 1
                    xj[e, s] = j
                    done = True
                    break
                if h[j] > peak:
                    peak = h[j]
            if not done:
                ret[e, s] = fin_px[e, s] * (1 - fin_hs[e, s]) / paid - 1
                xj[e, s] = -2


def _signal_table(kind, rs, sym, mode):
    led = ledger()
    g = led[(led.symbol == sym) & (led["mode"] == mode)]
    on = rs_on(rs, sym, mode)[g.sd.to_numpy()]
    col = "confirmed_at" if kind == "LC" else "dip_at"
    g = g[on & g.available.to_numpy() & g[col].notna().to_numpy()]
    t = _ns(g[col])
    keep = t < E.CUTOFF_NS
    return pd.DataFrame({"t_sig": t[keep], "sd_sig": g.sd.to_numpy()[keep], "date": g.date.to_numpy()[keep]})


def _warn_mask(sym, mode, bend):
    led = ledger()
    g = led[(led.symbol == sym) & (led["mode"] == mode) & led.warn_at.notna()]
    w = _ns(g.warn_at)
    w = w[w < E.CUTOFF_NS]
    i = np.searchsorted(bend, w, side="left")
    ic = np.clip(i, 0, len(bend) - 1)
    # 엔진 5분봉에 그 봉이 없으면(야간 드묾) 15분 안의 다음 봉 끝으로, 그보다 멀면(이 세계에 자료 없음) 표시하지 않는다
    ok = (i < len(bend)) & (bend[ic] - w <= 15 * E.NS_MIN)
    m = np.zeros(len(bend), bool)
    m[i[ok]] = True
    return m, {"warns": int(len(w)), "on_grid": int((bend[ic] == w).sum()), "shifted_le15m": int((ok & (bend[ic] != w)).sum()),
               "dropped_no_data": int((~ok).sum())}


def _long_matrix_build(kind, rs, sym, mode, delay_min, mult):
    """LC/LB 사건 × 108 청산. 반환 dict(ev, R, XT, diag)."""
    sig = _signal_table(kind, rs, sym, mode)
    b = E.bars(sym, 5, "24h")
    bend = b["end"].to_numpy()
    ib = np.searchsorted(bend, sig.t_sig.to_numpy(), side="left")
    off_grid = int((bend[np.clip(ib, 0, len(bend) - 1)] != sig.t_sig.to_numpy()).sum())
    ev = sig.assign(i_bar=ib, i_feat=ib, k=0, px_sig=np.nan)
    ev["t_sig_orig"] = ev["t_sig"]
    ev["t_sig"] = ev["t_sig"] + delay_min * E.NS_MIN
    ev = ev[ev.t_sig < E.CUTOFF_NS].reset_index(drop=True)
    n_sig = len(ev)
    att = E.attach_entry(ev, "SOXL", "kst")
    ex = E.exec_arrays("SOXL")
    S = len(LONG_EXITS)
    n = len(att)
    R = np.full((n, S), np.nan)
    XT = np.full((n, S), -1, np.int64)
    diag = {"signals": n_sig, "filled": n, "signal_off_5m_grid": off_grid}
    if n:
        if mult != 1.0:
            att["epx"] = ex["o"][att.ej.to_numpy()] * (1 + mult * ex["hs"][att.ej.to_numpy()])
        _RL["mask"], diag["warn_off_grid"] = _warn_mask(sym, mode, bend)
        dls = E.deadlines(sym, 5, "24h", "close", att, ex, "kst")
        _RL["mask"] = None
        scan_end = np.empty((n, S), np.int64)
        fin_px = np.empty((n, S))
        fin_hs = np.empty((n, S))
        fin_t = np.empty((n, S), np.int64)
        for s, e in enumerate(LONG_EXITS):
            se, fj, fp, fh, ft = dls[e["dl"]]
            scan_end[:, s], fin_px[:, s], fin_hs[:, s], fin_t[:, s] = se, fp, fh, ft
        sl = np.array([e["sl"] for e in LONG_EXITS])
        tp = np.array([e["tp"] for e in LONG_EXITS])
        tr = np.array([e["tr"] for e in LONG_EXITS])
        R, xj = _sim_cm(att.ej.to_numpy(), att.epx.to_numpy(), scan_end, fin_px, fin_hs, sl, tp, tr,
                        ex["h"], ex["l"], ex["o"], ex["hs"], mult)
        XT = np.where(xj >= 0, ex["t"][np.clip(xj, 0, len(ex["t"]) - 1)] + 5 * E.NS_MIN, fin_t)
        XT = np.where(np.isnan(R), -1, XT)
        rl = [LONG_EXIT_NAMES.index("RL|C1"), LONG_EXIT_NAMES.index("RL|C2")]
        c12 = [LONG_EXIT_NAMES.index("C1"), LONG_EXIT_NAMES.index("C2")]
        diag["RL_differs_from_C"] = [int((XT[:, a] != XT[:, b2]).sum()) for a, b2 in zip(rl, c12)]
    att["cost_mult"] = mult
    att["delay_min"] = delay_min
    return {"ev": att, "R": R, "XT": XT, "diag": diag}


@lru_cache(None)
def _long_matrix(kind, rs, sym, mode, delay_min=0, mult=1.0):
    return _long_matrix_build(kind, rs, sym, mode, delay_min, mult)


def _lh_build(rs, sym, mode, delay_min, mult):
    on = rs_on(rs, sym, mode)
    led = ledger()
    sds = np.sort(led[(led.symbol == sym) & (led["mode"] == mode)].sd.to_numpy())
    ex = E.exec_arrays("SOXL")
    t_ex, sd_ex, o, hs = ex["t"], ex["sd"], ex["o"], ex["hs"]
    ends = E.calendar()[3]
    rows = []
    for i, s in enumerate(sds):
        if not on[s]:
            continue
        ts = ends[s - 1] + delay_min * E.NS_MIN
        if ts >= E.CUTOFF_NS:
            continue
        j = int(np.searchsorted(t_ex, ts, side="left"))
        if j >= len(t_ex) or sd_ex[j] != s:
            continue                     # 그 세션에 SOXL 봉이 없다
        if ex["wall"][j] == 240 and j + 1 < len(t_ex):
            j += 1                       # 야간 봉이 없어 첫 봉이 04:00 이면 엔진처럼 04:05 시가(04:00 첫 봉은 늦은 보고 섞임)
        nxt = [x for x in sds[i + 1:] if not on[x]]
        ret, tx, jx = np.nan, -1, -1
        if nxt:
            s2 = int(nxt[0])
            tx0 = ends[s2 - 1] + delay_min * E.NS_MIN
            jx = int(np.searchsorted(t_ex, tx0, side="left"))
            if jx + 1 < len(t_ex) and ex["wall"][jx] == 240:
                jx += 1
            if jx < len(t_ex) and tx0 < E.CUTOFF_NS:
                ret = o[jx] * (1 - mult * hs[jx]) / (o[j] * (1 + mult * hs[j])) - 1
                tx = int(t_ex[jx])
            else:
                jx = -1
        rows.append(dict(t_sig=int(ends[s - 1]), t_sig_eff=int(ts), sd_sig=int(s), t_entry=int(t_ex[j]), ej=j,
                         epx=float(o[j] * (1 + mult * hs[j])), sd_entry=int(sd_ex[j]), t_exit=tx, exit_j=jx, ret=ret,
                         cost_mult=mult, delay_min=delay_min))
    return pd.DataFrame(rows)


@lru_cache(None)
def _lh_cached(rs, sym, mode, delay_min=0, mult=1.0):
    return _lh_build(rs, sym, mode, delay_min, mult)


def build_long_events(kind, rs, sym, mode, exit=None, entry_delay_min=0, half_spread_mult=1.0):
    """롱 사건표. LC/LB 이고 exit 가 주어지면 그 청산의 ret·t_exit 열을 붙인 DataFrame, exit=None 이면
    dict(ev, R, XT, exits). LH 는 DataFrame(ret·t_exit 포함)."""
    if kind == "LH":
        return _lh_cached(rs, sym, mode, int(entry_delay_min), float(half_spread_mult)).copy()
    m = _long_matrix(kind, rs, sym, mode, int(entry_delay_min), float(half_spread_mult))
    if exit is None:
        return {**m, "exits": LONG_EXIT_NAMES}
    s = LONG_EXIT_NAMES.index(exit)
    ev = m["ev"].copy()
    ev["ret"] = m["R"][:, s]
    ev["t_exit"] = m["XT"][:, s]
    ev["exit_rule"] = exit
    ev["t_sig_eff"] = ev["t_sig"]
    ev["t_sig"] = ev["t_sig_orig"]
    return ev


# ---------------------------------------------------------------- 숏 사건
@lru_cache(None)
def _short_file(variant):
    return pd.read_parquet(RES / f"short_events_{variant}.parquet")


def load_short_table(variant="main"):
    return _short_file(variant).copy()


@lru_cache(None)
def _short_cached(variant):
    return _short_file(variant)


def _default_short_variant():
    return "aux2025" if _W["name"] == "aux" else "main"


# ---------------------------------------------------------------- 뒤집기 청산 가격
def _flip_px(sym, T):
    """시각 T 에 sym 포지션을 닫는 가격·반 호가: T 에 시작하는 봉 시가, 없으면 T 직전 봉 종가."""
    ex = E.exec_arrays(sym)
    t, o, c, hs = ex["t"], ex["o"], ex["c"], ex["hs"]
    T = np.asarray(T, np.int64)
    j = np.searchsorted(t, T, side="left")
    jc = np.clip(j, 0, len(t) - 1)
    at = (j < len(t)) & (t[jc] == T)
    jp = np.clip(j - 1, 0, len(t) - 1)
    px = np.where(at, o[jc], c[jp])
    h = np.where(at, hs[jc], hs[jp])
    ok = at | (j - 1 >= 0)
    return np.where(ok, px, np.nan), np.where(ok, h, np.nan), at


# ---------------------------------------------------------------- 결합 핵심(numba)
@njit(cache=True)
def _seq(dirn, sd, t_entry, t_exit, ret, epx, cm, fpx0, fhs0, fpx1, fhs1, policy, lo, hi,
         take, rr, tx, how):
    """창 [lo, hi](진입 세션) 안 순차. 반환 거래 수. how: 0 자기 청산, 1 뒤집기 청산."""
    n = 0
    pos = -1
    free_at = -1
    for e in range(len(dirn)):
        if sd[e] < lo:
            continue
        if sd[e] > hi:
            break
        if np.isnan(ret[e]) or t_exit[e] < 0:
            continue
        if pos >= 0 and t_entry[e] >= free_at:
            pos = -1
        if pos >= 0:
            if policy == 0:
                continue
            p = take[pos]
            if dirn[p] == dirn[e]:
                continue
            if dirn[p] == 0:
                px, h = fpx0[e], fhs0[e]
            else:
                px, h = fpx1[e], fhs1[e]
            if np.isnan(px):
                continue
            rr[pos] = px * (1 - h * cm[p]) / epx[p] - 1
            tx[pos] = t_entry[e]
            how[pos] = 1
        take[n] = e
        rr[n] = ret[e]
        tx[n] = t_exit[e]
        how[n] = 0
        pos = n
        free_at = t_exit[e]
        n += 1
    return n


@njit(cache=True)
def _multi(dirn, sd, t_entry, t_exit, ret, epx, cm, fpx0, fhs0, fpx1, fhs1, policy, los, his, mon_of_sd,
           out, out_mon):
    """창마다 [n, 복리, 로그합, 최대낙폭(거래 단위)]; 창 0 의 거래를 진입 월로 잘라 out_mon[월, (n, 복리)]."""
    N = len(dirn)
    take = np.empty(N, np.int64)
    rr = np.empty(N)
    tx = np.empty(N, np.int64)
    how = np.empty(N, np.int64)
    for w in range(len(los)):
        n = _seq(dirn, sd, t_entry, t_exit, ret, epx, cm, fpx0, fhs0, fpx1, fhs1, policy, los[w], his[w],
                 take, rr, tx, how)
        eq = 1.0
        peak = 1.0
        mdd = 0.0
        sl = 0.0
        for q in range(n):
            eq *= 1 + rr[q]
            sl += np.log1p(rr[q])
            if eq > peak:
                peak = eq
            d = eq / peak - 1
            if d < mdd:
                mdd = d
        out[w, 0] = n
        out[w, 1] = eq - 1
        out[w, 2] = sl
        out[w, 3] = mdd
        if w == 0:
            for m in range(out_mon.shape[0]):
                out_mon[m, 0] = 0
                out_mon[m, 1] = 1.0
            for q in range(n):
                m = mon_of_sd[sd[take[q]]]
                if m >= 0:
                    out_mon[m, 0] += 1
                    out_mon[m, 1] *= 1 + rr[q]
            for m in range(out_mon.shape[0]):
                out_mon[m, 1] -= 1


# ---------------------------------------------------------------- 결합 입력 만들기
def _leg_arrays(df, d):
    """사건표 → 결합용 열 dict(dir d: 0 롱 SOXL, 1 숏 SOXS)."""
    te = df.t_entry.to_numpy().astype(np.int64)
    f0, h0, _ = _flip_px("SOXL", te)
    f1, h1, _ = _flip_px("SOXS", te)
    ts = df.t_sig.to_numpy().astype(np.int64)
    return {"dir": np.full(len(df), d, np.int64), "sd": df.sd_entry.to_numpy().astype(np.int64), "t_entry": te,
            "t_sig": ts, "t_exit": df.t_exit.to_numpy().astype(np.int64), "ret": df.ret.to_numpy().astype(float),
            "epx": df.epx.to_numpy().astype(float),
            "cm": (df.cost_mult.to_numpy().astype(float) if "cost_mult" in df else np.ones(len(df))),
            "fpx0": f0, "fhs0": h0, "fpx1": f1, "fhs1": h1,
            "sd_sig": (df.sd_sig.to_numpy().astype(np.int64) if "sd_sig" in df else sd_of_signal(ts))}


def _merge(L, S_):
    """롱·숏 열 dict 를 시간순으로 합친다(진입 시각, 신호 시각, 롱 먼저)."""
    if L is None:
        return S_
    if S_ is None:
        return L
    out = {k: np.concatenate([L[k], S_[k]]) for k in L}
    order = np.lexsort((out["dir"], out["t_sig"], out["t_entry"]))
    return {k: v[order] for k, v in out.items()}


def _subset(A, m):
    return {k: v[m] for k, v in A.items()}


def _order(A):
    o = np.lexsort((A["dir"], A["t_sig"], A["t_entry"]))
    return {k: v[o] for k, v in A.items()}


def _short_arrays(rule, table=None):
    df = table if table is not None else _short_cached(_default_short_variant())
    df = df[df.rule == rule].reset_index(drop=True)
    return _order(_leg_arrays(df, 1))


def _s1_mask(S_, rs, sym, mode):
    on = rs_on(rs, sym, mode)
    return ~on[np.clip(S_["sd_sig"], 0, len(on) - 1)]


def _long_arrays(lspec, long_events=None, delay=0, mult=1.0):
    if long_events is None:
        long_events = build_long_events(lspec["kind"], lspec["rs"], lspec["sym"], lspec["mode"], lspec.get("exit"),
                                        delay, mult)
    df = long_events
    if "sd_sig" not in df:
        df = df.assign(sd_sig=sd_of_signal(df.t_sig.to_numpy()))
    return _order(_leg_arrays(df, 0)), df


def _mon_of_sd():
    d = days()
    m = np.full(len(d), -1, np.int64)
    y = d.astype("datetime64[Y]").astype(int) + 1970
    mm = d.astype("datetime64[M]").astype(int) % 12
    m[y == 2026] = mm[y == 2026]
    return m


# ---------------------------------------------------------------- 공개 API
def _assemble(spec, short_table=None, long_events=None, half_spread_mult=1.0, entry_delay_min=0):
    L = Ldf = S_ = None
    if spec.get("long"):
        L, Ldf = _long_arrays(spec["long"], long_events, entry_delay_min, half_spread_mult)
    if spec.get("short"):
        S_ = _short_arrays(spec["short"], short_table)
        if spec.get("filt", "S0") == "S1":
            if not spec.get("long"):
                raise ValueError("S1 은 롱 변형의 RS 가 있어야 한다")
            lg = spec["long"]
            S_ = _subset(S_, _s1_mask(S_, lg["rs"], lg["sym"], lg["mode"]))
    if L is not None and half_spread_mult != 1.0 and long_events is not None:
        L["cm"] = np.full(len(L["dir"]), float(half_spread_mult))
    A = _merge(L, S_)
    return A


def simulate_combo(spec, short_table=None, long_events=None, half_spread_mult=1.0, entry_delay_min=0,
                   window=("2026-01-02", "2026-12-07")):
    """조합 하나를 창 안 순차로 돌려 거래 DataFrame 을 돌려준다(모듈 docstring 참조). 지금 세계(set_world)에서 돈다."""
    if _W["name"] is None:
        set_world("main")
    A = _assemble(spec, short_table, long_events, half_spread_mult, entry_delay_min)
    lo, hi = win_bounds(*window)
    N = len(A["dir"])
    take = np.empty(N, np.int64)
    rr = np.empty(N)
    tx = np.empty(N, np.int64)
    how = np.empty(N, np.int64)
    pol = 1 if spec.get("policy", "F") == "X" else 0
    n = _seq(A["dir"], A["sd"], A["t_entry"], A["t_exit"], A["ret"], A["epx"], A["cm"], A["fpx0"], A["fhs0"],
             A["fpx1"], A["fhs1"], pol, lo, hi, take, rr, tx, how)
    k = take[:n]
    d = days()
    out = pd.DataFrame({"direction": np.where(A["dir"][k] == 0, "long", "short"),
                        "symbol": np.where(A["dir"][k] == 0, "SOXL", "SOXS"),
                        "t_sig": A["t_sig"][k], "t_entry": A["t_entry"][k], "t_exit": tx[:n],
                        "exit_how": np.where(how[:n] == 1, "flip", "own"), "ret": rr[:n],
                        "ret_own_rule": A["ret"][k], "t_exit_own_rule": A["t_exit"][k], "epx": A["epx"][k],
                        "sd_entry": A["sd"][k], "session_date": d[A["sd"][k]].astype(str)})
    for c in ("t_sig", "t_entry", "t_exit", "t_exit_own_rule"):
        out[c[2:] + "_et"] = pd.to_datetime(out[c], utc=True).dt.tz_convert(ET).dt.strftime("%Y-%m-%d %H:%M")
    return out


def combo_windows(spec, short_table=None, long_events=None, half_spread_mult=1.0, entry_delay_min=0, windows=None):
    """모든 판정 창(기본: 세계가 main 이면 MAIN_WINDOWS, aux 면 AUX_WINDOWS)의 {n, compound, sumlog, mdd}."""
    windows = windows or (AUX_WINDOWS if _W["name"] == "aux" else MAIN_WINDOWS)
    out = {}
    for name, a, b in windows:
        t = simulate_combo(spec, short_table, long_events, half_spread_mult, entry_delay_min, (a, b))
        r = t.ret.to_numpy()
        eq = np.cumprod(1 + r)
        mdd = float(np.min(np.r_[1.0, eq] / np.maximum.accumulate(np.r_[1.0, eq]) - 1)) if len(r) else 0.0
        out[name] = {"n": int(len(r)), "compound": float(np.prod(1 + r) - 1), "sumlog": float(np.log1p(r).sum()),
                     "mdd": mdd}
    return out


# ---------------------------------------------------------------- 격자
def long_variants():
    out = [None]
    for rs, sym, mode in RS_SETTINGS:
        for kind in ENTRIES:
            for ex in LONG_EXIT_NAMES:
                out.append(dict(kind=kind, rs=rs, sym=sym, mode=mode, exit=ex))
    for rs, sym, mode in RS_SETTINGS:
        out.append(dict(kind="LH", rs=rs, sym=sym, mode=mode, exit="LH"))
    return out


def combos():
    out = []
    for lv in long_variants():
        if lv is None:
            for r in SHORT_RULES:
                out.append(dict(long=None, short=r, filt="S0", policy="NA"))
            continue
        out.append(dict(long=lv, short=None, filt="S0", policy="NA"))
        for r in SHORT_RULES:
            for f in FILTS:
                for p in POLICIES:
                    out.append(dict(long=lv, short=r, filt=f, policy=p))
    return out


def spec_cols(c):
    lv = c["long"] or {}
    return {"long_kind": lv.get("kind", "none"), "rs": lv.get("rs", ""), "sig_sym": lv.get("sym", ""),
            "sig_mode": lv.get("mode", ""), "long_exit": lv.get("exit", ""), "short_rule": c["short"] or "none",
            "filt": c["filt"], "policy": c["policy"]}


def spec_label(c):
    s = spec_cols(c)
    L = "none" if s["long_kind"] == "none" else f"{s['long_kind']}|{s['rs']}|{s['sig_sym']}|{s['sig_mode']}|{s['long_exit']}"
    return f"L[{L}] S[{s['short_rule']}|{s['filt']}] P[{s['policy']}]"


def _windows_main():
    names, los, his = [], [], []
    for n, a, b in MAIN_WINDOWS:
        lo, hi = win_bounds(a, b)
        names.append(n), los.append(lo), his.append(hi)
    for m in range(1, 13):
        a = pd.Timestamp(2026, m, 1)
        b = (a + pd.offsets.MonthEnd(0))
        if m == 12:
            b = pd.Timestamp("2026-12-07")
        lo, hi = win_bounds(a, b)
        names.append(f"M{m:02d}"), los.append(lo), his.append(hi)
    for m in ROLL_MONTHS:
        a = pd.Timestamp(2026, m, 1) - pd.DateOffset(months=3)
        b = pd.Timestamp(2026, m, 1) - pd.Timedelta(days=1)
        lo, hi = win_bounds(a, b)
        names.append(f"T{m:02d}"), los.append(lo), his.append(hi)
    for m in ROLL_MONTHS:
        lo, hi = win_bounds("2026-01-02", pd.Timestamp(2026, m, 1) - pd.Timedelta(days=1))
        names.append(f"X{m:02d}"), los.append(lo), his.append(hi)
    return names, np.array(los, np.int64), np.array(his, np.int64)


def _windows_aux():
    names, los, his = [], [], []
    for n, a, b in AUX_WINDOWS:
        lo, hi = win_bounds(a, b)
        names.append(n), los.append(lo), his.append(hi)
    return names, np.array(los, np.int64), np.array(his, np.int64)


def run_grid(world):
    """세계 하나에서 모든 조합의 창 통계. 반환 (names, stats[C, W, 4], mon[C, 12, 2])."""
    set_world(world)
    names, los, his = _windows_main() if world == "main" else _windows_aux()
    mon_of = _mon_of_sd()
    C = combos()
    W = len(names)
    stats = np.full((len(C), W, 4), np.nan)
    mon = np.zeros((len(C), 12, 2))
    shorts = {r: _short_arrays(r) for r in SHORT_RULES}
    s1 = {(r, s): _subset(shorts[r], _s1_mask(shorts[r], *s)) for r in SHORT_RULES for s in RS_SETTINGS}
    # 롱 설정별 사건(청산 열만 바뀐다)
    lmat = {}
    for rs, sym, mode in RS_SETTINGS:
        for kind in ENTRIES:
            m = _long_matrix(kind, rs, sym, mode)
            ev = m["ev"].copy()
            ev["t_sig"] = ev["t_sig_orig"]
            ev["sd_sig"] = sd_of_signal(ev.t_sig.to_numpy())
            ev["ret"] = np.nan
            ev["t_exit"] = -1
            base = _leg_arrays(ev, 0)
            o = np.lexsort((base["dir"], base["t_sig"], base["t_entry"]))
            lmat[(kind, rs, sym, mode)] = (base, o, m["R"], m["XT"])
        lh = _lh_cached(rs, sym, mode)
        lmat[("LH", rs, sym, mode)] = (_order(_leg_arrays(lh, 0)), None, None, None)

    def long_arr(lv):
        base, o, R, XT = lmat[(lv["kind"], lv["rs"], lv["sym"], lv["mode"])]
        if lv["kind"] == "LH":
            return base
        s = LONG_EXIT_NAMES.index(lv["exit"])
        A = dict(base)
        A["ret"] = R[:, s].copy()
        A["t_exit"] = XT[:, s].copy()
        return {k: v[o] for k, v in A.items()}

    cache_key, cache_L = None, None
    for ci, c in enumerate(C):
        lv = c["long"]
        if lv is not None:
            key = (lv["kind"], lv["rs"], lv["sym"], lv["mode"], lv["exit"])
            if key != cache_key:
                cache_key, cache_L = key, long_arr(lv)
            L = cache_L
        else:
            L = None
        S_ = None
        if c["short"]:
            S_ = shorts[c["short"]] if c["filt"] == "S0" else s1[(c["short"], (lv["rs"], lv["sym"], lv["mode"]))]
        A = _merge(L, S_)
        pol = 1 if c["policy"] == "X" else 0
        out = np.zeros((W, 4))
        om = np.zeros((12, 2))
        _multi(A["dir"], A["sd"], A["t_entry"], A["t_exit"], A["ret"], A["epx"], A["cm"], A["fpx0"], A["fhs0"],
               A["fpx1"], A["fhs1"], pol, los, his, mon_of, out, om)
        stats[ci] = out
        mon[ci] = om
    return names, stats, mon


# ---------------------------------------------------------------- 기준선
def buy_hold(sym, a, b):
    """창 첫 세션 첫 5분봉 시가(24h 세션 = 전날 20:00 ET 부터) → 창 마지막 세션 마지막 5분봉 종가(자료 끝 이내), 비용 없음."""
    ex = E.exec_arrays(sym)
    lo, hi = win_bounds(a, b)
    m = (ex["sd"] >= lo) & (ex["sd"] <= hi)
    i = np.flatnonzero(m)
    if not len(i):
        return None
    return {"ret": float(ex["c"][i[-1]] / ex["o"][i[0]] - 1),
            "from_et": str(pd.Timestamp(int(ex["t"][i[0]]), tz="UTC").tz_convert(ET)),
            "to_et_bar_start": str(pd.Timestamp(int(ex["t"][i[-1]]), tz="UTC").tz_convert(ET))}


# ---------------------------------------------------------------- 점검
def check_short_repro(summary_b2):
    out = {}
    for world, var, wins in (("main", "main", MAIN_WINDOWS), ("aux", "aux2025", AUX_WINDOWS)):
        set_world(world)
        for r in SHORT_RULES:
            res = combo_windows(dict(long=None, short=r, filt="S0", policy="F"), windows=wins)
            ref = summary_b2["variants"][var]["rules"][r]["seq_window_local"]
            mp = {"y2026": "y2026", "A_sel": "A_sel_H1", "A_conf": "A_conf_H2", "B_sel": "B_sel_JulSep",
                  "B_conf": "B_conf_Oct_Dec7", "recent_q": "recent_q", "aux2025": "aux2025"}
            for w, v in res.items():
                rf = ref[mp[w]]
                ok = v["n"] == rf["n"] and abs(v["compound"] - (rf["compound"] or 0.0)) < 6e-5
                out[f"{r}|{w}"] = {"mine": [v["n"], round(v["compound"], 6)], "b2": [rf["n"], rf["compound"]], "match": bool(ok)}
    set_world("main")
    return out


def check_lh_direct(rs="RS1", sym="SOXX", mode="full"):
    """LH 롱만 = SOXL 5분봉 원자료(캐시 parquet 직접 읽기)로 RS 연속 구간마다 첫 봉 시가 → 첫 비 RS 세션 첫 봉 시가 복리."""
    set_world("main")
    import exchange_calendars as xcals
    cache = RR.parent / "cache"
    raw = pd.concat([pd.read_parquet(cache / f"{n}.parquet") for n in
                     ("sip_5Min", "boats_5Min", "sip_5Min_live", "boats_5Min_live")], ignore_index=True)
    raw = raw[raw.symbol == "SOXL"].drop_duplicates(["symbol", "start"], keep="last").sort_values("start")
    raw = raw[raw.start < MAIN_CUTOFF.tz_convert("UTC")]
    loc = raw.start.dt.tz_convert(ET)
    key = (loc + pd.Timedelta(hours=4)).dt.normalize().dt.tz_localize(None)
    cal = xcals.get_calendar("XNYS", start="2024-06-01", end="2027-03-31")
    sess = pd.DatetimeIndex(cal.sessions_in_range("2024-11-01", "2026-12-31")).tz_localize(None)
    pos = np.searchsorted(sess.values, key.values)
    raw = raw.assign(sess=sess.values[np.clip(pos, 0, len(sess) - 1)])
    raw = raw[raw.sess.values == key.values]                     # 휴장일 봉 버림(엔진과 같다)
    # 세션 첫 봉; 그 봉이 04:00 ET(야간 봉 없음)면 엔진 체결 규칙대로 둘째 봉(04:05) 시가
    raw["wall"] = raw.start.dt.tz_convert(ET).dt.hour * 60 + raw.start.dt.tz_convert(ET).dt.minute
    g2 = raw.groupby("sess")
    first_open = g2.open.first().where(g2.wall.first() != 240, g2.open.nth(1).set_axis(g2.open.first().index))
    led = ledger()
    g = led[(led.symbol == sym) & (led["mode"] == mode)].sort_values("date")
    on = (g.rs1 == "strong").to_numpy() if rs == "RS1" else g.rs2.to_numpy().astype(bool)
    dates = pd.to_datetime(g.date).to_numpy()
    allc = json.loads((RR.parent / "results" / "costs.json").read_text(encoding="utf-8"))["monthly"]["SOXS"]
    bumped = g2.wall.first() == 240               # 04:05 봉(프리장) 체결 → 프리장 반 호가, 아니면 야간
    def hcost(dt):
        return allc["pre" if bumped[dt] else "overnight"][str(pd.Timestamp(dt).strftime("%Y-%m"))]
    prod_nc, prod_c, n = 1.0, 1.0, 0
    lo, hi = pd.Timestamp("2026-01-02"), pd.Timestamp("2026-12-07")
    i = 0
    while i < len(on):
        if on[i] and lo <= dates[i] <= hi:
            j = i
            while j < len(on) and on[j]:
                j += 1
            if j < len(on) and dates[i] in first_open.index and dates[j] in first_open.index:
                a, b = first_open[dates[i]], first_open[dates[j]]
                ha, hb = hcost(dates[i]), hcost(dates[j])
                prod_nc *= b / a
                prod_c *= b * (1 - hb) / (a * (1 + ha))
                n += 1
            i = j
        else:
            i += 1
    spec = dict(long=dict(kind="LH", rs=rs, sym=sym, mode=mode, exit="LH"), short=None, filt="S0", policy="F")
    t_c = simulate_combo(spec)
    t_nc = simulate_combo(spec, long_events=build_long_events("LH", rs, sym, mode, half_spread_mult=0.0),
                          half_spread_mult=0.0)
    return {"setting": f"{rs}|{sym}|{mode}", "direct_n": n, "direct_nocost": float(prod_nc - 1), "direct_cost": float(prod_c - 1),
            "engine_n": int(len(t_c)), "engine_cost": float(np.prod(1 + t_c.ret) - 1),
            "engine_nocost": float(np.prod(1 + t_nc.ret) - 1),
            "match_nocost": bool(abs((prod_nc - 1) - float(np.prod(1 + t_nc.ret) - 1)) < 1e-9 and n == len(t_nc)),
            "match_cost": bool(abs((prod_c - 1) - float(np.prod(1 + t_c.ret) - 1)) < 1e-9),
            "note": "직접 계산(캐시 parquet 를 pandas 로 직접 읽음)의 반 호가 = SOXS 월 중앙값(costs.json monthly, 세션 첫 봉이면 야간, 야간 봉이 없어 04:05 봉이면 프리장); 엔진은 같은 값을 exec_arrays 로 쓴다. "
                    "진입 세션이 2026 창 안인 구간만. 첫 비 RS 세션이 12/7 뒤면 미청산이라 양쪽 모두 뺀다."}


def check_no_overlap(tr):
    """거래끼리 겹치지 않음(다음 진입 ≥ 앞 청산)과 청산 ≥ 진입. 청산 = 진입(같은 봉에서 반대 신호로 뒤집힌 0분 거래)은 따로 센다."""
    te, tx = tr.t_entry.to_numpy(), tr.t_exit.to_numpy()
    return bool((tx >= te).all() and (te[1:] >= tx[:-1]).all()), int((tx == te).sum())


def check_causality_trades(tr):
    return bool((tr.t_entry >= tr.t_sig).all())


def check_simulate_cm():
    """mult=1 에서 _simulate_cm(이 파일) = engine._simulate."""
    set_world("main")
    m = _long_matrix("LB", "RS2", "SOXX", "full")
    ev = m["ev"]
    ex = E.exec_arrays("SOXL")
    dls = None
    _RL["mask"], _ = _warn_mask("SOXX", "full", E.bars("SOXX", 5, "24h")["end"].to_numpy())
    dls = E.deadlines("SOXX", 5, "24h", "close", ev, ex, "kst")
    _RL["mask"] = None
    n, S = len(ev), len(LONG_EXITS)
    se = np.empty((n, S), np.int64)
    fp = np.empty((n, S))
    fh = np.empty((n, S))
    for s, e in enumerate(LONG_EXITS):
        a, _, b, c, _ = dls[e["dl"]]
        se[:, s], fp[:, s], fh[:, s] = a, b, c
    sl = np.array([e["sl"] for e in LONG_EXITS])
    tp = np.array([e["tp"] for e in LONG_EXITS])
    tr = np.array([e["tr"] for e in LONG_EXITS])
    r1 = np.empty((n, S))
    x1 = np.empty((n, S), np.int64)
    _simulate_cm(ev.ej.to_numpy(), ev.epx.to_numpy(), se, fp, fh, sl, tp, tr, ex["h"], ex["l"], ex["o"], ex["hs"],
                 ex["hs"], r1, x1)
    return {"n": n, "max_abs_diff_vs_engine": float(np.nanmax(np.abs(r1 - m["R"]))),
            "same_nan": bool(np.array_equal(np.isnan(r1), np.isnan(m["R"])))}


# ---------------------------------------------------------------- 본 실행
def _cid(i):
    return f"K{i:05d}"


def main():
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    notes = []
    C = combos()
    print("조합 수", len(C), flush=True)

    # 격자 — main, aux
    gcache = CACHE / "grid_stats.npz"
    if "--reuse" in sys.argv and gcache.exists():
        z = np.load(gcache, allow_pickle=False)
        names, st, mon, names_aux, st_aux = list(z["names"]), z["st"], z["mon"], list(z["names_aux"]), z["st_aux"]
        _long_matrix.cache_clear()
    else:
        names, st, mon = run_grid("main")
        print("main 격자", round(time.time() - t0), "s", flush=True)
        names_aux, st_aux, _ = run_grid("aux")
        print("aux 격자", round(time.time() - t0), "s", flush=True)
        np.savez(gcache, names=np.array(names), st=st, mon=mon, names_aux=np.array(names_aux), st_aux=st_aux)
    t_grid = time.time() - t0
    set_world("main")

    rows = []
    for i, c in enumerate(C):
        r = {"id": _cid(i), **spec_cols(c)}
        rows.append(r)
    G = pd.DataFrame(rows)
    gcols = {}
    for wi, w in enumerate(names):
        if w[0] in "TX" and w[1:].isdigit():
            gcols[f"slog_{w}"] = st[:, wi, 2].astype(np.float32)
            gcols[f"n_{w}"] = st[:, wi, 0].astype(np.int16)
            continue
        gcols[f"n_{w}"] = st[:, wi, 0].astype(np.int16)
        gcols[f"ret_{w}"] = st[:, wi, 1].astype(np.float32)
        if not w.startswith("M"):
            gcols[f"slog_{w}"] = st[:, wi, 2].astype(np.float32)
    gcols["mdd_y2026"] = st[:, 0, 3].astype(np.float32)
    for m in range(12):
        gcols[f"m{m + 1:02d}_n"] = mon[:, m, 0].astype(np.int16)
        gcols[f"m{m + 1:02d}_ret"] = mon[:, m, 1].astype(np.float32)
    gcols["n_aux2025"] = st_aux[:, 0, 0].astype(np.int16)
    gcols["ret_aux2025"] = st_aux[:, 0, 1].astype(np.float32)
    gcols["mdd_aux2025"] = st_aux[:, 0, 3].astype(np.float32)
    G = pd.concat([G, pd.DataFrame(gcols)], axis=1)
    G.to_parquet(RES / "grid_summary.parquet", index=False)
    widx = {w: i for i, w in enumerate(names)}

    # 기준선
    set_world("main")
    base = {"buy_hold_main": {}, "cash": 0.0}
    for sym in ("SOXL", "SOXS"):
        base["buy_hold_main"][sym] = {w: buy_hold(sym, a, b) for w, a, b in MAIN_WINDOWS}
        base["buy_hold_main"][sym]["months"] = {}
        for m in range(1, 13):
            a = pd.Timestamp(2026, m, 1)
            b = pd.Timestamp("2026-12-07") if m == 12 else a + pd.offsets.MonthEnd(0)
            base["buy_hold_main"][sym]["months"][f"{m:02d}"] = buy_hold(sym, a, b)["ret"]
        base["buy_hold_main"][sym]["apr_dec7"] = buy_hold(sym, "2026-04-01", "2026-12-07")
    set_world("aux")
    base["buy_hold_aux2025"] = {sym: buy_hold(sym, "2025-01-02", "2025-12-31") for sym in ("SOXL", "SOXS")}
    set_world("main")
    cols = ["id", "long_kind", "rs", "sig_sym", "sig_mode", "long_exit", "short_rule", "filt", "policy"]
    wcols = [f"ret_{w}" for w, _, _ in MAIN_WINDOWS] + [f"n_{w}" for w, _, _ in MAIN_WINDOWS] + ["ret_aux2025", "n_aux2025", "mdd_y2026"]
    so = G[G.long_kind == "none"][cols + wcols]
    base["short_alone"] = so.to_dict("records")
    lo_ = G[(G.short_rule == "none")]
    base["long_alone_summary"] = {
        "variants": int(len(lo_)),
        "y2026_ret_quantiles": {str(q): float(lo_.ret_y2026.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "share_y2026_pos": float((lo_.ret_y2026 > 0).mean()),
        "best_y2026": lo_.sort_values("ret_y2026", ascending=False).head(10)[cols + wcols].to_dict("records"),
        "LH": lo_[lo_.long_kind == "LH"][cols + wcols].to_dict("records"),
        "user_base_long": lo_[(lo_.long_kind == "LC") & (lo_.rs == "RS1") & (lo_.sig_sym == "SOXX") &
                              (lo_.sig_mode == "full") & (lo_.long_exit == "K_END")][cols + wcols].to_dict("records"),
    }
    lo_[cols + wcols].to_csv(RES / "long_alone_all.csv", index=False, float_format="%.6f")
    json.dump(base, open(RES / "baselines.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

    # 선택
    def trades_key(c, a, b):
        t = simulate_combo(c, window=(a, b))
        return tuple(zip(t.direction, t.t_entry, t.t_exit, np.round(t.ret, 10))), t

    def find_id(c):
        lab = spec_label(c)
        for i, cc in enumerate(C):
            if spec_label(cc) == lab:
                return i
        raise KeyError(lab)

    user = [dict(long=dict(USER_BASE_LONG), short=r, filt="S0", policy="X") for r in ("U3_C0_kst", "R1")]
    user_ids = [find_id(c) for c in user]
    cand = {}
    sel_info = {}
    for split, (ws, wc) in SPLITS.items():
        a, b = [x for x in MAIN_WINDOWS if x[0] == ws][0][1:]
        sc = st[:, widx[ws], 2].copy()
        ok = st[:, widx[ws], 0] >= MIN_TRADES
        sc[~ok] = -np.inf
        order = np.argsort(-sc, kind="stable")
        seen, picked, scanned = set(), [], 0
        for i in order:
            if not np.isfinite(sc[i]) or len(picked) >= 20:
                break
            scanned += 1
            k, _ = trades_key(C[i], a, b)
            if k in seen:
                continue
            seen.add(k)
            picked.append(int(i))
        sel_info[split] = {"eligible_ge10": int(ok.sum()), "scanned_for_distinct": scanned, "picked": [_cid(i) for i in picked]}
        for rank, i in enumerate(picked):
            cand.setdefault(i, {"why": []})["why"].append(f"{split}_top{rank + 1}")
    for i, c in zip(user_ids, ("user_U3", "user_R1")):
        cand.setdefault(i, {"why": []})["why"].append(f"{c}")

    # 관문
    def short_only_windows(c):
        """숏만(같은 거르기): S1 이면 롱 RS 세션의 숏 신호를 뺀 숏 다리만."""
        S_ = _short_arrays(c["short"])
        if c["filt"] == "S1":
            lg = c["long"]
            S_ = _subset(S_, _s1_mask(S_, lg["rs"], lg["sym"], lg["mode"]))
        out = {}
        for w, a, b in MAIN_WINDOWS:
            lo, hi = win_bounds(a, b)
            N = len(S_["dir"])
            take, rr, tx, how = np.empty(N, np.int64), np.empty(N), np.empty(N, np.int64), np.empty(N, np.int64)
            n = _seq(S_["dir"], S_["sd"], S_["t_entry"], S_["t_exit"], S_["ret"], S_["epx"], S_["cm"], S_["fpx0"],
                     S_["fhs0"], S_["fpx1"], S_["fhs1"], 0, lo, hi, take, rr, tx, how)
            out[w] = {"n": int(n), "compound": float(np.prod(1 + rr[:n]) - 1)}
        return out

    cand_out = []
    trades_frames = []
    mon_rows = []
    for i, info in sorted(cand.items()):
        c = C[i]
        row = G.iloc[i]
        wres = {w: {"n": int(row[f"n_{w}"]), "ret": float(row[f"ret_{w}"]), "sumlog": float(row[f"slog_{w}"])}
                for w, _, _ in MAIN_WINDOWS}
        wres["aux2025"] = {"n": int(row.n_aux2025), "ret": float(row.ret_aux2025)}
        wres["mdd_y2026"] = float(row.mdd_y2026)
        lo_w = None
        if c["long"]:
            j = find_id(dict(long=c["long"], short=None, filt="S0", policy="NA"))
            lo_w = {w: {"n": int(G.iloc[j][f"n_{w}"]), "ret": float(G.iloc[j][f"ret_{w}"])} for w, _, _ in MAIN_WINDOWS}
        so_w = short_only_windows(c) if c["short"] else None
        gates = {}
        for split, (ws, wc) in SPLITS.items():
            g = {"G1_select_pos": wres[ws]["ret"] > 0, "G2_confirm_pos": wres[wc]["ret"] > 0}
            if c["long"] and c["short"]:
                g["G3_beats_legs"] = bool(wres[wc]["ret"] > lo_w[wc]["ret"] and wres[wc]["ret"] > so_w[wc]["compound"])
                g["G3_detail"] = {"combo": wres[wc]["ret"], "long_only": lo_w[wc]["ret"], "short_only": so_w[wc]["compound"]}
            else:
                g["G3_beats_legs"] = False
                g["G3_detail"] = "한쪽 다리만인 조합: 결합이 더하는 값이 없다(롱만·숏만 중 하나와 같음)"
            g["G5_recent_q_pos"] = wres["recent_q"]["ret"] > 0
            g["G8_aux2025_ge_-30%"] = bool(wres["aux2025"]["ret"] >= -0.30) if wres["aux2025"]["n"] > 0 else True
            g["passed_so_far"] = bool(g["G1_select_pos"] and g["G2_confirm_pos"] and g["G3_beats_legs"] and
                                      g["G5_recent_q_pos"] and g["G8_aux2025_ge_-30%"])
            gates[split] = g
        cand_out.append({"id": _cid(i), "label": spec_label(c), "why": info["why"], "spec": c, "windows": wres,
                         "months_cut_from_y2026": {f"{m:02d}": {"n": int(row[f"m{m:02d}_n"]), "ret": float(row[f"m{m:02d}_ret"])}
                                                   for m in range(1, 13)},
                         "long_only_windows": lo_w, "short_only_windows": so_w, "gates": gates,
                         "gates_left_to_verifiers": ["G4", "G6", "G7", "search_width"]})
        tr = simulate_combo(c)
        set_world("aux")
        tra = simulate_combo(c, window=("2025-01-02", "2025-12-31"))
        set_world("main")
        tr["window"] = "y2026"
        tra["window"] = "aux2025"
        allt = pd.concat([tr, tra], ignore_index=True)
        allt.insert(0, "combo", _cid(i))
        allt.to_csv(RES / f"trades_{_cid(i)}.csv", index=False, float_format="%.6f")
        trades_frames.append(allt)
        for m in range(1, 13):
            mon_rows.append({"id": _cid(i), "label": spec_label(c), "why": "+".join(info["why"]), "month": f"2026-{m:02d}",
                             "n_cut": int(row[f"m{m:02d}_n"]), "ret_cut": float(row[f"m{m:02d}_ret"]),
                             "n_month_local": int(row[f"n_M{m:02d}"]), "ret_month_local": float(row[f"ret_M{m:02d}"])})
    pd.DataFrame(mon_rows).to_csv(RES / "monthly_candidates.csv", index=False, float_format="%.6f")

    # 이동 전방
    roll = {"rule": f"매달 직전 3개월(T)·누적(X) 창 안 순차 로그합 1위(거래 ≥ {MIN_TRADES}) 조합을 그 달 창 안 순차로 적용, 달끼리 복리(전환 비용 없음)",
            "methods": {}}
    for meth in ("T", "X"):
        chain, months = 1.0, []
        for m in ROLL_MONTHS:
            w = widx[f"{meth}{m:02d}"]
            sc = st[:, w, 2].copy()
            sc[st[:, w, 0] < MIN_TRADES] = -np.inf
            if not np.isfinite(sc).any():
                months.append({"month": f"2026-{m:02d}", "pick": None, "ret": 0.0})
                continue
            i = int(np.argmax(sc))
            r = float(st[i, widx[f"M{m:02d}"], 1])
            chain *= 1 + r
            months.append({"month": f"2026-{m:02d}", "pick": _cid(i), "label": spec_label(C[i]),
                           "score_slog": float(sc[i]), "score_n": int(st[i, w, 0]),
                           "ties_at_max": int((sc == sc[i]).sum()),
                           "month_n": int(st[i, widx[f"M{m:02d}"], 0]), "month_ret": r})
        roll["methods"]["trailing3" if meth == "T" else "expanding"] = {"months": months, "chained_apr_dec7": chain - 1}
    fixed = {}
    for i in sorted(cand):
        ch = float(np.prod([1 + st[i, widx[f"M{m:02d}"], 1] for m in ROLL_MONTHS]) - 1)
        fixed[_cid(i)] = {"label": spec_label(C[i]), "why": cand[i]["why"], "chained_month_local_apr_dec7": ch}
    roll["fixed_candidates"] = fixed
    roll["buy_hold_apr_dec7"] = {s: base["buy_hold_main"][s]["apr_dec7"] for s in ("SOXL", "SOXS")}
    roll["buy_hold_months"] = {s: {f"{m:02d}": base["buy_hold_main"][s]["months"][f"{m:02d}"] for m in ROLL_MONTHS}
                               for s in ("SOXL", "SOXS")}
    json.dump(roll, open(RES / "rolling.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

    # 점검
    print("점검…", flush=True)
    checks = {}
    b2 = json.loads((RES / "short_summary.json").read_text(encoding="utf-8"))
    checks["i_short_only_repro_b2"] = check_short_repro(b2)
    checks["i_all_match"] = bool(all(v["match"] for v in checks["i_short_only_repro_b2"].values()))
    checks["ii_lh_direct"] = [check_lh_direct(*s) for s in RS_SETTINGS]
    checks["simulate_cm_equals_engine"] = check_simulate_cm()
    rng = np.random.default_rng(20261208)
    sample = sorted(set(rng.choice(len(C), 400, replace=False).tolist()) | set(cand))
    ov, ca, n_tr, flips, zero_len = [], [], 0, 0, 0
    grid_vs_api = []
    for i in sample:
        t = simulate_combo(C[i])
        okv, z = check_no_overlap(t) if len(t) else (True, 0)
        ov.append(okv)
        zero_len += z
        ca.append(check_causality_trades(t) if len(t) else True)
        n_tr += len(t)
        flips += int((t.exit_how == "flip").sum())
        grid_vs_api.append(abs(float(np.prod(1 + t.ret) - 1) - float(st[i, 0, 1])) < 1e-4 and len(t) == int(st[i, 0, 0]))
    checks["iii_no_overlap"] = {"combos": len(sample), "trades": n_tr, "flips": flips, "zero_length_flips": zero_len,
                                "all_ok": bool(all(ov))}
    checks["iv_entry_ge_signal"] = {"combos": len(sample), "all_ok": bool(all(ca))}
    checks["grid_equals_api_y2026"] = {"combos": len(sample), "all_ok": bool(all(grid_vs_api)),
                                       "bad": int(len(grid_vs_api) - sum(grid_vs_api))}
    # 롱 사건 진단(신호 시각 격자·체결·RL)
    diag = {}
    for rs, sym, mode in RS_SETTINGS:
        for kind in ENTRIES:
            m = _long_matrix(kind, rs, sym, mode)
            ev = m["ev"]
            d = dict(m["diag"])
            d["entry_ge_signal"] = bool((ev.t_entry >= ev.t_sig).all()) if len(ev) else True
            d["entry_ge_signal_orig"] = bool((ev.t_entry >= ev.t_sig_orig).all()) if len(ev) else True
            XT = m["XT"]
            ok = XT >= 0
            d["exit_after_entry"] = bool((XT[ok] > np.repeat(ev.t_entry.to_numpy()[:, None], XT.shape[1], 1)[ok]).all())
            d["n_2026"] = int(((ev.sd_entry >= win_bounds("2026-01-02", "2026-12-07")[0])).sum())
            diag[f"{kind}|{rs}|{sym}|{mode}"] = d
        lh = _lh_cached(rs, sym, mode)
        diag[f"LH|{rs}|{sym}|{mode}"] = {"events": int(len(lh)), "unresolved": int(lh.ret.isna().sum()),
                                         "entry_ge_signal": bool((lh.t_entry >= lh.t_sig).all())}
    checks["long_event_diag"] = diag
    # flip 가격 대체(봉 없음) 빈도
    set_world("main")
    fb = {}
    for r in SHORT_RULES:
        df = _short_cached("main")
        df = df[df.rule == r]
        _, _, at = _flip_px("SOXL", df.t_entry.to_numpy())
        fb[f"short_{r}_close_long_at_bar"] = [int(at.sum()), int(len(at))]
    for rs, sym, mode in RS_SETTINGS:
        ev = _long_matrix("LC", rs, sym, mode)["ev"]
        _, _, at = _flip_px("SOXS", ev.t_entry.to_numpy())
        fb[f"LC_{rs}_{sym}_{mode}_close_short_at_bar"] = [int(at.sum()), int(len(at))]
    checks["flip_bar_exists"] = fb
    # 2025 보조 자료 틈
    set_world("aux")
    gaps = {}
    for sym in ("SOXL", "SOXS"):
        ex = E.exec_arrays(sym)
        lo, hi = win_bounds("2025-01-02", "2025-12-31")
        m = (ex["sd"] >= lo) & (ex["sd"] <= hi)
        mon_, ph_ = E.month_of(ex["sd"][m]), ex["ph"][m]
        gaps[sym] = {mm: {E.PHASES[k]: int(((mon_ == mm) & (ph_ == k)).sum()) for k in range(4)} for mm in sorted(set(mon_))}
        sess_with = set(np.unique(ex["sd"][m]).tolist())
        gaps[sym + "_sessions_missing"] = [str(days()[s]) for s in range(lo, hi + 1) if s not in sess_with]
    checks["aux2025_bar_counts_by_month_phase"] = gaps
    set_world("main")

    notes += [
        "SOXL 반 호가: engine results/costs.json 에 SOXL 이 없어 SOXS 실측(시간대 × 월 중앙값)을 대리값으로 썼다. 2026-01·02 월값이 24~28bp 로 커서 그 달 롱 비용이 과대일 수 있다.",
        "RL 청산은 원장 warn_at(연구 정의대로 RS2 세션에서만 계산된 경고)을 쓴다. RS1 롱이 RS2 가 아닌 세션에 있으면 경고가 없어 C1/C2 와 같다(long_event_diag.RL_differs_from_C). warn_any_at(모든 세션 확장 열)은 쓰지 않았다.",
        "롱 H{n} 청산의 '신호 시간봉' = 신호 종목 5분봉(24h). H1~H12 = 신호 뒤 5~60분.",
        "K_END = 엔진 정의(한국 24:00 = UTC 15:00 에 시작하는 봉 시가/직전 봉 종가, LOC 근사). 회복 연구의 '한국 23:55 봉 시가'와 5분 차이.",
        "숏 S1 거르기의 세션 = 신호 봉(t_sig−1ns)이 속한 세션. 롱만·숏만 조합은 결합 방식이 의미 없어 policy=NA 하나만 셌다. 숏만 S1 은 격자에 넣지 않고 G3 비교에만 계산했다.",
        "X 뒤집기: 새 신호 진입 봉 시각 T 에 기존 종목 봉이 없으면 T 직전 봉 종가로 닫는다(checks.flip_bar_exists = [T 에 봉 있음, 전체]).",
        "창 성과는 창 안 순차(빈손 시작). 월별 mXX 는 y2026 순차를 진입 월로 자른 값. 이동 전방은 월 국소(Mxx) 창 안 순차.",
        "청산 기한이 자료 끝(12/7 20:00 ET) 뒤인 사건(ret NaN)은 엔진처럼 건너뛰었다 — LH 마지막 RS 구간이 12/7 까지 이어지면 빠진다.",
        "기준선 보유: 창 첫 세션 첫 5분봉(전날 20:00 ET 야간) 시가 → 마지막 세션 마지막 봉 종가, 비용 없음.",
        "G3: 한쪽 다리만 조합은 false(결합 값 없음). G8: 2025 거래 0건이면 통과로 둔다. G4·G6·G7·탐색 폭은 검증 에이전트 몫.",
        "관문 판정 선택 점수의 동점은 조합 번호 순(안정 정렬). 같은 거래 묶음(방향·진입·청산·수익)은 하나로 셌다.",
        "2025 보조(era 2025a): 2025-01~05 야간 봉은 BOATS 2025a 캐시라 드물다(aux2025_bar_counts_by_month_phase). full 모드 신호·LH 의 야간 첫 봉에 영향.",
        "LH: 세션 첫 SOXL 봉이 04:00 ET(그 밤 야간 봉 없음)면 엔진 attach_entry·market 규칙대로 04:05 봉 시가로 사고판다(04:00 첫 봉은 늦은 보고가 섞여 체결가로 쓰지 않음).",
        "X 에서 롱·숏 신호의 진입 봉이 같으면(동시) 신호 시각이 이른 쪽(같으면 롱)을 먼저 잡고 곧바로 같은 봉 시가에 뒤집는다 — 0분 거래(손실 ≈ 반 호가 2개)가 생긴다(checks.iii_no_overlap.zero_length_flips). 문자 그대로의 X 정의를 따랐다.",
        "LC/LB 신호가 엔진 5분봉 격자에 없으면(신호 종목 봉 누락) i_bar 는 다음 봉(H 청산이 그만큼 늦다). main 세계에서 2025-06 이전 신호·경고는 자료가 없어 체결·표시되지 않는다(long_event_diag).",
        "격자 수치(grid_summary.parquet)는 float32 로 저장했다. 후보의 창 수치는 그 값을 쓰고, 거래 CSV 는 float64 재계산이다(차이 < 1e-6).",
    ]
    cj = {"protocol": "protocol.md §3·§5·§6", "search_width": {"combos": len(C), "long_variants": len(long_variants()) - 1,
                                                               "long_exits_per_LC_LB": len(LONG_EXIT_NAMES),
                                                               "short_variants": len(SHORT_RULES), "filters": FILTS,
                                                               "policies": POLICIES,
                                                               "windows_per_combo_main": len(names)},
          "selection": sel_info,
          "gate_pass_counts_so_far": {sp: int(sum(x["gates"][sp]["passed_so_far"] for x in cand_out)) for sp in SPLITS},
          "gate_fail_counts": {sp: {gk: int(sum(not x["gates"][sp][gk] for x in cand_out))
                                    for gk in ("G1_select_pos", "G2_confirm_pos", "G3_beats_legs", "G5_recent_q_pos", "G8_aux2025_ge_-30%")}
                               for sp in SPLITS},
          "candidates": cand_out, "notes": notes,
          "checks": checks, "runtime_seconds": round(time.time() - t0), "runtime_grid_seconds": round(t_grid),
          "grid_reused_from_cache": bool("--reuse" in sys.argv and gcache.exists())}
    json.dump(cj, open(RES / "candidates.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: float(o) if isinstance(o, np.floating) else int(o) if isinstance(o, np.integer) else bool(o) if isinstance(o, np.bool_) else str(o))
    print("끝", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
