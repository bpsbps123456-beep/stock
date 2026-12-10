"""SOXS 1·2·3분봉 패턴 → 목표 +X% 연구의 정본 엔진(2026-12-11). 정의는 ../BRIEF.md(사전 등록)가 정한다.

- 신호: SOXS 1분봉을 1·2·3분으로 묶은 봉(미국 동부 0시 기준 격자 + 봉 경계 이동 off). 봉은 끝 시각에 알려진다.
- 원자: RUN(색 연속)·CNT(N봉 중 m개)·RISE(N봉 등락 r%). 사건 = 상태가 거짓→참이 되는 봉 마감.
- 실행: 방아쇠 마감 뒤 첫 1분봉 시가(5분 안, 한국 08~24시), 행동 쪽 S = SOXS 매수, L = SOXL 매수.
- 청산 112 = 목표 7 × 손절 4(없음 포함) × 기한 4(60분·한국 24:00·C0·C1). 같은 봉 목표·손절이면 손절 먼저.
- 순차: 한 번에 한 포지션, 청산 봉과 같은 봉에서는 다시 사지 않는다. 비용 본값 0%.
"""
import os
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
ET, KST = "America/New_York", "Asia/Seoul"
NS_MIN = 60_000_000_000
GAP_NS = 30 * NS_MIN          # 이보다 긴 공백에서 연속·창 계산을 끊는다
FILL_NS = 5 * NS_MIN          # 방아쇠 뒤 이 안에 체결 봉이 없으면 미체결
TOUCH = 1.0002                # 목표 체결: 고가 ≥ 목표가 × TOUCH
SD_FLOOR = 0.01               # 고르는 점수의 거래당 표준편차 하한(BRIEF §5)
TFS = (1, 2, 3)
TP = np.array([0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05])
SL = np.array([0.0, 0.02, 0.03, 0.05])                    # 0 = 손절 없음
DLS = ("H60", "KEND", "C0", "C1")
EXITS = [(i, s, d) for i in range(len(TP)) for s in range(len(SL)) for d in range(len(DLS))]
EXIT_NAMES = [f"TP{TP[i]*100:g}_SL{SL[s]*100:g}_{DLS[d]}" for i, s, d in EXITS]
NX = len(EXITS)
SIDES = ("S", "L")
EXEC = {"S": "SOXS", "L": "SOXL"}
SIP_NIGHT_FROM = pd.Timestamp("2026-12-06 20:00", tz=ET).value
END_NS = pd.Timestamp("2026-12-09 20:00", tz=ET).value
Y2026 = pd.Timestamp("2026-01-02", tz=ET).value

# ---------------------------------------------------------------- 원자 정의(BRIEF §3)
RUN_K = (2, 3, 4, 5, 6, 7, 8)
CNT_NM = ((5, 3), (5, 4), (5, 5), (10, 6), (10, 7), (10, 8), (20, 12), (20, 14), (20, 16))
RISE_N = (5, 10, 20)
RISE_R = (0.005, 0.01, 0.02, 0.03)


def atom_specs():
    """분봉 하나의 원자 56개: (계열, 색/방향, 모수...)."""
    out = []
    for c in ("r", "g"):
        for k in RUN_K:
            out.append(("RUN", c, k))
    for c in ("r", "g"):
        for n, m in CNT_NM:
            out.append(("CNT", c, n, m))
    for d in ("u", "d"):
        for n in RISE_N:
            for r in RISE_R:
                out.append(("RISE", d, n, r))
    return out


ATOMS = atom_specs()
NA = len(ATOMS)   # 56


def atom_name(tf, a):
    s = ATOMS[a]
    if s[0] == "RUN":
        return f"{tf}m.RUN.{s[1]}{s[2]}"
    if s[0] == "CNT":
        return f"{tf}m.CNT.{s[1]}{s[3]}/{s[2]}"
    return f"{tf}m.RISE.{s[1]}{s[2]}.{s[3]*100:g}%"


# ---------------------------------------------------------------- 자료
_M1 = {}


def load_1m(sym):
    """1분봉(ns, o, h, l, c, enter). 04:00 ET 첫 SIP 봉(23시간 세션 전)은 시가 = 직전 봉 종가, 고저 = 시가·종가 범위,
    진입 불가(BRIEF §1)."""
    if sym in _M1:
        return _M1[sym]
    d = pd.read_parquet(CACHE / f"m1_{sym}.parquet").sort_values("start").reset_index(drop=True)
    d["start"] = d["start"].dt.as_unit("ns")
    ns = d["start"].astype("int64").to_numpy()
    o, h, lo, c = (d[k].to_numpy(np.float64).copy() for k in ("open", "high", "low", "close"))
    loc = d["start"].dt.tz_convert(ET)
    mod = (loc.dt.hour * 60 + loc.dt.minute).to_numpy()
    fix = (mod == 240) & (d["feed"].to_numpy() == "sip") & (ns < SIP_NIGHT_FROM)
    fix[0] = False
    idx = np.flatnonzero(fix)
    prev_ok = (ns[idx] - ns[idx - 1]) <= 30 * NS_MIN
    o[idx[prev_ok]] = c[idx[prev_ok] - 1]
    h[idx] = np.maximum(o[idx], c[idx])
    lo[idx] = np.minimum(o[idx], c[idx])
    enter = ~fix
    kst = d["start"].dt.tz_convert(KST)
    kh = kst.dt.hour.to_numpy()
    window = (kh >= 8)                                   # 한국 08:00~24:00
    knext = (kst.dt.normalize() + pd.Timedelta(days=1)).dt.as_unit("ns").astype("int64").to_numpy()   # 그 한국 날짜의 24:00
    month = (loc.dt.year.to_numpy() - 2025) * 12 + loc.dt.month.to_numpy() - 1   # 0 = 2025-01
    out = dict(ns=ns, o=o, h=h, l=lo, c=c, enter=enter, window=window, kend=knext, month=month,
               khour=kh, n=len(ns))
    _M1[sym] = out
    return out


_CAL = {}


def session_closes():
    """XNYS 정규장 종가 시각(ns, 반일장 포함) 2025-01-02~2027-01."""
    if "c" not in _CAL:
        import exchange_calendars as xc
        s = xc.get_calendar("XNYS").schedule.loc["2025-01-01":"2027-01-31"]
        _CAL["c"] = s["close"].dt.as_unit("ns").astype("int64").to_numpy()
        _CAL["d"] = np.array(s.index.date)
    return _CAL["c"]


def auction_price(m, t_close):
    """정규장 종가: 종가 시각에 시작하는 1분봉 시가(종가 경매), 없으면 직전 봉 종가. (가격, 그 봉 번호)."""
    j = np.searchsorted(m["ns"], t_close, "left")
    exact = (j < m["n"]) & (m["ns"][np.minimum(j, m["n"] - 1)] == t_close)
    px = np.where(exact, m["o"][np.minimum(j, m["n"] - 1)], m["c"][np.maximum(j - 1, 0)])
    bar = np.where(exact, j, j - 1)
    return px, bar


def soxx_regime():
    """SOXX 정규장 종가와 EMA20 → (종가 시각 ns, 아래 여부). 전일(직전 완료) 종가로 알 수 있는 값."""
    m = load_1m("SOXX")
    cl = session_closes()
    cl = cl[(cl > m["ns"][0]) & (cl <= END_NS)]
    px, _ = auction_price(m, cl)
    ema = pd.Series(px).ewm(span=20, adjust=False).mean().to_numpy()
    return cl, px < ema


# ---------------------------------------------------------------- 봉·원자
def tf_bars(tf, off=0, sym="SOXS"):
    m = load_1m(sym)
    mins = m["ns"] // NS_MIN
    b = (mins - off) // tf
    if tf == 1 and off == 0:
        st = m["ns"].copy()
        return dict(start=st, end=st + NS_MIN, o=m["o"], h=m["h"], l=m["l"], c=m["c"])
    brk = np.flatnonzero(np.diff(b)) + 1
    first = np.r_[0, brk]
    last = np.r_[brk - 1, len(b) - 1]
    st = (b[first] * tf + off) * NS_MIN
    return dict(start=st, end=st + tf * NS_MIN, o=m["o"][first], h=np.maximum.reduceat(m["h"], first),
                l=np.minimum.reduceat(m["l"], first), c=m["c"][last])


@nb.njit(cache=True)
def _seg_pos(start, gap):
    pos = np.zeros(len(start), np.int64)
    for i in range(1, len(start)):
        pos[i] = 0 if start[i] - start[i - 1] > gap else pos[i - 1] + 1
    return pos


@nb.njit(cache=True)
def _runs(color, pos):
    rr = np.zeros(len(color), np.int64)
    rg = np.zeros(len(color), np.int64)
    for i in range(len(color)):
        pr = rr[i - 1] if (i > 0 and pos[i] > 0) else 0
        pg = rg[i - 1] if (i > 0 and pos[i] > 0) else 0
        rr[i] = pr + 1 if color[i] < 0 else 0
        rg[i] = pg + 1 if color[i] > 0 else 0
    return rr, rg


def atom_states(bars):
    """(봉 수 × 56) 상태와 사건(거짓→참, 구간 첫 봉의 직전은 거짓)."""
    pos = _seg_pos(bars["start"], GAP_NS)
    color = np.sign(bars["c"] - bars["o"]).astype(np.int64)
    rr, rg = _runs(color, pos)
    n = len(color)
    S = np.zeros((n, NA), bool)
    red = (color < 0).astype(np.int64)
    grn = (color > 0).astype(np.int64)
    cr, cg = np.r_[0, np.cumsum(red)], np.r_[0, np.cumsum(grn)]
    c = bars["c"]
    for a, s in enumerate(ATOMS):
        if s[0] == "RUN":
            S[:, a] = (rr if s[1] == "r" else rg) >= s[2]
        elif s[0] == "CNT":
            N, mm = s[2], s[3]
            cs = cr if s[1] == "r" else cg
            cnt = np.zeros(n, np.int64)
            cnt[N - 1:] = cs[N:] - cs[:-N]
            S[:, a] = (pos >= N - 1) & (cnt >= mm)
        else:
            N, r = s[2], s[3]
            ch = np.full(n, np.nan)
            ch[N:] = c[N:] / c[:-N] - 1
            ok = pos >= N
            S[:, a] = ok & ((ch >= r) if s[1] == "u" else (ch <= -r))
    prev = np.zeros_like(S)
    prev[1:] = S[:-1]
    prev[pos == 0] = False
    return S, S & ~prev


def asof_states(bars, S, t):
    """시각 t(ns)까지 마감된 마지막 봉의 상태. 30분 넘게 묵은 봉이면 거짓."""
    j = np.searchsorted(bars["end"], t, "right") - 1
    ok = (j >= 0) & ((t - bars["end"][np.maximum(j, 0)]) <= GAP_NS)
    out = S[np.maximum(j, 0)]
    out[~ok] = False
    return out


def entry_index(m, t, delay_min=0):
    """방아쇠 시각 t → 실행 1분봉 번호(없으면 −1). 첫 봉 시작 ≥ t+지연, 진입 가능 봉, 5분 안, 한국 08~24시."""
    tt = t + delay_min * NS_MIN
    j = np.searchsorted(m["ns"], tt, "left")
    j = np.minimum(j, m["n"] - 1)
    # 04:00 정리 봉이면 다음 봉
    bad = ~m["enter"][j]
    j = np.where(bad, np.minimum(j + 1, m["n"] - 1), j)
    ok = (m["ns"][j] >= tt) & (m["ns"][j] < tt + FILL_NS) & m["enter"][j] & m["window"][j] & (m["ns"][j] < END_NS)
    return np.where(ok, j, -1)


# ---------------------------------------------------------------- 청산 표
@nb.njit(cache=True, parallel=True)
def _exit_table(ns, o, h, lo, c, entries, dl_idx, dl_px, dl_bar, tp, sl, touch, out_r, out_x, out_k):
    """entries[q] = 진입 봉 j. dl_idx[q, d] = 기한 d 전 마지막 봉, dl_px/dl_bar = 기한 청산가·청산 봉.
    out_r/out_x/out_k[x, q]: 수익률·청산 봉·청산 종류(0 기한, 1 목표, 2 손절)."""
    ntp, nsl, nd = len(tp), len(sl), dl_idx.shape[1]
    for q in nb.prange(len(entries)):
        j = entries[q]
        e = o[j]
        last = dl_idx[q, nd - 1]
        for d in range(nd):
            if dl_idx[q, d] > last:
                last = dl_idx[q, d]
        hit_tp = np.full(ntp, 1 << 60, np.int64)
        hit_sl = np.full(nsl, 1 << 60, np.int64)
        px_sl = np.zeros(nsl)
        pt, ps = 0, 1
        for k in range(j, last + 1):
            while pt < ntp and h[k] >= e * (1 + tp[pt]) * touch:
                hit_tp[pt] = k
                pt += 1
            while ps < nsl and lo[k] <= e * (1 - sl[ps]):
                hit_sl[ps] = k
                px_sl[ps] = min(o[k], e * (1 - sl[ps]))
                ps += 1
            if pt >= ntp and ps >= nsl:
                break
        x = 0
        for i in range(ntp):
            for s in range(nsl):
                for d in range(nd):
                    L = dl_idx[q, d]
                    th = hit_tp[i] if hit_tp[i] <= L else (1 << 60)
                    sh = hit_sl[s] if (s > 0 and hit_sl[s] <= L) else (1 << 60)
                    if sh <= th and sh < (1 << 60):
                        out_r[x, q] = px_sl[s] / e - 1
                        out_x[x, q] = sh
                        out_k[x, q] = 2
                    elif th < (1 << 60):
                        out_r[x, q] = tp[i]
                        out_x[x, q] = th
                        out_k[x, q] = 1
                    else:
                        out_r[x, q] = dl_px[q, d] / e - 1
                        out_x[x, q] = dl_bar[q, d]
                        out_k[x, q] = 0
                    x += 1


def exit_table(sym, entries):
    """진입 봉 목록 → (수익 (112 × q) float32, 청산 봉 int32, 종류 int8, 자료 끝 넘김 bool)."""
    m = load_1m(sym)
    entries = np.asarray(entries, np.int64)
    t0 = m["ns"][entries]
    cl = session_closes()
    i0 = np.searchsorted(cl, t0, "right")
    c0 = cl[np.minimum(i0, len(cl) - 1)]
    c1 = cl[np.minimum(i0 + 1, len(cl) - 1)]
    kend = m["kend"][entries]
    dts = np.stack([np.minimum(t0 + 60 * NS_MIN, kend), kend, c0, c1], 1)     # 기한 시각
    nd = dts.shape[1]
    dl_idx = np.empty((len(entries), nd), np.int64)
    dl_px = np.empty((len(entries), nd))
    dl_bar = np.empty((len(entries), nd), np.int64)
    for d in range(nd):
        L = np.searchsorted(m["ns"], dts[:, d], "left") - 1
        L = np.maximum(L, entries)
        dl_idx[:, d] = L
        if DLS[d] in ("C0", "C1"):
            px, bar = auction_price(m, dts[:, d])
            dl_px[:, d], dl_bar[:, d] = px, np.maximum(bar, entries)
        else:
            dl_px[:, d], dl_bar[:, d] = m["c"][L], L
    beyond = dts[:, -1] > END_NS
    r = np.empty((NX, len(entries)), np.float32)
    x = np.empty((NX, len(entries)), np.int32)
    k = np.empty((NX, len(entries)), np.int8)
    _exit_table(m["ns"], m["o"], m["h"], m["l"], m["c"], entries, dl_idx, dl_px, dl_bar, TP, SL, TOUCH, r, x, k)
    return r, x, k, beyond


# ---------------------------------------------------------------- 순차 거래
@nb.njit(cache=True)
def sequential(eidx, R, X, xcol):
    """eidx: 시간순 진입 봉(−1 = 미체결). R/X: (청산 × 봉) 표(봉 번호로 바로 찾는다). 반환: 탄 사건 위치."""
    took = np.empty(len(eidx), np.int64)
    n = 0
    free = -1
    for p in range(len(eidx)):
        j = eidx[p]
        if j < 0 or j <= free:
            continue
        took[n] = p
        n += 1
        free = X[xcol, j]
    return took[:n]


def stats(r, floor=SD_FLOOR):
    r = np.asarray(r, float)
    n = len(r)
    if n == 0:
        return dict(n=0, mean=np.nan, t=np.nan, cum=0.0, win=np.nan)
    mu = r.mean()
    sd = r.std(ddof=1) if n > 1 else 0.0
    return dict(n=n, mean=mu, t=mu / max(sd, floor) * np.sqrt(n), cum=float(np.prod(1 + r) - 1), win=float((r > 0).mean()))
