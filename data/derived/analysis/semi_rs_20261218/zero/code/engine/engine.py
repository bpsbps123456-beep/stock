"""그날 봉만으로 새로 재는 반도체 상대강도(제로베이스, zero/BRIEF.md) 본 엔진 — 창 가격·신호 33개·순위·설정 594개·민감도 4종.

BRIEF §2~§3을 그대로 옮긴다. 해석이 필요한 자리는 CHOICES에 적고 engine_notes.json에 남긴다.
신호는 그날 결정 시각까지 끝난 봉(+ G·P 창은 전 세션 15:55 봉 종가 C₋₁)만 쓴다. 진입 = 창 바로 다음 5분봉 VWAP.
실행: py data/derived/analysis/semi_rs_20261218/zero/code/engine/engine.py  (주식 폴더에서)
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
Z = os.path.dirname(os.path.dirname(HERE))           # .../semi_rs_20261218/zero
F = os.path.dirname(Z)                                # .../semi_rs_20261218
CACHE = os.path.join(F, "cache", "sip5m")
OUT = os.path.join(Z, "results", "engine")
sys.path.insert(0, os.path.join(F, "code"))
from universe import universe  # noqa: E402

OPEN_MIN = 9 * 60 + 30            # 09:30 ET
FULL_SLOTS = 78                   # 09:30~15:55 시작 5분 칸
EARLY_CLOSE_SLOTS = {date(2026, 11, 27): 42}   # 1세대와 같음: 11/27 정규장 = 09:30~12:55 시작 42칸
PM_START = 8 * 60                 # 08:00 ET
PM_SLOTS = 18                     # 08:00~09:25 시작 18칸
PM_MIN_VOL = 300
ENTRY_FALLBACK = 2                # 지정 봉이 없으면 +5분·+10분 시작 봉까지 본다('10분 안 다음 봉')

WINDOWS = ["O15", "O30", "O40", "O60", "G15", "G30", "G40", "G60", "P"]
NBARS = {15: 3, 30: 6, 40: 8, 60: 12}
MEASURES = ["M1", "M2", "M3", "M4"]
SIGNALS = [f"{w}|{m}" for w in WINDOWS[:-1] for m in MEASURES] + ["P|M1"]
KS = [1, 3, 5]
FILTERS = ["F0", "F1", "F2"]
EXITS = ["X1", "X2"]
CONFIGS = [f"{s}|K{k}|{f}|{x}" for s in SIGNALS for k in KS for f in FILTERS for x in EXITS]
BENCH_COLS = [f"{b}|{w}|{x}" for w in WINDOWS for x in EXITS for b in ("EW", "SOXX")]
VARIANTS = {"main": ("vwap", False), "entry_close": ("close", False),
            "entry_delay5": ("delay5", False), "core40": ("vwap", True)}
EXTRA = ["SOXX", "SPY", "QQQ"]

CHOICES = [
    "세션 = SPY 5분봉에 09:30~15:55 시작 봉이 있는 날(1세대와 같음, 160세션 2026-05-01~12-17). 11/27 조기 폐장은 정규장 42칸(09:30~12:55 시작).",
    "C₋₁ = 전 세션 마지막 정규장 칸(15:55, 11/27은 12:55 시작) 종가. 그 세션 안에서 빈 칸은 직전 종가로 채운다(세션을 넘어 채우지 않음). 전 세션 정규장 봉이 하나도 없으면 C₋₁ 결측.",
    "O = 09:30 시작 봉 Open, 없으면 09:30~09:55 시작 봉 중 첫 봉 Open, 없으면 그날 그 종목 결측(O·G 창 신호와 X2 청산가 모두 이 규칙).",
    "P_N = 09:30+N−5 시작 봉 종가. 09:30부터 그 봉까지 세션 안 직전 종가로 채우고, 그 구간에 봉이 하나도 없으면 결측(신호 결측).",
    "창 안 봉 종가 열 c_1..c_n(n=N/5): 세션 안 직전 종가로 채우고, 첫 실제 봉 앞의 빈 칸은 기준값(O 창 = O, G 창 = C₋₁)으로 채운다(봉 수익 0). 봉 수익 r_k = c_k/c_{k−1} − 1, c_0 = 기준값. 그래서 Π(1+r_k) − 1 = 창 수익.",
    "PM = 08:00~09:25 시작 5분봉의 Σ(VWAP×Volume)/ΣVolume. ΣVolume < 300주면 결측(SOXX도 같은 규칙; SOXX PM 결측일은 P 신호 전체 결측 → 현금).",
    "M1 = 창 수익 − SOXX 창 수익. M2 = mean(r_k > r_SOXX,k)(같으면 진 것으로 셈). M3 = Σ_{r_SOXX,k>0} r_k ÷ Σ_{r_SOXX,k>0} r_SOXX,k, SOXX 상승 봉이 없으면 그날 모든 종목 결측(현금). "
    "M4 = L_k = Σ_{i≤k}[log(1+r_i) − log(1+r_SOXX,i)]를 k=1..n에 최소제곱 회귀한 기울기. P 창은 M1만.",
    "신호 유효 조건: 종목의 기준값(O 또는 C₋₁)·P_N(또는 PM)과 SOXX의 같은 값이 모두 있어야 한다.",
    "순위: 신호 내림차순 → M1 내림차순 → 티커 알파벳 오름차순(부동소수 정확 일치만 동점).",
    "거름: F0 없음. F1 = SOXX 창 수익 > 0인 날만 매매(아니면 현금). F2 = M1 > 0인 종목만 후보(모자라면 있는 만큼, 없으면 현금).",
    "상위 K를 먼저 고른 뒤 진입가가 없는 종목은 빼고(다음 순위로 채우지 않음) 남은 종목 같은 비중. 아무도 못 사면 그날 0.0(현금), invested=0.",
    "진입 main: O·G 창은 09:30+N 시작 봉 VWAP, P 창은 09:30 시작 봉 VWAP. 그 봉이 없으면 +5분, +10분 시작 봉 VWAP(첫 유효값). 그래도 없으면 매수 불가.",
    "진입 entry_close(낙관, 지연 0): O·G 창은 P_N(창 마지막 봉 종가, 채움 규칙 같음). P 창은 08:00~09:25 프리장 봉 중 마지막 봉 종가(09:25 봉, 없으면 그 앞 가장 늦은 프리장 봉).",
    "진입 entry_delay5: main보다 5분 늦은 봉 VWAP(O·G: 09:35+N 시작, P: 09:35 시작), 없으면 +5·+10분 봉.",
    "core40: universe(core=True) 40종목 안에서 순위·EW·무작위를 다시 계산(신호 값은 SOXX 대비라 종목별로 같음).",
    "X1 청산 = 그날 마지막 정규장 칸 종가(15:55 시작, 11/27은 12:55). X2 청산 = 다음 세션 O(09:30 봉 Open, 없으면 09:30~09:55 첫 봉 Open). "
    "마지막 진입일 2026-12-17의 X2는 다음 세션 자료가 없어 12-17 X1 종가로 판다(flag: last_entry_x2_uses_close).",
    "진입가는 있는데 청산가가 없는 보유 종목은 빼고 남은 종목 같은 비중(건수는 exit_missing_count에 기록; 0건이면 영향 없음).",
    "EW|<창>|<청산> = 그 창의 진입 봉(변형별 진입 규칙)과 같은 청산가로, 진입·청산가가 모두 있는 유니버스 전 종목 단순 평균(신호 유무와 무관). SOXX|<창>|<청산> = SOXX의 같은 체결 수익. "
    "O15와 G15(그리고 O30/G30 등)는 진입 봉이 같아 EW·SOXX 열 값이 같다.",
    "config_returns 지수 = 세션 2026-05-01~12-17 전부. 05-01은 C₋₁이 없어 G·P 창 설정과 그 신호가 NaN(계산 불가). O 창 설정은 05-01부터 값이 있다.",
    "회전율·비용: X1·X2 모두 매일 진입하고 그날(또는 다음 시가) 전부 판다고 보고 하루 비용 승수 = 2 × invested(0 또는 1). "
    "비용 반영 수익 = r − 2·c·invested (c = 편도 비용). 남은 종목끼리 같은 비중이라 invested는 0 또는 1이다. EW·SOXX에는 비용을 물리지 않는다.",
    "picks_main = 실제 보유한 종목(매수 불가로 뺀 뒤)을 쉼표로 이은 문자열(순위 순). 현금일은 빈 문자열.",
]


# ----------------------------------------------------------------------------- data
def load_sessions():
    spy = pd.read_parquet(os.path.join(CACHE, "SPY.parquet"))
    mins = spy.index.hour * 60 + spy.index.minute
    m = (mins >= OPEN_MIN) & (mins < 16 * 60)
    return sorted(set(spy.index[m].date))


class Data:
    """세션 × 칸 × 종목 배열. 정규장 칸 0..77(09:30~15:55 시작), 프리장 칸 0..17(08:00~09:25 시작)."""

    def __init__(self, sessions, tickers):
        self.sessions, self.tickers = list(sessions), list(tickers)
        n, N = len(sessions), len(tickers)
        self.n, self.N = n, N
        sidx = {d: i for i, d in enumerate(sessions)}
        self.nslots = np.array([EARLY_CLOSE_SLOTS.get(d, FULL_SLOTS) for d in sessions], dtype=int)
        shp = (n, FULL_SLOTS, N)
        self.ro, self.rc, self.rv = np.full(shp, np.nan), np.full(shp, np.nan), np.full(shp, np.nan)
        pshp = (n, PM_SLOTS, N)
        self.pv, self.pvol, self.pc = np.full(pshp, np.nan), np.zeros(pshp), np.full(pshp, np.nan)
        for j, sym in enumerate(tickers):
            df = pd.read_parquet(os.path.join(CACHE, f"{sym}.parquet"))
            idx = df.index
            mins = np.asarray(idx.hour * 60 + idx.minute)
            sess = np.array([sidx.get(d, -1) for d in idx.date])
            o, c, v, vol = (df[k].to_numpy(float) for k in ("Open", "Close", "VWAP", "Volume"))
            slot = (mins - OPEN_MIN) // 5
            ok = (sess >= 0) & (mins >= OPEN_MIN)
            ok[ok] = slot[ok] < self.nslots[sess[ok]]
            self.ro[sess[ok], slot[ok], j] = o[ok]
            self.rc[sess[ok], slot[ok], j] = c[ok]
            self.rv[sess[ok], slot[ok], j] = v[ok]
            ps = (mins - PM_START) // 5
            okp = (sess >= 0) & (mins >= PM_START) & (mins < OPEN_MIN)
            self.pv[sess[okp], ps[okp], j] = v[okp]
            self.pvol[sess[okp], ps[okp], j] = vol[okp]
            self.pc[sess[okp], ps[okp], j] = c[okp]
        self._derive()

    def _derive(self):
        n = self.n
        # 세션 안 직전 종가 채우기(세션을 넘지 않음)
        cf = self.rc.copy()
        for k in range(1, FULL_SLOTS):
            cf[:, k] = np.where(np.isnan(cf[:, k]), cf[:, k - 1], cf[:, k])
        self.cf = cf
        O = np.full((n, self.N), np.nan)
        for k in range(5, -1, -1):                       # 뒤에서부터 덮어 첫 유효 봉이 남게
            v = self.ro[:, k]
            O = np.where(np.isfinite(v), v, O)
        self.O = O
        self.close = cf[np.arange(n), self.nslots - 1]   # X1 청산가
        self.C_prev = np.vstack([np.full((1, self.N), np.nan), self.close[:-1]])
        vol = self.pvol.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            pm = np.nansum(self.pv * self.pvol, axis=1) / vol
        self.PM_vol = vol
        self.PM = np.where(vol >= PM_MIN_VOL, pm, np.nan)
        pcl = np.full((n, self.N), np.nan)
        for k in range(PM_SLOTS):                         # 앞에서부터 덮어 마지막 유효 봉이 남게
            v = self.pc[:, k]
            pcl = np.where(np.isfinite(v), v, pcl)
        self.PM_last_close = pcl
        self.P = {N: cf[:, NBARS[N] - 1] for N in NBARS}
        nxt = np.vstack([O[1:], np.full((1, self.N), np.nan)])
        self.next_open = nxt
        x2 = nxt.copy()
        x2[-1] = self.close[-1]                           # 12-17 진입분은 그날 종가(flag)
        self.exit = {"X1": self.close, "X2": x2}

    def vwap_at(self, slot):
        """slot 시작 봉 VWAP, 없으면 +1·+2칸(10분 안). 반환 (가격, 쓴 칸 오프셋 −1=없음)."""
        px = np.full((self.n, self.N), np.nan)
        off = np.full((self.n, self.N), -1, dtype=int)
        for d in range(ENTRY_FALLBACK, -1, -1):
            v = self.rv[:, slot + d]
            px = np.where(np.isfinite(v), v, px)
            off = np.where(np.isfinite(v), d, off)
        return px, off

    def entry(self, window, kind):
        if window == "P":
            if kind == "close":
                return self.PM_last_close, None
            return self.vwap_at(0 if kind == "vwap" else 1)
        n = NBARS[int(window[1:])]
        if kind == "close":
            return self.P[int(window[1:])], None
        return self.vwap_at(n if kind == "vwap" else n + 1)


# ----------------------------------------------------------------------------- signals
def window_bars(d, window):
    """O·G 창의 (기준값 ref, 봉 수익 r (n_sess, n, N), 창 수익 ret, 유효 valid)."""
    N = int(window[1:])
    n = NBARS[N]
    ref = d.O if window[0] == "O" else d.C_prev
    c = d.cf[:, :n, :].copy()
    c = np.where(np.isnan(c), ref[:, None, :], c)        # 첫 실제 봉 앞 = 기준값
    prev = np.concatenate([ref[:, None, :], c[:, :-1, :]], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = c / prev - 1.0
        ret = d.P[N] / ref - 1.0
    valid = np.isfinite(ref) & np.isfinite(d.P[N])
    return ref, r, np.where(valid, ret, np.nan), valid


def compute_signals(d, univ_idx, soxx_j):
    """반환 sig: id -> (n_sess, len(univ)) 배열, wret: window -> 종목 창 수익, sret: window -> SOXX 창 수익(n_sess,)."""
    sig, wret, sret = {}, {}, {}
    ui = np.array(univ_idx)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for w in WINDOWS[:-1]:
            ref, r, ret, valid = window_bars(d, w)
            rS, retS, vS = r[:, :, soxx_j], ret[:, soxx_j], valid[:, soxx_j]
            ru, retu, vu = r[:, :, ui], ret[:, ui], valid[:, ui]
            ok = vu & vS[:, None]
            m1 = retu - retS[:, None]
            m2 = (ru > rS[:, :, None]).mean(axis=1)
            up = rS > 0
            den = np.where(up, rS, 0.0).sum(axis=1)
            num = np.where(up[:, :, None], ru, 0.0).sum(axis=1)
            m3 = np.where(up.any(axis=1)[:, None], num / den[:, None], np.nan)
            L = np.cumsum(np.log1p(ru) - np.log1p(rS)[:, :, None], axis=1)
            n = r.shape[1]
            k = np.arange(1, n + 1, dtype=float)
            kc = k - k.mean()
            m4 = (kc[None, :, None] * (L - L.mean(axis=1, keepdims=True))).sum(axis=1) / (kc ** 2).sum()
            for name, v in (("M1", m1), ("M2", m2), ("M3", m3), ("M4", m4)):
                sig[f"{w}|{name}"] = np.where(ok, v, np.nan)
            wret[w] = np.where(vu, retu, np.nan)
            sret[w] = np.where(vS, retS, np.nan)
        retP = d.PM / d.C_prev - 1.0
        okP = np.isfinite(retP)
        rPS = np.where(okP[:, soxx_j], retP[:, soxx_j], np.nan)
        rPu = np.where(okP[:, ui], retP[:, ui], np.nan)
        sig["P|M1"] = rPu - rPS[:, None]
        wret["P"], sret["P"] = rPu, rPS
    return sig, wret, sret


def make_picks(sig, sret, tickers):
    """(signal, K, F) -> 세션별 상위 K 종목 위치 목록(매수 가능 여부 반영 전). tickers는 알파벳 순이어야 한다."""
    assert list(tickers) == sorted(tickers)
    nsess = next(iter(sig.values())).shape[0]
    tick = np.arange(len(tickers))
    picks = {}
    for s in SIGNALS:
        w = s.split("|")[0]
        v_all, m1_all = sig[s], sig[f"{w}|M1"]
        for k in KS:
            for f in FILTERS:
                picks[(s, k, f)] = [None] * nsess
        for t in range(nsess):
            v, m1 = v_all[t], m1_all[t]
            ok = np.isfinite(v) & np.isfinite(m1)
            ix = tick[ok]
            order = ix[np.lexsort((ix, -m1[ix], -v[ix]))] if len(ix) else ix
            soxx_up = bool(np.isfinite(sret[w][t]) and sret[w][t] > 0)
            pos = order[m1[order] > 0]
            for k in KS:
                picks[(s, k, "F0")][t] = list(order[:k])
                picks[(s, k, "F1")][t] = list(order[:k]) if soxx_up else []
                picks[(s, k, "F2")][t] = list(pos[:k])
    return picks


# ----------------------------------------------------------------------------- returns
def run_variant(d, name, univ, picks, sig_computable):
    kind, _ = VARIANTS[name]
    ui = [d.tickers.index(t) for t in univ]
    sj = d.tickers.index("SOXX")
    nsess = d.n
    ret = np.full((nsess, len(CONFIGS)), np.nan)
    inv = np.full((nsess, len(CONFIGS)), np.nan)
    nheld = np.full((nsess, len(CONFIGS)), np.nan)
    held_str = {} if name == "main" else None
    bench = {}
    notes = {"entry_fallback_used": {}, "entry_missing_for_pick": 0, "exit_missing_for_held": 0}
    stock_ret = {}
    for w in WINDOWS:
        epx, off = d.entry(w, kind)
        if off is not None:
            notes["entry_fallback_used"][w] = int(((off > 0) & np.isfinite(d.O))[:, ui].sum())
        for x in EXITS:
            with np.errstate(invalid="ignore", divide="ignore"):
                R = d.exit[x] / epx - 1.0
            stock_ret[(w, x)] = (epx, R)
            Ru = R[:, ui]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                bench[f"EW|{w}|{x}"] = np.nanmean(Ru, axis=1)
            bench[f"SOXX|{w}|{x}"] = R[:, sj]
    for c, cfg in enumerate(CONFIGS):
        s, kk, f, x = cfg.rsplit("|", 3)
        w = s.split("|")[0]
        k = int(kk[1:])
        epx, R = stock_ret[(w, x)]
        Eu, Ru = epx[:, ui], R[:, ui]
        rows = picks[(s, k, f)]
        col_str = [] if held_str is not None else None
        for t in range(nsess):
            if not sig_computable[w][t]:
                if col_str is not None:
                    col_str.append(None)
                continue
            top = rows[t]
            held = [i for i in top if np.isfinite(Eu[t, i])]
            notes["entry_missing_for_pick"] += len(top) - len(held)
            h2 = [i for i in held if np.isfinite(Ru[t, i])]
            notes["exit_missing_for_held"] += len(held) - len(h2)
            ret[t, c] = float(np.mean(Ru[t, h2])) if h2 else 0.0
            inv[t, c] = 1.0 if h2 else 0.0
            nheld[t, c] = len(h2)
            if col_str is not None:
                col_str.append(",".join(univ[i] for i in h2))
        if held_str is not None:
            held_str[cfg] = col_str
    for key in bench:
        w = key.split("|")[1]
        bench[key] = np.where(sig_computable[w], bench[key], np.nan) if w[0] in "GP" else bench[key]
    idx = pd.DatetimeIndex([pd.Timestamp(t) for t in d.sessions], name="entry_date")
    out = pd.DataFrame(ret, index=idx, columns=CONFIGS)
    out = pd.concat([out, pd.DataFrame({k: bench[k] for k in BENCH_COLS}, index=idx)], axis=1)
    invested = pd.DataFrame(inv, index=idx, columns=CONFIGS)
    n_held = pd.DataFrame(nheld, index=idx, columns=CONFIGS)
    picks_df = pd.DataFrame(held_str, index=idx) if held_str is not None else None
    return out, invested, n_held, picks_df, notes


# ----------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    U = sorted(universe())
    C40 = sorted(universe(core=True))
    sessions = load_sessions()
    tickers = U + EXTRA
    d = Data(sessions, tickers)
    sj = tickers.index("SOXX")
    uidx = [tickers.index(t) for t in U]
    sig, wret, sret = compute_signals(d, uidx, sj)
    # 계산 가능 여부: G·P 창은 첫 세션(C₋₁ 없음) 불가
    sig_computable = {w: np.array([not (w[0] in "GP" and t == 0) for t in range(d.n)]) for w in WINDOWS}

    picks51 = make_picks(sig, sret, U)
    cpos = [U.index(t) for t in C40]
    sig40 = {k: v[:, cpos] for k, v in sig.items()}
    picks40 = make_picks(sig40, sret, C40)

    notes = {"choices": CHOICES, "n_sessions": d.n, "first_session": str(sessions[0]), "last_session": str(sessions[-1]),
             "universe51": U, "core40": C40, "n_configs": len(CONFIGS), "n_signals": len(SIGNALS),
             "last_entry_x2_uses_close": str(sessions[-1]), "variants": {}}
    for name in VARIANTS:
        univ, pk = (C40, picks40) if name == "core40" else (U, picks51)
        out, inv, nh, pdf, vn = run_variant(d, name, univ, pk, sig_computable)
        out.to_parquet(os.path.join(OUT, f"config_returns_{name}.parquet"))
        inv.to_parquet(os.path.join(OUT, f"invested_{name}.parquet"))
        nh.to_parquet(os.path.join(OUT, f"n_held_{name}.parquet"))
        if pdf is not None:
            pdf.to_parquet(os.path.join(OUT, "picks_main.parquet"))
        notes["variants"][name] = vn
        print(name, out.shape, "main test", out["O15|M1|K3|F0|X2"].loc["2026-11-02":].add(1).prod() - 1)

    # signals_main ---------------------------------------------------------
    idx = pd.MultiIndex.from_product([pd.DatetimeIndex([pd.Timestamp(t) for t in sessions]), U], names=["date", "ticker"])
    cols = {s: sig[s].reshape(-1) for s in SIGNALS}
    for w in WINDOWS:
        cols[f"ret_{w}"] = wret[w].reshape(-1)
        cols[f"soxx_{w}"] = np.repeat(sret[w], len(U))
    pd.DataFrame(cols, index=idx).to_parquet(os.path.join(OUT, "signals_main.parquet"))

    # stock_paths ----------------------------------------------------------
    idx2 = pd.MultiIndex.from_product([pd.DatetimeIndex([pd.Timestamp(t) for t in sessions]), tickers], names=["date", "ticker"])
    sp = {"in_universe": np.tile([t in U for t in tickers], d.n), "in_core40": np.tile([t in C40 for t in tickers], d.n),
          "O": d.O, "C_prev": d.C_prev, "PM": d.PM, "PM_vol": d.PM_vol, "PM_last_close": d.PM_last_close}
    for N in NBARS:
        sp[f"P_{N}"] = d.P[N]
    for w in ["15", "30", "40", "60", "P"]:
        win = "P" if w == "P" else f"O{w}"
        sp[f"entry_vwap_{w}"] = d.entry(win, "vwap")[0]
        sp[f"entry_d5_{w}"] = d.entry(win, "delay5")[0]
    sp["entry_close_P"] = d.PM_last_close
    sp["close"] = d.close
    sp["next_open"] = d.next_open
    sp["exit_x2"] = d.exit["X2"]
    sp["px_1030"] = d.cf[:, 11]           # 10:25 시작 봉 종가 = 10:30 가격(= P_60)
    sp["vwap_1030_bar"] = d.rv[:, 12]     # 10:30 시작 봉 VWAP(채움 없음)
    sp["last_entry_flag"] = np.repeat(np.arange(d.n) == d.n - 1, len(tickers))
    sp = {k: (np.asarray(v).reshape(-1)) for k, v in sp.items()}
    pd.DataFrame(sp, index=idx2).to_parquet(os.path.join(OUT, "stock_paths.parquet"))

    # 결측·적격 집계 ---------------------------------------------------------
    elig = {}
    for w in WINDOWS:
        cnt = np.isfinite(sig[f"{w}|M1"]).sum(axis=1)
        elig[w] = {"min": int(cnt[1:].min()) if w[0] in "GP" else int(cnt.min()), "median": float(np.median(cnt)),
                   "max": int(cnt.max()), "days_below_51": int((cnt < len(U)).sum())}
    cntP = np.isfinite(sig["P|M1"]).sum(axis=1)
    pm_ok = np.isfinite(d.PM[:, uidx])
    notes["eligible_counts_summary"] = elig
    notes["eligible_counts_per_day"] = {str(sessions[t]): {w: int(np.isfinite(sig[f"{w}|M1"][t]).sum()) for w in WINDOWS}
                                        for t in range(d.n)}
    notes["P_window_coverage"] = {
        "soxx_pm_missing_days": [str(sessions[t]) for t in range(d.n) if not np.isfinite(d.PM[t, sj])],
        "per_ticker_pm_missing_sessions": {U[i]: int((~pm_ok[1:, i]).sum()) for i in range(len(U)) if (~pm_ok[1:, i]).any()},
        "P_eligible_min_median_max": [int(cntP[1:].min()), float(np.median(cntP[1:])), int(cntP.max())],
        "note": "PM 거래량 300주 미만이면 그 종목 P 결측. 첫 세션 05-01은 C₋₁이 없어 P 전체 결측.",
    }
    m3_cash = {w: [str(sessions[t]) for t in range(d.n) if not np.isfinite(sig[f"{w}|M3"][t]).any() and np.isfinite(sret[w][t])]
               for w in WINDOWS[:-1]}
    notes["M3_no_soxx_up_bar_days"] = {w: v for w, v in m3_cash.items()}
    notes["missing_O_sessions"] = {U[i]: int((~np.isfinite(d.O[:, uidx[i]])).sum()) for i in range(len(U)) if (~np.isfinite(d.O[:, uidx[i]])).any()}
    with open(os.path.join(OUT, "engine_notes.json"), "w", encoding="utf-8") as fh:
        json.dump(notes, fh, ensure_ascii=False, indent=1)
    return notes


if __name__ == "__main__":
    main()
    sys.path.insert(0, HERE)
    import handcheck  # noqa: E402
    handcheck.main()
