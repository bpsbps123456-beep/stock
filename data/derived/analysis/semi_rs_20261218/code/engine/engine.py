"""반도체 상대강도 연구(BRIEF.md) 본 백테스트 엔진 — 세션·봉 묶기·기준 B·신호 S0~S9·순위·보유 수익.

BRIEF §1~3과 부록을 그대로 옮긴다. 해석이 필요한 자리는 INTERPRETATION에 적고 engine_notes.json에 남긴다.
결정 시각 = t 세션 16:00 종가(그날 봉까지만), 진입 = t+1 세션 실행가, 청산 = t+2 세션 실행가(마지막 진입일은 그날 16:00 종가).
"""
from __future__ import annotations

import os
import sys
import warnings
from datetime import date

import numpy as np
import pandas as pd

F = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(F, "cache", "sip5m")
OUT = os.path.join(F, "results", "engine")
sys.path.insert(0, os.path.join(F, "code"))
from universe import universe  # noqa: E402

OPEN_MIN = 9 * 60 + 30          # 09:30 ET
FULL_SLOTS = 78                 # 09:30~15:55 시작 5분 칸
EARLY_CLOSE_SLOTS = {date(2026, 11, 27): 42}   # 13:00 조기 폐장: 09:30~12:55 시작 42칸(SPY 거래 건수로 이날만 확인)
BARS = {"15m": 15, "40m": 40, "60m": 60, "240m": 240, "1d": None}
BPD = {"15m": 26, "40m": 10, "60m": 7, "240m": 2, "1d": 1}   # S1 단위(조기 폐장도 같은 값)
WINDOWS = [1, 2, 3, 5, 10, 20]
KS = [1, 3, 5]
SIDES = ["TOP", "BOT"]
EXEC10_SLOT = 5                 # 09:55 시작 5분봉(종가 = 10:00 ET)

INTERPRETATION = [
    "세션 = SPY 5분봉에 09:30~16:00 시작 봉이 있는 날(160세션, 2026-05-01~12-17).",
    "조기 폐장 2026-11-27: 정규장 칸을 실제 정규장 09:30~12:55 시작 42칸으로 둔다(13:00 뒤 봉은 시간외라 신호에서 뺌). "
    "그날 15분 14개·40분 6개(마지막 12:50~13:00)·60분 4개(마지막 12:30~13:00)·240분 1개·일봉 1개. 일봉 종가 = 12:55 봉 종가.",
    "16:00 종가 = 그 세션 마지막 정규장 5분 칸(15:55 시작, 조기 폐장은 12:55 시작) 종가(빈 칸은 직전 종가로 채움). 16:00 시작 봉(종가 경매 인쇄)은 쓰지 않는다.",
    "빈 5분 칸은 직전 종가로 채운다. 세션 첫 칸들이 비면 직전 세션 마지막 종가로 채운다(직전 값이 없으면 결측). 정규장 봉이 하나도 없는 종목·세션은 통째로 결측.",
    "봉 수익률은 세션을 이어 붙인 봉 종가 열에서 계산(첫 봉은 직전 세션 마지막 종가 대비). 직전 세션이 결측이면 그 첫 봉 수익률은 결측.",
    "창 W의 봉 = 세션 t-W+1..t의 묶은 봉, 창 시작 직전 값 = 세션 t-W의 마지막 봉 종가. 창 안 봉 수익률 중 하나라도 결측이면(결측 세션 포함) 그 종목 신호는 결측.",
    "기준 B = 각 봉에서 수익률이 있는 유니버스 종목 단순수익률의 단순 평균. 기준 지수 I = B 누적곱(첫 봉은 1).",
    "S0|na|W는 일봉 x(log(1+r)-log(1+B_일봉))의 창 합으로 저장한다. 모든 봉 크기에서 S0 = log(P_t/P_t-W) - (종목 공통 상수)라 순위·동점 처리는 봉 크기와 무관하다. "
    "S8의 분자 S0은 그 봉 크기의 x 합을 쓴다(분모와 같은 봉).",
    "S3·S4: B>0(엄격) 봉 3개 미만이면 S3 결측, B<0(엄격) 봉 3개 미만 또는 S3 결측이면 S4 결측. B=0 봉은 어느 쪽에도 넣지 않음.",
    "S2(t) = S1(세션 t-W+1..t) - S1(세션 t-2W+1..t-W). 두 창 모두 유효해야 한다.",
    "S7: H-Lo < 0.005*Lo면 1.5(Lo 위치가 창 시작 직전 값이면 H=Lo라 1.5). 그 밖은 (P_now-Lo)/(H-Lo)를 [0,1.5]로 자름.",
    "S8: 봉 2개 이하 또는 x 표본표준편차(ddof=1)=0이면 결측.",
    "순위: 신호 내림차순 → 같은 W의 S0|na|W 내림차순 → 티커 알파벳 오름차순(S0 자신은 S0 → 티커). 동점은 부동소수 정확 일치.",
    "BOT K = 같은 순위표의 맨 아래 K개(최하위부터). 즉 신호 오름차순, 동점은 S0 오름차순, 그다음 티커 알파벳 내림차순.",
    "진입 시가 = 09:30 시작 5분봉 Open, 없으면 09:30~09:55 시작 봉 중 첫 봉 Open, 없으면 매수 불가(뺀 뒤 다음 순위로 채우지 않고 남은 종목 같은 비중). "
    "청산가 = 다음 세션의 같은 규칙 시가. 마지막 진입일(12-17)은 12-17 16:00 종가.",
    "10:00 체결(u51_10) = 09:55 시작 5분봉 종가, 그 봉이 없으면 09:30~09:55 시작 봉 중 마지막 봉 종가(하나도 없으면 결측). 매수 가능 여부도 이 값으로 판단. 고르는 순위는 u51_open과 같은 신호.",
    "상위 K가 전부 매수 불가거나 신호 있는 종목이 없으면 그날 0.0(현금). n_held_<variant>.parquet로 실제 보유 수를 함께 낸다(0 = 현금/신호 없음).",
    "회전율 = Σ|그날 목표 비중 - 전 진입일 목표 비중|(비중 흐름은 무시, 지수 첫 행 이전 비중 0 → 첫 매수일 1). 현금일은 직전 비중 합만큼.",
    "EW = 그날 진입가와 청산가가 모두 있는 유니버스 종목의 단순 평균 보유 수익(같은 체결). SOXX = 같은 체결의 SOXX 보유 수익.",
    "config_returns 지수 = 어떤 설정이든 처음 매수할 수 있는 진입일(결정일 = 둘째 세션 05-04 → 05-05)부터 12-17까지. "
    "W가 긴 설정의 초반 신호 없는 날은 0.0이다(지시대로). n_held로 구분할 것.",
    "stock_ret_open_h3/h5 = Open(d+h)/Open(d)-1(같은 시가 규칙), d+h가 자료 밖이면 NaN(종가 대체 없음).",
    "core40_open: universe(core=True) 40종목 안에서 B·신호·순위·EW를 모두 다시 계산.",
]


# ----------------------------------------------------------------------------- calendar
class Calendar:
    def __init__(self, sessions):
        self.sessions = list(sessions)
        self.n = len(self.sessions)
        self.sidx = {d: i for i, d in enumerate(self.sessions)}
        self.nslots = np.array([EARLY_CLOSE_SLOTS.get(d, FULL_SLOTS) for d in self.sessions], dtype=int)
        self.slot_start = np.concatenate([[0], np.cumsum(self.nslots)[:-1]]).astype(int)
        self.nflat = int(self.nslots.sum())
        self.last_slot = self.slot_start + self.nslots - 1
        self.bar_last, self.bar_start, self.bar_end, self.bar_sess = {}, {}, {}, {}
        for name, m in BARS.items():
            last, sess, bs, be = [], [], [], []
            for s, ns in enumerate(self.nslots):
                bs.append(len(last))
                if m is None:
                    ends = [ns]
                else:
                    step = m // 5
                    nb = -(-ns // step)
                    ends = [min((b + 1) * step, ns) for b in range(nb)]
                for e in ends:
                    last.append(self.slot_start[s] + e - 1)
                    sess.append(s)
                be.append(len(last))
            self.bar_last[name] = np.array(last, dtype=int)
            self.bar_sess[name] = np.array(sess, dtype=int)
            self.bar_start[name] = np.array(bs, dtype=int)
            self.bar_end[name] = np.array(be, dtype=int)

    @property
    def dates(self):
        return pd.DatetimeIndex([pd.Timestamp(d) for d in self.sessions])


def load_sessions():
    spy = pd.read_parquet(os.path.join(CACHE, "SPY.parquet"))
    mins = spy.index.hour * 60 + spy.index.minute
    m = (mins >= OPEN_MIN) & (mins < 16 * 60)
    return sorted(set(spy.index[m].date))


# ----------------------------------------------------------------------------- price panel
class Panel:
    """종목별 정규장 5분 칸 배열(세션을 이어 붙인 평면 배열)."""

    def __init__(self, cal, tickers):
        self.cal, self.tickers = cal, list(tickers)
        N = len(self.tickers)
        self.close_raw = np.full((cal.nflat, N), np.nan)
        self.open_raw = np.full((cal.nflat, N), np.nan)
        self.has_sess = np.zeros((cal.n, N), dtype=bool)
        for j, sym in enumerate(self.tickers):
            df = pd.read_parquet(os.path.join(CACHE, f"{sym}.parquet"))
            idx = df.index
            mins = np.asarray(idx.hour * 60 + idx.minute)
            sess = np.array([cal.sidx.get(d, -1) for d in idx.date])
            slot = (mins - OPEN_MIN) // 5
            ok = (sess >= 0) & (mins >= OPEN_MIN)
            ok[ok] = slot[ok] < cal.nslots[sess[ok]]
            flat = cal.slot_start[sess[ok]] + slot[ok]
            self.close_raw[flat, j] = df["Close"].to_numpy()[ok]
            self.open_raw[flat, j] = df["Open"].to_numpy()[ok]
            self.has_sess[np.unique(sess[ok]), j] = True
        ff = pd.DataFrame(self.close_raw).ffill().to_numpy().copy()
        miss = np.repeat(~self.has_sess, cal.nslots, axis=0)
        ff[miss] = np.nan
        self.close_ff = ff

    def col(self, tickers):
        ix = [self.tickers.index(t) for t in tickers]
        return ix

    # 실행가 --------------------------------------------------------------
    def open_price(self):
        """세션별 시가: 09:30 봉 Open, 없으면 09:30~09:55 첫 봉 Open."""
        cal = self.cal
        out = np.full((cal.n, len(self.tickers)), np.nan)
        for k in range(EXEC10_SLOT, -1, -1):   # 뒤에서부터 덮어써 첫 유효 봉이 남게
            v = self.open_raw[cal.slot_start + k]
            out = np.where(np.isfinite(v), v, out)
        return out

    def price_1000(self):
        """세션별 10:00 가격: 09:55 봉 종가, 없으면 09:30~09:55 마지막 봉 종가."""
        cal = self.cal
        out = np.full((cal.n, len(self.tickers)), np.nan)
        for k in range(0, EXEC10_SLOT + 1):    # 앞에서부터 덮어써 마지막 유효 봉이 남게
            v = self.close_raw[cal.slot_start + k]
            out = np.where(np.isfinite(v), v, out)
        return out

    def close_1600(self):
        return self.close_ff[self.cal.last_slot]


# ----------------------------------------------------------------------------- signals
def signal_ids():
    ids = [f"S0|na|W{W}" for W in WINDOWS]
    for s in range(1, 10):
        for bar in BARS:
            for W in WINDOWS:
                if BPD[bar] * W >= 3:
                    ids.append(f"S{s}|{bar}|W{W}")
    return ids


def bar_series(cal, close_ff, bar):
    """봉 종가 C, 수익률 r, 기준 B, 초과 로그수익 x, 기준 지수 I."""
    C = close_ff[cal.bar_last[bar]]
    r = np.full_like(C, np.nan)
    r[1:] = C[1:] / C[:-1] - 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        B = np.nanmean(r, axis=1)
    x = np.log1p(r) - np.log1p(B)[:, None]
    lb = np.where(np.isfinite(B), np.log1p(B), 0.0)
    I = np.exp(np.cumsum(lb))
    return C, r, B, x, I


def window_signals(r, B, x, C, I, a, e, bpd):
    """창 [a, e) 봉(창 시작 직전 값 = a-1)의 S0_bar·S1·S3~S9. 반환 dict name -> (N,)"""
    with np.errstate(invalid="ignore", divide="ignore"):
        return _window_signals(r, B, x, C, I, a, e, bpd)


def _window_signals(r, B, x, C, I, a, e, bpd):
    n = e - a
    rw, Bw, xw = r[a:e], B[a:e], x[a:e]
    N = rw.shape[1]
    valid = np.isfinite(rw).all(axis=0)
    nan = np.full(N, np.nan)
    res = {}
    S0b = xw.sum(axis=0)
    L = np.cumsum(xw, axis=0)
    k = np.arange(1, n + 1, dtype=float)
    kc = k - k.mean()
    slope = (kc[:, None] * (L - L.mean(axis=0))).sum(axis=0) / (kc ** 2).sum()
    res["S1"] = slope * bpd
    up, dn = Bw > 0, Bw < 0
    nu, nd = int(up.sum()), int(dn.sum())
    if nu >= 3:
        S3 = rw[up].sum(axis=0) / Bw[up].sum()
    else:
        S3 = nan.copy()
    res["S3"] = S3
    if nu >= 3 and nd >= 3:
        res["S4"] = S3 - rw[dn].sum(axis=0) / Bw[dn].sum()
    else:
        res["S4"] = nan.copy()
    P = C[a - 1:e]                     # n+1
    Iw = I[a - 1:e]
    tau = int(np.argmin(Iw[:n]))
    res["S5"] = np.log(P[n] / P[tau]) - np.log(Iw[n] / Iw[tau])
    Pf = np.where(np.isfinite(P), P, np.inf)
    res["S6"] = np.log(P[n] / Pf.min(axis=0))
    pos = np.argmin(Pf, axis=0)                        # 최저 종가의 첫 위치(0 = 창 시작 직전 값)
    cm = np.maximum.accumulate(np.where(np.isfinite(P), P, -np.inf), axis=0)
    cols = np.arange(N)
    Lo, H = P[pos, cols], cm[pos, cols]                # H = 처음부터 Lo 위치까지 최고 종가
    ratio = np.clip((P[n] - Lo) / (H - Lo), 0.0, 1.5)
    res["S7"] = np.where(H - Lo < 0.005 * Lo, 1.5, ratio)
    if n <= 2:
        res["S8"] = nan.copy()
    else:
        sd = xw.std(axis=0, ddof=1)
        res["S8"] = np.where(sd > 0, S0b / (sd * np.sqrt(n)), np.nan)
    res["S9"] = L[-1] - np.maximum(0.0, L.max(axis=0))
    res["S0b"] = S0b
    for kk in res:
        res[kk] = np.where(valid, res[kk], np.nan)
    return res


def compute_signals(cal, close_ff):
    """close_ff: (nflat, N) 이 유니버스의 채운 5분 종가. 반환 dict sid -> (nsess, N)"""
    nS, N = cal.n, close_ff.shape[1]
    out = {}
    for bar in BARS:
        C, r, B, x, I = bar_series(cal, close_ff, bar)
        bs, be = cal.bar_start[bar], cal.bar_end[bar]
        for W in WINDOWS:
            valid_combo = BPD[bar] * W >= 3
            if not valid_combo and bar != "1d":
                continue
            arrs = {k: np.full((nS, N), np.nan) for k in ["S0b", "S1", "S3", "S4", "S5", "S6", "S7", "S8", "S9"]}
            for t in range(W, nS):
                a, e = bs[t - W + 1], be[t]
                res = window_signals(r, B, x, C, I, a, e, BPD[bar])
                for kk, v in res.items():
                    arrs[kk][t] = v
            if bar == "1d":
                out[f"S0|na|W{W}"] = arrs["S0b"]
            if not valid_combo:
                continue
            S1 = arrs["S1"]
            S2 = np.full_like(S1, np.nan)
            S2[W:] = S1[W:] - S1[:-W]
            arrs["S2"] = S2
            for s in range(1, 10):
                out[f"S{s}|{bar}|W{W}"] = arrs[f"S{s}"]
    ids = signal_ids()
    assert set(ids) == set(out), (len(ids), len(out))
    return {k: out[k] for k in ids}


# ----------------------------------------------------------------------------- ranking
def s0_id(sid):
    return "S0|na|" + sid.split("|")[2]


def rank_orders(sig, tickers):
    """sig: dict sid -> (nsess, N). 반환 dict sid -> list(nsess) of 순위 배열(유효 종목만, 1위부터)."""
    N = len(tickers)
    trank = np.argsort(np.argsort(np.array(tickers)))
    orders = {}
    for sid, arr in sig.items():
        s0 = sig[s0_id(sid)]
        per = []
        for t in range(arr.shape[0]):
            v = arr[t]
            idx = np.where(np.isfinite(v))[0]
            if idx.size == 0:
                per.append(idx)
                continue
            s0v = s0[t, idx]
            s0v = np.where(np.isfinite(s0v), s0v, -np.inf)
            o = np.lexsort((trank[idx], -s0v, -v[idx]))
            per.append(idx[o])
        orders[sid] = per
    return orders


# ----------------------------------------------------------------------------- backtest
def config_ids(sids=None):
    sids = sids or signal_ids()
    return [f"{sid}|K{K}|{side}" for side in SIDES for sid in sids for K in KS]


def holding_returns(entry_px, close16):
    """entry_px (nsess, N) 실행가. R[d] = entry_px[d+1]/entry_px[d]-1, 마지막 d는 close16[d]/entry_px[d]-1."""
    exit_px = np.full_like(entry_px, np.nan)
    exit_px[:-1] = entry_px[1:]
    exit_px[-1] = close16[-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        R = exit_px / entry_px - 1.0
    return R, exit_px


def run_configs(orders, entry_px, R, tickers, cal, first_entry):
    """반환 ret, turnover, n_held (DataFrame, index 진입일), picks(dict cfg->list)."""
    N = len(tickers)
    ents = list(range(first_entry, cal.n))
    cfgs = config_ids(list(orders))
    ret = np.zeros((len(ents), len(cfgs)))
    tov = np.zeros((len(ents), len(cfgs)))
    nh = np.zeros((len(ents), len(cfgs)), dtype=np.int16)
    picks = {}
    c = 0
    tick = np.array(tickers)
    for side in SIDES:
        for sid in orders:
            per = orders[sid]
            for K in KS:
                prev = np.zeros(N)
                plist = []
                for i, d in enumerate(ents):
                    o = per[d - 1]
                    sel = o[:K] if side == "TOP" else o[::-1][:K]
                    held = sel[np.isfinite(entry_px[d, sel])] if sel.size else sel
                    w = np.zeros(N)
                    if held.size:
                        w[held] = 1.0 / held.size
                        rr = R[d, held]
                        if not np.isfinite(rr).all():
                            raise RuntimeError(f"청산가 결측: {sid} {cal.sessions[d]} {tick[held]}")
                        ret[i, c] = rr.mean()
                    tov[i, c] = np.abs(w - prev).sum()
                    nh[i, c] = held.size
                    prev = w
                    if side == "TOP":
                        plist.append(",".join(tick[held]))
                if side == "TOP":
                    picks[f"{sid}|K{K}|{side}"] = plist
                c += 1
    idx = cal.dates[first_entry:]
    idx.name = "entry_date"
    return (pd.DataFrame(ret, index=idx, columns=cfgs), pd.DataFrame(tov, index=idx, columns=cfgs),
            pd.DataFrame(nh, index=idx, columns=cfgs), pd.DataFrame(picks, index=idx))


def first_trade_entry(orders):
    """어떤 설정이든 처음 순위가 생기는 결정일 t의 다음 세션."""
    nS = len(next(iter(orders.values())))
    for t in range(nS - 1):
        if any(per[t].size for per in orders.values()):
            return t + 1
    raise RuntimeError("신호 없음")


def ew_and_bench(R_univ, R_soxx, idx_slice):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ew = np.nanmean(R_univ[idx_slice], axis=1)
    cnt = np.isfinite(R_univ[idx_slice]).sum(axis=1)
    return ew, R_soxx[idx_slice], cnt
