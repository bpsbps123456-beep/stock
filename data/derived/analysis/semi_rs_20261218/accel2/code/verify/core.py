"""검증 역할용 세 번째 구현(엔진·indep 코드를 읽지 않고 BRIEF 부록만으로 작성).

원자료 5분봉 → 세션·정규장 칸 → 묶은 봉 → S2(W2)·S0 신호, 시가·10:00·16:00 가격.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../../../.."))
F = os.path.join(ROOT, "data/derived/analysis/semi_rs_20261218")
A = os.path.join(F, "accel2")
sys.path.insert(0, os.path.join(F, "code"))
from universe import universe  # noqa: E402

U = sorted(universe())
BAR_SLOTS = {"15m": 3, "40m": 8, "60m": 12, "240m": 48}
UNITS = {"15m": 26, "40m": 10, "60m": 7, "240m": 2}


def _mins(idx):
    return idx.hour * 60 + idx.minute


def load_year(cache_dir):
    spy = pd.read_parquet(os.path.join(cache_dir, "SPY.parquet"))
    m = _mins(spy.index)
    reg = spy[(m >= 570) & (m <= 955)]
    dates = sorted(set(reg.index.date))
    # 조기 폐장: 14:00~15:55 SPY 거래량(13:00 종가 경매 봉 제외) / 09:30~12:55 거래량
    early = {}
    ratios = {}
    for d in dates:
        day = reg[reg.index.date == d]
        mm = _mins(day.index)
        am = day.Volume[(mm < 780)].sum()
        pm = day.Volume[(mm >= 840)].sum()
        ratios[d] = pm / am if am > 0 else np.nan
        early[d] = bool(ratios[d] < 0.1)
    nslots = np.array([42 if early[d] else 78 for d in dates])
    S = len(dates)
    date_pos = {d: i for i, d in enumerate(dates)}

    tick = [t for t in U if os.path.exists(os.path.join(cache_dir, f"{t}.parquet"))]
    absent = [t for t in U if t not in tick]
    N = len(tick)
    C = np.full((S, 78, N), np.nan)   # 실제 5분봉 종가(빈 칸 NaN)
    O = np.full((S, 78, N), np.nan)
    for n, t in enumerate(tick):
        df = pd.read_parquet(os.path.join(cache_dir, f"{t}.parquet"))
        mm = _mins(df.index)
        df = df[(mm >= 570) & (mm <= 955)]
        mm = _mins(df.index)
        ds = df.index.date
        for (d, j, o, c) in zip(ds, (mm - 570) // 5, df.Open.values, df.Close.values):
            s = date_pos.get(d)
            if s is None or j >= nslots[s]:
                continue
            C[s, j, n] = c
            O[s, j, n] = o
    valid = np.zeros((S, N), bool)
    for s in range(S):
        valid[s] = ~np.all(np.isnan(C[s, :nslots[s]]), axis=0)
    # 채우기: 세션 안 ffill, 첫 칸들은 직전 세션(유효할 때만) 마지막 값
    CF = np.full_like(C, np.nan)
    for s in range(S):
        ns = nslots[s]
        blk = pd.DataFrame(C[s, :ns]).ffill().to_numpy(copy=True)
        if s > 0:
            prev_last = CF[s - 1, nslots[s - 1] - 1]
            prev_ok = valid[s - 1]
            for n in range(N):
                if valid[s, n] and prev_ok[n] and np.isnan(blk[0, n]):
                    first = np.argmax(~np.isnan(blk[:, n]))
                    blk[:first, n] = prev_last[n]
        blk[:, ~valid[s]] = np.nan
        CF[s, :ns] = blk
    close16 = np.array([CF[s, nslots[s] - 1] for s in range(S)])
    # 시가: 09:30 칸 시가, 없으면 09:30~09:55 첫 봉 시가
    openp = np.full((S, N), np.nan)
    px10 = np.full((S, N), np.nan)
    for s in range(S):
        for n in range(N):
            oo = O[s, :6, n]
            ok = np.where(~np.isnan(oo))[0]
            if len(ok):
                openp[s, n] = oo[ok[0]]
                px10[s, n] = C[s, ok[-1], n]
    return dict(dates=[pd.Timestamp(d) for d in dates], early=[pd.Timestamp(d) for d in dates if early[d]],
                ratios=ratios, nslots=nslots, tick=tick, absent=absent, CF=CF, valid=valid,
                close16=close16, open=openp, px10=px10)


def bars(Y, size):
    """세션별 묶은 봉 종가 → 이어 붙인 봉 수익률 행렬과 세션별 봉 범위."""
    m = BAR_SLOTS[size]
    CF, nslots, valid = Y["CF"], Y["nslots"], Y["valid"]
    S, _, N = CF.shape
    rows, sess_of = [], []
    for s in range(S):
        nb = int(np.ceil(nslots[s] / m))
        for b in range(nb):
            last = min((b + 1) * m, nslots[s]) - 1
            rows.append(CF[s, last])
            sess_of.append(s)
    Cb = np.array(rows)
    sess_of = np.array(sess_of)
    R = np.full_like(Cb, np.nan)
    R[1:] = Cb[1:] / Cb[:-1] - 1
    # 직전 세션이 결측이면 첫 봉 수익률 결측(이미 Cb NaN이라 자동), 자료 첫 봉은 NaN
    start = np.array([np.where(sess_of == s)[0][0] for s in range(S)])
    end = np.array([np.where(sess_of == s)[0][-1] for s in range(S)])
    with np.errstate(invalid="ignore"):
        rB = np.nanmean(R, axis=1)
    X = np.log1p(R) - np.log1p(rB)[:, None]
    return dict(X=X, R=R, start=start, end=end)


def slope_window(Bz, s_lo, s_hi, units):
    a, b = Bz["start"][s_lo], Bz["end"][s_hi]
    x = Bz["X"][a:b + 1]
    n = x.shape[0]
    L = np.cumsum(x, axis=0)
    k = np.arange(1, n + 1, dtype=float)
    kc = k - k.mean()
    sl = (kc[:, None] * (L - L.mean(axis=0))).sum(axis=0) / (kc ** 2).sum()
    sl[np.isnan(x).any(axis=0)] = np.nan
    return sl * units


def xsum_window(Bz, s_lo, s_hi):
    a, b = Bz["start"][s_lo], Bz["end"][s_hi]
    x = Bz["X"][a:b + 1]
    out = x.sum(axis=0)
    out[np.isnan(x).any(axis=0)] = np.nan
    return out


def s2_signals(Y, size, W=2):
    """decision 세션 t별 S2, S1 최근, S1 앞 창, S0(같은 봉 x 합) 행렬 (S, N)."""
    Bz = bars(Y, size)
    S, N = Y["close16"].shape
    s1r = np.full((S, N), np.nan)
    s1p = np.full((S, N), np.nan)
    s0 = np.full((S, N), np.nan)
    for t in range(2 * W - 1, S):
        s1r[t] = slope_window(Bz, t - W + 1, t, UNITS[size])
        s1p[t] = slope_window(Bz, t - 2 * W + 1, t - W, UNITS[size])
        s0[t] = xsum_window(Bz, t - W + 1, t)
    for t in range(W - 1, 2 * W - 1):
        s0[t] = xsum_window(Bz, t - W + 1, t)
    return dict(S2=s1r - s1p, S1r=s1r, S1p=s1p, S0=s0)


def hold_returns(Y, mode="open"):
    """진입 세션 e별 종목 보유 수익(e 진입 → e+1 같은 규칙, 마지막 세션은 그날 16:00 종가)."""
    P = Y["open"] if mode == "open" else Y["px10"]
    S, N = P.shape
    ex = np.full_like(P, np.nan)
    ex[:-1] = P[1:]
    ex[-1] = Y["close16"][-1]
    return ex / P - 1


def rank_top(sig, tie, tick, K, bottom=False, allowed=None):
    """sig 내림차순, 동점 tie 내림차순, 티커 오름차순. 유효 신호만."""
    idx = [n for n in range(len(tick)) if not np.isnan(sig[n]) and (allowed is None or allowed[n])]
    if bottom:
        idx.sort(key=lambda n: (sig[n], tie[n] if not np.isnan(tie[n]) else 0.0, [-ord(c) for c in tick[n]]))
    else:
        idx.sort(key=lambda n: (-sig[n], -(tie[n] if not np.isnan(tie[n]) else 0.0), tick[n]))
    return idx[:K]


def run_strategy(Y, sig, tie, K, hret, first_entry=None, last_entry=None, allowed=None, bottom=False):
    """결정 t → 진입 t+1. 반환: DataFrame(entry_date, ret, ew, n_held, picks)."""
    dates, tick = Y["dates"], Y["tick"]
    S, N = hret.shape
    out = []
    for t in range(S - 1):
        e = t + 1
        d = dates[e]
        if first_entry is not None and d < pd.Timestamp(first_entry):
            continue
        if last_entry is not None and d > pd.Timestamp(last_entry):
            continue
        okew = ~np.isnan(hret[e])
        if allowed is not None:
            okew &= allowed
        ew = hret[e][okew].mean() if okew.any() else np.nan
        top = rank_top(sig[t], tie[t], tick, K, bottom=bottom, allowed=allowed)
        held = [n for n in top if not np.isnan(hret[e, n])]
        r = float(np.mean(hret[e, held])) if held else 0.0
        out.append((d, r, ew, len(held), ",".join(tick[n] for n in top)))
    return pd.DataFrame(out, columns=["entry_date", "ret", "ew", "n_held", "picks"]).set_index("entry_date")
