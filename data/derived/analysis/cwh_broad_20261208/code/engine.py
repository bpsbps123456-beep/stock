"""60분봉 컵앤핸들 지표(cup_with_handle_20261202/tradingview_cwh.pine)를 줄 단위로 옮긴 로컬 엔진.

Codex의 run.py를 쓰지 않고 Pine 원본에서 직접 옮겼다(독립 대조). 구조:
  1) build_bars: Alpaca 30분봉 → 트레이딩뷰와 같은 60분봉. 정규장은 09:30 기준(마지막 15:30봉은 30분),
     확장거래는 04:00~20:00 정시 기준(09:00봉 = 프리 30분 + 정규 30분). 거래가 없는 시간은 봉이 없다(트레이딩뷰와 같음).
  2) find_signals: 매 봉 마감의 findBreakout 결과(돌파선, 손잡이 저점). 가격 이력만의 함수라 보유 상태와 무관하게 미리 구한다.
  3) simulate: 원본 108~160행 상태기계. 보유 중·부적격 봉에서는 신호를 버린다(원본은 그 봉에서 findBreakout을 부르지 않는다).
Pine for 루프는 시작 > 끝이면 거꾸로 돈다. 원본에서 그런 경우는 조건상 생기지 않는다(legsFit·haveHistory가 막음).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd

ET = "America/New_York"
SEOUL = "Asia/Seoul"
HOLD_BARS = 35
FIRST_SIGNAL_BAR = 40  # 원본은 bar_index >= 33이지만 서버 이력은 수년이라 늘 충족한다. 로컬은 5월 1일부터라 lookback(최대 39봉)을 다 갖춘 봉부터 본다.


@lru_cache(maxsize=1)
def _calendar():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
    from desk.config import market_calendar
    return market_calendar()


@lru_cache(maxsize=4)
def session_table(first: str, last: str) -> pd.DataFrame:
    cal = _calendar()
    rows = []
    for day in cal.sessions_in_range(first, last):
        open_ = cal.session_open(day).tz_convert(ET)
        close = cal.session_close(day).tz_convert(ET)
        early = close.hour < 16
        ext_end = close.normalize() + pd.Timedelta(hours=17 if early else 20)
        rows.append((pd.Timestamp(day).date(), open_, close, close.normalize() + pd.Timedelta(hours=4), ext_end))
    return pd.DataFrame(rows, columns=["day", "open", "close", "ext_open", "ext_close"]).set_index("day")


def build_bars(m30: pd.DataFrame, session: str, cutoff: pd.Timestamp) -> pd.DataFrame:
    """m30: ET 시각 인덱스의 30분봉(Open High Low Close). session: 'rth' | 'eth'. cutoff 이후 시작 봉은 버린다."""
    m30 = m30.loc[m30.index < cutoff, ["Open", "High", "Low", "Close"]]
    if m30.empty:  # 예: 7월 뒤 상장한 ANT의 5~6월 구간
        return pd.DataFrame(columns=["open", "high", "low", "close", "close_time", "is_last", "tday",
                                     "kst_open_hour", "kst_close_hour"], index=pd.DatetimeIndex([], tz=ET))
    days = pd.Index(m30.index.date)
    table = session_table(str(min(days)), str(max(days)))
    known = days.isin(table.index)
    m30, days = m30[known], days[known]
    info = table.loc[days]
    t = m30.index
    cols = ("open", "close") if session == "rth" else ("ext_open", "ext_close")
    start = pd.DatetimeIndex(info[cols[0]]).tz_convert(ET)
    end = pd.DatetimeIndex(info[cols[1]]).tz_convert(ET)
    keep = (t >= start) & (t < end)
    m30, start, end = m30[keep], start[keep], end[keep]
    t = m30.index
    key = start + ((t - start) // pd.Timedelta(hours=1)) * pd.Timedelta(hours=1)
    g = m30.groupby(key)
    bars = pd.DataFrame({"open": g["Open"].first(), "high": g["High"].max(), "low": g["Low"].min(), "close": g["Close"].last()})
    sess_end = pd.Series(end, index=key).groupby(level=0).first().loc[bars.index]
    nominal = pd.Series(bars.index + pd.Timedelta(hours=1), index=bars.index)
    close_time = nominal.where(nominal <= sess_end, sess_end)
    bars["close_time"] = close_time
    bars["is_last"] = (close_time == sess_end).to_numpy()
    bars["tday"] = [d.toordinal() for d in bars.index.date]
    bars["kst_open_hour"] = bars.index.tz_convert(SEOUL).hour
    bars["kst_close_hour"] = pd.DatetimeIndex(bars["close_time"]).tz_convert(SEOUL).hour
    return bars


def _cup_fits(h, l, c, i, left_ago, rim_ago, pullback):
    low_ago = rim_ago + 1
    for ago in range(rim_ago + 2, left_ago):  # Pine: rimAgo + 2 to leftAgo - 1
        if l[i - ago] <= l[i - low_ago]:
            low_ago = ago
    trough = l[i - low_ago]
    left_high = h[i - left_ago]
    rim_high = h[i - rim_ago]
    depth = left_high - trough
    left_leg = left_ago - low_ago
    right_leg = low_ago - rim_ago
    short, long_ = min(left_leg, right_leg), max(left_leg, right_leg)
    if not (short >= 4 and long_ <= 3 * short and left_high > 0
            and depth / left_high >= 0.05 and depth / left_high <= 0.28):
        return False
    if not (rim_high >= left_high - 0.40 * depth and rim_high <= left_high + 0.15 * depth):
        return False
    fraction = pullback / depth
    if not (fraction >= 0.10 and fraction <= 0.45):
        return False
    for ago in range(rim_ago + 1, low_ago):  # Pine: rimAgo + 1 to lowAgo - 1 (rightLeg >= 4라 오름차순)
        if h[i - ago] > rim_high:
            return False
    near = 0
    for ago in range(rim_ago + 1, left_ago):  # Pine: rimAgo + 1 to leftAgo - 1
        if c[i - ago] <= trough + 0.35 * depth:
            near += 1
    return near >= 3


def _find_breakout(h, l, c, i, strict, bar_index):
    for handle_bars in range(2, 7):
        rim_ago = handle_bars + 1
        rim_high = h[i - rim_ago]
        if rim_high <= 0 or not (c[i - 1] <= rim_high and c[i] > rim_high):
            continue
        handle_high = h[i - handle_bars]
        lowest = l[i - handle_bars]
        for ago in range(1, handle_bars):
            handle_high = max(handle_high, h[i - ago])
            lowest = min(lowest, l[i - ago])
        pullback = rim_high - lowest
        if handle_high > rim_high or pullback / rim_high < 0.005 or pullback / rim_high > 0.10:
            continue
        found = False
        if strict:
            if bar_index >= rim_ago + 30:
                left_ago = rim_ago + 1
                for ago in range(rim_ago + 2, rim_ago + 31):
                    if h[i - ago] >= h[i - left_ago]:
                        left_ago = ago
                found = left_ago - rim_ago >= 10 and _cup_fits(h, l, c, i, left_ago, rim_ago, pullback)
        else:
            oldest = min(rim_ago + 30, bar_index - 2)
            for ago in range(rim_ago + 10, oldest + 1):
                cand = h[i - ago]
                if (cand >= h[i - ago + 2] and cand >= h[i - ago + 1] and cand >= h[i - ago - 1]
                        and cand >= h[i - ago - 2] and _cup_fits(h, l, c, i, ago, rim_ago, pullback)):
                    found = True
                    break
        if found:
            return rim_high, lowest, handle_bars
    return math.nan, math.nan, 0


def find_signals(bars: pd.DataFrame, strict: bool, new_listing: bool = False):
    """new_listing: 자료가 상장일부터 시작하는 종목(ANT 등). 원본처럼 bar_index >= 33부터, bar_index를 실제 봉 번호로 쓴다."""
    h, l, c = (bars[k].to_numpy(float) for k in ("high", "low", "close"))
    n = len(bars)
    pivot = np.full(n, np.nan)
    stop = np.full(n, np.nan)
    handle = np.zeros(n, int)
    first = 33 if new_listing else FIRST_SIGNAL_BAR
    offset = 0 if new_listing else 10_000
    if n <= first:
        return pivot, stop, handle
    # 싼 사전 거르기: 어떤 손잡이 길이로든 종가가 rim 고가를 처음 넘는 봉만 자세히 본다.
    cand = np.zeros(n, bool)
    for hb in range(2, 7):
        r = hb + 1
        rim = np.full(n, np.nan)
        rim[r:] = h[:-r]
        prev_c = np.full(n, np.nan)
        prev_c[1:] = c[:-1]
        cand |= (prev_c <= rim) & (c > rim)
    for i in np.flatnonzero(cand):
        if i < first:
            continue
        p, s, hb = _find_breakout(h, l, c, i, strict, bar_index=offset + i)
        if not math.isnan(p):
            pivot[i], stop[i], handle[i] = p, s, hb
    return pivot, stop, handle


def simulate(bars, pivot, stop, *, manual: bool, tp_r: float, start, sym="", hold=HOLD_BARS, count_from=None):
    """원본 상태기계. start(ET Timestamp) 이후 진입한 닫힌 거래와 미결 거래를 돌려준다.
    신호·진입 취소 수는 count_from(기본 start) 이후 봉만 센다(트레이딩뷰 stSig·stGap과 같은 기준)."""
    count_from = start if count_from is None else count_from
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    tday = bars["tday"].to_numpy()
    kst_o = bars["kst_open_hour"].to_numpy()
    kst_c = bars["kst_close_hour"].to_numpy()
    last = bars["is_last"].to_numpy()
    times = bars.index
    n = len(bars)
    queued = math.nan
    queued_sig = -1
    entry = stop_px = math.nan
    entry_i = -1
    sig_i = -1
    held = 0
    trades, gaps, n_signals = [], 0, 0
    for i in range(n):
        eligible_open = (not manual) or (i > 0 and tday[i] == tday[i - 1] and kst_o[i] >= 8)
        buy = (not math.isnan(queued)) and eligible_open and o[i] > queued
        if (not math.isnan(queued)) and eligible_open and o[i] <= queued and times[i] >= count_from:
            gaps += 1
        if buy:
            entry, stop_px, entry_i, sig_i, held_now = o[i], queued, i, queued_sig, 1
        else:
            held_now = held + 1
        occupied = not math.isnan(entry)
        reason, px, ambiguous = "", math.nan, False
        if occupied:
            target = entry + tp_r * (entry - stop_px)
            if o[i] <= stop_px:
                reason, px = "stop_gap", o[i]
            elif o[i] >= target:
                reason, px = "target_gap", o[i]
            elif l[i] <= stop_px:
                reason, px = "stop", stop_px
                ambiguous = h[i] >= target
            elif h[i] >= target:
                reason, px = "target", target
            elif held_now >= hold:
                reason, px = "time", c[i]
        eligible_close = (not manual) or ((not last[i]) and kst_c[i] >= 8)
        if occupied and reason:
            if times[entry_i] >= start:
                trades.append(dict(
                    sym=sym, signal=times[sig_i], entry_time=times[entry_i], exit_time=times[i],
                    entry=entry, stop=stop_px, target=entry + tp_r * (entry - stop_px), exit=px, reason=reason,
                    ret=px / entry - 1, r_mult=(px - entry) / (entry - stop_px), bars_held=held_now,
                    ambiguous=ambiguous, signal_i=sig_i, entry_i=entry_i, exit_i=i, n_bars=n, closed=True))
            entry = stop_px = math.nan
            held = 0
        elif occupied:
            held = held_now
        else:
            held = 0
        queued = math.nan
        if (not occupied) and eligible_close and not math.isnan(pivot[i]):
            queued, queued_sig = stop[i], i
            if times[i] >= count_from:
                n_signals += 1
    if not math.isnan(entry) and times[entry_i] >= start:
        trades.append(dict(sym=sym, signal=times[sig_i], entry_time=times[entry_i], exit_time=pd.NaT,
                           entry=entry, stop=stop_px, target=entry + tp_r * (entry - stop_px), exit=math.nan,
                           reason="open", ret=math.nan, r_mult=math.nan, bars_held=held, ambiguous=False,
                           signal_i=sig_i, entry_i=entry_i, exit_i=-1, n_bars=n, closed=False))
    return trades, gaps, n_signals
