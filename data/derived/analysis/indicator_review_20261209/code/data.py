"""지표 점검 공용 자료 (2026-12-09). 모든 갈래가 이 모듈 하나로 같은 가격을 쓴다.

- minutes(sym): Alpaca SIP 1분봉(분할 반영), 연장 04:00~20:00 ET, 2025-12-10~2026-12-08. ET 시각 인덱스.
  주간거래(20:00~04:00 ET, 한국 오전 10시~오후 6시) 봉은 없다 → 24시간 가정 지표는 이 구간을 못 본다.
- bars(sym, mins, session): 1분봉을 N분봉으로. session='ext'는 04:00부터, 'reg'는 09:30부터 정규장 안에서 끊는다
  (트레이딩뷰 분봉 정렬과 같은 방식: 세션 시작 기준, 정규장 마지막 봉은 16:00에 잘린 짧은 봉).
- daily(sym): 정규장 일봉. yfinance auto_adjust=False(분할만 반영, 트레이딩뷰 기본값과 같은 기준), 2024-06-01부터.
  2026-12-09 트레이딩뷰 MCP 일봉과 대조(BRIEF.md '자료 대조').
- 평가 창: EVAL0='2026-11-02'(11월 첫 거래일)~EVAL1='2026-12-08'. 2026 맥락: '2026-01-02'~. 최근 분기: '2026-09-01'~.
- 비용 본값 0%(AGENTS.md 연구 보고 규칙). 민감도만 편도 0.1%·0.25%.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../../.."))
CACHE = os.path.join(ROOT, "data/derived/analysis/alpaca_sip/cache")
OUT = os.path.join(HERE, "..", "results")
ET = "America/New_York"
SYMS = ["SOXL", "SOXS", "KORU", "MU"]
EVAL0, EVAL1 = "2026-11-02", "2026-12-08"
Y2026, RECENT_Q = "2026-01-02", "2026-09-01"
COST_SENS = (0.001, 0.0025)
# 13:00 ET 조기 폐장일(SOXX 정규장 13:00 뒤 거래량 비중으로 확인: 2025-12-24 0.8%, 2026-11-27 16.9%, 그다음 날은 20.8%).
# 이날 13:00~16:00 체결은 트레이딩뷰에서 정규장 봉이 아니다(session.ismarket 거짓) — 2026-12-09 검토자 보고로 고침.
EARLY_CLOSE = {"2025-12-24", "2026-11-27"}

# 종목별 캐시 조각(앞에서부터 이어 붙이고 겹치면 뒤 조각이 이긴다)
PARTS = {
    "MU": ["alp1m_2026h1", "alp1m", "alp1m_2026q4", "alp1m_ind1209"],
    "KORU": ["alp1m_ind1209_koru", "alp1m_ind1209"],
}
DEFAULT_PARTS = ["alp1m_fill2026", "alp1m_2026q4", "alp1m_ind1209"]   # SOXL·SOXS·SOXX

_min_cache: dict[str, pd.DataFrame] = {}


def minutes(sym: str) -> pd.DataFrame:
    if sym in _min_cache:
        return _min_cache[sym]
    frames = []
    for part in PARTS.get(sym, DEFAULT_PARTS):
        p = os.path.join(CACHE, part, f"{sym}.parquet")
        if os.path.exists(p):
            frames.append(pd.read_parquet(p))
    if not frames:
        raise FileNotFoundError(sym)
    d = pd.concat(frames)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d = d[["Open", "High", "Low", "Close", "Volume"]]
    _min_cache[sym] = d
    return d


def _reg_mask(idx: pd.DatetimeIndex) -> np.ndarray:
    m = np.asarray(idx.hour * 60 + idx.minute)
    early = np.isin(np.asarray(idx.strftime("%Y-%m-%d")), list(EARLY_CLOSE))
    return (m >= 570) & np.where(early, m < 780, m < 960)


def _session_mask(idx: pd.DatetimeIndex, session: str) -> np.ndarray:
    if session == "reg":
        return _reg_mask(idx)
    m = idx.hour * 60 + idx.minute
    return np.asarray((m >= 240) & (m < 1200))


def bars(sym: str, mins: int, session: str = "ext") -> pd.DataFrame:
    """N분봉. 인덱스 = 봉 시작 시각(ET). 컬럼 Open High Low Close Volume, reg(정규장 봉 여부), day(ET 날짜)."""
    d = minutes(sym)
    d = d[_session_mask(d.index, session)]
    m = np.asarray(d.index.hour * 60 + d.index.minute)
    base = 570 if session == "reg" else 240
    slot = (m - base) // mins
    day = d.index.tz_localize(None).normalize()
    g = d.groupby([day, slot])
    b = g.agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"), Volume=("Volume", "sum"))
    start = g.apply(lambda x: x.index[0]).rename("t")
    b = b.join(start)
    b.index.names = ["day", "slot"]
    b = b.reset_index()
    b["t"] = [day_ + pd.Timedelta(minutes=int(base + s * mins)) for day_, s in zip(b["day"], b["slot"])]
    b["t"] = pd.DatetimeIndex(b["t"]).tz_localize(ET)
    b = b.set_index("t").drop(columns=["slot"])
    b["reg"] = _reg_mask(b.index)
    return b


_daily_cache: dict[str, pd.DataFrame] = {}


def daily(sym: str, start: str = "2024-06-01") -> pd.DataFrame:
    """정규장 일봉(분할만 반영). 결과는 results/daily_<sym>.csv로 저장해 두고 다시 쓴다(같은 날 재요청 시 끝 값 흔들림 방지)."""
    if sym in _daily_cache:
        return _daily_cache[sym]
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"daily_{sym.replace('^', '')}.csv")
    if os.path.exists(path):
        d = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        import yfinance as yf
        d = yf.download(sym, start=start, end="2026-12-09", auto_adjust=False, progress=False, multi_level_index=False)
        d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(how="all")
        if d.empty or d["Close"].iloc[-5:].isna().any():
            raise RuntimeError(f"{sym} 일봉 끝 값이 비었다 — 트레이딩뷰로 대조")
        d.index = pd.DatetimeIndex(d.index).tz_localize(None)
        d.to_csv(path)
    _daily_cache[sym] = d
    return d


def daily_from_minutes(sym: str) -> pd.DataFrame:
    """1분봉 정규장으로 만든 일봉(대조용). 종가는 15:59 봉 종가라 공식 종가(16:00 마감 경매)와 조금 다를 수 있다."""
    d = minutes(sym)
    d = d[_session_mask(d.index, "reg")]
    day = d.index.tz_localize(None).normalize()
    return d.groupby(day).agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"), Volume=("Volume", "sum"))
