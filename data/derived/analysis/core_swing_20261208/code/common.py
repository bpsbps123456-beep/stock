"""핵심 N종목 + 40분봉 단타 연구 공통 모듈 (2026-12-08, Path-Q 연구).

모든 갈래가 이 모듈의 자료·봉·시간·구간·종목군 정의를 쓴다(갈래마다 다시 만들지 않는다).

자료
- 1분봉: Alpaca SIP(04:00~20:00 ET, 분할 반영). 공용 캐시 data/derived/analysis/alpaca_sip/cache/의
  alp1m_2026h1(2025-12-10~2026-06-23) · alp1m(06-24~10-28) · alp1m_fill2026(빠졌던 종목, 2025-12-10~10-28)
  · alp1m_2026q4(10-29~12-07)을 이어 붙인다. 받기: code/fetch_minutes.py.
- 일봉 7종목 규칙: desk/strategies.py(load_book·momentum_ranking·select·project_caps·run_model) 그대로.

봉: tf분봉은 세션 시작에 맞춘다(트레이딩뷰와 같음). 정규장 'reg' 09:30 기준(09:30·10:10 … 15:30, 마지막 30분),
    연장 'ext' 04:00 기준(04:00·04:40 … 09:20·10:00 … 19:20, 하루 24봉). 'end' = 봉 완성 시각(ET).
    EMA는 날을 넘어 이어서 계산한다(ewm span=n, adjust=False, 2025-12-10부터 예열).
시간: 사용자 주문 가능 시간은 한국시간 08:00~24:00(docs/desk_system.md §1). awake()가 판정한다.
      미국 서머타임 해제 2026-11-01 — 그 전 KST=ET+13시간, 그 뒤 +14시간(zoneinfo가 처리).
"""
from __future__ import annotations

import functools
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(HERE, "../../../../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

ALP = os.path.join(ROOT, "data/derived/analysis/alpaca_sip/cache")
PARTS = ("alp1m_2026h1", "alp1m", "alp1m_fill2026", "alp1m_2026q4")
CACHE = os.path.join(BASE, "cache")
RESULTS = os.path.join(BASE, "results")
ET, KST = "America/New_York", "Asia/Seoul"
WARM, FIRST, END = "2025-12-10", "2026-01-02", "2026-12-07"
REG_OPEN, REG_CLOSE, EXT_OPEN, EXT_CLOSE = 570, 960, 240, 1200

# 평가 구간(결과를 보기 전에 고정). SEL로 고르고 CONF로 확인한다. Q = 최근 63거래일.
WINDOWS = {
    "Y26": ("2026-01-02", "2026-12-07"),
    "SEL": ("2026-01-02", "2026-08-31"),
    "CONF": ("2026-09-01", "2026-12-07"),
    "H1": ("2026-01-02", "2026-06-30"),
    "H2": ("2026-07-01", "2026-12-07"),
    "Q": ("2026-09-08", "2026-12-07"),
    "JUL": ("2026-06-22", "2026-07-29"),      # 7월 급락(SOXX 6/22 고점 → 7/29 저점)
    "OCTNOV": ("2026-10-05", "2026-11-20"),   # 최근 하락(SOXX 10/5 고점 → 11/20 저점)
    "REB": ("2026-11-20", "2026-12-07"),      # 최근 반등
}
# 비용(편도). 수수료는 0원(§1)이라 호가 차이만 넣는다. 정규장 밖 체결은 호가가 넓어 더한다. 민감도는 갈래가 따로 돌린다.
COST_REG = 0.0010
COST_EXT = 0.0025
EXTRA_ETFS = ["SPY", "QQQ", "SOXX", "SOXL", "SOXS", "TQQQ"]


# ───────────────────────── 1분봉 ─────────────────────────
@functools.lru_cache(maxsize=64)
def minute(sym: str) -> pd.DataFrame:
    """그 종목 1분봉(ET 시각 인덱스) — 네 캐시를 이어 붙이고 겹치면 뒤 캐시를 쓴다. 없으면 빈 표."""
    frames = []
    for part in PARTS:
        p = os.path.join(ALP, part, f"{sym}.parquet")
        if os.path.exists(p):
            frames.append(pd.read_parquet(p)[["Open", "High", "Low", "Close", "Volume"]])
    if not frames:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume", "date", "mod", "reg"])
    d = pd.concat(frames)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d = d[(d.index >= pd.Timestamp(WARM, tz=ET)) & (d.index < pd.Timestamp(END, tz=ET) + pd.Timedelta(days=1))].copy()
    d["date"] = pd.to_datetime(d.index.date)
    d["mod"] = d.index.hour * 60 + d.index.minute
    close = pd.Series(d["date"].map(_reg_close()).fillna(REG_CLOSE).to_numpy(), index=d.index)
    d["reg"] = (d["mod"] >= REG_OPEN) & (d["mod"] < close)
    return d


@functools.lru_cache(maxsize=1)
def _reg_close() -> dict:
    """날짜 → 정규장 마감(ET 분). 조기 마감일(2025-12-24·2026-11-27 13:00)은 거래소 달력(XNYS)에서 읽는다.
    2026-12-08 독립 검증(V1)이 시계 기준 16:00으로 잡아 반일장 애프터를 정규장으로 센 것을 찾아 고쳤다."""
    from desk import config
    sched = config.market_calendar().schedule.loc[WARM:END]
    out = {}
    for day, row in sched.iterrows():
        c = pd.Timestamp(row["close"]).tz_convert(ET)
        out[pd.Timestamp(day).tz_localize(None).normalize()] = c.hour * 60 + c.minute
    return out


def available() -> list[str]:
    syms = set()
    for part in PARTS:
        syms |= {os.path.basename(f)[:-8] for f in glob.glob(os.path.join(ALP, part, "*.parquet"))}
    return sorted(syms)


def coverage(sym: str) -> tuple[str | None, str | None]:
    d = minute(sym)
    if d.empty:
        return None, None
    return str(d.index[0].date()), str(d.index[-1].date())


# ───────────────────────── 봉 ─────────────────────────
def _build(sym: str, tf: int, sess: str) -> pd.DataFrame:
    d = minute(sym)
    if d.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume", "end", "date"])
    if sess == "reg":
        d = d[d["reg"]]
    start = REG_OPEN if sess == "reg" else EXT_OPEN
    day0 = d.index.normalize()
    key = day0 + pd.to_timedelta(start + ((d["mod"].to_numpy() - start) // tf) * tf, unit="m")
    g = d.groupby(key)
    out = pd.DataFrame({"Open": g["Open"].first(), "High": g["High"].max(), "Low": g["Low"].min(),
                        "Close": g["Close"].last(), "Volume": g["Volume"].sum()})
    naive = lambda x: pd.DatetimeIndex(x).tz_convert("UTC").tz_localize(None)  # noqa: E731
    sess_end = pd.Series(naive(d.index) + pd.Timedelta(minutes=1), index=day0).groupby(level=0).max()
    day_end = sess_end.reindex(out.index.normalize()).to_numpy()
    end = np.minimum((naive(out.index) + pd.Timedelta(minutes=tf)).to_numpy(), day_end)
    out["end"] = pd.DatetimeIndex(end).tz_localize("UTC").tz_convert(ET)
    out["date"] = pd.to_datetime(out.index.date)
    return out


def bars(sym: str, tf: int = 40, sess: str = "reg") -> pd.DataFrame:
    """tf분봉(index = 봉 시작 ET, 'end' = 완성 시각). 디스크 캐시 cache/bars{tf}_{sess}/<sym>.parquet."""
    folder = os.path.join(CACHE, f"bars{tf}_{sess}")
    path = os.path.join(folder, f"{sym}.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    out = _build(sym, tf, sess)
    if len(out):
        os.makedirs(folder, exist_ok=True)
        out.to_parquet(path)
    return out


def ema(x: pd.Series, n: int) -> pd.Series:
    """트레이딩뷰 ta.ema와 같은 재귀식(alpha = 2/(n+1)). 시작값만 다르고 예열 뒤에는 차이가 없다."""
    return x.ewm(span=n, adjust=False).mean()


# ───────────────────────── 시간 ─────────────────────────
def awake(ts) -> np.ndarray:
    """한국시간 08:00~23:59이면 True(사용자가 주문할 수 있는 시간). ts: tz 있는 DatetimeIndex·Series·Timestamp."""
    idx = pd.DatetimeIndex(ts if not isinstance(ts, pd.Timestamp) else [ts])
    return np.asarray(idx.tz_convert(KST).hour >= 8)


def is_regular(ts) -> np.ndarray:
    idx = pd.DatetimeIndex(ts if not isinstance(ts, pd.Timestamp) else [ts]).tz_convert(ET)
    m = idx.hour * 60 + idx.minute
    return np.asarray((m >= REG_OPEN) & (m < REG_CLOSE))


def fill_cost(ts, reg_cost: float = COST_REG, ext_cost: float = COST_EXT) -> np.ndarray:
    """체결 시각에 따른 편도 비용(정규장 reg_cost, 그 밖 ext_cost)."""
    return np.where(is_regular(ts), reg_cost, ext_cost)


def first_fill(sym: str, after, *, session: str = "ext", awake_only: bool = False):
    """after(포함) 이후 첫 1분봉의 (시각, 시가). session='reg'면 정규장 분만, 'ext'면 04:00~20:00 전부.
    awake_only면 한국시간 08:00~24:00 분만. 없으면 (None, None)."""
    d = minute(sym)
    if d.empty:
        return None, None
    mask = d["reg"].to_numpy() if session == "reg" else np.ones(len(d), bool)
    if awake_only:
        mask = mask & awake(d.index)
    pos = np.flatnonzero(mask)
    t = np.searchsorted(d.index.values, pd.Timestamp(after).tz_convert(ET).tz_convert("UTC").tz_localize(None).to_datetime64())
    j = np.searchsorted(pos, t)
    if j >= len(pos):
        return None, None
    i = pos[j]
    return d.index[i], float(d["Open"].iloc[i])


# ───────────────────────── 종목군 ─────────────────────────
@functools.lru_cache(maxsize=4)
def _snapshots(fid: str) -> dict:
    from gbrc.etf.trades import load_fund_snapshots
    return load_fund_snapshots(fid, "9999-12-31")


@functools.lru_cache(maxsize=4096)
def fund_members(fid: str, day: str) -> tuple[str, ...]:
    """day(미국 거래일)보다 앞선 날짜의 최신 PDF에 있는 미국 상장 보유 종목(야후 티커). TIME=456600, KoAct=2ETFQ1.
    7종목 규칙과 같은 시점 규칙(docs/desk_system.md §3 '후보')."""
    from desk import strategies as S
    from gbrc.etf.market import exclusion_reason, is_cash_holding, listing_market, yahoo_ticker
    snaps = _snapshots(fid)
    dates = sorted(d for d in snaps if d < day)
    if not dates:
        return ()
    out = set()
    for row in snaps[dates[-1]]["holdings"]:
        if is_cash_holding(row) or exclusion_reason(row):
            continue
        key = S.research_key(row.get("code"))
        if listing_market(key) == "US":
            t = yahoo_ticker(key)
            if t:
                out.add(t)
    return tuple(sorted(out))


def time_members(day: str) -> tuple[str, ...]:
    return fund_members("456600", day)


def both_members(day: str) -> tuple[str, ...]:
    return tuple(sorted(set(fund_members("456600", day)) | set(fund_members("2ETFQ1", day))))


def ai_us() -> list[str]:
    import watchlist
    return sorted(s for s in watchlist.AI_SUBSECTOR if "." not in s)


@functools.lru_cache(maxsize=1)
def sessions() -> list[str]:
    """2026-01-02~END 미국 정규장 날짜(QQQ 정규장 1분봉이 있는 날)."""
    d = minute("QQQ")
    days = sorted({str(x.date()) for x in d.index[d["reg"].to_numpy()]})
    return [x for x in days if FIRST <= x <= END]


def window_mask(index, name: str) -> np.ndarray:
    a, b = WINDOWS[name]
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_convert(ET).tz_localize(None)
    days = idx.normalize()
    return np.asarray((days >= pd.Timestamp(a)) & (days <= pd.Timestamp(b)))
