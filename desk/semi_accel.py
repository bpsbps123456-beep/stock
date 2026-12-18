"""반도체 2일 가속 상위 3 관찰 탭(2026-12-18 사용자 결정, 연구 data/derived/analysis/semi_rs_20261218/accel2/).

종이 기록 전용이다. 주문 수량·비중(같은 1/3 말고)을 내지 않고, 7종목 주문 규칙(desk/rule_log.py)을 바꾸지 않는다.

규칙 `S2|60m|W2|K3`(연구 code/indep/run.py와 같은 계산):
- 정규장 09:30~마감 5분 칸(전일 78칸, 조기 폐장 42칸). 있는 세션 안의 빈 칸은 직전 종가로 채우고(세션을 넘어),
  정규장 봉이 하나도 없는 종목·세션은 결측.
- 60분봉 = [09:30+60k, 09:30+60(k+1)) 칸의 마지막 종가(전일 7개, 조기 폐장 4개).
- r = 종가/직전 봉 종가 − 1(세션을 넘어), B = 그 봉 유니버스 r 평균, x = log1p(r) − log1p(B).
- S1(창) = x 누적합을 k=1..n에 회귀한 기울기 × 7(조기 폐장도 7). S2 = S1(t−1,t) − S1(t−3,t−2).
- 엄격: 네 세션 모두 정규장 봉이 있고 두 창의 x가 모두 있어야 신호. S0 = 최근 2세션 x 합.
- 순위: S2 내림차순, 동점은 S0 내림차순, 그다음 티커. 상위 3을 t 종가에 정하고 t+1 시가에 사서 t+2 시가에 판다.
- 시가 = 09:30 봉 시가, 없으면 09:30~10:00 첫 정규장 봉 시가. EW = 두 시가가 모두 있는 유니버스 평균. 비용 0%.

기록:
- 유니버스는 연구 입력(inputs_manifest.json, 합친 해시 ffb8e763b1cd)의 51종목으로 고정한다(UNIVERSE).
  watchlist.AI_UNIVERSE를 고쳐도 규칙은 따라 바뀌지 않고, 기록의 universe_sha가 UNIVERSE_SHA와 다르면 잠그지 않는다.
- 결정일 t = 마감 + 20분이 지난 가장 최근 세션. 진입 = 다음 세션, 청산 = 그다음 세션(시가 09:30 ET).
- 잠금: t ≥ 시행일(START)이고 진입 시가 전이고 신호가 MIN_SIGNALS 종목 이상이면 picks/<t>.json을 한 번만 쓴다.
  진입 시가가 지나도록 기록이 없으면 'missed'(늦은 기록은 절대 쓰지 않고 성적에 넣지 않는다).
  '진입 시가 전'은 쓰기 직전에 벽시계를 다시 읽어 판단한다(받기·다른 요청 대기에 걸린 시간을 빼먹지 않는다).
- 채점: 청산 시가 + SCORE_AFTER가 지난 잠긴 기록을 paper_ledger.jsonl에 한 줄씩 덧붙인다(desk/ledger.py).
  SCORE_AFTER를 50분으로 둔 이유: 대체 시가 창(09:30~10:00)이 무료 키 16분 지연을 지나 다 보여야 EW 분모가 연구와 같다.
- 청산 시가 결측(라이브 전용, 연구 run.py는 청산 가격이 늘 있다고 단언했다): 진입한 종목의 청산일 09:30~10:00 시가가
  없으면 청산일 마감 + DATA_DELAY까지 기다린 뒤 ① 청산일 10:00 뒤 첫 정규장 봉 시가('after_10'), ② 그것도 없으면
  청산일 전(진입일) 마지막 정규장 종가('last_close')로 판다. 같은 가격을 EW 줄에도 넣고, 기록 줄에 exit_type='fallback'과
  종목별 exit_type을 남긴다. 거래 정지·상장 폐지·인수로 기록이 영원히 '보유 중'에 머물러 캐시·예약 실행을 막지 않게 한다.
- 시험 서버(DESK_JOURNAL_DIR)는 config.record_dir로 기록·원장·캐시를 모두 scratch 폴더에 쓴다.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import threading
import time as _time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from . import config, ledger
from .common import read_cache, write_atomic, write_once

RULE_NAME = "반도체 2일 가속 상위 3"
RULE_CODE = "S2|60m|W2|K3"
START = "2026-12-17"            # 첫 결정일(사용자 채택 2026-12-18 개장 전 첫 잠금)
REVIEW_AT = 40                  # 마감 40회 뒤 누적 초과로 유지·재검토를 본다
MIN_SIGNALS = 45                # 51종목 중 이보다 적게 계산되면 자료 문제로 보고 잠그지 않는다
BAR_MIN, BPD, W, K = 60, 7, 2, 3
OPEN_MIN = 9 * 60 + 30
FALLBACK_END_MIN = 10 * 60      # 대체 시가 창 끝(10:00, 미포함)
LOOKBACK = 7                    # 결정에 받는 세션 t−6..t(신호는 t−4..t만 쓰고 앞은 여유)
DECIDE_AFTER = timedelta(minutes=20)
SCORE_AFTER = timedelta(minutes=50)
DATA_DELAY = timedelta(minutes=16)   # 무료 키는 끝이 지금 15분 안이면 403
CACHE_SEC = 20 * 60
BENCH = "SOXX"
SOURCE = "alpaca_sip_5m_split"
BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
KST = "Asia/Seoul"
NY = "America/New_York"

FOLDER = config.CACHE / "semi_accel"
PICKS = config.record_dir(FOLDER / "picks")
LEDGER = config.record_dir(FOLDER / "paper_ledger.jsonl")
PAYLOAD = config.record_dir(FOLDER / "cache" / "payload.json")
RESEARCH = config.ROOT / "data" / "derived" / "analysis" / "semi_rs_20261218" / "accel2"
RESEARCH_REPORT = "data/derived/analysis/semi_rs_20261218/accel2/report.md"
RESEARCH_KEY = "가속 상위3(대표)"

# 규칙 유니버스(고정): 연구 code/universe.py가 2026-12-18에 watchlist.AI_UNIVERSE에서 뽑은 51종목과 소분류.
# 연구 입력 목록(inputs_manifest.json의 sip5m 파일 이름에서 SOXX·SPY·QQQ를 뺀 것)과 같은지 테스트가 확인한다.
_UNIVERSE_BY_SUB = {
    "GPU·AI 가속기": ["NVDA", "AMD", "CBRS"],
    "맞춤형 ASIC·디자인하우스": ["AVGO", "MRVL"],
    "CPU·모바일·IP": ["INTC", "ARM", "QCOM", "SWKS"],
    "인터커넥트 칩": ["CRDO", "ALAB", "RMBS", "MTSI"],
    "아날로그·전력 반도체": ["TXN", "ADI", "NXPI", "MCHP", "ON", "MPWR", "STM", "NVTS", "AOSL"],
    "파운드리": ["TSM", "UMC", "GFS", "TSEM"],
    "OSAT(후공정 외주)": ["ASX", "AMKR"],
    "DRAM·HBM": ["MU"],
    "NAND·SSD": ["SNDK"],
    "SSD 컨트롤러": ["SIMO"],
    "HDD": ["STX", "WDC"],
    "전공정 장비(글로벌)": ["AMAT", "LRCX", "KLAC", "ASML"],
    "테스트 장비": ["TER", "KEYS", "AEHR"],
    "테스트 소켓·프로브": ["FORM"],
    "소재": ["ENTG", "AXTI"],
    "광 전송·광모듈": ["CIEN", "LITE", "COHR", "AAOI", "FN", "VIAV", "IPGP"],
    "광섬유·케이블": ["GLW"],
}
UNIVERSE = {T: sub for sub, syms in _UNIVERSE_BY_SUB.items() for T in syms}
UNIVERSE_SHA = "891107e1c16e"   # universe_sha(UNIVERSE) — 정렬 티커를 쉼표로 이은 sha256 앞 12자리

_LOCK = threading.Lock()


class SemiAccelError(Exception):
    """자료를 받지 못했거나 계산할 수 없을 때(한국어 문장)."""


def universe() -> dict[str, str]:
    """고정 유니버스 51종목 {티커: 소분류}(watchlist를 고쳐도 바뀌지 않는다)."""
    return dict(UNIVERSE)


def universe_sha(tickers: Iterable[str]) -> str:
    return hashlib.sha256(",".join(sorted(tickers)).encode("utf-8")).hexdigest()[:12]


# ── 순수 계산 ──────────────────────────────────────────────────────────────────

def slope(xs) -> float:
    """x 누적합을 k=1..n에 회귀한 기울기 × BPD(연구 slope 'strict'와 같은 식)."""
    xs = np.asarray(xs, float)
    if len(xs) < 2 or not np.all(np.isfinite(xs)):
        return np.nan
    L = np.cumsum(xs)
    k = np.arange(1, len(L) + 1, dtype=float)
    kc = k - k.mean()
    return float((kc * (L - L.mean())).sum() / (kc * kc).sum()) * BPD


def slot_count(close) -> int:
    """세션 마감 시각(또는 칸 수)에서 5분 칸 수. 16:00 → 78, 13:00 → 42."""
    if isinstance(close, (int, np.integer)):
        return int(close)
    ts = pd.Timestamp(close)
    ts = ts.tz_localize(NY) if ts.tzinfo is None else ts.tz_convert(NY)
    return (ts.hour * 60 + ts.minute - OPEN_MIN) // 5


def layout(nslot: Sequence[int]):
    """세션별 칸 수 → (세션 시작 칸 번호, 60분봉마다 마지막 칸 번호, 세션별 60분봉 번호)."""
    off = np.concatenate([[0], np.cumsum(nslot)]).astype(int)
    bar_last, bar_sess = [], []
    for i, n in enumerate(nslot):
        for b in range((n * 5 + BAR_MIN - 1) // BAR_MIN):
            bar_last.append(off[i] + min((b + 1) * BAR_MIN // 5, n) - 1)
            bar_sess.append(i)
    bar_last, bar_sess = np.array(bar_last, int), np.array(bar_sess, int)
    return off, bar_last, [np.where(bar_sess == i)[0] for i in range(len(nslot))]


def _local(index: pd.DatetimeIndex):
    """ET 벽시계 기준 (분, 날짜) 배열."""
    idx = index.tz_localize(NY) if index.tz is None else index.tz_convert(NY)
    local = idx.tz_localize(None)
    return np.asarray(local.hour * 60 + local.minute), local.values.astype("datetime64[D]")


def _slot_closes(df: pd.DataFrame, day_arr, nslot, off):
    m, d = _local(df.index)
    pos = np.minimum(np.searchsorted(day_arr, d), len(day_arr) - 1)
    si = np.where(day_arr[pos] == d, pos, -1)
    ok = (si >= 0) & (m >= OPEN_MIN)
    lim = np.where(si >= 0, np.asarray(nslot)[np.maximum(si, 0)], 0)
    slot = (m - OPEN_MIN) // 5
    ok &= (slot < lim) & ((m - OPEN_MIN) % 5 == 0)
    c = np.full(int(off[-1]), np.nan)
    c[off[si[ok]] + slot[ok]] = df["Close"].to_numpy(float)[ok]
    pres = np.zeros(len(day_arr), bool)
    pres[np.unique(si[ok])] = True
    c = pd.Series(c).ffill().to_numpy().copy()
    for i in np.where(~pres)[0]:
        c[off[i]:off[i + 1]] = np.nan
    return c, pres


def order(rows: list[dict]) -> list[dict]:
    """S2 내림차순, 동점은 S0 내림차순, 그다음 티커 오름차순. rank를 매긴 새 목록."""
    out = sorted(rows, key=lambda r: (-r["s2"], -r["s0"], r["ticker"]))
    return [{"rank": i, **{k: v for k, v in r.items() if k != "rank"}} for i, r in enumerate(out, 1)]


def rank_signals(bars: Mapping[str, pd.DataFrame], sessions: Sequence[tuple], tickers=None) -> dict:
    """마지막 세션을 결정일로 하는 S2 순위(입출력 없음).

    bars: {티커: 5분봉 DataFrame(ET 시각 인덱스, Open·Close)}. 세션 밖 봉은 무시한다(연구 parquet 전체를 넘겨도 된다).
    sessions: 오래된 것부터 [(날짜 'YYYY-MM-DD', 마감 시각 또는 5분 칸 수)]. 4개 이상, 라이브는 7개(sessions_ending).
    tickers: B(유니버스 평균)를 낼 종목. {티커: 소분류}면 행에 sub를 붙인다. None이면 bars 전부.
    """
    if len(sessions) < 2 * W:
        raise SemiAccelError(f"세션이 {2 * W}개보다 적어 가속을 계산할 수 없습니다")
    subs = dict(tickers) if isinstance(tickers, Mapping) else None
    names = sorted(tickers if tickers is not None else bars)
    days = [str(d)[:10] for d, _ in sessions]
    nslot = [slot_count(c) for _, c in sessions]
    off, bar_last, sess_bars = layout(nslot)
    day_arr = np.array(days, dtype="datetime64[D]")
    n = len(days)
    present = [T for T in names if bars.get(T) is not None and len(bars[T])]
    rows = []
    if present:
        closes, pres = zip(*(_slot_closes(bars[T], day_arr, nslot, off) for T in present))
        C = np.vstack(closes)
        P = np.vstack(pres)
        BC = C[:, bar_last]
        R = np.full_like(BC, np.nan)
        R[:, 1:] = BC[:, 1:] / BC[:, :-1] - 1
        with warnings.catch_warnings(), np.errstate(invalid="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            Bm = np.nanmean(np.where(np.isfinite(R), R, np.nan), axis=0)
        X = np.log1p(R) - np.log1p(Bm)[None, :]
        i = n - 1
        rec = np.concatenate([sess_bars[j] for j in range(i - W + 1, i + 1)])
        old = np.concatenate([sess_bars[j] for j in range(i - 2 * W + 1, i - W + 1)])
        last = C[:, off[1:] - 1]   # 세션별 마지막 칸 종가
        for a, T in enumerate(present):
            if not P[a, i - 2 * W + 1:i + 1].all():
                continue
            xr, xo = X[a, rec], X[a, old]
            if not (np.all(np.isfinite(xr)) and np.all(np.isfinite(xo))):
                continue
            s_recent, s_prior = slope(xr), slope(xo)
            s0 = float(xr.sum())
            row = {"ticker": T, "s2": s_recent - s_prior, "s_recent": s_recent, "s_prior": s_prior, "s0": s0,
                   "rel2d": float(np.expm1(s0)), "ret2d": float(last[a, i] / last[a, i - W] - 1)}
            if subs is not None:
                row = {"ticker": T, "sub": subs.get(T), **{k: v for k, v in row.items() if k != "ticker"}}
            rows.append(row)
    ranking = order(rows)
    have = {r["ticker"] for r in ranking}
    return {"decision_date": days[-1], "sessions": days, "ranking": ranking, "picks": ranking[:K],
            "missing": [T for T in names if T not in have], "n_signals": len(ranking)}


def opens(bars: Mapping[str, pd.DataFrame], day: str) -> dict[str, float]:
    """그날 시가: 09:30 봉 시가, 없으면 09:30~10:00 첫 정규장 봉 시가. 없는 종목은 뺀다."""
    target = np.datetime64(str(day)[:10], "D")
    out = {}
    for T, df in bars.items():
        if df is None or not len(df):
            continue
        m, d = _local(df.index)
        ok = (d == target) & (m >= OPEN_MIN) & (m < FALLBACK_END_MIN) & ((m - OPEN_MIN) % 5 == 0)
        if not ok.any():
            continue
        v = float(df["Open"].to_numpy(float)[ok][np.argmin(m[ok])])
        if np.isfinite(v):
            out[T] = v
    return out


def fallback_exit(bars: Mapping[str, pd.DataFrame], entry_day: str, exit_day: str) -> dict[str, tuple[float, str]]:
    """청산 시가(09:30~10:00)가 없는 종목의 대체 청산 가격 {티커: (가격, 종류)}.

    ① 청산일 10:00 뒤 첫 정규장 봉 시가('after_10'), ② 없으면 청산일 전(= 진입일) 마지막 정규장 종가('last_close').
    진입 가격이 있는 종목이면 진입일 정규장 봉이 있으므로 ②는 늘 찾는다."""
    cal = config.market_calendar()
    end = {day: OPEN_MIN + 5 * slot_count(cal.session_close(day)) for day in (entry_day, exit_day)}
    x_day, e_day = np.datetime64(exit_day, "D"), np.datetime64(entry_day, "D")
    out = {}
    for T, df in bars.items():
        if df is None or not len(df):
            continue
        m, d = _local(df.index)
        late = (d == x_day) & (m >= FALLBACK_END_MIN) & (m < end[exit_day])
        if late.any():
            v = float(df["Open"].to_numpy(float)[late][np.argmin(m[late])])
            if np.isfinite(v):
                out[T] = (v, "after_10")
                continue
        prev = (d == e_day) & (m >= OPEN_MIN) & (m < end[entry_day])
        if prev.any():
            v = float(df["Close"].to_numpy(float)[prev][np.argmax(m[prev])])
            if np.isfinite(v):
                out[T] = (v, "last_close")
    return out


def score(record: dict, entry_open: Mapping[str, float], exit_open: Mapping[str, float],
          fallback: Mapping[str, tuple[float, str]] | None = None) -> dict | None:
    """잠긴 기록 하나의 성적. 가격이 하나도 없거나, 진입했는데 청산 시가도 대체 가격도 없는 종목이 있으면 None(아직 채점 안 함).

    전략 = 진입 가격이 있는 종목 평균(없는 종목은 빼고, 셋 다 없으면 현금 0%). EW = 두 가격이 다 있는 유니버스 평균.
    fallback(fallback_exit)은 진입했는데 청산 시가가 없는 고른 종목에만 쓰고, 그 가격을 EW 줄에도 같이 넣는다."""
    fallback = fallback or {}
    uni = sorted({r["ticker"] for r in record["ranking"]} | set(record.get("missing", [])))
    rets = {T: exit_open[T] / entry_open[T] - 1 for T in uni if T in entry_open and T in exit_open}
    if not rets:
        return None
    picks, held = [], []
    for p in record["picks"]:
        T = p["ticker"]
        e, x = entry_open.get(T), exit_open.get(T)
        kind = None if e is None else "open"
        if e is not None and x is None:
            if T not in fallback:
                return None
            x, kind = fallback[T]
            rets[T] = x / e - 1
        r = x / e - 1 if e is not None else None
        if r is not None:
            held.append(r)
        picks.append({"ticker": T, "entry": e, "exit": x, "ret": _r(r), "exit_type": kind})
    ret = float(np.mean(held)) if held else 0.0
    ew = float(np.mean(list(rets.values())))
    soxx = (exit_open[BENCH] / entry_open[BENCH] - 1) if BENCH in entry_open and BENCH in exit_open else None
    fell_back = any(p["exit_type"] not in (None, "open") for p in picks)
    return {"decision_date": record["decision_date"], "entry_date": record["entry_date"],
            "exit_date": record["exit_date"], "tickers": [p["ticker"] for p in picks], "picks": picks,
            "ret": _r(ret), "ew": _r(ew), "excess_pp": _r((ret - ew) * 100), "soxx": _r(soxx), "n_ew": len(rets),
            "exit_type": "fallback" if fell_back else "open"}


def transition(holding: Sequence[str] | None, picks: Sequence[str]) -> dict:
    """진입일 시가에 팔 것·둘 것·살 것. 보유 기록이 없으면 전부 매수."""
    held = list(holding or [])
    return {"sell": [T for T in held if T not in picks], "keep": [T for T in held if T in picks],
            "buy": [T for T in picks if T not in held]}


def summarize(closed: list[dict]) -> dict:
    """마감 회차(결정일 순) 누적. 누적 = Π(1+r)−1, 초과 %p = (전략 누적 − EW 누적)×100, wins = EW를 이긴 회차."""
    closed = sorted(closed, key=lambda r: r["decision_date"])
    cs = ce = 1.0
    curve = []
    for r in closed:
        cs *= 1 + r["ret"]
        ce *= 1 + r["ew"]
        curve.append({"date": r["exit_date"], "strategy": _r(cs - 1), "ew": _r(ce - 1)})
    n = len(closed)
    excess = (cs - ce) * 100
    verdict = "building" if n < REVIEW_AT else ("holding" if excess > 0 else "review")
    return {"summary": {"n_closed": n, "cum_ret": _r(cs - 1), "cum_ew": _r(ce - 1), "cum_excess_pp": _r(excess),
                        "wins": sum(r["ret"] > r["ew"] for r in closed), "review_at": REVIEW_AT, "verdict": verdict},
            "curve": curve}


def _r(x, nd: int = 8):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


# ── 달력 ──────────────────────────────────────────────────────────────────────

def _clock() -> pd.Timestamp:
    """지금 벽시계(KST). 시험이 바꿔 끼운다."""
    return pd.Timestamp.now(tz=KST)


def _ts(now=None) -> pd.Timestamp:
    ts = _clock() if now is None else pd.Timestamp(now)
    if ts.tzinfo is None:
        raise ValueError("now에는 시간대가 있어야 합니다")
    return ts.tz_convert(KST)


def _kst(ts) -> str:
    return pd.Timestamp(ts).tz_convert(KST).floor("s").isoformat()


def timing(now=None) -> dict:
    """결정일(마감 + 20분이 지난 가장 최근 세션)·진입일·청산일과 그 시각(UTC Timestamp)."""
    now = _ts(now)
    cal = config.market_calendar()
    day = cal.date_to_session(now.tz_convert(NY).date().isoformat(), direction="previous")
    while cal.session_close(day) + DECIDE_AFTER > now:
        day = cal.previous_session(day)
    entry = cal.next_session(day)
    exit_ = cal.next_session(entry)
    return {"decision": day.date().isoformat(), "entry": entry.date().isoformat(), "exit": exit_.date().isoformat(),
            "decision_close": cal.session_close(day), "entry_open": cal.session_open(entry),
            "exit_open": cal.session_open(exit_)}


def sessions_ending(day: str, n: int = LOOKBACK) -> list[tuple[str, pd.Timestamp]]:
    """day로 끝나는 n세션 [(날짜, 마감 시각)] — 조기 폐장은 마감이 13:00이라 42칸이 된다."""
    cal = config.market_calendar()
    return [(d.date().isoformat(), cal.session_close(d)) for d in cal.sessions_window(day, -n)]


def _session_open(day: str) -> pd.Timestamp:
    return config.market_calendar().session_open(day)


# ── 자료 받기 ─────────────────────────────────────────────────────────────────

def _headers() -> dict:
    from .defensive_screener import _alpaca_credentials
    from .finviz_basket import BasketError
    try:
        key, secret = _alpaca_credentials()
    except BasketError as exc:
        raise SemiAccelError("Alpaca API 키(.env)가 없어 5분봉을 받을 수 없습니다") from exc
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def _utc(ts) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def _fetch_window(symbols: list[str], start, end, headers: dict) -> dict[str, list]:
    import requests
    params = {"symbols": ",".join(symbols), "timeframe": "5Min", "start": _utc(start), "end": _utc(end),
              "adjustment": "split", "feed": "sip", "limit": 10000, "sort": "asc"}
    out: dict[str, list] = {}
    with requests.Session() as session:
        while True:
            data = None
            for attempt in range(5):
                try:
                    resp = session.get(BARS_URL, headers=headers, params=params, timeout=30)
                except requests.RequestException as exc:
                    if attempt == 4:
                        raise SemiAccelError(f"Alpaca 5분봉 접속 실패: {type(exc).__name__}") from exc
                    _time.sleep(1.5 * 2 ** attempt)
                    continue
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt == 4:
                        raise SemiAccelError(f"Alpaca 5분봉 응답 오류 {resp.status_code}(재시도 초과)")
                    _time.sleep(1.5 * 2 ** attempt)
                    continue
                if resp.status_code == 403:
                    raise SemiAccelError("Alpaca가 5분봉 요청을 거절했습니다(403, 무료 키는 최근 15분 자료를 주지 않습니다)")
                if resp.status_code != 200:
                    raise SemiAccelError(f"Alpaca 5분봉 응답 오류 {resp.status_code}")
                try:   # 200인데 JSON이 아닌 본문(중계 서버 안내 쪽, 잘린 응답)은 재시도 뒤 SemiAccelError
                    data = resp.json()
                except (ValueError, requests.RequestException):
                    data = None
                if isinstance(data, dict) and isinstance(data.get("bars") or {}, dict):
                    break
                if attempt == 4:
                    raise SemiAccelError("Alpaca 5분봉 응답을 읽지 못했습니다(JSON 형식이 아님, 재시도 초과)")
                _time.sleep(1.5 * 2 ** attempt)
            for sym, rows in (data.get("bars") or {}).items():
                if not isinstance(rows, list):
                    raise SemiAccelError(f"Alpaca 5분봉 응답 형식이 다릅니다({sym})")
                out.setdefault(sym, []).extend(rows)
            token = data.get("next_page_token")
            if not token:
                return out
            params["page_token"] = token


def fetch_bars(symbols: list[str], windows: list[tuple], now=None) -> dict[str, pd.DataFrame]:
    """Alpaca SIP 5분봉(분할 반영). windows = [(시작, 끝)] 시각 쌍, 끝은 지금 − 16분으로 자른다. 실패하면 SemiAccelError."""
    cutoff = _ts(now) - DATA_DELAY
    jobs = [(pd.Timestamp(s), min(pd.Timestamp(e), cutoff)) for s, e in windows]
    jobs = [(s, e) for s, e in jobs if e > s]
    if not jobs or not symbols:
        return {}
    headers = _headers()
    with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as pool:
        parts = list(pool.map(lambda w: _fetch_window(list(symbols), w[0], w[1], headers), jobs))
    merged: dict[str, list] = {}
    for part in parts:
        for sym, rows in part.items():
            merged.setdefault(sym, []).extend(rows)
    out = {}
    for sym, rows in merged.items():
        if not rows:
            continue
        try:
            df = pd.DataFrame(rows)
            df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("t"), utc=True)).tz_convert(NY)
            df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"})
            df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float).sort_index()
        except (KeyError, ValueError, TypeError) as exc:
            raise SemiAccelError(f"Alpaca 5분봉 응답 형식이 다릅니다({sym}: {type(exc).__name__})") from exc
        out[sym] = df[~df.index.duplicated(keep="last")]
    return out


def _decision_bars(t: dict, tickers: list[str], now) -> tuple[list, dict]:
    sessions = sessions_ending(t["decision"])
    windows = [(_session_open(d), close) for d, close in sessions]
    return sessions, fetch_bars(tickers, windows, now)


def _open_bars(days: Iterable[str], tickers: list[str], now) -> dict[str, pd.DataFrame]:
    windows = [(o, o + pd.Timedelta(minutes=FALLBACK_END_MIN - OPEN_MIN)) for o in (_session_open(d) for d in sorted(days))]
    return fetch_bars(tickers, windows, now)


# ── 기록·원장 ─────────────────────────────────────────────────────────────────

def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def records(folder: Path | None = None) -> dict[str, dict]:
    """잠긴 기록 {결정일: 기록}. 깨진 기록은 고치지 않고 오류를 낸다."""
    folder = Path(folder or PICKS)
    return {p.stem: _read_json(p) for p in sorted(folder.glob("????-??-??.json"))}


def ledger_rows(path: Path | None = None) -> dict[str, dict]:
    rows = {}
    for r in ledger.read(path or LEDGER):
        rows.setdefault(r["decision_date"], r)   # 두 프로세스가 겹쳐 같은 줄이 두 번 붙어도 첫 줄만
    return rows


def _row(r: dict, keys=("rank", "ticker", "sub", "s2", "s_recent", "s_prior", "s0", "rel2d", "ret2d")) -> dict:
    return {k: (_r(r.get(k), 6) if k not in ("rank", "ticker", "sub") else r.get(k)) for k in keys}


def make_record(result: dict, t: dict, uni: Mapping[str, str], locked_at) -> dict:
    return {"decision_date": t["decision"], "entry_date": t["entry"], "exit_date": t["exit"],
            "decision_close_kst": _kst(t["decision_close"]), "entry_open_kst": _kst(t["entry_open"]),
            "exit_open_kst": _kst(t["exit_open"]), "locked_at": _kst(locked_at),
            "rule": RULE_CODE, "universe_sha": universe_sha(uni), "universe_n": len(uni),
            "picks": [_row(r) for r in result["picks"]], "ranking": [_row(r) for r in result["ranking"]],
            "missing": list(result["missing"]), "n_signals": result["n_signals"], "source": SOURCE}


def try_lock(result: dict, t: dict, uni: Mapping[str, str], lock_now, folder: Path | None = None) -> tuple[dict | None, str | None]:
    """조건이 맞으면 기록을 한 번만 쓴다. (기록 또는 None, 쓰지 않은 이유)."""
    path = Path(folder or PICKS) / f"{t['decision']}.json"
    if path.exists():
        return _read_json(path), None
    if t["decision"] < START:
        return None, f"시행일({START}) 전 결정이라 기록하지 않습니다"
    if pd.Timestamp(lock_now) >= t["entry_open"]:
        return None, None   # missed — 늦은 기록은 쓰지 않는다
    if universe_sha(uni) != UNIVERSE_SHA:
        return None, (f"유니버스({len(uni)}종목, {universe_sha(uni)})가 연구 고정 유니버스({UNIVERSE_SHA})와 달라 "
                      "기록하지 않았습니다")
    if result["n_signals"] < MIN_SIGNALS:
        return None, (f"신호가 {result['n_signals']}종목뿐이라(기준 {MIN_SIGNALS}) 기록하지 않았습니다 — "
                      "5분봉 자료를 확인하세요")
    write_once(path, make_record(result, t, uni, lock_now))
    return _read_json(path), None


def _score_fallback(rec: dict, entry_px: Mapping[str, float], exit_px: Mapping[str, float],
                    now: pd.Timestamp) -> tuple[dict | None, str | None]:
    """청산 시가가 빠진 기록: 청산일 마감 + DATA_DELAY 뒤 대체 청산 가격(fallback_exit)으로 채점한다. (줄 또는 None, 이유)."""
    d = rec["decision_date"]
    uni = {r["ticker"] for r in rec["ranking"]} | set(rec.get("missing", []))
    gone = [p["ticker"] for p in rec["picks"] if p["ticker"] in entry_px and p["ticker"] not in exit_px]
    if not gone or not any(T in entry_px and T in exit_px for T in uni):
        return None, f"{d} 결정분의 진입·청산 시가를 받지 못해 채점을 미뤘습니다"
    cal = config.market_calendar()
    ready = cal.session_close(rec["exit_date"]) + DATA_DELAY
    names = ", ".join(gone)
    if now < ready:
        return None, f"{d} 결정분: {names} 청산 시가가 없어 청산일 마감 뒤({_kst(ready)}) 대체 가격으로 채점합니다"
    windows = [(_session_open(day), cal.session_close(day)) for day in (rec["entry_date"], rec["exit_date"])]
    try:
        fb = fallback_exit(fetch_bars(gone, windows, now), rec["entry_date"], rec["exit_date"])
    except SemiAccelError as exc:
        return None, f"{d} 결정분: {names} 대체 청산 가격을 받지 못했습니다({exc})"
    row = score(rec, entry_px, exit_px, fb)
    if row is None:
        return None, f"{d} 결정분: {names} 대체 청산 가격도 없어 채점을 미뤘습니다"
    return row, None


def score_pending(now=None, folder: Path | None = None, path: Path | None = None) -> dict:
    """청산 시가 + SCORE_AFTER가 지난 기록을 채점해 원장에 덧붙인다. 보유 중 기록의 진입 가격도 돌려준다."""
    now = _ts(now)
    recs = records(folder)
    done = ledger_rows(path)
    todo, hold = [], []
    for d, rec in recs.items():
        if d in done:
            continue
        entry_open, exit_open = pd.Timestamp(rec["entry_open_kst"]), pd.Timestamp(rec["exit_open_kst"])
        if now >= exit_open + SCORE_AFTER:
            todo.append(rec)
        elif now >= entry_open + DATA_DELAY:
            hold.append(rec)
    days = {r["entry_date"] for r in todo + hold} | {r["exit_date"] for r in todo}
    result = {"added": 0, "drift": 0, "issues": [], "entry_px": {}}
    if not days:
        return result
    tickers = sorted({T for r in todo + hold for T in [x["ticker"] for x in r["ranking"]] + r.get("missing", [])})
    bars = _open_bars(days, tickers + [BENCH], now)
    px = {d: opens(bars, d) for d in days}
    rows = []
    for rec in todo:
        entry_px, exit_px = px[rec["entry_date"]], px[rec["exit_date"]]
        row = score(rec, entry_px, exit_px)
        if row is None:
            row, why = _score_fallback(rec, entry_px, exit_px, now)
            if why:
                result["issues"].append(why)
        if row is not None:
            rows.append({**row, "source": SOURCE})
    if rows:
        result.update(ledger.append(path or LEDGER, rows, key="decision_date"))
    result["entry_px"] = {r["decision_date"]: px[r["entry_date"]] for r in hold}
    return result


def _missed(t: dict, recs: Mapping[str, dict], now) -> list[str]:
    """시행일 뒤 진입 시가가 지나도록 기록이 없던 결정일."""
    if t["decision"] < START:
        return []
    cal = config.market_calendar()
    out = []
    for d in cal.sessions_in_range(START, t["decision"]):
        day = d.date().isoformat()
        if day not in recs and cal.session_open(cal.next_session(d)) <= now:
            out.append(day)
    return out


def paper(recs: Mapping[str, dict], done: Mapping[str, dict], now, entry_px: Mapping[str, dict] | None = None) -> dict:
    entry_px = entry_px or {}
    trades = []
    for d in sorted(set(recs) | set(done), reverse=True):
        if d in done:
            r = done[d]
            trades.append({k: r.get(k) for k in ("decision_date", "entry_date", "exit_date", "tickers", "ret", "ew",
                                                  "excess_pp", "soxx", "picks")}
                          | {"status": "closed", "exit_type": r.get("exit_type", "open")})
            continue
        rec = recs[d]
        status = "waiting" if now < pd.Timestamp(rec["entry_open_kst"]) else "holding"
        px = entry_px.get(d, {})
        trades.append({"decision_date": d, "entry_date": rec["entry_date"], "exit_date": rec["exit_date"],
                       "tickers": [p["ticker"] for p in rec["picks"]], "status": status,
                       "ret": None, "ew": None, "excess_pp": None, "soxx": None, "exit_type": None,
                       "picks": [{"ticker": p["ticker"], "entry": px.get(p["ticker"]), "exit": None, "ret": None}
                                 for p in rec["picks"]]})
    return {"trades": trades, **summarize(list(done.values()))}


def research() -> dict:
    """연구 판정·구간 초과(%p)·2026 월별(연구 결과 파일에서 읽는다)."""
    out = {"verdict": "관찰 후보 — 종이 기록", "report": RESEARCH_REPORT, "headline_pp": {}, "monthly": []}
    try:
        chase = json.loads((RESEARCH / "results" / "main" / "chase_split.json").read_text(encoding="utf-8"))
        out["headline_pp"] = {k: round(float(v), 2) for k, v in chase["excess_pp_vs_EW"][RESEARCH_KEY].items()}
        with open(RESEARCH / "results" / "main" / "monthly.csv", encoding="utf-8-sig", newline="") as f:
            out["monthly"] = [{"month": r["month"], "rep_cum": float(r["rep_cum"]), "ew_cum": float(r["EW_cum"]),
                               "excess_pp": float(r["rep_excess"])}
                              for r in csv.DictReader(f) if r["month"].startswith("2026")]
    except (OSError, KeyError, ValueError):
        pass
    return out


# ── 화면 자료 ─────────────────────────────────────────────────────────────────

def build(now=None) -> dict:
    """잠금·채점을 하고 /api/semi-accel 계약 JSON을 만든다(캐시 없이).

    now를 주지 않으면(서버·예약 실행) 잠금 직전에 벽시계를 다시 읽어 '진입 시가 전'을 판단한다. now를 주면(시험)
    그 시각에 이 함수 안에서 흐른 시간만 더한다."""
    live = now is None
    started = _time.monotonic()
    now = _ts(now)

    def current() -> pd.Timestamp:
        return _clock() if live else now + pd.Timedelta(seconds=_time.monotonic() - started)

    t = timing(now)
    uni = universe()
    issues: list[str] = []
    recs = records()
    record = recs.get(t["decision"])
    computed = None
    lock_now = now
    if record is None:
        try:
            sessions, bars = _decision_bars(t, sorted(uni), now)
            computed = rank_signals(bars, sessions, uni)
        except SemiAccelError as exc:
            issues.append(str(exc))
        lock_now = current()   # 받기가 개장을 넘겼으면 쓰지 않고 'missed'
        if computed is not None:
            record, why = try_lock(computed, t, uni, lock_now)
            if why:
                issues.append(why)
            if record is not None:
                recs[t["decision"]] = record
    try:
        scored = score_pending(current())
    except SemiAccelError as exc:
        scored = {"issues": [f"채점용 시가를 받지 못했습니다: {exc}"], "entry_px": {}}
    issues += scored["issues"]
    done = ledger_rows()

    signal = None
    src = record or computed
    if src is not None:
        if record is not None:
            lock = {"state": "locked", "locked_at": record.get("locked_at")}
        elif lock_now < t["entry_open"]:
            lock = {"state": "pending", "locked_at": None}
        else:
            lock = {"state": "missed", "locked_at": None}
        signal = {"decision_date": t["decision"], "entry_date": t["entry"], "exit_date": t["exit"],
                  "decision_close_kst": _kst(t["decision_close"]), "entry_open_kst": _kst(t["entry_open"]),
                  "exit_open_kst": _kst(t["exit_open"]), "lock": lock,
                  "picks": [_row(r) for r in src["picks"]], "ranking": [_row(r) for r in src["ranking"]],
                  "missing": list(src["missing"])}
    hold_rec = next((r for r in recs.values() if r["exit_date"] == t["entry"]), None)
    holding = None if hold_rec is None else {
        "decision_date": hold_rec["decision_date"], "entry_date": hold_rec["entry_date"],
        "exit_date": hold_rec["exit_date"], "tickers": [p["ticker"] for p in hold_rec["picks"]]}
    picks = [p["ticker"] for p in signal["picks"]] if signal else []
    trans = transition(holding["tickers"] if holding else None, picks) if signal else {"sell": [], "keep": [], "buy": []}
    book = paper(recs, done, lock_now, scored.get("entry_px"))
    book["missed"] = _missed(t, recs, lock_now)
    return {"rule": {"name": RULE_NAME, "code": RULE_CODE, "universe_n": len(uni), "start": START, "review_at": REVIEW_AT},
            "generated_at": now.floor("s").isoformat(), "signal": signal, "holding": holding, "transition": trans,
            "paper": book, "research": research(), "issue": " / ".join(issues) if issues else None}


def _cache_key(t: dict, now) -> str:
    return f"{t['decision']}|{now >= t['entry_open']}|{now >= t['entry_open'] + SCORE_AFTER}"


def payload(force: bool = False, now=None) -> dict:
    """/api/semi-accel. 20분 캐시(결정일·개장·채점 시점이 바뀌거나 다른 프로세스가 잠그면 다시 만든다). force면 다시 받는다.

    시계는 _LOCK을 잡은 뒤 읽고, now를 주지 않았으면 build도 스스로 벽시계를 읽는다(다른 요청을 기다린 시간이
    잠금 판단에서 빠지면 개장 뒤 기록에 개장 전 locked_at이 찍힌다)."""
    with _LOCK:
        ts = _ts(now)
        t = timing(ts)
        key = _cache_key(t, ts)
        if not force:
            cached = read_cache(PAYLOAD)
            if (cached and cached.get("_key") == key and _time.time() - cached.get("_epoch", 0) < CACHE_SEC
                    and cached.get("signal")
                    and (cached["signal"]["lock"]["state"] == "locked") == (PICKS / f"{t['decision']}.json").exists()):
                return {k: v for k, v in cached.items() if not k.startswith("_")}
        out = build(now)   # None이면 build가 벽시계를 쓴다
        if out["issue"] is None:
            write_atomic(PAYLOAD, {**out, "_key": key, "_epoch": _time.time()}, indent=None)
        return out


def scheduled() -> tuple[bool, str | None]:
    """예약 실행(desk/ops.py)이 부른다: 다시 받아 잠금·채점."""
    out = payload(force=True)
    return out["issue"] is None, out["issue"]


# ── 명령줄 ────────────────────────────────────────────────────────────────────

_STATE = {"locked": "잠김", "pending": "잠금 대기", "missed": "놓침(성적 제외)"}


def _pct(x, signed=True) -> str:
    return "—" if x is None else (f"{x:+.2%}" if signed else f"{x:.2%}")


def print_report(p: dict) -> None:
    rule = p["rule"]
    print(f"{rule['name']} ({rule['code']}) | 유니버스 {rule['universe_n']}종목 | 시행 {rule['start']}")
    s = p["signal"]
    if s:
        print(f"결정 {s['decision_date']} → 매수 {s['entry_date']} 시가({s['entry_open_kst']}), "
              f"매도 {s['exit_date']} 시가({s['exit_open_kst']}) | 기록 {_STATE[s['lock']['state']]}"
              + (f" {s['lock']['locked_at']}" if s["lock"]["locked_at"] else ""))
        for r in s["ranking"][:10]:
            mark = "*" if r["rank"] <= K else " "
            print(f"{mark}{r['rank']:>2} {r['ticker']:<5} {r['sub'] or '':<12} S2 {r['s2']:+.4f} "
                  f"(최근 {r['s_recent']:+.4f}, 앞 {r['s_prior']:+.4f}) 2일 상대 {_pct(r['rel2d'])}, 2일 {_pct(r['ret2d'])}")
        print(f"신호 {len(s['ranking'])}종목, 결측 {len(s['missing'])}: {', '.join(s['missing']) or '없음'}")
    else:
        print("신호 없음")
    h, tr = p["holding"], p["transition"]
    if h:
        print(f"보유(결정 {h['decision_date']}): {', '.join(h['tickers'])}")
    print(f"진입일 시가 — 매도 {tr['sell'] or '-'} 유지 {tr['keep'] or '-'} 매수 {tr['buy'] or '-'} (각 1/3)")
    sm = p["paper"]["summary"]
    print(f"종이 기록: 마감 {sm['n_closed']}회, 누적 {_pct(sm['cum_ret'])} 대 EW {_pct(sm['cum_ew'])} "
          f"({sm['cum_excess_pp']:+.2f}%p), EW 이긴 회차 {sm['wins']}, 판정 {sm['verdict']}({sm['review_at']}회 뒤 점검)")
    for tr_ in p["paper"]["trades"][:5]:
        print(f"  {tr_['decision_date']} {tr_['status']:<7} {', '.join(tr_['tickers'])} 전략 {_pct(tr_['ret'])} EW {_pct(tr_['ew'])}"
              + (" (대체 청산 가격)" if tr_.get("exit_type") == "fallback" else ""))
    if p["paper"].get("missed"):
        print(f"놓친 결정일: {', '.join(p['paper']['missed'])}")
    if p["issue"]:
        print(f"문제: {p['issue']}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="py -m desk semi-accel", description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="/api/semi-accel과 같은 JSON")
    parser.add_argument("--refresh", action="store_true", help="20분 캐시를 무시하고 다시 받기")
    args = parser.parse_args(argv)
    try:
        p = payload(force=args.refresh)
    except SemiAccelError as exc:
        print(f"반도체 가속 관찰 자료 미확인 ({exc})")
        return 1
    if args.json:
        from .common import clean
        print(json.dumps(clean(p), ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print_report(p)
    return int(p["issue"] is not None)
