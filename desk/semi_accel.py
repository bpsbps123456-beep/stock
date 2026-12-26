"""2일 가속 상위 3 관찰 탭 — 공식 나스닥 상위 100(2026-12-19 사용자 채택), 비교 반도체 51(2026-12-18 사용자 결정).

종이 기록 전용이다. 주문 수량·비중(같은 1/3 말고)을 내지 않고, 7종목 주문 규칙(desk/rule_log.py)을 바꾸지 않는다.

트랙 두 개가 같은 계산(rank_signals·score)을 쓰고 기록 폴더만 다르다:
- N100(공식, 2026-12-18 결정분부터, n100/picks·n100/paper_ledger.jsonl): 결정일마다 나스닥 상위 100을 다시 뽑는다
  (연구 data/derived/analysis/semi_rs_20261218/wide/ code/engine.py member_fns 'N100'과 같은 거름, n100_members).
  같은 잠긴 순위로 상위 1·3·5를 함께 채점한다(공식은 3, 1·5는 종목 수를 정하려는 비교 — 2026-12-19 사용자 질문).
- U51(비교, 2026-12-17 결정분부터, picks·paper_ledger.jsonl): 아래 고정 51종목. 이전 공식 규칙을 같은 방식으로 이어 기록한다.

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
import re
import threading
import time as _time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from . import config, ledger
from .common import read_cache, replacing, write_atomic, write_once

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
PICKS = config.record_dir(FOLDER / "picks")                          # 반도체 51 비교 기록(2026-12-17~)
LEDGER = config.record_dir(FOLDER / "paper_ledger.jsonl")
PAYLOAD = config.record_dir(FOLDER / "cache" / "payload.json")
N100_PICKS = config.record_dir(FOLDER / "n100" / "picks")            # 나스닥 상위 100 공식 기록(2026-12-18~)
N100_LEDGER = config.record_dir(FOLDER / "n100" / "paper_ledger.jsonl")
MEMBERS_CACHE = config.record_dir(FOLDER / "cache" / "n100_members")  # 결정일별 멤버(다시 만들 수 있음, Git 제외)
LIST_CACHE = config.record_dir(FOLDER / "cache" / "nasdaqlisted")     # 날짜별 나스닥 상장 목록 원문(Git 제외)
RESEARCH = config.ROOT / "data" / "derived" / "analysis" / "semi_rs_20261218" / "accel2"
RESEARCH_REPORT = "data/derived/analysis/semi_rs_20261218/accel2/report.md"
RESEARCH_KEY = "가속 상위3(대표)"
WIDE = config.ROOT / "data" / "derived" / "analysis" / "semi_rs_20261218" / "wide"
WIDE_REPORT = "data/derived/analysis/semi_rs_20261218/wide/report.md"

# 나스닥 상위 100(연구 wide/code/engine.py member_fns 'N100'·filter_inputs, symbols.py와 같은 정의):
# 나스닥 상장 보통주 중 결정일 t 포함 최근 5세션 모두 거래가 있고, t일 실제 종가(분할 미반영) ≥ $5인 종목을
# DV20(거래량 × VWAP의 t−19..t 중앙값, 상장 뒤 거래 없는 날 0, 상장 전 제외) 내림차순(동점 티커)으로 100개.
NASDAQ_LIST_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
_BAD_NAME = re.compile(r"warrant|\bunits?\b|\brights?\b|preferred|depositary shares,? each representing a 1/|notes due|%|"
                       r"subordinated|debenture|\bsubunit", re.I)   # 연구 symbols.py BAD와 같다
N_TOP, MIN_PRICE, DV_WIN, PRESENT_WIN = 100, 5.0, 20, 5
DAILY_LOOKBACK = 40             # 일봉을 받는 세션 수(DV20 20세션 + 상장 첫 거래를 가릴 여유)
DAILY_CHUNK = 200               # 일봉 한 요청에 묶는 종목 수(200 × 40봉 < 한 쪽 10,000봉)
MIN_LISTED = 1000               # 이보다 적으면 상장 목록이 잘린 것으로 본다(2026-12-18 목록 3,300여 개)
MIN_DAILY = 2000                # 결정일 일봉이 있는 상장 종목이 이보다 적으면 일봉이 덜 모인 것으로 보고 다시 시도
LIST_MAX_AGE_DAYS = 7           # 목록을 못 받으면 이 일수 안의 저장본을 쓴다
MEMBERS_AFTER = timedelta(hours=4) + DATA_DELAY   # 결정일 일봉 확정: 장후 거래 끝(마감 + 4시간) + 16분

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


@dataclass(frozen=True)
class Track:
    """기록 트랙 하나. 계산은 같고 유니버스·시행일·기록 폴더·함께 채점할 K·참고 지수만 다르다."""
    key: str
    name: str
    code: str
    label: str                      # 유니버스 짧은 이름(화면)
    start: str                      # 첫 결정일
    min_signals: int                # 이보다 적게 계산되면 자료 문제로 보고 잠그지 않는다
    ks: tuple = ()                  # 같은 잠긴 순위로 함께 채점할 상위 K(비면 공식 3종목만)
    benches: tuple = (BENCH,)       # 채점 줄에 같이 적는 참고 지수(소문자 키)
    official: bool = False


U51 = Track("u51", RULE_NAME, RULE_CODE, "반도체 51", START, MIN_SIGNALS)
N100 = Track("n100", "나스닥 상위 100 2일 가속 상위 3", "S2|60m|W2|K3|N100", "나스닥 상위 100", "2026-12-18", 90,
             ks=(1, 3, 5), benches=("QQQ", BENCH), official=True)
TRACKS = {"n100": N100, "u51": U51}


def _picks(track: Track) -> Path:
    return N100_PICKS if track.key == "n100" else PICKS


def _ledger(track: Track) -> Path:
    return N100_LEDGER if track.key == "n100" else LEDGER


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


def tracked(record: dict, ks: Sequence[int] = ()) -> list[str]:
    """채점에 쓰는 종목: 고른 3종목 + 함께 채점할 상위 max(ks)(순위 순). 청산 시가가 없으면 대체 가격을 받을 대상."""
    names = [p["ticker"] for p in record["picks"]]
    if ks:
        ranked = [r["ticker"] for r in sorted(record["ranking"], key=lambda r: r.get("rank", 0))]
        names += [T for T in ranked[:max(ks)] if T not in names]
    return names


def score(record: dict, entry_open: Mapping[str, float], exit_open: Mapping[str, float],
          fallback: Mapping[str, tuple[float, str]] | None = None, ks: Sequence[int] = (),
          benches: Sequence[str] = (BENCH,)) -> dict | None:
    """잠긴 기록 하나의 성적. 가격이 하나도 없거나, 진입했는데 청산 시가도 대체 가격도 없는 종목이 있으면 None(아직 채점 안 함).

    전략 = 진입 가격이 있는 종목 평균(없는 종목은 빼고, 셋 다 없으면 현금 0%). EW = 두 가격이 다 있는 유니버스 평균.
    fallback(fallback_exit)은 진입했는데 청산 시가가 없는 채점 종목(tracked)에만 쓰고, 그 가격을 EW 줄에도 같이 넣는다.
    ks를 주면 같은 순위의 상위 K마다 같은 방식의 수익을 k_ret에 더한다(연구 engine.daily_k와 같은 식)."""
    fallback = fallback or {}
    uni = sorted({r["ticker"] for r in record["ranking"]} | set(record.get("missing", [])))
    rets = {T: exit_open[T] / entry_open[T] - 1 for T in uni if T in entry_open and T in exit_open}
    if not rets:
        return None
    kinds = {}
    for T in tracked(record, ks):
        e, x = entry_open.get(T), exit_open.get(T)
        if e is None:
            continue
        kinds[T] = "open"
        if x is None:
            if T not in fallback:
                return None
            x, kinds[T] = fallback[T]
            rets[T] = x / e - 1
    picks, held = [], []
    for p in record["picks"]:
        T = p["ticker"]
        e = entry_open.get(T)
        x = exit_open.get(T, fallback.get(T, (None,))[0]) if e is not None else exit_open.get(T)
        r = rets.get(T) if e is not None else None
        if r is not None:
            held.append(r)
        picks.append({"ticker": T, "entry": e, "exit": x, "ret": _r(r), "exit_type": kinds.get(T)})
    ret = float(np.mean(held)) if held else 0.0
    ew = float(np.mean(list(rets.values())))
    fell_back = any(p["exit_type"] not in (None, "open") for p in picks)
    out = {"decision_date": record["decision_date"], "entry_date": record["entry_date"],
           "exit_date": record["exit_date"], "tickers": [p["ticker"] for p in picks], "picks": picks,
           "ret": _r(ret), "ew": _r(ew), "excess_pp": _r((ret - ew) * 100)}
    for b in benches:
        out[b.lower()] = _r(exit_open[b] / entry_open[b] - 1) if b in entry_open and b in exit_open else None
    out.update({"n_ew": len(rets), "exit_type": "fallback" if fell_back else "open"})
    if ks:
        ranked = [r["ticker"] for r in sorted(record["ranking"], key=lambda r: r.get("rank", 0))]
        k_ret = {}
        for k in ks:
            got = [rets[T] for T in ranked[:k] if T in entry_open and T in rets]
            k_ret[str(k)] = _r(float(np.mean(got))) if got else 0.0
        out["k_ret"] = k_ret
    return out


def transition(holding: Sequence[str] | None, picks: Sequence[str]) -> dict:
    """진입일 시가에 팔 것·둘 것·살 것. 보유 기록이 없으면 전부 매수."""
    held = list(holding or [])
    return {"sell": [T for T in held if T not in picks], "keep": [T for T in held if T in picks],
            "buy": [T for T in picks if T not in held]}


def summarize(closed: list[dict]) -> dict:
    """마감 회차(결정일 순) 누적. 누적 = Π(1+r)−1, 초과 %p = (전략 누적 − EW 누적)×100, wins = EW를 이긴 회차.
    줄에 k_ret(상위 K별 수익)이 있으면 K별 누적 k_cum도 더한다."""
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
    summary = {"n_closed": n, "cum_ret": _r(cs - 1), "cum_ew": _r(ce - 1), "cum_excess_pp": _r(excess),
               "wins": sum(r["ret"] > r["ew"] for r in closed), "review_at": REVIEW_AT, "verdict": verdict}
    ks = sorted({k for r in closed for k in (r.get("k_ret") or {})}, key=int)
    if ks and all(set(ks) <= set(r.get("k_ret") or {}) for r in closed):
        summary["k_cum"] = {k: _r(float(np.prod([1 + r["k_ret"][k] for r in closed])) - 1) for k in ks}
        summary["k_wins"] = {k: sum(r["k_ret"][k] > r["ew"] for r in closed) for k in ks}
    return {"summary": summary, "curve": curve}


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


def _fetch_window(symbols: list[str], start, end, headers: dict, timeframe: str = "5Min",
                  adjustment: str = "split", *, feed: str = "sip", quick: bool = False) -> dict[str, list]:
    import requests
    kind = {"5Min": "5분봉", "1Min": "1분봉", "1Day": "일봉"}.get(timeframe, timeframe)
    attempts = 1 if quick else 5   # 23분 표시는 브라우저에서 마감 전까지만 다시 요청한다.
    params = {"symbols": ",".join(symbols), "timeframe": timeframe, "start": _utc(start), "end": _utc(end),
              "adjustment": adjustment, "feed": feed, "limit": 10000, "sort": "asc"}
    out: dict[str, list] = {}
    with requests.Session() as session:
        while True:
            data = None
            for attempt in range(attempts):
                try:
                    resp = session.get(BARS_URL, headers=headers, params=params, timeout=4 if quick else 30)
                except requests.RequestException as exc:
                    if attempt == attempts - 1:
                        raise SemiAccelError(f"Alpaca {kind} 접속 실패: {type(exc).__name__}") from exc
                    _time.sleep(1.5 * 2 ** attempt)
                    continue
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt == attempts - 1:
                        raise SemiAccelError(f"Alpaca {kind} 응답 오류 {resp.status_code}(재시도 초과)")
                    _time.sleep(1.5 * 2 ** attempt)
                    continue
                if resp.status_code == 403:
                    if feed != "sip":
                        raise SemiAccelError(f"Alpaca가 {feed.upper()} {kind} 요청을 거절했습니다(403)")
                    raise SemiAccelError(f"Alpaca가 {kind} 요청을 거절했습니다(403, 무료 키는 최근 15분 자료를 주지 않습니다)")
                if resp.status_code != 200:
                    raise SemiAccelError(f"Alpaca {kind} 응답 오류 {resp.status_code}")
                try:   # 200인데 JSON이 아닌 본문(중계 서버 안내 쪽, 잘린 응답)은 재시도 뒤 SemiAccelError
                    data = resp.json()
                except (ValueError, requests.RequestException):
                    data = None
                if isinstance(data, dict) and isinstance(data.get("bars") or {}, dict):
                    break
                if attempt == attempts - 1:
                    raise SemiAccelError(f"Alpaca {kind} 응답을 읽지 못했습니다(JSON 형식이 아님, 재시도 초과)")
                _time.sleep(1.5 * 2 ** attempt)
            for sym, rows in (data.get("bars") or {}).items():
                if not isinstance(rows, list):
                    raise SemiAccelError(f"Alpaca {kind} 응답 형식이 다릅니다({sym})")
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


def fetch_daily(symbols: list[str], first_day: str, last_day: str, now=None) -> pd.DataFrame:
    """Alpaca SIP 일봉(분할 미반영 = 그날 실제 가격·거래량, VWAP). 열 symbol·date(ET 'YYYY-MM-DD')·close·volume·vwap.
    끝은 지금 − 16분으로 자른다. 실패하면 SemiAccelError."""
    cols = ["symbol", "date", "close", "volume", "vwap"]
    start = pd.Timestamp(f"{first_day} 00:00", tz=NY)
    end = min(pd.Timestamp(f"{last_day} 23:59", tz=NY), _ts(now) - DATA_DELAY)
    if end <= start or not symbols:
        return pd.DataFrame(columns=cols)
    headers = _headers()
    chunks = [list(symbols[i:i + DAILY_CHUNK]) for i in range(0, len(symbols), DAILY_CHUNK)]
    with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as pool:
        parts = list(pool.map(lambda c: _fetch_window(c, start, end, headers, "1Day", "raw"), chunks))
    rows = []
    for part in parts:
        for sym, bars in part.items():
            for b in bars:
                try:
                    rows.append((sym, pd.Timestamp(b["t"]).tz_convert(NY).date().isoformat(), float(b["c"]),
                                 float(b["v"]), float(b["vw"]) if b.get("vw") is not None else np.nan))
                except (KeyError, TypeError, ValueError) as exc:
                    raise SemiAccelError(f"Alpaca 일봉 응답 형식이 다릅니다({sym}: {type(exc).__name__})") from exc
    d = pd.DataFrame(rows, columns=cols)
    return d.drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)


def parse_nasdaq_list(text: str) -> tuple[list[str], str]:
    """nasdaqlisted.txt → (보통주 티커 정렬 목록, 파일 생성 시각 문자열). 연구 symbols.py와 같은 거름:
    ETF = N, 시험 종목 = N, 이름이 워런트·유닛·권리·우선주·예탁 분할·채권류가 아닌 것. 형식이 다르면 SemiAccelError."""
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines or not lines[0].startswith("Symbol|Security Name|"):
        raise SemiAccelError("나스닥 상장 목록 형식이 다릅니다(머리 줄)")
    head = lines[0].split("|")
    need = ("Symbol", "Security Name", "Test Issue", "ETF")
    if any(n not in head for n in need):
        raise SemiAccelError("나스닥 상장 목록에 필요한 열이 없습니다")
    col = {n: head.index(n) for n in need}
    created = next((l.split("|")[0].split(":", 1)[1].strip() for l in lines if l.startswith("File Creation Time")), None)
    if not created:
        raise SemiAccelError("나스닥 상장 목록이 잘렸습니다(생성 시각 줄 없음)")
    out = set()
    for line in lines[1:]:
        f = line.split("|")
        if line.startswith("File Creation Time") or len(f) != len(head) or not f[col["Symbol"]]:
            continue
        if f[col["ETF"]] == "N" and f[col["Test Issue"]] == "N" and not _BAD_NAME.search(f[col["Security Name"]]):
            out.add(f[col["Symbol"]])
    if len(out) < MIN_LISTED:
        raise SemiAccelError(f"나스닥 상장 보통주가 {len(out)}개뿐이라 목록을 믿을 수 없습니다(기준 {MIN_LISTED})")
    return sorted(out), created


def _get_nasdaq_list() -> str:
    import requests
    last = None
    for attempt in range(3):
        try:
            resp = requests.get(NASDAQ_LIST_URL, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code == 200:
                return resp.text
            last = f"응답 {resp.status_code}"
        except requests.RequestException as exc:
            last = type(exc).__name__
        _time.sleep(1.5 * 2 ** attempt)
    raise SemiAccelError(f"나스닥 상장 목록 받기 실패({last})")


def nasdaq_listed(now=None) -> tuple[list[str], dict]:
    """나스닥 상장 보통주 목록과 출처(생성 시각·sha 12자리·종목 수·파일). 미국 날짜마다 한 번 받아 LIST_CACHE에 두고,
    못 받으면 LIST_MAX_AGE_DAYS 안의 저장본을 쓴다. 그것도 없으면 SemiAccelError."""
    day = _ts(now).tz_convert(NY).date()
    path = LIST_CACHE / f"{day.isoformat()}.txt"
    if path.exists():
        text, src = path.read_text(encoding="utf-8"), path
    else:
        try:
            text, src = _get_nasdaq_list(), path
            parse_nasdaq_list(text)   # 확인한 목록만 저장
            with replacing(path) as temp:
                Path(temp).write_text(text, encoding="utf-8", newline="\n")
        except SemiAccelError as exc:
            older = sorted(p for p in LIST_CACHE.glob("????-??-??.txt")
                           if 0 <= (day - date.fromisoformat(p.stem)).days <= LIST_MAX_AGE_DAYS)
            if not older:
                raise
            text, src = older[-1].read_text(encoding="utf-8"), older[-1]
    syms, created = parse_nasdaq_list(text)
    return syms, {"created": created, "sha12": hashlib.sha256(text.encode("utf-8")).hexdigest()[:12],
                  "n": len(syms), "file": src.name}


def n100_members(daily: pd.DataFrame, listed: Iterable[str], sessions: Sequence[str]) -> list[dict]:
    """결정일 = sessions[-1]의 나스닥 상위 100(입출력 없음). daily = fetch_daily 꼴, sessions = 오래된 것부터.
    반환: DV20 내림차순(동점 티커) [{ticker, dv20(달러), close}]."""
    sessions = [str(s)[:10] for s in sessions]
    d = daily[daily["symbol"].isin(set(listed)) & daily["date"].isin(sessions)]
    if d.empty:
        return []
    vw = d["vwap"].where(d["vwap"].notna(), d["close"])
    d = d.assign(dv=(d["volume"] * vw).where(d["volume"] > 0, 0.0))
    dv = d.pivot(index="date", columns="symbol", values="dv").reindex(sessions)
    vol = d.pivot(index="date", columns="symbol", values="volume").reindex(sessions)
    close = d.pivot(index="date", columns="symbol", values="close").reindex(sessions)
    listed_yet = (dv > 0).cummax()                      # 첫 거래 전(상장 전)은 빼고, 그 뒤 거래 없는 날은 0
    filled = dv.fillna(0.0).where(listed_yet)
    med = filled.rolling(DV_WIN, min_periods=1).median().iloc[-1]
    present = (vol.iloc[-PRESENT_WIN:] > 0).all()
    px = close.iloc[-1]
    ok = present & (px >= MIN_PRICE) & med.notna()
    rows = sorted(((s, float(med[s]), float(px[s])) for s in ok.index[ok.to_numpy()]), key=lambda r: (-r[1], r[0]))
    return [{"ticker": s, "dv20": round(v, 2), "close": round(p, 4)} for s, v, p in rows[:N_TOP]]


def n100_universe(t: dict, now=None) -> tuple[dict[str, str | None], dict]:
    """결정일 t의 나스닥 상위 100 {티커: 반도체 소분류(51종목이면) 또는 None}과 출처.

    Alpaca 일봉 거래량·VWAP에는 장후 거래(16:00~20:00 ET)가 들어간다(2026-12-18 RKLB 일봉 2,507만 주, 정규장 5분봉
    합 1,757만 주). 그래서 결정일 마감 + MEMBERS_AFTER(장후 끝 + 16분) 전 계산은 잠정(final=False)으로만 돌려주고
    캐시하지 않는다(잠금도 기다린다). 그 뒤 계산만 결정일별 MEMBERS_CACHE에 두고 다시 쓴다(연구는 확정 일봉)."""
    path = MEMBERS_CACHE / f"{t['decision']}.json"
    meta = read_cache(path)
    if not (meta and meta.get("decision") == t["decision"] and len(meta.get("members") or []) == N_TOP):
        now = _ts(now)
        final_at = t["decision_close"] + MEMBERS_AFTER
        listed, src = nasdaq_listed(now)
        cal = config.market_calendar()
        sessions = [d.date().isoformat() for d in cal.sessions_window(t["decision"], -DAILY_LOOKBACK)]
        daily = fetch_daily(listed, sessions[0], sessions[-1], now)
        n_day = int(daily.loc[daily["date"] == t["decision"], "symbol"].nunique()) if len(daily) else 0
        if n_day < MIN_DAILY:
            raise SemiAccelError(f"{t['decision']} 일봉이 상장 종목 {n_day}개에만 있어(기준 {MIN_DAILY}) 나스닥 상위 100을 "
                                 "아직 정하지 않았습니다")
        members = n100_members(daily, listed, sessions)
        if len(members) < N_TOP:
            raise SemiAccelError(f"나스닥 상위 100 조건을 만족한 종목이 {len(members)}개뿐입니다")
        meta = {"decision": t["decision"], "members": members, "nasdaq_list": src, "n_daily": n_day,
                "sessions": [sessions[-DV_WIN], sessions[-1]], "computed_at": _kst(now),
                "final": bool(now >= final_at), "final_at": _kst(final_at)}
        if meta["final"]:
            write_atomic(path, meta)
    return {m["ticker"]: UNIVERSE.get(m["ticker"]) for m in meta["members"]}, meta


def track_universe(track: Track, t: dict, now=None) -> tuple[dict[str, str | None], dict | None]:
    return n100_universe(t, now) if track.key == "n100" else (universe(), None)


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
    out = {k: (_r(r.get(k), 6) if k not in ("rank", "ticker", "sub") else r.get(k)) for k in keys}
    if r.get("dv20_musd") is not None:   # 나스닥 상위 100: 결정일 20일 거래대금 중앙값(백만 달러)
        out["dv20_musd"] = round(float(r["dv20_musd"]), 1)
    return out


def annotate(result: dict, meta: dict | None) -> dict:
    """나스닥 상위 100 순위 행에 DV20(백만 달러)을 붙인다(멤버 정보가 없으면 그대로)."""
    if meta:
        dv = {m["ticker"]: m["dv20"] / 1e6 for m in meta["members"]}
        for r in result["ranking"]:
            r["dv20_musd"] = dv.get(r["ticker"])
        result["picks"] = result["ranking"][:K]
    return result


def make_record(result: dict, t: dict, uni: Mapping[str, str], locked_at, track: Track | None = None,
                meta: dict | None = None) -> dict:
    track = track or U51
    rec = {"decision_date": t["decision"], "entry_date": t["entry"], "exit_date": t["exit"],
           "decision_close_kst": _kst(t["decision_close"]), "entry_open_kst": _kst(t["entry_open"]),
           "exit_open_kst": _kst(t["exit_open"]), "locked_at": _kst(locked_at),
           "rule": track.code, "universe_sha": universe_sha(uni), "universe_n": len(uni),
           "picks": [_row(r) for r in result["picks"]], "ranking": [_row(r) for r in result["ranking"]],
           "missing": list(result["missing"]), "n_signals": result["n_signals"], "source": SOURCE}
    if track.key == "n100":
        rec["track"] = track.key
        rec["universe"] = {"kind": "nasdaq_top100_dv20", "min_price": MIN_PRICE, "dv_win": DV_WIN,
                           "present_win": PRESENT_WIN, **({k: meta[k] for k in ("nasdaq_list", "n_daily", "sessions", "computed_at",
                                                                             "members") if k in meta} if meta else {})}
    return rec


def try_lock(result: dict, t: dict, uni: Mapping[str, str], lock_now, folder: Path | None = None,
             track: Track | None = None, meta: dict | None = None) -> tuple[dict | None, str | None]:
    """조건이 맞으면 기록을 한 번만 쓴다. (기록 또는 None, 쓰지 않은 이유)."""
    track = track or U51
    path = Path(folder or _picks(track)) / f"{t['decision']}.json"
    if path.exists():
        return _read_json(path), None
    if t["decision"] < track.start:
        return None, f"시행일({track.start}) 전 결정이라 기록하지 않습니다"
    if pd.Timestamp(lock_now) >= t["entry_open"]:
        return None, None   # missed — 늦은 기록은 쓰지 않는다
    if track.key == "u51" and universe_sha(uni) != UNIVERSE_SHA:
        return None, (f"유니버스({len(uni)}종목, {universe_sha(uni)})가 연구 고정 유니버스({UNIVERSE_SHA})와 달라 "
                      "기록하지 않았습니다")
    if meta is not None and meta.get("final") is False:
        return None, None   # 결정일 일봉 확정(장후 끝 + 16분) 전 — 잠금 대기(문제 아님, 다음 실행이 잠근다)
    if track.key == "n100" and len(uni) != N_TOP:
        return None, f"나스닥 상위 100 멤버가 {len(uni)}종목이라 기록하지 않았습니다"
    if result["n_signals"] < track.min_signals:
        return None, (f"신호가 {result['n_signals']}종목뿐이라(기준 {track.min_signals}) 기록하지 않았습니다 — "
                      "5분봉 자료를 확인하세요")
    write_once(path, make_record(result, t, uni, lock_now, track, meta))
    return _read_json(path), None


def _score_fallback(rec: dict, entry_px: Mapping[str, float], exit_px: Mapping[str, float],
                    now: pd.Timestamp, track: Track | None = None) -> tuple[dict | None, str | None]:
    """청산 시가가 빠진 기록: 청산일 마감 + DATA_DELAY 뒤 대체 청산 가격(fallback_exit)으로 채점한다. (줄 또는 None, 이유)."""
    track = track or U51
    d = rec["decision_date"]
    uni = {r["ticker"] for r in rec["ranking"]} | set(rec.get("missing", []))
    gone = [T for T in tracked(rec, track.ks) if T in entry_px and T not in exit_px]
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
    row = score(rec, entry_px, exit_px, fb, track.ks, track.benches)
    if row is None:
        return None, f"{d} 결정분: {names} 대체 청산 가격도 없어 채점을 미뤘습니다"
    return row, None


def score_pending(now=None, folder: Path | None = None, path: Path | None = None, track: Track | None = None) -> dict:
    """청산 시가 + SCORE_AFTER가 지난 기록을 채점해 원장에 덧붙인다. 보유 중 기록의 진입 가격도 돌려준다."""
    track = track or U51
    now = _ts(now)
    folder = folder or _picks(track)
    path = path or _ledger(track)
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
    bars = _open_bars(days, tickers + [b for b in track.benches if b not in tickers], now)
    px = {d: opens(bars, d) for d in days}
    rows = []
    for rec in todo:
        entry_px, exit_px = px[rec["entry_date"]], px[rec["exit_date"]]
        row = score(rec, entry_px, exit_px, None, track.ks, track.benches)
        if row is None:
            row, why = _score_fallback(rec, entry_px, exit_px, now, track)
            if why:
                result["issues"].append(why)
        if row is not None:
            rows.append({**row, "source": SOURCE})
    if rows:
        result.update(ledger.append(path, rows, key="decision_date"))
    result["entry_px"] = {r["decision_date"]: px[r["entry_date"]] for r in hold}
    return result


def _missed(t: dict, recs: Mapping[str, dict], now, start: str = START) -> list[str]:
    """시행일 뒤 진입 시가가 지나도록 기록이 없던 결정일."""
    if t["decision"] < start:
        return []
    cal = config.market_calendar()
    out = []
    for d in cal.sessions_in_range(start, t["decision"]):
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
                                                  "excess_pp", "soxx", "qqq", "k_ret", "picks")}
                          | {"status": "closed", "exit_type": r.get("exit_type", "open")})
            continue
        rec = recs[d]
        status = "waiting" if now < pd.Timestamp(rec["entry_open_kst"]) else "holding"
        px = entry_px.get(d, {})
        trades.append({"decision_date": d, "entry_date": rec["entry_date"], "exit_date": rec["exit_date"],
                       "tickers": [p["ticker"] for p in rec["picks"]], "status": status,
                       "ret": None, "ew": None, "excess_pp": None, "soxx": None, "qqq": None, "k_ret": None,
                       "exit_type": None,
                       "picks": [{"ticker": p["ticker"], "entry": px.get(p["ticker"]), "exit": None, "ret": None}
                                 for p in rec["picks"]]})
    return {"trades": trades, **summarize(list(done.values()))}


def research(track: Track | None = None) -> dict:
    """연구 판정·구간 차이(%p)·월별(연구 결과 파일에서 읽는다).

    반도체 51: 3세대 연구의 51종목 평균 대비 초과. 나스닥 상위 100: 5세대 연구의 같은 규칙 반도체 51 상위 3 대비 차이
    (판정 주 구간 7월 이후·11월 이후와 분기, 2026-12-19 사용자 결정 — 1~6월·2025는 화면에 두지 않는다)."""
    if track is not None and track.key == "n100":
        return _research_n100()
    out = {"verdict": "관찰 후보 — 종이 기록", "report": RESEARCH_REPORT, "headline_pp": {}, "monthly": [],
           "headline_label": "구간별 51종목 평균 대비 차이", "monthly_label": "2026 월별 차이(%p)",
           "monthly_names": ["가속 상위 3", "평균"]}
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


def _research_n100() -> dict:
    out = {"verdict": "사용자 채택 2026-12-19 · 연구 판정은 관찰 후보", "report": WIDE_REPORT, "headline_pp": {},
           "monthly": [], "headline_label": "같은 규칙 반도체 51 상위 3 대비 차이",
           "monthly_label": "7월 이후 월별 반도체 51 대비 차이(%p)", "monthly_names": ["나스닥 상위 100", "반도체 51"]}
    try:
        s = json.loads((WIDE / "results" / "recent" / "summary.json").read_text(encoding="utf-8"))
        for w in ("H2", "N2", "Q3", "Q4"):
            a, b = s["windows"][w]
            out["headline_pp"][f"{a}~{b}"] = round(float(s["table"][w]["N100"]["delta_vs_U51_pp"]), 2)
        with open(WIDE / "results" / "recent" / "monthly_delta.csv", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r["month"] >= "2026-07":
                    base, gap = float(r["U51_cum"]), float(r["N100"])
                    out["monthly"].append({"month": r["month"], "rep_cum": round(base + gap, 2), "ew_cum": base,
                                           "excess_pp": gap})
    except (OSError, KeyError, ValueError):
        pass
    return out


# ── 화면 자료 ─────────────────────────────────────────────────────────────────

def build_track(track: Track | None = None, now=None) -> dict:
    """트랙 하나의 잠금·채점과 화면 JSON(캐시 없이).

    now를 주지 않으면(서버·예약 실행) 잠금 직전에 벽시계를 다시 읽어 '진입 시가 전'을 판단한다. now를 주면(시험)
    그 시각에 이 함수 안에서 흐른 시간만 더한다."""
    track = track or U51
    live = now is None
    started = _time.monotonic()
    now = _ts(now)

    def current() -> pd.Timestamp:
        return _clock() if live else now + pd.Timedelta(seconds=_time.monotonic() - started)

    t = timing(now)
    uni: Mapping[str, str | None] | None = None
    meta: dict | None = None
    issues: list[str] = []
    folder, path = _picks(track), _ledger(track)
    recs = records(folder)
    record = recs.get(t["decision"])
    computed = None
    lock_now = now
    if record is None:
        try:
            uni, meta = track_universe(track, t, now)
            sessions, bars = _decision_bars(t, sorted(uni), now)
            computed = annotate(rank_signals(bars, sessions, uni), meta)
        except Exception as exc:   # 목록·캐시 쓰기·pandas 오류도 이 트랙 issue로(화면과 다른 트랙을 막지 않게)
            issues.append(str(exc) if isinstance(exc, SemiAccelError) else f"{type(exc).__name__}: {exc}")
        lock_now = current()   # 받기가 개장을 넘겼으면 쓰지 않고 'missed'
        if computed is not None:
            record, why = try_lock(computed, t, uni, lock_now, folder, track, meta)
            if why:
                issues.append(why)
            if record is not None:
                recs[t["decision"]] = record
    try:
        scored = score_pending(current(), folder, path, track)
    except SemiAccelError as exc:
        scored = {"issues": [f"채점용 시가를 받지 못했습니다: {exc}"], "entry_px": {}}
    issues += scored["issues"]
    done = ledger_rows(path)

    signal = None
    src = record or computed
    if src is not None:
        if record is not None:
            lock = {"state": "locked", "locked_at": record.get("locked_at")}
        elif lock_now < t["entry_open"]:
            lock = {"state": "pending", "locked_at": None}
            if meta is not None and meta.get("final") is False:
                lock["wait_until"] = meta["final_at"]   # 결정일 일봉 확정 뒤 잠근다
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
    book["missed"] = _missed(t, recs, lock_now, track.start)
    return {"rule": {"key": track.key, "name": track.name, "code": track.code, "label": track.label,
                     "universe_n": N_TOP if track.key == "n100" else len(UNIVERSE), "start": track.start,
                     "review_at": REVIEW_AT, "k": K, "ks": list(track.ks), "official": track.official},
            "generated_at": now.floor("s").isoformat(), "signal": signal, "holding": holding, "transition": trans,
            "paper": book, "research": research(track), "issue": " / ".join(issues) if issues else None}


TRACK_ORDER = ("n100", "u51")   # 공식 트랙이 맨 위 칸, 다음은 compare 칸(시험은 한 트랙만 돌리게 바꿔 끼운다)


def build(now=None) -> dict:
    """/api/semi-accel 계약 JSON: 공식 나스닥 상위 100 트랙이 맨 위 칸, 반도체 51 비교 트랙은 compare 칸(캐시 없이).
    공식 트랙을 먼저 잠근다(개장 직전에 받기가 길어져도 공식 기록이 먼저)."""
    main_key, *rest = TRACK_ORDER
    out, err = _guarded(TRACKS[main_key], now)
    issues = [out["issue"]] if out and out["issue"] else []
    compare = None
    for key in rest[:1]:
        comp, cerr = _guarded(TRACKS[key], now)
        label = TRACKS[key].label
        if comp is None:
            issues.append(f"{label} 비교: {cerr}")
            continue
        if comp["issue"]:
            issues.append(f"{label} 비교: {comp['issue']}")
        compare = {k: comp[k] for k in ("rule", "signal", "holding", "transition", "paper", "research")}
    if out is None:   # 비교 트랙은 위에서 이미 잠갔다. 공식 화면 자료가 없으니 오류로 올린다
        raise SemiAccelError(" / ".join([err] + issues))
    if compare is not None:
        out["compare"] = compare
    out["issue"] = " / ".join(issues) if issues else None
    return out


def _guarded(track: Track, now) -> tuple[dict | None, str | None]:
    """build_track을 부르되 기록·원장 읽기·쓰기 같은 예상 밖 오류는 (None, 문구)로 바꾼다(한 트랙 오류가 다른 트랙
    잠금을 막지 않게, 2026-12-19 검토)."""
    try:
        return build_track(track, now), None
    except Exception as exc:
        return None, f"{track.label}: {type(exc).__name__}: {exc}"


def _cache_key(t: dict, now) -> str:
    return f"{t['decision']}|{now >= t['entry_open']}|{now >= t['entry_open'] + SCORE_AFTER}"


def _cache_fresh(cached: dict, t: dict) -> bool:
    """캐시의 트랙별 잠금 상태가 지금 기록 파일과 같은지(다른 프로세스가 잠갔으면 다시 만든다)."""
    sigs = [cached.get("signal")] + ([(cached.get("compare") or {}).get("signal")] if len(TRACK_ORDER) > 1 else [])
    return all(sig and (sig["lock"]["state"] == "locked") == (_picks(TRACKS[key]) / f"{t['decision']}.json").exists()
               for key, sig in zip(TRACK_ORDER, sigs))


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
                    and _cache_fresh(cached, t)):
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


def _print_track(p: dict, top: int = 10) -> None:
    rule = p["rule"]
    print(f"{rule['name']} ({rule['code']}) | 유니버스 {rule['universe_n']}종목 | 시행 {rule['start']}")
    s = p["signal"]
    if s:
        print(f"결정 {s['decision_date']} → 매수 {s['entry_date']} 시가({s['entry_open_kst']}), "
              f"매도 {s['exit_date']} 시가({s['exit_open_kst']}) | 기록 {_STATE[s['lock']['state']]}"
              + (f" {s['lock']['locked_at']}" if s["lock"]["locked_at"] else ""))
        for r in s["ranking"][:top]:
            mark = "*" if r["rank"] <= K else " "
            dv = f" DV20 ${r['dv20_musd']:,.0f}M" if r.get("dv20_musd") is not None else ""
            print(f"{mark}{r['rank']:>2} {r['ticker']:<5} {r['sub'] or '':<12} S2 {r['s2']:+.4f} "
                  f"(최근 {r['s_recent']:+.4f}, 앞 {r['s_prior']:+.4f}) 2일 상대 {_pct(r['rel2d'])}, 2일 {_pct(r['ret2d'])}{dv}")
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
    if sm.get("k_cum"):
        print("같은 순위 상위 K 누적: " + ", ".join(f"상위 {k} {_pct(v)}" for k, v in sm["k_cum"].items()))
    for tr_ in p["paper"]["trades"][:5]:
        print(f"  {tr_['decision_date']} {tr_['status']:<7} {', '.join(tr_['tickers'])} 전략 {_pct(tr_['ret'])} EW {_pct(tr_['ew'])}"
              + (" (대체 청산 가격)" if tr_.get("exit_type") == "fallback" else ""))
    if p["paper"].get("missed"):
        print(f"놓친 결정일: {', '.join(p['paper']['missed'])}")


def print_report(p: dict) -> None:
    _print_track(p)
    if p.get("compare"):
        print("\n[비교] ", end="")
        _print_track(p["compare"], top=5)
    if p["issue"]:
        print(f"문제: {p['issue']}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="py -m desk semi-accel", description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="/api/semi-accel과 같은 JSON")
    parser.add_argument("--refresh", action="store_true", help="20분 캐시를 무시하고 다시 받기")
    parser.add_argument("--context", action="store_true", help="상위 20 회사 설명·최근 뉴스(표시 전용, §19.1)도 함께")
    args = parser.parse_args(argv)
    try:
        p = payload(force=args.refresh)
    except SemiAccelError as exc:
        print(f"가속 관찰 자료 미확인 ({exc})")
        return 1
    ctx = None
    if args.context and p.get("signal"):
        from . import accel_context
        ranked = [r["ticker"] for r in sorted(p["signal"]["ranking"], key=lambda r: r["rank"])]
        try:
            ctx = accel_context.payload(p["signal"]["decision_date"], ranked, force=args.refresh)
        except SemiAccelError as exc:
            print(f"회사 설명·뉴스 미확인 ({exc})")
    if args.json:
        from .common import clean
        print(json.dumps(clean({**p, "context": ctx} if ctx else p), ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print_report(p)
        if ctx:
            from .accel_context import print_context
            print_context(ctx)
    return int(p["issue"] is not None)
