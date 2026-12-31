"""'실험' 탭 — 연구에서 '더 지켜볼 것'으로 남은 매매 방법을 매일 자동으로 종이 기록한다(2026-12-25 사용자 "실험탭 하나 만들어서 다 기록에 넣어줘요").

왜: SOXS 지표 여섯 개의 승률이 12/10부터 급락했다. '승률이 낮아지면 SOXL판으로 바꾸기'는 연구에서 성적이 좋았지만 결과를 본 뒤에
찾은 규칙이라, 앞으로 쌓이는 날로만 판정한다. 주문 수량은 내지 않고 7종목 규칙·Pine 지표·가속 규칙에 영향을 주지 않는다.

실험 1(SOXS↔SOXL 갈아타기). 정본은 docs/desk_system.md §20.
- 거래: 지표 여섯 개의 SOXS판과 SOXL판(거울)을 1분봉에서 다시 만든다(desk/soxs_rules.py, 봉은 desk/soxs_tape.py).
- 판정: 정규장 종가까지 끝난 거래로 정하고 그날 20:00 ET(한국 아침)부터 새로 사는 것에만 쓴다. 든 거래는 원래 규칙대로 끝낸다.
- 자금: 지표마다 6분의 1, 매일 20:00 ET에 다시 맞춘다. 비용 0%. 지표마다 한도는 1이라 반대 판이 쓰고 남은 몫만 새로 산다.
- 본 기준은 알림 1분 뒤 체결 전부(lag1), 함께 보는 기준은 아스트라를 화면에 LONG이 뜬 것만 센다(shown).
- 계산은 연구 soxs_flow_20261225/code/switch.py·soxs_soxl_rebalance_20261225/code/study.py와 같다(시험이 숫자를 대조한다).

실험 2·3·4(나스닥 가속 급등 먼저 팔기 균등·1위 50%·1위 100%)는 desk/accel_early.py가 계산한다.

기록(data/derived/desk/experiments/):
- soxs_flow/decisions/<거래일>.json  그 거래일에 쓸 쪽. 시작 전에 한 번만 쓴다. 늦으면 late=true로 적고 계산은 이어 간다.
- soxs_flow/daily.jsonl              끝난 거래일의 방법별 수익. 덧붙이기만 한다.
- soxs_flow/trades.jsonl             START 뒤 들어가 끝난 거래. 덧붙이기만 한다.
- state.json                         화면용 사본(다시 만들 수 있음, Git 제외).
전체 계산을 두 번 해 결과가 같을 때만 쓴다(2026-12-26 이 PC의 메모리 불량으로 같은 계산이 다르게 나온 일이 있었다).
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import threading
import time
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, ledger, soxs_tape
from . import soxs_rules as rules
from .common import clean, read_cache, write_atomic, write_once
from .soxs_rules import MIN, RULES, session_start

SINCE = "2026-11-02"            # 거래를 다시 만드는 시작. 바꾸면 초반 거래가 달라지므로 고정한다
START = "2026-12-28"            # 기록 첫 거래일
REVIEW_AT = 60                  # 이만큼 쌓이면 유지·재검토를 본다
CUT, N = .45, 20                # 승률 문턱과 건수
CASES = ("lag1", "shown")
MAX_AGE = 60 * 60               # 화면을 열 때 이보다 오래된 계산이면 다시 한다(초)
RUN_LIMIT = 420                 # 별도 프로세스 한 번의 시간 한도(초)
SAME_RET = 2e-4                 # 적힌 수익과 같다고 보는 차이. Alpaca가 하루 뒤 봉을 정정해 거래 수익이 최대 0.008%p 달라졌다

ROOT_DIR = config.CACHE / "experiments"
FOLDER = config.record_dir(ROOT_DIR / "soxs_flow")
DECISIONS, DAILY, TRADES = FOLDER / "decisions", FOLDER / "daily.jsonl", FOLDER / "trades.jsonl"
STATE = config.record_dir(ROOT_DIR / "state.json")
ANALYSIS = config.ROOT / "data" / "derived" / "analysis"
REPORTS = ["data/derived/analysis/soxs_flow_20261225/report.md",
           "data/derived/analysis/soxs_soxl_rebalance_20261225/report.md"]


class ExperimentError(Exception):
    """화면에 그대로 보여 줄 한국어 오류."""


@dataclass(frozen=True)
class Arm:
    key: str
    group: str          # main / ref / gen24 / gen25
    name: str
    note: str
    source: tuple       # 연구 성적이 있는 CSV와 줄 이름


_F, _G = "soxs_flow_20261225/results/switch.csv", "soxs_soxl_rebalance_20261225/results/grid.csv"
_T = "soxs_flow_20261225/results/threshold.csv"
ARMS = (
    Arm("keep", "main", "지금 그대로", "늘 SOXS판", (_F, "SOXS판만(지금)")),
    Arm("flip", "main", "승률 45% 이하면 SOXL판", "최근 20건 승률이 45% 이하인 동안 SOXL판으로 산다", (_T, "뒤집기 20건 45%")),
    Arm("rest", "main", "승률 45% 이하면 쉬기", "같은 신호에 새로 사지 않는다", (_T, "쉬기 20건 45%")),
    Arm("long", "ref", "SOXL판만", "늘 SOXL판(비교용)", (_F, "SOXL판만")),
    Arm("sma20", "gen24", "SOXX 20일선", "SOXX 종가가 20일 평균 이상이면 SOXL판", (_F, "SOXX SMA20")),
    Arm("win20", "gen24", "승률 높은 쪽 20건", "두 판의 최근 20건 승률 중 높은 쪽", (_F, "승률 20건")),
    Arm("win30", "gen24", "승률 높은 쪽 30건", "두 판의 최근 30건 승률 중 높은 쪽", (_F, "승률 30건")),
    Arm("avg30", "gen24", "건당 수익 높은 쪽 30건", "두 판의 최근 30건 평균 수익 중 높은 쪽", (_F, "건당 30건")),
    Arm("dry10", "gen24", "10건 평균 손해면 쉬기", "SOXS판 최근 10건 평균이 0 이하면 쉰다", (_F, "쉬기 건당 10건")),
    Arm("dry20", "gen24", "20건 평균 손해면 쉬기", "SOXS판 최근 20건 평균이 0 이하면 쉰다", (_F, "쉬기 건당 20건")),
    Arm("scale", "gen25", "승률만큼 나누기", "20건 승률 65% 이상은 SOXS판, 35% 이하는 SOXL판, 사이는 비례해 나눈다", (_G, "A일 F2 20건")),
    Arm("fade", "gen25", "최근 거래에 무게", "10건마다 무게가 반이 되는 승률이 45% 이하면 SOXL판", (_G, "A일 F7 반감 10건 45%")),
    Arm("live", "gen25", "거래마다 바로 바꾸기", "승률 45% 규칙을 거래가 끝날 때마다 다시 본다", (_G, "A즉 F1 20건 45%")),
    Arm("hold", "gen25", "SOXL 그대로 보유", "승률 45% 이하인 동안 지표 없이 SOXL을 들고 간다", (_G, "C F1 20건 45%")),
)
KEYS = [a.key for a in ARMS]
GROUPS = {"main": "먼저 볼 세 가지", "ref": "비교", "gen24": "미리 정한 후보(24세대)", "gen25": "비중 옮기기 후보(25세대)"}
CRITERIA = [
    f"{START} 거래일에 새로 산 것부터 센다. 그 전 성적은 연구 값이라 판정에 쓰지 않는다.",
    f"{REVIEW_AT}거래일이 쌓이면 '지금 그대로'보다 누적이 높고, 가장 좋았던 한 주를 빼도 높으면 유지한다. 아니면 재검토한다.",
    "열네 줄 가운데 우연히 이긴 줄이 나올 수 있어, 유지가 나와도 규칙은 사용자가 정할 때만 바꾼다.",
]


# ── 신호 ─────────────────────────────────────────────────────────────────────

def book_of(trades: list[dict], case: str) -> list[dict]:
    """한 기준의 거래. 두 기준은 아스트라만 다르다. 같은 분이면 판 이름 순(연구와 같음)."""
    return sorted((q for q in trades if q["case"] == (case if q["rule"] == "astra" else "lag1")),
                  key=lambda q: (q["plan"], q["world"]))


class Past:
    """한 판에서 끝난 거래를 끝난 순서로. 실제로 샀는지와 상관없이 모두 센다."""

    def __init__(self, book: list[dict], world: str):
        self.done = sorted((q for q in book if q["world"] == world and q["exit"]), key=lambda q: (q["exit"], q["entry"], q["rule"]))
        self.at = [q["exit"] for q in self.done]
        self.ret = [q["ret"] for q in self.done]

    def last(self, t: int, n: int) -> list[float] | None:
        k = bisect_right(self.at, t)
        return self.ret[k - n:k] if k >= n else None

    def win(self, t: int, n: int) -> float | None:
        x = self.last(t, n)
        return None if x is None else sum(r > 0 for r in x) / n

    def avg(self, t: int, n: int) -> float | None:
        x = self.last(t, n)
        return None if x is None else float(np.mean(x))

    def faded(self, t: int, half: int) -> float | None:
        """half건마다 무게가 반으로 줄어드는 승률."""
        a = b = 0.
        k, q = bisect_right(self.at, t), .5 ** (1 / half)
        for r in self.ret[:k]:
            a, b = a * q + (r > 0), b * q + 1
        return a / b if k >= 2 * half else None


SOXS_SIDE, SOXL_SIDE, REST = (1., 0.), (0., 1.), (0., 0.)


def _low(x: float | None, cut: float = CUT) -> bool:
    return x is not None and x <= cut + 1e-9


def _higher(s, l):
    return SOXL_SIDE if s is not None and l is not None and l > s else SOXS_SIDE


def weights(S: Past, L: Past, t: int, above: bool | None) -> dict[str, tuple[float, float]]:
    """t까지 끝난 거래로 정한 방법별 (SOXS판 비중, SOXL판 비중). hold의 SOXL 몫은 지표 거래가 아니라 보유다."""
    low = _low(S.win(t, N))
    p = S.win(t, N)
    w = 1. if p is None else min(max((p - .35) / .30, 0.), 1.)
    flip = SOXL_SIDE if low else SOXS_SIDE
    return {
        "keep": SOXS_SIDE, "long": SOXL_SIDE, "flip": flip, "live": flip, "hold": flip, "rest": REST if low else SOXS_SIDE,
        "sma20": SOXL_SIDE if above else SOXS_SIDE,
        "win20": _higher(S.win(t, 20), L.win(t, 20)), "win30": _higher(S.win(t, 30), L.win(t, 30)),
        "avg30": _higher(S.avg(t, 30), L.avg(t, 30)),
        "dry10": REST if (S.avg(t, 10) or 0) <= 0 and S.avg(t, 10) is not None else SOXS_SIDE,
        "dry20": REST if (S.avg(t, 20) or 0) <= 0 and S.avg(t, 20) is not None else SOXS_SIDE,
        "scale": (w, 1 - w), "fade": SOXL_SIDE if _low(S.faded(t, 10)) else SOXS_SIDE,
    }


# ── 하루 수익 ──────────────────────────────────────────────────────────────────

def _slices(q: dict, ends: list[int], tape: pd.DataFrame, through: int) -> list[tuple[int, float]]:
    """거래 하나를 거래일(20:00 ET 평가)로 나눈 (거래일 번호, 수익)."""
    out, last, k = [], q["paid"], bisect_right(ends, q["entry"])
    stop = q["exit"] or through
    while k < len(ends) and ends[k] < stop:
        p = float(rules.mark(tape, ends[k]))
        out.append((k, p / last - 1))
        last, k = p, k + 1
    if k < len(ends):
        out.append((k, q["sold"] / last - 1))
    return out


def run(book: list[dict], parts: dict, first: int, days: list[str], daily: dict, live, hold=None):
    """한 방법의 거래일별 수익과 실제로 산 거래. daily[거래일] = 비중, live(거래) = 그때 비중(거래마다 바꾸는 방법만)."""
    val = {r: np.ones(len(days)) for r in RULES}
    carry = {r: np.zeros(len(days)) for r in RULES}
    until, used, taken = {}, {}, []
    for q in book:
        d, r, w = rules.session_of(q["entry"]), q["rule"], q["world"]
        if d < days[first] or d not in daily or q["plan"] < until.get((r, w), 0):
            continue
        s, l = live(q) if live else daily[d]
        size = s if w == "S" else 0. if hold is not None else l
        other = "L" if w == "S" else "S"
        z = min(size, 1 - (used[r, other] if q["plan"] < until.get((r, other), 0) else 0.))
        if z <= 1e-9:
            continue
        until[r, w], used[r, w] = q["exit"] or rules.NEVER, z
        taken.append(q)
        for n, (k, g) in enumerate(parts[id(q)]):
            val[r][k] *= 1 + z * g
            if n:
                carry[r][k] = max(carry[r][k], z)
    out = np.mean([val[r] for r in RULES], axis=0) - 1
    if hold is not None:
        off = np.array([1 - daily[d][0] if i >= first else 0. for i, d in enumerate(days)])
        out = out + np.mean([np.minimum(off, 1 - carry[r]) for r in RULES], axis=0) * hold
    return out, taken


def _days(first: str, through: int) -> list[str]:
    """first부터 through까지 시작한 거래일."""
    out, day = [], first
    while session_start(day) < through:
        out.append(day)
        day = config.market_calendar().next_session(day).date().isoformat()
    return out


def _asof(day: str) -> int:
    """거래일 day의 판정 시각: 앞 거래일 정규장 종가."""
    cal = config.market_calendar()
    return cal.session_close(cal.previous_session(day)).value


def closes_of(bars: pd.DataFrame, through: int) -> pd.Series:
    """SOXX 정규장 종가(마감 봉의 시가). 마감 봉이 끝난 날만."""
    m, out = rules._Tape(bars, "SOXX", through), {}
    for day in config.market_calendar().sessions_in_range(rules.session_of(int(bars.t.iloc[0])), rules.session_of(through)):
        z = config.market_calendar().session_close(day).value
        if z + MIN <= through:
            out[day.date().isoformat()] = m.closing(z)
    return pd.Series(out)


def decide(books: dict, soxx: pd.Series, day: str) -> dict:
    """거래일 day에 쓸 비중(기준마다)과 그 근거."""
    t = _asof(day)
    before = config.market_calendar().previous_session(day).date().isoformat()
    c = soxx.loc[:before]
    if len(c) < 20 or c.index[-1] != before:
        raise ExperimentError(f"{before} SOXX 종가가 아직 없습니다")
    sma = float(c.iloc[-20:].mean())
    out = dict(session=day, asof=before, soxx=float(c.iloc[-1]), sma20=sma, weights={}, rates={})
    for case, (S, L) in books.items():
        out["weights"][case] = {k: list(v) for k, v in weights(S, L, t, bool(c.iloc[-1] >= sma)).items()}
        out["rates"][case] = {name: {str(n): dict(win=p.win(t, n), avg=p.avg(t, n)) for n in (10, 20, 30)} for name, p in (("S", S), ("L", L))}
    return out


def arms_daily(trades: list[dict], bars: dict, first: str, through: int, decisions: dict, case: str) -> dict:
    """{방법: (끝난 거래일별 수익, 산 거래)}와 거래일. decisions[거래일]의 비중을 그대로 쓴다."""
    book = book_of(trades, case)
    days = _days(first, through)
    ends = [soxs_tape.day_end(d) for d in days]
    tape = {"S": bars["SOXS"], "L": bars["SOXL"]}
    parts = {id(q): _slices(q, ends, tape[q["world"]], through) for q in book if q["entry"] >= session_start(first)}
    S, L = Past(book, "S"), Past(book, "L")
    edge = np.array([session_start(first)] + [min(e, through) for e in ends])
    px = rules.mark(bars["SOXL"], edge)
    if first == START:                  # 기록 첫날의 SOXL 보유는 시작 뒤 첫 봉에 산다. 앞 거래일 끝 가격은 이미 지나가 살 수 없었다
        i = int(bars["SOXL"].t.searchsorted(edge[0]))
        if i < len(bars["SOXL"]):
            px[0] = bars["SOXL"].o.iloc[i]
    hold = px[1:] / px[:-1] - 1
    out = {}
    for k in KEYS:
        daily = {d: decisions[d]["weights"][case][k] for d in days if d in decisions}
        now = (lambda q: weights(S, L, q["plan"], None)["live"]) if k == "live" else None
        out[k] = run(book, parts, 0, days, daily, now, hold if k == "hold" else None)
    return dict(days=days, ends=ends, arms=out)


# ── 성적 ─────────────────────────────────────────────────────────────────────

def _cum(r) -> float:
    return float(np.prod(1 + np.asarray(r, float)) - 1)


def _drawdown(r) -> float:
    v = np.r_[1., np.cumprod(1 + np.asarray(r, float))]
    return float((v / np.maximum.accumulate(v) - 1).min())


def _without_best_week(days: list[str], a, b) -> float | None:
    """가장 많이 벌어 준 한 주를 뺀 뒤의 누적 차이(a − b)."""
    week = pd.to_datetime(days).to_period("W-FRI").astype(str).to_numpy()
    a, b = np.asarray(a, float), np.asarray(b, float)
    return min((_cum(a[week != w]) - _cum(b[week != w]) for w in set(week)), default=None)


def verdict(n: int, gap: float, trimmed: float | None) -> str:
    if n < REVIEW_AT:
        return "쌓는 중"
    return "유지" if gap > 0 and trimmed is not None and trimmed > 0 else "재검토"


def summary(rows: list[dict], case: str) -> dict:
    """원장의 날짜로 방법별 성적. 판정은 REVIEW_AT째 날에 한 번 정하고 뒤에 바꾸지 않는다."""
    days = [r["session"] for r in rows]
    keep = [r["ret"][case]["keep"] for r in rows]
    out = {}
    for k in KEYS:
        x = [r["ret"][case][k] for r in rows]
        head = slice(0, REVIEW_AT)
        trimmed = _without_best_week(days, x, keep)
        out[k] = dict(cum=_cum(x), drawdown=_drawdown(x), gap=_cum(x) - _cum(keep), trimmed=trimmed,
                      verdict="기준" if k == "keep" else verdict(len(x), _cum(x[head]) - _cum(keep[head]),
                                                              _without_best_week(days[head], x[head], keep[head])))
    return out


def research() -> dict:
    """연구 때 성적(7월 이후·11월 이후·12월). 화면에 참고로만 싣는다."""
    out, tables = {}, {}
    for a in ARMS:
        path, name = a.source
        if path not in tables:
            with (ANALYSIS / path).open(encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
            tables[path] = {r[0]: dict(zip(rows[0], r)) for r in rows[1:]}
        row = tables[path].get(name)
        out[a.key] = None if row is None else {k: float(row[c]) for k, c in (("jul", "7월 이후"), ("nov", "11월 이후"), ("dec", "12월"))}
    return out


# ── 한 번 계산 ─────────────────────────────────────────────────────────────────

def _iso(t: int) -> str | None:
    return pd.Timestamp(t, tz="UTC").tz_convert(config.KST).isoformat(timespec="minutes") if t else None


def rules_sha() -> str:
    text = Path(rules.__file__).read_text(encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def locked() -> dict[str, dict]:
    folder = DECISIONS if DECISIONS.exists() else config.real_record(DECISIONS)
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("????-??-??.json"))}


def _round(x, n=8):
    if isinstance(x, dict):
        return {k: _round(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, n) for v in x]
    return round(float(x), n) if isinstance(x, (float, np.floating)) else x


def compute(now=None) -> dict:
    """봉을 이어 거래·판정·거래일별 수익까지 한 번 계산한다. 아무것도 적지 않는다(하루치 봉 파일만 예외)."""
    tape = soxs_tape.load(now)
    bars, through = tape["bars"], tape["through"]
    trades = rules.play(bars, session_start(SINCE), through)
    books = {c: tuple(Past(book_of(trades, c), w) for w in "SL") for c in CASES}
    soxx = closes_of(bars["SOXX"], through)
    fresh, day = {}, START
    while _asof(day) + MIN <= through:
        fresh[day] = _round(decide(books, soxx, day))
        day = config.market_calendar().next_session(day).date().isoformat()
    old = locked()
    use = {d: old.get(d, v) for d, v in fresh.items()}
    days, done, daily = [], [], []
    if session_start(START) < through:
        by = {c: arms_daily(trades, bars, START, through, use, c) for c in CASES}
        days, ends = by["lag1"]["days"], by["lag1"]["ends"]
        for i, d in enumerate(days):
            if ends[i] <= through:
                daily.append(dict(session=d, ret=_round({c: {k: by[c]["arms"][k][0][i] for k in KEYS} for c in CASES})))
        taken = {c: {k: [_trade_key(q) for q in by[c]["arms"][k][1]] for k in KEYS} for c in CASES}
    else:
        taken = {c: {k: [] for k in KEYS} for c in CASES}
    done = [_line(q) for q in trades if q["exit"] and q["entry"] >= session_start(START)]
    from . import exp_trend
    return dict(trend=exp_trend.compute(trades, bars, through, use), through=through, issues=tape["issues"], decisions=fresh, daily=daily, trades=done, taken=taken,
                view=_view(trades, books, through))


def _trade_key(q: dict) -> str:
    return f"{q['case']}|{q['world']}|{q['rule']}|{_iso(q['entry'])}"


def _line(q: dict) -> dict:
    return dict(key=_trade_key(q), case=q["case"], world=q["world"], rule=q["rule"], plan=_iso(q["plan"]), entry=_iso(q["entry"]),
                exit=_iso(q["exit"]), paid=round(q["paid"], 4), sold=round(q["sold"], 4), why=q["why"], ret=round(q["ret"], 6))


def _view(trades: list[dict], books: dict, through: int) -> dict:
    """화면에만 쓰는 값: 승률 추이, 지표별 최근 승률, 열린 거래, 최근 거래."""
    lag = book_of(trades, "lag1")
    trend = []
    for day in config.market_calendar().sessions_in_range(SINCE, rules.session_of(through)):
        t = config.market_calendar().session_close(day).value
        if t + MIN <= through:
            trend.append(dict(day=day.date().isoformat(), S=books["lag1"][0].win(t, N), L=books["lag1"][1].win(t, N), shown=books["shown"][0].win(t, N)))
    per = []
    for r in RULES:
        row = dict(rule=r, name=rules.NAMES[r])
        for w in "SL":
            x = [q["ret"] for q in Past([q for q in lag if q["rule"] == r], w).done][-10:]
            row[w] = dict(n=len(x), win=sum(v > 0 for v in x) / len(x) if x else None, avg=float(np.mean(x)) if x else None)
        per.append(row)
    ended = sorted((q for q in lag if q["exit"]), key=lambda q: -q["exit"])[:24]
    return _round(dict(trend=trend, rules=per, open=[_line(q) for q in lag if not q["exit"]], recent=[_line(q) for q in ended]))


# ── 기록 ─────────────────────────────────────────────────────────────────────

def _now(now=None) -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)


def five(now=None):
    from . import accel_five
    try:
        return accel_five.payload(now)
    except Exception as exc:
        return {"issue": f"실험 5 확인 보류 · {exc}"}


def market():
    """기존 실험의 판정·수익과 분리한 방향별 참고 자료."""
    try:
        from . import accel_market
        return accel_market.payload()
    except Exception as exc:
        return {"issue": f"시장 방향 확인 보류 · {type(exc).__name__}"}


def record(now=None) -> dict:
    """두 번 계산해 같을 때만 판정·수익·거래를 적고 화면용 사본을 만든다. {ok, issues, added}"""
    notes = []
    early = _early(now, notes)          # 실험 1이 실패해도 실험 2 원장은 쌓이게 먼저 한다
    if now is None:
        five()  # 기존 예약 실행에서도 개장 전 모의 진입을 한 번만 잠근다.
    direction = market() if now is None else None
    at = _now(now)                      # 두 계산이 같은 분까지의 봉을 쓰게 시각을 한 번만 정한다
    x, y = compute(at), compute(at)
    if (x["through"], x["issues"]) != (y["through"], y["issues"]):
        raise ExperimentError("1분봉을 두 번 받은 결과가 달라 이번에는 적지 않았습니다. 다음 실행에서 다시 합니다")
    if json.dumps(clean(x), sort_keys=True) != json.dumps(clean(y), sort_keys=True):
        raise ExperimentError("같은 계산을 두 번 했는데 결과가 달라 적지 않았습니다. 컴퓨터 메모리를 점검하세요")
    x["market"] = direction
    with ledger.exclusive(STATE):       # 예약 실행과 화면의 다시 계산이 겹쳐도 한 번에 하나만 적는다
        return _write(x, early, notes, now)


def _write(x: dict, early: dict | None, notes: list[str], now) -> dict:
    issues, added, sha = list(x["issues"]), dict(decisions=0, daily=0, trades=0), rules_sha()
    for day, d in x["decisions"].items():
        late = _now(now).value >= session_start(day)
        added["decisions"] += write_once(DECISIONS / f"{day}.json",
                                         clean({**d, "decided_at": _now(now).tz_convert(config.KST).isoformat(timespec="seconds"), "late": late, "rules_sha": sha}))
    held = locked()
    changed = [d for d, v in x["decisions"].items() if d in held and held[d]["weights"] != v["weights"]]
    if changed:
        issues.append(f"{changed[-1]} 판정이 다시 계산한 값과 다릅니다(잠근 값을 씁니다, 모두 {len(changed)}일)")
    for path, key, rows, value in ((DAILY, "session", x["daily"], "ret"), (TRADES, "key", x["trades"], "ret")):
        old = {r[key]: r[value] for r in ledger.read(path)}
        drift = sum(k in old and not _same(old[k], r[value]) for r in rows for k in [r[key]])
        if drift:
            issues.append(f"{'거래일 수익' if key == 'session' else '끝난 거래'} {drift}건이 다시 계산한 값과 다릅니다(적힌 값을 씁니다)")
        extra = {"late": None} if key == "session" else {}
        new = [{**r, **{k: held[r[key]]["late"] for k in extra}} for r in rows if r[key] not in old]
        added["daily" if key == "session" else "trades"] = ledger.append(path, new, key)["added"]
    from . import exp_trend
    x["trend_paper"] = exp_trend.store(x["trend"], held, issues, now)
    issues += notes
    write_atomic(STATE, clean(_state(x, held, issues, early, now)))
    return dict(ok=not issues, issues=issues, added=added)


def _same(a, b) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return abs(a - b) < SAME_RET


def _early(now, issues: list[str]) -> dict | None:
    """실험 2~4. 실패해도 실험 1은 이어 간다."""
    from . import accel_early
    try:
        got = accel_early.update(now)
        issues += got["issues"]
        if got["drift"]:
            issues.append(f"급등 먼저 팔기 {got['drift']}건이 다시 계산한 값과 다릅니다(적힌 값을 씁니다)")
        out = accel_early.payload(now)
        issues += out.pop("issues")
        return out
    except Exception as exc:                # 화면에 그대로 알린다
        issues.append(f"급등 먼저 팔기를 계산하지 못했습니다: {type(exc).__name__}: {exc}")
        return None


def _state(x: dict, held: dict, issues: list[str], early: dict | None, now) -> dict:
    rows = list({r["session"]: r for r in reversed(ledger.read(DAILY))}.values())[::-1]      # 같은 날이 두 줄이면 첫 줄만 센다
    taken = {r["key"]: r for r in ledger.read(TRADES)}
    score = {c: summary(rows, c) for c in CASES}
    for c in CASES:
        for k in KEYS:
            got = [taken[t]["ret"] for t in x["taken"][c][k] if t in taken]
            score[c][k].update(trades=len(got), win=sum(r > 0 for r in got) / len(got) if got else None)
    latest = held[max(held)] if held else None
    return dict(computed_at=_now(now).tz_convert(config.KST).isoformat(timespec="seconds"), through=_iso(x["through"]),
                start=START, base_day=config.market_calendar().previous_session(START).date().isoformat(), review_at=REVIEW_AT, issues=issues, criteria=CRITERIA, reports=REPORTS,
                groups=GROUPS, arms=[dict(key=a.key, group=a.group, name=a.name, note=a.note) for a in ARMS], research=research(),
                decision=latest and {**latest, "start_kst": _iso(session_start(latest["session"])), "end_kst": _iso(soxs_tape.day_end(latest["session"]))},
                history=[dict(session=d, late=v["late"], flip=v["weights"]["lag1"]["flip"], win=v["rates"]["lag1"]["S"]["20"]["win"])
                         for d, v in sorted(held.items())][-30:],
                market=x.get("market"), days=[r["session"] for r in rows], late=sum(bool(r.get("late")) for r in rows),
                curves={c: {k: [r["ret"][c][k] for r in rows] for k in KEYS} for c in CASES}, score=score, early=early, trend_paper=x.get("trend_paper"), **x["view"])


# ── 화면·예약 실행 ──────────────────────────────────────────────────────────────

_LOCK = threading.Lock()


def spawn(tries: int = 2) -> tuple[bool, str | None]:
    """기록을 별도 프로세스에서 한다. 계산이 죽어도 서버와 브리핑은 계속 돌게 하려는 것이다."""
    text = None
    for _ in range(tries):
        try:
            p = subprocess.run([sys.executable, "-X", "utf8", "-m", "desk", "exp", "--record"], cwd=config.ROOT, capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=RUN_LIMIT)
        except subprocess.TimeoutExpired:
            text = f"계산이 {RUN_LIMIT}초 안에 끝나지 않았습니다"
            continue
        lines = (p.stdout + p.stderr).strip().splitlines()
        if p.returncode in (0, 3):      # 3: 적었지만 살필 것이 있음
            return p.returncode == 0, None if p.returncode == 0 else lines[-1]
        text = lines[-1] if lines else f"계산 프로세스가 비정상 종료했습니다({p.returncode})"
    return False, text


def payload(force: bool = False) -> dict:
    """저장된 계산. 한 시간이 지났거나 force면 다시 계산한다."""
    with _LOCK:
        state, problem = read_cache(STATE), None
        old = state is None or (datetime.now(config.KST) - datetime.fromisoformat(state["computed_at"])).total_seconds() > MAX_AGE
        early = (state or {}).get("early") or {}
        single = early.get("single_t1")
        if (force or old or not state.get("trend_paper") or (early and not {"half_t1", "single_t1", "coverage"} <= early.keys())
                or (single and "planned_n" not in single["summary"])):
            ok, problem = spawn(1)
            state = read_cache(STATE) or state
        if state is None:
            raise ExperimentError(problem or "아직 계산한 기록이 없습니다")
        if problem and problem not in state["issues"]:
            state["issues"] = [*state["issues"], problem]
    return dict(state, five=five(), market=market())


def print_report(s: dict) -> None:
    d = s["decision"]
    side = {(1., 0.): "SOXS판", (0., 1.): "SOXL판", (0., 0.): "쉬기"}
    print(f"실험 1 SOXS↔SOXL 갈아타기 — {s['start']}부터 {len(s['days'])}거래일, 계산 {s['computed_at']}")
    if d:
        p = d["rates"]["lag1"]
        print(f"{d['session']} 판정({'늦게 적음' if d['late'] else '시작 전 잠금'}): 최근 20건 승률 SOXS판 {p['S']['20']['win']:.0%}, SOXL판 {p['L']['20']['win']:.0%}")
    if s.get("trend_paper"):
        from . import exp_trend
        exp_trend.report(s["trend_paper"])
    for a in s["arms"]:
        r, w = s["score"]["lag1"][a["key"]], d and tuple(d["weights"]["lag1"][a["key"]])
        now = "SOXL 보유" if a["key"] == "hold" and w == (0., 1.) else side.get(w, w and f"SOXS {w[0]:.0%}·SOXL {w[1]:.0%}")
        print(f"  {a['name']:<16} 지금 {now}  누적 {r['cum']:+.1%}  차이 {r['gap'] * 100:+.1f}%p  {r['trades']}건  {r['verdict']}")
    if s["early"]:
        e = s["early"]["summary"]
        print(f"실험 2 급등 종목 먼저 팔기 — {e['n']}진입일, 공식과 차이 합 {e['sum_diff_pp']:+.1f}%p, {e['verdict']}")
        for key, note in (("missing", "잠금 누락"), ("overdue", "채점 지연"), ("unplanned", "비율 사후 확인")):
            days = s["early"].get("coverage", {}).get(key)
            if days:
                print(f"  {note} {len(days)}일 · {', '.join(days)}")
        for key, num, label in (("half_t1", 3, "1위 50% / 2·3위 각 25%"), ("single_t1", 4, "1위 100%")):
            if not s["early"].get(key):
                continue
            m = s["early"][key]["summary"]
            print(f"실험 {num} 급등 먼저 팔기 · {label} — {m['n']}진입일, 관찰")
            if m["n"]:
                print(f"  누적 {m['cum']:+.2%} · 균등 조기 매도 대비 {m['gap_pp']:+.2f}%p · 공식 대비 {m['base_gap_pp']:+.2f}%p")
                if "cum_hold" in m:
                    print(f"  같은 비중 다음 시가까지 {m['cum_hold']:+.2%} · 조기 매도 차이 {m['timing_pp']:+.2f}%p · 최대 낙폭 {m['mdd']:.2%} · 비율 사전 잠금 {m['planned_n']}일")
                print("  누적 기여도", " · ".join(f"{p['ticker']} {p['contribution_pp']:+.2f}%p" for p in m["contributions"]))
    v = s.get("five")
    if v and "issue" not in v:
        r = v["rows"][0]
        print(f"실험 5 1위 100% · 프리장 조건부 + 23분 — {r['entry']} {r.get('ticker', '')} {r['status']} {r.get('note', '')}")
        print(f"  채점 {v['n']}/40일 · 장전 {v['pre']}일" + (
            f" · 누적 {v['cum']:+.2%} · 시가+23분 {v['open']:+.2%} · 최대 낙폭 {v['mdd']:.2%}" if v['n'] else ""))
    elif v:
        print(v["issue"])
    if s.get("market"):
        from . import accel_market
        accel_market.print_report(s["market"])
    for i in s["issues"]:
        print("  확인:", i)


def main(argv: list[str]) -> int:
    if "--market" in argv:
        from . import accel_market
        data = market()
        if "--json" in argv:
            print(json.dumps(clean(data), ensure_ascii=False, indent=1))
        else:
            accel_market.print_report(data)
        return 1 if data.get("issue") or data.get("issues") else 0
    if "--record" in argv:
        started = time.time()
        try:
            r = record()
        except (ExperimentError, soxs_tape.TapeError, ValueError, TimeoutError) as exc:
            print(f"실험 기록 실패: {exc}")
            return 1
        print(f"실험 기록: 판정 {r['added']['decisions']}·거래일 {r['added']['daily']}·거래 {r['added']['trades']} 추가 ({time.time() - started:.0f}초)")
        if r["issues"]:
            print(" / ".join(r["issues"]))
        return 0 if r["ok"] else 3
    try:
        s = payload(force="--refresh" in argv)
    except ExperimentError as exc:
        print(exc)
        return 1
    print(json.dumps(s, ensure_ascii=False, indent=1)) if "--json" in argv else print_report(s)
    return 0
