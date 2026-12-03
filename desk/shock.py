"""뉴스 충격 종이 기록 (docs/desk_system.md §13.8).

테마 악재·호재 뉴스를 가격 반응을 보기 전에 원장에 잠그고, 기록 시각의 조건(테마 대용 50일선, VIX,
SPY 50일선)과 함께 1·2·3거래일 뒤 결과를 채점한다. 근거 연구는
data/derived/analysis/news_shock_short_20261203/README.md다. 1~3일 숏 자체는 기각됐고, 사후 후보
'테마 대용이 50일선 아래 & 시장 평온(VIX < 20 또는 SPY ≥ 50일선)'을 앞으로의 기록으로만 확인한다.

    py -m desk shock check            # 시세 수신 점검(클라우드 Yahoo 차단 확인)
    py -m desk shock add <JSON>       # {"events": [...]} 기록(기록 시각·조건·해시를 이 명령이 붙임)
    py -m desk shock fill             # 시세가 막혀 비어 있던 조건을 그 기록 시각 기준으로 채움(별도 해시)
    py -m desk shock report [--days N] [--json]   # 끝난 채점은 shock_scores.json에 고정
    py -m desk shock show | validate
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from . import config
from .common import clean, write_atomic
from .config import market_calendar

LEDGER = config.ROOT / "data" / "news_evidence" / "shock_paper.json"
SCORES = config.ROOT / "data" / "news_evidence" / "shock_scores.json"
NY = "America/New_York"

# Theme -> proxy basket (1x short is scored on it) and the best listed inverse ETF (3x if any, else 2x),
# fixed in the research (v2_lev.py, names checked 2026-12-04). OTHER takes the event's other_proxy.
THEMES = {
    "SEMIS": {"proxy": ["SOXX"], "inverse": ["SOXS"]},
    "MEMORY": {"proxy": ["MU"], "inverse": ["SOXS"]},
    "AI_BIGTECH": {"proxy": ["QQQ"], "inverse": ["SQQQ"]},
    "SOFTWARE": {"proxy": ["IGV"], "inverse": ["TECS"]},
    "AI_INFRA": {"proxy": ["CRWV", "ORCL", "NBIS"], "inverse": ["CORD"]},
    "CRYPTO": {"proxy": ["IBIT"], "inverse": ["SBIT"]},
    "QUANTUM": {"proxy": ["IONQ", "RGTI", "QBTS"], "inverse": ["IONZ", "RGTZ", "QBTZ"]},
    "AI_POWER": {"proxy": ["OKLO", "CEG", "VST"], "inverse": []},
    "BROAD_MARKET": {"proxy": ["SPY"], "inverse": ["SPXU"]},
    "EV_TSLA": {"proxy": ["TSLA"], "inverse": ["TSLZ"]},
    "OTHER": {"proxy": [], "inverse": []},
}
EVENT_TYPES = {"policy_regulation", "export_control_trade", "corporate_announcement", "research_technology",
               "security_incident", "financing_credit", "macro_central_bank", "geopolitical", "notable_figure",
               "competitive_disruption", "legal", "other"}
REQUIRED = ("id", "direction", "theme", "event_type", "headline", "summary", "first_public_utc", "time_precision",
            "et_date", "source_name", "source_url", "severity", "ex_ante_rationale", "price_reaction_in_sources")
OPTIONAL = ("other_proxy", "company_ticker", "secondary_themes", "related_to", "timestamp_evidence", "confidence", "note")
LOCKED = ("recorded_at", "entry_after_utc", "conditions", "conditions_pub", "sha256")
LOCKED_OPTIONAL = ("conditions_error", "conditions_pub_error")
COND_KINDS = ("conditions", "conditions_pub")
HOLDS = (1, 2, 3)
COST = 0.001           # round trip, as in the research
LAG = timedelta(minutes=10)
CLOSE_GRACE = timedelta(minutes=15)   # a daily bar counts once the regular session closed this long ago
SMA = 50
VIX_CALM = 20.0
VIX_STALE_DAYS = 4
BAD_PRINT = 0.08
LOCK_STALE_SEC = 15 * 60
PARTIAL_DAYS = 14      # still not fully scored this long after entry (e.g. a delisted inverse): freeze what exists
STALE_DAYS = 120       # never scored this long after entry (prices blocked throughout): freeze as empty
REVIEW_N = 20          # candidate events with a 3-day result before the user reviews (§13.8)
TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


class ShockError(ValueError):
    pass


# ---------------------------------------------------------------- validation and ledger
def digest(obj: dict) -> str:
    body = {k: v for k, v in obj.items() if k != "sha256"}
    text = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _utc(text: str, where: str) -> datetime:
    s = str(text).strip()
    if s[-1:] in ("Z", "z"):
        s = s[:-1] + "+00:00"
    try:
        t = datetime.fromisoformat(s)
    except ValueError as exc:
        raise ShockError(f"{where}: 시각 형식 오류 {text!r}") from exc
    if t.tzinfo is None:
        raise ShockError(f"{where}: 시간대가 없는 시각 {text!r}")
    return t.astimezone(timezone.utc)


def norm_url(url: str) -> str:
    """Duplicate key for a source: scheme+host lower-cased, no query/fragment, no trailing slash."""
    u = urlsplit(str(url).strip())
    return f"{u.scheme.lower()}://{u.netloc.lower()}{u.path.rstrip('/')}"


def proxies(ev: dict) -> list[str]:
    if ev["theme"] == "OTHER":
        return [ev["other_proxy"].strip().upper()]
    return list(THEMES[ev["theme"]]["proxy"])


def validate_event(ev: dict, locked: bool = True) -> None:
    where = f"사건 {ev.get('id', '?')}"
    allowed = set(REQUIRED) | set(OPTIONAL) | (set(LOCKED) | set(LOCKED_OPTIONAL) if locked else set())
    unknown = sorted(set(ev) - allowed)
    if unknown:
        raise ShockError(f"{where}: 모르는 필드 {unknown}")
    missing = [k for k in REQUIRED + (LOCKED if locked else ()) if k not in ev]
    if missing:
        raise ShockError(f"{where}: 필드 없음 {missing}")
    if not isinstance(ev["id"], str) or not re.fullmatch(r"[A-Za-z0-9_\-]{3,60}", ev["id"]):
        raise ShockError(f"{where}: id는 영문·숫자·_·- 3~60자")
    if ev["direction"] not in ("negative", "positive"):
        raise ShockError(f"{where}: direction은 negative/positive")
    if ev["theme"] not in THEMES:
        raise ShockError(f"{where}: 테마 {ev['theme']} 없음 ({', '.join(THEMES)})")
    if ev["theme"] == "OTHER" and not (isinstance(ev.get("other_proxy"), str)
                                       and TICKER_RE.match(ev["other_proxy"].strip().upper())):
        raise ShockError(f"{where}: OTHER는 미국 상장 대용 종목 other_proxy(문자열)가 필요")
    if ev["event_type"] not in EVENT_TYPES:
        raise ShockError(f"{where}: event_type {ev['event_type']} 없음")
    if ev["time_precision"] not in ("exact", "hour", "date_only"):
        raise ShockError(f"{where}: time_precision은 exact/hour/date_only")
    if not isinstance(ev["severity"], int) or isinstance(ev["severity"], bool) or not 3 <= ev["severity"] <= 5:
        raise ShockError(f"{where}: severity는 3~5 정수")
    if not isinstance(ev["source_url"], str) or not ev["source_url"].startswith("https://"):
        raise ShockError(f"{where}: source_url은 https")
    if not isinstance(ev["price_reaction_in_sources"], bool):
        raise ShockError(f"{where}: price_reaction_in_sources는 true/false")
    for k in ("headline", "summary", "source_name", "ex_ante_rationale"):
        if not isinstance(ev[k], str) or not ev[k].strip():
            raise ShockError(f"{where}: {k} 비어 있음")
    try:
        et_day = date.fromisoformat(str(ev["et_date"]))
    except ValueError as exc:
        raise ShockError(f"{where}: et_date는 실제 날짜 YYYY-MM-DD") from exc
    pub = _utc(ev["first_public_utc"], where)
    if ev["time_precision"] != "date_only" and pd.Timestamp(pub).tz_convert(NY).date() != et_day:
        raise ShockError(f"{where}: et_date {et_day}가 공개 시각의 뉴욕 날짜와 다름")
    if locked:
        rec = _utc(ev["recorded_at"], where)
        if ev["time_precision"] != "date_only" and pub > rec + timedelta(minutes=5):
            raise ShockError(f"{where}: 공개 시각이 기록 시각보다 늦음")
        if _utc(ev["entry_after_utc"], where) < rec:
            raise ShockError(f"{where}: 진입 기준 시각이 기록 시각보다 이름")
        for k in COND_KINDS:
            if ev[k] is not None and not isinstance(ev[k], dict):
                raise ShockError(f"{where}: {k} 형식 오류")
        if ev["sha256"] != digest(ev):
            raise ShockError(f"{where}: 해시 불일치(기록 뒤 수정됨)")


def validate(data: dict) -> None:
    if not isinstance(data, dict) or not isinstance(data.get("events"), list):
        raise ShockError("원장 형식: {'version': 1, 'events': [...], 'fills': [...]}")
    seen = set()
    for ev in data["events"]:
        validate_event(ev, locked=True)
        if ev["id"] in seen:
            raise ShockError(f"중복 id {ev['id']}")
        seen.add(ev["id"])
    keys = set()
    for f in data.get("fills", []):
        if set(f) != {"id", "kind", "computed_at", "value", "sha256"} or f["kind"] not in COND_KINDS:
            raise ShockError(f"채움 기록 형식 오류 {f.get('id')}")
        if f["id"] not in seen or (f["id"], f["kind"]) in keys or f["sha256"] != digest(f):
            raise ShockError(f"채움 기록 {f['id']}/{f['kind']}: 사건 없음·중복·해시 불일치")
        keys.add((f["id"], f["kind"]))


def read_ledger(path: Path | None = None) -> dict:
    path = Path(path or LEDGER)
    if not path.exists():
        return {"version": 1, "events": [], "fills": []}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    data.setdefault("fills", [])
    validate(data)
    return data


def effective(data: dict, ev: dict, kind: str = "conditions") -> dict | None:
    """Locked conditions, or the later fill computed as of the same moment (no look-ahead)."""
    if ev.get(kind) is not None:
        return ev[kind]
    for f in data.get("fills", []):
        if f["id"] == ev["id"] and f["kind"] == kind:
            return f["value"]
    return None


class _Lock:
    """Exclusive ledger lock with the owner's pid/time; a lock older than LOCK_STALE_SEC is broken."""

    def __init__(self, path: Path):
        self.path = Path(path).with_suffix(".lock")

    def __enter__(self):
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()} {time.time():.0f}".encode())
                os.close(fd)
                return self
            except FileExistsError:
                try:
                    age = time.time() - self.path.stat().st_mtime
                except FileNotFoundError:
                    continue
                if age < LOCK_STALE_SEC:
                    raise ShockError("다른 기록 작업이 진행 중입니다") from None
                self.path.unlink(missing_ok=True)
        raise ShockError("기록 잠금을 얻지 못했습니다")

    def __exit__(self, *exc):
        self.path.unlink(missing_ok=True)


# ---------------------------------------------------------------- prices (injectable for tests)
def _yf_daily(tickers: list[str], start: str) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out = {}
    for t in tickers:
        try:
            d = yf.Ticker(t).history(start=start, auto_adjust=True)
        except Exception:  # one ticker failing leaves the others
            continue
        if d is not None and not d.empty:
            d.index = pd.DatetimeIndex(d.index.tz_localize(None) if d.index.tz is not None else d.index).normalize()
            out[t] = d[["Open", "High", "Low", "Close"]]
    return out


def _yf_hourly(tickers: list[str], start: str) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out = {}
    for t in tickers:
        try:
            h = yf.Ticker(t).history(start=start, interval="1h", prepost=True, auto_adjust=False)
        except Exception:
            continue
        if h is not None and not h.empty:
            h.index = h.index.tz_convert("UTC")
            out[t] = h[["Open", "High", "Low", "Close"]]
    return out


def sessions(start: str, end: str) -> pd.DataFrame:
    """XNYS sessions with UTC open/close (index = session date, naive)."""
    sch = market_calendar().schedule.loc[start:end]
    out = pd.DataFrame({"open": pd.DatetimeIndex(sch["open"]).tz_convert("UTC"),
                        "close": pd.DatetimeIndex(sch["close"]).tz_convert("UTC")})
    out.index = pd.DatetimeIndex(sch.index).tz_localize(None).normalize()
    return out


def completed(daily: pd.DataFrame, at: datetime, sess: pd.DataFrame) -> pd.DataFrame:
    """Rows of sessions whose regular close + CLOSE_GRACE is at or before `at` (no live bar)."""
    done = sess.index[sess["close"] + CLOSE_GRACE <= pd.Timestamp(at)]
    return daily[daily.index.isin(done)]


# ---------------------------------------------------------------- conditions
def conditions(ev: dict, at: datetime, daily_fn: Callable | None = None) -> dict:
    """Theme proxy vs 50-day SMA (majority of the basket), VIX close, SPY vs 50-day SMA - all from the
    last regular close completed before `at`. The candidate flags are the research's post-hoc rule."""
    syms = proxies(ev)
    start = (pd.Timestamp(at) - pd.Timedelta(days=200)).strftime("%Y-%m-%d")
    data = (daily_fn or _yf_daily)(sorted(set(syms) | {"SPY", "^VIX"}), start)
    sess = sessions(start, pd.Timestamp(at).strftime("%Y-%m-%d"))
    done = sess.index[sess["close"] + CLOSE_GRACE <= pd.Timestamp(at)]
    if not len(done):
        raise ShockError("확정 세션 없음")
    as_of = done[-1]

    def ratio(s: str) -> float:
        d = data.get(s)
        if d is None:
            raise ShockError(f"{s} 일봉 없음")
        c = completed(d, at, sess)["Close"].dropna()
        if not len(c) or c.index[-1] != as_of:
            raise ShockError(f"{s} 마지막 확정 종가가 {as_of.date()}가 아님")
        if len(c) < SMA:
            raise ShockError(f"{s} 일봉 {len(c)}개로 {SMA}일선 불가")
        return float(c.iloc[-1] / c.iloc[-SMA:].mean())

    ratios = {s: ratio(s) for s in syms}
    spy_ratio = ratio("SPY")
    vix = data.get("^VIX")
    vix = completed(vix, at, sess)["Close"].dropna() if vix is not None else None
    if vix is None or vix.empty or (as_of - vix.index[-1]).days > VIX_STALE_DAYS:
        raise ShockError("VIX 확정 종가 없음")
    below = sum(r < 1.0 for r in ratios.values()) > len(ratios) / 2
    vix_close = float(vix.iloc[-1])
    out = {"as_of_close": as_of.date().isoformat(), "proxy_vs_sma50": ratios, "below50": bool(below),
           "vix": vix_close, "vix_date": vix.index[-1].date().isoformat(), "vix_lt20": vix_close < VIX_CALM,
           "spy_vs_sma50": spy_ratio, "spy_ge50": spy_ratio >= 1.0}
    out["cand_vix"] = bool(below and out["vix_lt20"])
    out["cand_spy"] = bool(below and out["spy_ge50"])
    return out


def pub_time(ev: dict) -> datetime:
    """Effective publication: date_only news counts as published at 23:59 New York time on et_date."""
    if ev["time_precision"] == "date_only":
        return pd.Timestamp(f"{ev['et_date']} 23:59", tz=NY).tz_convert("UTC").to_pydatetime()
    return _utc(ev["first_public_utc"], ev["id"])


def entry_after(ev: dict, recorded: datetime) -> datetime:
    """Forward record: the first possible entry is after BOTH publication and recording, plus LAG."""
    return max(pub_time(ev), recorded) + LAG


def _measure(ev: dict, kind: str, now: datetime, daily_fn) -> tuple[dict | None, str | None]:
    at = now if kind == "conditions" else min(pub_time(ev), now)
    try:
        return clean(conditions(ev, at, daily_fn)), None
    except (TypeError, AttributeError, NameError):
        raise  # programming errors must not be locked in as "no data"
    except Exception as exc:  # network/data failure: the news is still locked, `fill` can add it later
        return None, str(exc)[:200]


def record(payload: dict, path: Path | None = None, now: datetime | None = None, daily_fn: Callable | None = None) -> list[dict]:
    """Stamp, lock and append new events. Existing ids, already recorded sources and future times are refused."""
    events = payload.get("events") if isinstance(payload, dict) else None
    if not isinstance(events, list) or not events:
        raise ShockError("가져올 JSON은 {'events': [...]} 형식이어야 합니다")
    now = now or datetime.now(timezone.utc)
    path = Path(path or LEDGER)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _Lock(path):
        data = read_ledger(path)
        ids, urls = {e["id"] for e in data["events"]}, {norm_url(e["source_url"]) for e in data["events"]}
        added = []
        for incoming in events:
            ev = copy.deepcopy(incoming)
            for k in LOCKED + LOCKED_OPTIONAL:
                ev.pop(k, None)
            if isinstance(ev.get("other_proxy"), str):
                ev["other_proxy"] = ev["other_proxy"].strip().upper()
            validate_event(ev, locked=False)
            if ev["id"] in ids:
                raise ShockError(f"이미 기록된 id {ev['id']}: 기록은 고칠 수 없습니다")
            if norm_url(ev["source_url"]) in urls:
                raise ShockError(f"이미 기록된 원문 {ev['source_url']}")
            if ev["time_precision"] == "date_only":
                if date.fromisoformat(ev["et_date"]) > pd.Timestamp(now).tz_convert(NY).date():
                    raise ShockError(f"사건 {ev['id']}: et_date가 미래")
            elif _utc(ev["first_public_utc"], ev["id"]) > now + timedelta(minutes=5):
                raise ShockError(f"사건 {ev['id']}: 공개 시각이 미래")
            ev["recorded_at"] = now.astimezone(timezone.utc).isoformat(timespec="seconds")
            ev["entry_after_utc"] = entry_after(ev, now).isoformat(timespec="seconds")
            for kind in COND_KINDS:
                ev[kind], err = _measure(ev, kind, now, daily_fn)
                if err:
                    ev[f"{kind}_error"] = err
            ev["sha256"] = digest(ev)
            data["events"].append(ev)
            ids.add(ev["id"])
            urls.add(norm_url(ev["source_url"]))
            added.append(ev)
        validate(data)
        write_atomic(path, data)
        return added


def fill(path: Path | None = None, now: datetime | None = None, daily_fn: Callable | None = None) -> list[dict]:
    """Compute conditions that could not be measured at recording time, AS OF that recording time
    (completed() cuts at it, so later prices are not used). Each fill is appended once with its own hash."""
    now = now or datetime.now(timezone.utc)
    path = Path(path or LEDGER)
    with _Lock(path):
        data = read_ledger(path)
        added = []
        for ev in data["events"]:
            for kind in COND_KINDS:
                if effective(data, ev, kind) is not None:
                    continue
                rec = _utc(ev["recorded_at"], ev["id"])
                val, err = _measure(ev, kind, rec, daily_fn)
                if val is None:
                    continue
                f = {"id": ev["id"], "kind": kind, "computed_at": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
                     "value": val}
                f["sha256"] = digest(f)
                data["fills"].append(f)
                added.append(f)
        if added:
            validate(data)
            write_atomic(path, data)
        return added


# ---------------------------------------------------------------- scoring
def entry_bar(hourly: pd.DataFrame, daily: pd.DataFrame, after: datetime, sess: pd.DataFrame):
    """First 1h bar starting at or after `after` whose start is 08-24 KST: (trading day, price, bar UTC).

    Pre/post-market bars are not dividend-adjusted, so the price is rescaled by that day's adjusted
    daily close / last regular-session hourly close. A bar after the regular close belongs to the next
    session. An open that is more than BAD_PRINT away from both the previous bar's close and its own
    close is treated as a bad print and replaced by the bar close."""
    hourly = hourly.dropna(subset=["Open", "Close"])
    h = hourly[hourly.index >= pd.Timestamp(after)]
    kst = (h.index.hour + 9) % 24
    h = h[(kst >= 8) & (kst <= 23)]
    if h.empty:
        return None
    t = h.index[0]
    day = pd.Timestamp(t.tz_convert(NY).date())
    later = sess.index[sess.index > day]
    if day in sess.index and t < sess.at[day, "close"]:
        k_day = day
    elif len(later):
        k_day = later[0]
    else:
        return None
    factor = 1.0
    if day in sess.index and day in daily.index:
        reg = hourly[(hourly.index >= sess.at[day, "open"]) & (hourly.index < sess.at[day, "close"])]
        if len(reg):
            factor = float(daily.at[day, "Close"] / reg["Close"].iloc[-1])
    if not math.isfinite(factor) or factor <= 0:
        return None
    o, c = float(h["Open"].iloc[0]), float(h["Close"].iloc[0])
    before = hourly[hourly.index < t]
    prev = float(before["Close"].iloc[-1]) if len(before) else None
    px = o
    if (prev is None or abs(o / prev - 1) > BAD_PRINT) and abs(o / c - 1) > BAD_PRINT:
        px = c
    px *= factor
    return (k_day, px, t) if math.isfinite(px) and px > 0 else None


def _leg(syms: list[str], hourly: dict, daily: dict, after: datetime, sess: pd.DataFrame, k_target=None):
    """Entries for every ticker on one trading day: the latest ticker's day, or k_target if given.
    A ticker whose first eligible bar falls on an earlier day re-enters at that day's 04:00 ET bar."""
    ents = {}
    for s in syms:
        if s not in hourly or s not in daily:
            return None
        e = entry_bar(hourly[s], daily[s], after, sess)
        if e is None:
            return None
        ents[s] = e
    k_day = k_target or max(e[0] for e in ents.values())
    for s, e in list(ents.items()):
        if e[0] != k_day:
            again = entry_bar(hourly[s], daily[s], max(pd.Timestamp(after), sess.at[k_day, "open"] - timedelta(hours=6)), sess)
            if again is None or again[0] != k_day:
                return None
            ents[s] = again
    return k_day, ents


def score_event(ev: dict, now: datetime, hourly: dict, daily: dict, sess: pd.DataFrame) -> dict:
    """1x short of the theme basket (long for positive news) and the inverse ETF bought on the same
    trading day; exits at the regular open of the h-th session. Holds not yet reached are left out."""
    after = _utc(ev["entry_after_utc"], ev["id"])
    out = {"entry_day": None, "fav": {}, "inverse": {}}
    sign = 1.0 if ev["direction"] == "negative" else -1.0
    fav = _leg(proxies(ev), hourly, daily, after, sess)
    if fav is None:
        return out
    k_day, ents = fav
    out["entry_day"] = k_day.date().isoformat()
    out["entry_bar_utc"] = min(e[2] for e in ents.values()).isoformat()
    legs = {"fav": ents}
    inv_syms = THEMES[ev["theme"]]["inverse"] if ev["direction"] == "negative" else []
    if inv_syms:
        inv = _leg(inv_syms, hourly, daily, after, sess, k_target=k_day)
        if inv is not None:
            legs["inverse"] = inv[1]
    pos = sess.index.get_loc(k_day)
    for leg, e in legs.items():
        for hd in HOLDS:
            if pos + hd >= len(sess) or sess["open"].iloc[pos + hd] > pd.Timestamp(now):
                continue
            ex_day = sess.index[pos + hd]
            vals = []
            for s, (_, px, _) in e.items():
                d = daily[s]
                if ex_day not in d.index or not np.isfinite(d.at[ex_day, "Open"]):
                    break
                r = d.at[ex_day, "Open"] / px - 1.0
                vals.append(-sign * r if leg == "fav" else r)
            if len(vals) == len(e) and all(math.isfinite(v) for v in vals):
                out[leg][str(hd)] = float(np.mean(vals)) - COST
    out["inverse_listed"] = bool(inv_syms)
    return out


def _done(ev: dict, sc: dict) -> bool:
    if sc.get("entry_day") is None:
        return False
    finite = lambda leg: all(isinstance(sc[leg].get(str(h)), float) and math.isfinite(sc[leg][str(h)]) for h in HOLDS)
    return finite("fav") and (not sc.get("inverse_listed") or finite("inverse"))


def read_scores(path: Path | None = None) -> dict:
    path = Path(path or SCORES)
    if not path.exists():
        return {"version": 1, "scores": {}}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _valid_stored(data: dict, i: str, s: dict) -> bool:
    """A frozen score counts only if its own hash holds and it belongs to the current event hash."""
    return (isinstance(s, dict) and s.get("sha256") == digest(s)
            and any(e["id"] == i and e["sha256"] == s.get("event_sha256") for e in data["events"]))


def score_all(data: dict, now: datetime | None = None, scores_path: Path | None = None,
              hourly_fn: Callable | None = None, daily_fn: Callable | None = None, save: bool = True) -> tuple[dict, str | None]:
    """Finished scores come from shock_scores.json (hashed, keyed to the event hash); open ones are
    computed live and frozen once all holds are done, or as they stand (`incomplete`) PARTIAL_DAYS after
    entry. An event never scored within STALE_DAYS is frozen empty, so one unscorable ticker never widens the price window
    past Yahoo's 730-day 1h limit. Returns (scores, warning)."""
    now = now or datetime.now(timezone.utc)
    stored = read_scores(scores_path)
    out = {i: s for i, s in stored["scores"].items() if _valid_stored(data, i, s)}
    todo = [e for e in data["events"] if e["id"] not in out]
    if not todo:
        return out, None
    live = [e for e in todo if _utc(e["entry_after_utc"], e["id"]) >= now - timedelta(days=STALE_DAYS)]
    stale = [e for e in todo if e not in live]
    warn, fresh = None, {}
    stamp = now.astimezone(timezone.utc).isoformat(timespec="seconds")
    if live:
        syms = sorted({s for e in live for s in proxies(e)} | {s for e in live for s in THEMES[e["theme"]]["inverse"]})
        start = (min(_utc(e["entry_after_utc"], e["id"]) for e in live) - timedelta(days=7)).strftime("%Y-%m-%d")
        try:
            hourly, daily = (hourly_fn or _yf_hourly)(syms, start), (daily_fn or _yf_daily)(syms, start)
        except Exception as exc:
            hourly, daily, warn = {}, {}, f"시세 수신 실패: {str(exc)[:120]}"
        if not hourly or not daily:
            warn = warn or "시세 수신 실패(Yahoo 차단 또는 휴장)"
        else:
            sess = sessions(start, (pd.Timestamp(now) + pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
            for e in live:
                sc = score_event(e, now, hourly, daily, sess)
                out[e["id"]] = sc
                partial = _utc(e["entry_after_utc"], e["id"]) < now - timedelta(days=PARTIAL_DAYS)
                if _done(e, sc) or (partial and sc.get("entry_day")):
                    fresh[e["id"]] = {**sc, "event_sha256": e["sha256"], "frozen_at": stamp}
                    if not _done(e, sc):
                        fresh[e["id"]]["incomplete"] = True
    for e in stale:  # past the window: keep what was measured (possibly nothing) and stop retrying
        fresh[e["id"]] = {"entry_day": None, "fav": {}, "inverse": {}, "incomplete": True,
                          "event_sha256": e["sha256"], "frozen_at": stamp}
        out[e["id"]] = fresh[e["id"]]
    if fresh and save:
        path = Path(scores_path or SCORES)
        with _Lock(path):
            current = read_scores(path)
            for i, sc in fresh.items():
                sc = clean(sc)
                sc["sha256"] = digest(sc)
                current["scores"][i] = sc
                out[i] = sc
            write_atomic(path, current)
    return out, warn


def _stats(v: list[float]) -> dict:
    return {"n": len(v), "mean": float(np.mean(v)) if v else None, "median": float(np.median(v)) if v else None,
            "win": float(np.mean([x > 0 for x in v])) if v else None}


def scoreboard(data: dict, scores: dict) -> dict:
    """Paper results by group. 'union' = either post-hoc variant at recording time (the review group)."""
    def cand(ev, kind="conditions"):
        c = effective(data, ev, kind)
        return None if c is None else bool(c.get("cand_vix") or c.get("cand_spy"))
    groups = {"후보(둘 중 하나)": lambda e: cand(e) is True,
              "후보(50일선 아래 & VIX<20)": lambda e: bool((effective(data, e) or {}).get("cand_vix")),
              "후보(50일선 아래 & SPY≥50일선)": lambda e: bool((effective(data, e) or {}).get("cand_spy")),
              "후보 아님": lambda e: cand(e) is False,
              "조건 미기록": lambda e: cand(e) is None,
              "공개 시점 기준 후보": lambda e: cand(e, "conditions_pub") is True}
    out = {}
    for direction in ("negative", "positive"):
        for name, test in groups.items():
            evs = [e for e in data["events"] if e["direction"] == direction and test(e) and e["id"] in scores]
            row = {"events": len(evs)}
            for leg in ("fav", "inverse"):
                for hd in HOLDS:
                    row[f"{leg}_{hd}"] = _stats([scores[e["id"]][leg][str(hd)] for e in evs if str(hd) in scores[e["id"]][leg]])
            out[f"{direction}|{name}"] = row
    return out


# ---------------------------------------------------------------- report
def _pct(v) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v * 100:+.2f}%"


def report(path: Path | None = None, days: int = 2, now: datetime | None = None, as_json: bool = False,
           scores_path: Path | None = None, hourly_fn: Callable | None = None, daily_fn: Callable | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    data = read_ledger(path)
    scores, warn = score_all(data, now, scores_path, hourly_fn=hourly_fn, daily_fn=daily_fn)
    board = scoreboard(data, scores)
    recent = [e for e in data["events"] if _utc(e["recorded_at"], e["id"]) >= now - timedelta(days=days)]
    union = board.get("negative|후보(둘 중 하나)", {})
    n_cand = union.get("fav_3", {}).get("n", 0)
    if as_json:
        return json.dumps(clean({"recent": recent, "scores": scores, "board": board, "warning": warn,
                                 "review": {"n": n_cand, "needed": REVIEW_N}}), ensure_ascii=False, indent=1)
    lines = [f"## 뉴스 충격 종이 기록 (기록 {len(data['events'])}건, 최근 {days}일 {len(recent)}건)"]
    if warn:
        lines.append(f"> {warn} — 채점은 저장된 결과만 보인다. 시세가 되는 곳에서 `py -m desk shock fill`·`report`를 다시 실행한다.")
    if recent:
        lines += ["", "| 뉴스 | 방향·테마·심각도 | 테마 50일선 | VIX | SPY 50일선 | 후보 | 인버스 |", "|---|---|---|---|---|---|---|"]
        for e in recent:
            c = effective(data, e)
            inv = "·".join(THEMES[e["theme"]]["inverse"]) or "없음"
            head = e["headline"].replace("|", "/")[:70]
            if c:
                ratio = float(np.mean(list(c["proxy_vs_sma50"].values())))
                cand = "예" if (c["cand_vix"] or c["cand_spy"]) and e["direction"] == "negative" else "아니오"
                lines.append(f"| {head} | {'악재' if e['direction'] == 'negative' else '호재'}·{e['theme']}·{e['severity']} | "
                             f"{'아래' if c['below50'] else '위'} ({(ratio - 1) * 100:+.1f}%) | {c['vix']:.1f} | "
                             f"{'위' if c['spy_ge50'] else '아래'} | {cand} | {inv} |")
            else:
                lines.append(f"| {head} | {e['theme']}·{e['severity']} | 조건 미기록({(e.get('conditions_error') or '')[:40]}) | | | | {inv} |")
    lines += ["", "### 채점 (비용 0.1% 뒤 평균·중앙값, 악재는 1배 숏·호재는 롱 / 인버스는 같은 거래일에 매수, h일째 정규장 시가 청산)",
              "| 묶음 | 사건 | 1일 | 2일 | 3일 (중앙) | 인버스 3일 |", "|---|---|---|---|---|---|"]
    cell = lambda r: f"{_pct(r['mean'])} ({r['n']}건)" if r["n"] else "—"
    for key, row in board.items():
        if not row["events"]:
            continue
        d, name = key.split("|")
        r3 = row["fav_3"]
        three = f"{_pct(r3['mean'])} ({_pct(r3['median'])}, {r3['n']}건)" if r3["n"] else "—"
        lines.append(f"| {'악재' if d == 'negative' else '호재'} {name} | {row['events']} | {cell(row['fav_1'])} | "
                     f"{cell(row['fav_2'])} | {three} | {cell(row['inverse_3'])} |")
    lines += ["", f"후보 악재 3일 결과 {n_cand}/{REVIEW_N}건. {REVIEW_N}건이 차면 §13.8 기준(평균 +1% 이상·중앙값 > 0·후보 아닌 악재보다 높음)으로 사용자 검토. "
              "종이 기록용이며 매수 추천·주문 수량이 아니다."]
    return "\n".join(lines)


def check(daily_fn: Callable | None = None) -> str:
    """Preflight for the cloud routine: can we get confirmed SPY / ^VIX daily closes?"""
    start = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%d")
    got = (daily_fn or _yf_daily)(["SPY", "^VIX"], start)
    missing = [t for t in ("SPY", "^VIX") if t not in got]
    if missing:
        raise ShockError(f"시세 수신 실패 {missing} — 클라우드면 환경 Network access에 Yahoo 도메인 허용 필요")
    return f"시세 수신 정상: SPY {got['SPY'].index[-1].date()}, VIX {got['^VIX'].index[-1].date()}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="py -m desk shock")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("json_path")
    r = sub.add_parser("report")
    r.add_argument("--days", type=int, default=2)
    r.add_argument("--json", action="store_true")
    for name in ("show", "validate", "fill", "check"):
        sub.add_parser(name)
    args = p.parse_args(argv)
    try:
        if args.cmd == "check":
            print(check())
        elif args.cmd == "add":
            payload = json.loads(Path(args.json_path).read_text(encoding="utf-8-sig"))
            for ev in record(payload, path=LEDGER):
                c = ev["conditions"]
                state = ("미기록: " + ev.get("conditions_error", "")) if c is None else ("후보" if (c["cand_vix"] or c["cand_spy"]) else "후보 아님")
                print(f"기록 {ev['id']} {ev['recorded_at']} 진입 기준 {ev['entry_after_utc']} 조건 {state}")
        elif args.cmd == "fill":
            got = fill(path=LEDGER)
            print(f"조건 채움 {len(got)}건" + "".join(f"\n  {f['id']} {f['kind']}" for f in got))
        elif args.cmd == "report":
            print(report(path=LEDGER, days=args.days, as_json=args.json, scores_path=SCORES))
        elif args.cmd == "show":
            for e in read_ledger(LEDGER)["events"]:
                print(e["recorded_at"], e["id"], e["direction"], e["theme"], e["severity"], e["headline"][:80])
        else:
            data = read_ledger(LEDGER)
            print(f"원장 검증 통과: 사건 {len(data['events'])}건, 채움 {len(data['fills'])}건")
        return 0
    except Exception as exc:  # the routine reads the message; a traceback would hide it
        print(f"오류: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
