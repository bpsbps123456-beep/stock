"""뉴스 충격 종이 기록 (docs/desk_system.md §13.8).

테마 악재·호재 뉴스를 가격 반응을 보기 전에 원장에 잠그고, 기록 시각의 조건(테마 대용 50일선, VIX,
SPY 50일선)과 함께 1·2·3거래일 뒤 결과를 채점한다. 근거 연구는
data/derived/analysis/news_shock_short_20261203/README.md다. 1~3일 숏 자체는 기각됐고, 사후 후보
'테마 대용이 50일선 아래 & 시장 평온(VIX < 20 또는 SPY ≥ 50일선)'을 앞으로의 기록으로만 확인한다.

    py -m desk shock add <JSON>       # {"events": [...]} 를 기록(기록 시각·조건·해시를 이 명령이 붙임)
    py -m desk shock report [--days N] [--json]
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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import config
from .common import clean, now_iso, write_atomic
from .config import market_calendar

LEDGER = config.ROOT / "data" / "news_evidence" / "shock_paper.json"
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
LOCKED = ("recorded_at", "entry_after_utc", "conditions", "sha256")
HOLDS = (1, 2, 3)
COST = 0.001           # round trip, as in the research
LAG = timedelta(minutes=10)
CLOSE_GRACE = timedelta(minutes=15)   # a daily bar counts once the regular session closed this long ago
SMA = 50
VIX_CALM = 20.0
BAD_PRINT = 0.08
REVIEW_N = 20          # candidate events with a 3-day result before the user reviews (§13.8)
TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


class ShockError(ValueError):
    pass


# ---------------------------------------------------------------- validation and ledger
def digest(ev: dict) -> str:
    body = {k: v for k, v in ev.items() if k != "sha256"}
    text = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _utc(text: str, where: str) -> datetime:
    try:
        t = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError as exc:
        raise ShockError(f"{where}: 시각 형식 오류 {text!r}") from exc
    if t.tzinfo is None:
        raise ShockError(f"{where}: 시간대가 없는 시각 {text!r}")
    return t.astimezone(timezone.utc)


def proxies(ev: dict) -> list[str]:
    if ev["theme"] == "OTHER":
        return [ev["other_proxy"].strip().upper()]
    return list(THEMES[ev["theme"]]["proxy"])


def validate_event(ev: dict, locked: bool = True) -> None:
    where = f"사건 {ev.get('id', '?')}"
    missing = [k for k in REQUIRED + (LOCKED if locked else ()) if k not in ev]
    if missing:
        raise ShockError(f"{where}: 필드 없음 {missing}")
    if not isinstance(ev["id"], str) or not re.fullmatch(r"[A-Za-z0-9_\-]{3,60}", ev["id"]):
        raise ShockError(f"{where}: id는 영문·숫자·_·- 3~60자")
    if ev["direction"] not in ("negative", "positive"):
        raise ShockError(f"{where}: direction은 negative/positive")
    if ev["theme"] not in THEMES:
        raise ShockError(f"{where}: 테마 {ev['theme']} 없음 ({', '.join(THEMES)})")
    if ev["theme"] == "OTHER" and not TICKER_RE.match(str(ev.get("other_proxy", "")).strip().upper()):
        raise ShockError(f"{where}: OTHER는 미국 상장 대용 종목 other_proxy가 필요")
    if ev["event_type"] not in EVENT_TYPES:
        raise ShockError(f"{where}: event_type {ev['event_type']} 없음")
    if ev["time_precision"] not in ("exact", "hour", "date_only"):
        raise ShockError(f"{where}: time_precision은 exact/hour/date_only")
    if not isinstance(ev["severity"], int) or isinstance(ev["severity"], bool) or not 3 <= ev["severity"] <= 5:
        raise ShockError(f"{where}: severity는 3~5 정수")
    if not str(ev["source_url"]).startswith("https://"):
        raise ShockError(f"{where}: source_url은 https")
    if not isinstance(ev["price_reaction_in_sources"], bool):
        raise ShockError(f"{where}: price_reaction_in_sources는 true/false")
    for k in ("headline", "summary", "source_name", "ex_ante_rationale"):
        if not isinstance(ev[k], str) or not ev[k].strip():
            raise ShockError(f"{where}: {k} 비어 있음")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(ev["et_date"])):
        raise ShockError(f"{where}: et_date는 YYYY-MM-DD")
    pub = _utc(ev["first_public_utc"], where)
    if locked:
        rec = _utc(ev["recorded_at"], where)
        if pub > rec + timedelta(minutes=5):
            raise ShockError(f"{where}: 공개 시각이 기록 시각보다 늦음")
        if _utc(ev["entry_after_utc"], where) < rec:
            raise ShockError(f"{where}: 진입 기준 시각이 기록 시각보다 이름")
        if ev["conditions"] is not None and not isinstance(ev["conditions"], dict):
            raise ShockError(f"{where}: conditions 형식 오류")
        if ev["sha256"] != digest(ev):
            raise ShockError(f"{where}: 해시 불일치(기록 뒤 수정됨)")


def validate(data: dict) -> None:
    if not isinstance(data, dict) or not isinstance(data.get("events"), list):
        raise ShockError("원장 형식: {'version': 1, 'events': [...]}")
    seen = set()
    for ev in data["events"]:
        validate_event(ev, locked=True)
        if ev["id"] in seen:
            raise ShockError(f"중복 id {ev['id']}")
        seen.add(ev["id"])


def read_ledger(path: Path | None = None) -> dict:
    path = path or LEDGER
    if not Path(path).exists():
        return {"version": 1, "events": []}
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    validate(data)
    return data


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


# ---------------------------------------------------------------- conditions at recording time
def conditions(ev: dict, at: datetime, daily_fn: Callable | None = None) -> dict:
    """Theme proxy vs 50-day SMA (majority of the basket), VIX close, SPY vs 50-day SMA - all from the
    last regular close completed before `at`. The candidate flags are the research's post-hoc rule."""
    syms = proxies(ev)
    start = (pd.Timestamp(at) - pd.Timedelta(days=200)).strftime("%Y-%m-%d")
    data = (daily_fn or _yf_daily)(sorted(set(syms) | {"SPY", "^VIX"}), start)
    sess = sessions(start, pd.Timestamp(at).strftime("%Y-%m-%d"))
    ratios, as_of = {}, None
    for s in syms:
        d = data.get(s)
        if d is None:
            raise ShockError(f"{s} 일봉 없음")
        c = completed(d, at, sess)["Close"].dropna()
        if len(c) < SMA:
            raise ShockError(f"{s} 일봉 {len(c)}개로 {SMA}일선 불가")
        ratios[s] = float(c.iloc[-1] / c.iloc[-SMA:].mean())
        as_of = c.index[-1] if as_of is None else max(as_of, c.index[-1])
    spy = completed(data["SPY"], at, sess)["Close"].dropna() if "SPY" in data else None
    vix = completed(data["^VIX"], at, sess)["Close"].dropna() if "^VIX" in data else None
    if spy is None or len(spy) < SMA or vix is None or vix.empty:
        raise ShockError("SPY·VIX 일봉 없음")
    below = sum(r < 1.0 for r in ratios.values()) > len(ratios) / 2
    spy_ratio, vix_close = float(spy.iloc[-1] / spy.iloc[-SMA:].mean()), float(vix.iloc[-1])
    out = {"as_of_close": as_of.date().isoformat(), "proxy_vs_sma50": ratios, "below50": bool(below),
           "vix": vix_close, "vix_lt20": vix_close < VIX_CALM, "spy_vs_sma50": spy_ratio, "spy_ge50": spy_ratio >= 1.0}
    out["cand_vix"] = bool(below and out["vix_lt20"])
    out["cand_spy"] = bool(below and out["spy_ge50"])
    return out


def entry_after(ev: dict, recorded: datetime) -> datetime:
    """Forward record: the first possible entry is after BOTH publication and recording, plus LAG.
    date_only news counts as published at 23:59 New York time on et_date."""
    if ev["time_precision"] == "date_only":
        pub = pd.Timestamp(f"{ev['et_date']} 23:59", tz=NY).tz_convert("UTC").to_pydatetime()
    else:
        pub = _utc(ev["first_public_utc"], ev["id"])
    return max(pub, recorded) + LAG


def record(payload: dict, path: Path | None = None, now: datetime | None = None, daily_fn: Callable | None = None) -> list[dict]:
    """Stamp, lock and append new events. Existing ids and already recorded source URLs are refused."""
    events = payload.get("events") if isinstance(payload, dict) else None
    if not isinstance(events, list) or not events:
        raise ShockError("가져올 JSON은 {'events': [...]} 형식이어야 합니다")
    now = now or datetime.now(timezone.utc)
    path = Path(path or LEDGER)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lock")
    try:
        os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError as exc:
        raise ShockError("다른 기록 작업이 진행 중입니다") from exc
    try:
        data = read_ledger(path)
        ids, urls = {e["id"] for e in data["events"]}, {e["source_url"] for e in data["events"]}
        added = []
        for incoming in events:
            ev = copy.deepcopy(incoming)
            for k in LOCKED + ("conditions_error",):
                ev.pop(k, None)
            if "other_proxy" in ev and ev["other_proxy"]:
                ev["other_proxy"] = str(ev["other_proxy"]).strip().upper()
            validate_event(ev, locked=False)
            if ev["id"] in ids:
                raise ShockError(f"이미 기록된 id {ev['id']}: 기록은 고칠 수 없습니다")
            if ev["source_url"] in urls:
                raise ShockError(f"이미 기록된 원문 {ev['source_url']}")
            pub = _utc(ev["first_public_utc"], ev["id"])
            if pub > now + timedelta(minutes=5):
                raise ShockError(f"사건 {ev['id']}: 공개 시각이 미래")
            ev["recorded_at"] = now.astimezone(timezone.utc).isoformat(timespec="seconds")
            ev["entry_after_utc"] = entry_after(ev, now).isoformat(timespec="seconds")
            try:
                ev["conditions"] = clean(conditions(ev, now, daily_fn))
            except Exception as exc:  # the news is still locked; it just drops out of the candidate split
                ev["conditions"] = None
                ev["conditions_error"] = str(exc)[:200]
            ev["sha256"] = digest(ev)
            data["events"].append(ev)
            ids.add(ev["id"])
            urls.add(ev["source_url"])
            added.append(ev)
        validate(data)
        write_atomic(path, data)
        return added
    finally:
        lock.unlink()


# ---------------------------------------------------------------- scoring
def entry_bar(hourly: pd.DataFrame, daily: pd.DataFrame, after: datetime, sess: pd.DataFrame):
    """First 1h bar starting at or after `after` whose start is 08-24 KST: (trading day, price, bar UTC).

    Pre/post-market bars are not dividend-adjusted, so the price is rescaled by that day's adjusted
    daily close / last regular-session hourly close. A post-market bar belongs to the next session."""
    h = hourly[hourly.index >= pd.Timestamp(after)]
    kst = (h.index.hour + 9) % 24
    h = h[(kst >= 8) & (kst <= 23)]
    if h.empty:
        return None
    t = h.index[0]
    et = t.tz_convert(NY)
    day = pd.Timestamp(et.date())
    mins = et.hour * 60 + et.minute
    if day not in sess.index:
        nxt = sess.index[sess.index > day]
        if not len(nxt):
            return None
        k_day = nxt[0]
    else:
        k_day = day if mins < 960 else (sess.index[sess.index > day][0] if (sess.index > day).any() else None)
    if k_day is None:
        return None
    reg = hourly[(hourly.index >= sess.at[day, "open"]) & (hourly.index < sess.at[day, "close"])] if day in sess.index else hourly.iloc[0:0]
    factor = float(daily.at[day, "Close"] / reg["Close"].iloc[-1]) if (len(reg) and day in daily.index) else 1.0
    o, c = float(h["Open"].iloc[0]), float(h["Close"].iloc[0])
    prev = daily[daily.index < k_day]["Close"]
    px = o * factor
    if len(prev) and abs(px / prev.iloc[-1] - 1) > BAD_PRINT and abs(o / c - 1) > BAD_PRINT:
        px = c * factor  # stale or bad thin-market print
    return k_day, px, t


def score_event(ev: dict, now: datetime, hourly: dict, daily: dict, sess: pd.DataFrame) -> dict:
    """1x short of the theme basket (long for positive news) and the inverse ETF bought at the same
    first eligible bar; exits at the regular open of the h-th session. None where not yet known."""
    after = _utc(ev["entry_after_utc"], ev["id"])
    out = {"entry_day": None, "fav": {}, "inverse": {}}
    sign = 1.0 if ev["direction"] == "negative" else -1.0
    legs = {"fav": proxies(ev), "inverse": THEMES[ev["theme"]]["inverse"] if ev["direction"] == "negative" else []}
    for leg, syms in legs.items():
        if not syms:
            continue
        ents = []
        for s in syms:
            if s not in hourly or s not in daily:
                break
            e = entry_bar(hourly[s], daily[s], after, sess)
            if e is None:
                break
            ents.append((s, e))
        if len(ents) != len(syms):
            continue
        k_day = max(e[0] for _, e in ents)
        if leg == "fav":
            out["entry_day"] = k_day.date().isoformat()
            out["entry_bar_utc"] = min(e[2] for _, e in ents).isoformat()
        pos = sess.index.get_loc(k_day)
        for hd in HOLDS:
            if pos + hd >= len(sess) or sess["open"].iloc[pos + hd] > pd.Timestamp(now):
                continue
            ex_day = sess.index[pos + hd]
            vals = []
            for s, (_, px, _) in ents:
                d = daily[s]
                if ex_day not in d.index or not np.isfinite(d.at[ex_day, "Open"]):
                    break
                r = d.at[ex_day, "Open"] / px - 1.0
                vals.append(-sign * r if leg == "fav" else r)
            if len(vals) == len(ents):
                out[leg][str(hd)] = float(np.mean(vals)) - COST
    return out


def score_all(data: dict, now: datetime | None = None, days: int = 120,
              hourly_fn: Callable | None = None, daily_fn: Callable | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    hourly_fn, daily_fn = hourly_fn or _yf_hourly, daily_fn or _yf_daily
    evs = [e for e in data["events"] if _utc(e["recorded_at"], e["id"]) >= now - timedelta(days=days)]
    if not evs:
        return {}
    syms = sorted({s for e in evs for s in proxies(e)} | {s for e in evs for s in THEMES[e["theme"]]["inverse"]})
    start = (min(_utc(e["entry_after_utc"], e["id"]) for e in evs) - timedelta(days=5)).strftime("%Y-%m-%d")
    hourly, daily = hourly_fn(syms, start), daily_fn(syms, start)
    sess = sessions(start, (pd.Timestamp(now) + pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    return {e["id"]: score_event(e, now, hourly, daily, sess) for e in evs}


def scoreboard(data: dict, scores: dict) -> dict:
    """Paper results by group; 'candidate' follows the research's two post-hoc variants."""
    groups = {"후보(50일선 아래 & VIX<20)": lambda c: c and c.get("cand_vix"),
              "후보(50일선 아래 & SPY≥50일선)": lambda c: c and c.get("cand_spy"),
              "후보 아님": lambda c: c is not None and not c.get("cand_vix") and not c.get("cand_spy"),
              "조건 미기록": lambda c: c is None}
    out = {}
    for direction in ("negative", "positive"):
        for name, test in groups.items():
            evs = [e for e in data["events"] if e["direction"] == direction and test(e.get("conditions")) and e["id"] in scores]
            row = {}
            for leg in ("fav", "inverse"):
                for hd in HOLDS:
                    v = [scores[e["id"]][leg].get(str(hd)) for e in evs]
                    v = [x for x in v if x is not None]
                    row[f"{leg}_{hd}"] = {"n": len(v), "mean": float(np.mean(v)) if v else None,
                                          "win": float(np.mean([x > 0 for x in v])) if v else None}
            out[f"{direction}|{name}"] = {"events": len(evs), **row}
    return out


# ---------------------------------------------------------------- report
def _pct(v) -> str:
    return "—" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v * 100:+.2f}%"


def report(path: Path | None = None, days: int = 2, now: datetime | None = None, as_json: bool = False,
           hourly_fn: Callable | None = None, daily_fn: Callable | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    data = read_ledger(path or LEDGER)
    scores = score_all(data, now, hourly_fn=hourly_fn, daily_fn=daily_fn)
    board = scoreboard(data, scores)
    recent = [e for e in data["events"] if _utc(e["recorded_at"], e["id"]) >= now - timedelta(days=days)]
    if as_json:
        return json.dumps(clean({"recent": recent, "scores": scores, "board": board}), ensure_ascii=False, indent=1)
    lines = [f"## 뉴스 충격 종이 기록 (기록 {len(data['events'])}건, 최근 {days}일 {len(recent)}건)"]
    if recent:
        lines += ["", "| 뉴스 | 방향·테마·심각도 | 테마 50일선 | VIX | SPY 50일선 | 후보 | 인버스 |", "|---|---|---|---|---|---|---|"]
        for e in recent:
            c = e.get("conditions")
            inv = "·".join(THEMES[e["theme"]]["inverse"]) or "없음"
            if c:
                ratio = np.mean(list(c["proxy_vs_sma50"].values()))
                cand = "예" if (c["cand_vix"] or c["cand_spy"]) and e["direction"] == "negative" else "아니오"
                lines.append(f"| {e['headline'][:70]} | {'악재' if e['direction'] == 'negative' else '호재'}·{e['theme']}·{e['severity']} | "
                             f"{'아래' if c['below50'] else '위'} ({(ratio - 1) * 100:+.1f}%) | {c['vix']:.1f} | "
                             f"{'위' if c['spy_ge50'] else '아래'} | {cand} | {inv} |")
            else:
                lines.append(f"| {e['headline'][:70]} | {e['theme']}·{e['severity']} | 조건 미기록 ({e.get('conditions_error', '')[:40]}) | | | | {inv} |")
    lines += ["", "### 채점 (1배는 비용 0.1% 뒤, 악재는 숏·호재는 롱 / 인버스는 같은 봉에 매수, h일째 정규장 시가 청산)",
              "| 묶음 | 사건 | 1일 | 2일 | 3일 | 인버스 3일 |", "|---|---|---|---|---|---|"]
    for key, row in board.items():
        if not row["events"]:
            continue
        d, name = key.split("|")
        cell = lambda r: f"{_pct(r['mean'])} ({r['n']}건)" if r["n"] else "—"
        lines.append(f"| {'악재' if d == 'negative' else '호재'} {name} | {row['events']} | {cell(row['fav_1'])} | "
                     f"{cell(row['fav_2'])} | {cell(row['fav_3'])} | {cell(row['inverse_3'])} |")
    n_cand = max(board.get("negative|후보(50일선 아래 & VIX<20)", {}).get("fav_3", {}).get("n", 0),
                 board.get("negative|후보(50일선 아래 & SPY≥50일선)", {}).get("fav_3", {}).get("n", 0))
    lines += ["", f"후보 3일 결과 {n_cand}/{REVIEW_N}건. {REVIEW_N}건이 차면 §13.8 기준으로 사용자 검토. 매수 추천·주문 수량이 아니다."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="py -m desk shock")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("json_path")
    r = sub.add_parser("report")
    r.add_argument("--days", type=int, default=2)
    r.add_argument("--json", action="store_true")
    sub.add_parser("show")
    sub.add_parser("validate")
    args = p.parse_args(argv)
    try:
        if args.cmd == "add":
            payload = json.loads(Path(args.json_path).read_text(encoding="utf-8-sig"))
            for ev in record(payload, path=LEDGER):
                c = ev["conditions"]
                print(f"기록 {ev['id']} {ev['recorded_at']} 진입 기준 {ev['entry_after_utc']} "
                      f"조건 {'미기록: ' + ev.get('conditions_error', '') if c is None else ('후보' if (c['cand_vix'] or c['cand_spy']) else '후보 아님')}")
            return 0
        if args.cmd == "report":
            print(report(path=LEDGER, days=args.days, as_json=args.json))
            return 0
        if args.cmd == "show":
            data = read_ledger(LEDGER)
            for e in data["events"]:
                print(e["recorded_at"], e["id"], e["direction"], e["theme"], e["severity"], e["headline"][:80])
            return 0
        read_ledger(LEDGER)
        print("원장 검증 통과")
        return 0
    except ShockError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
