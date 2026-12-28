"""실험 5. 개장 전 지연 SIP로 잠근 모의 진입과 1위의 실제 23분 첫 수신만 결합한다."""
import json
import math

import pandas as pd
import requests

from . import accel_flow as flow, common, config, semi_accel as sa

START = "2026-12-29"
PLANS = config.record_dir(config.CACHE / "experiments/accel_five/plans")


def window(entry):
    start = pd.Timestamp(entry + " 04:05", tz=sa.NY)
    return start, start + pd.Timedelta(seconds=20)


def quote(ticker, start, end):
    r = requests.get("https://data.alpaca.markets/v2/stocks/quotes", headers=sa._headers(),
                     params=dict(symbols=ticker, feed="sip", start=sa._utc(start),
                                 end=sa._utc(end), limit=10000, sort="asc"), timeout=6)
    r.raise_for_status()
    data = r.json()
    if data.get("next_page_token") or not isinstance(data.get("quotes"), dict):
        raise ValueError("호가 응답 불완전")
    ticks = [q for q in data["quotes"].get(ticker, []) if start <= pd.Timestamp(q["t"]) < end]
    if not ticks:
        return None
    q = ticks[-1]
    return {k: q[k] for k in ("t", "bp", "ap", "bs", "as")}


def decision(cash, timely, q):
    if not cash:
        return "시가 · 전날 현금 미확인", None
    if not timely:
        return "시가 · 순위 확정 지연", None
    if not q:
        return "시가 · 구간 내 호가 없음", None
    b, a, bs, size = (float(q[k]) for k in ("bp", "ap", "bs", "as"))
    if not all(math.isfinite(x) and x > 0 for x in (b, a, bs, size)) or b > a:
        return "시가 · 유효 호가 없음", None
    mid = (a + b) / 2
    if (a - b) / mid > .01 + 1e-12:
        return "시가 · 호가 차이 1% 초과", None
    return "프리장 · 중간값", mid


def previous_cash(lock, records):
    if lock["e"] == START:
        return True
    prev = config.market_calendar().previous_session(lock["t"]).date().isoformat()
    if prev not in records:
        return False
    prior = flow._lock(records[prev])
    if prior["e"] != lock["t"]:
        raise ValueError("전일 순위 날짜 불일치")
    seen = flow._observation(prior, 1)
    return bool(seen and seen["early"])


def plan(entry, records, now=None):
    at = sa._ts(now)
    start, end = window(entry)
    opened = sa._session_open(entry)
    result = dict(entry=entry, time=sa._kst(start), check=sa._kst(end + sa.DATA_DELAY),
                  signal=sa._kst(opened + 23 * flow.MIN), status="순위 확정 대기")
    day = config.market_calendar().previous_session(entry).date().isoformat()
    if day not in records:
        return result
    lock = flow._lock(records[day])
    if lock["e"] != entry:
        raise ValueError("잠금 날짜 불일치")
    ticker = lock["names"][0]
    result["ticker"] = ticker
    cash = previous_cash(lock, records)
    timely = sa._ts(lock["locked_at"]) <= start
    path = PLANS / (entry + ".json")
    if not path.exists():
        if at >= opened:
            return dict(result, status="개장 전 기록 누락")
        if at < end + sa.DATA_DELAY:
            return dict(result, status="지연 호가 확인 대기" if cash else "시가 예정 · 전날 현금 미확인")
        q = quote(ticker, start, end) if cash and timely else None
        stamp = sa._ts(now)
        if stamp >= opened:
            return dict(result, status="개장 전 기록 누락")
        common.write_once(path, dict(lock=lock, cash=cash, quote=q, recorded=sa._kst(stamp)))
    saved = json.loads(path.read_text(encoding="utf8"))
    q = saved["quote"]
    if (saved["lock"] != lock or saved["cash"] != cash
            or not end + sa.DATA_DELAY <= sa._ts(saved["recorded"]) < opened
            or (q and not start <= pd.Timestamp(q["t"]) < end)):
        raise ValueError("사전 기록과 잠금·현금·시각 불일치")
    status, mid = decision(cash, timely, q)
    return dict(result, status=status, mid=mid, recorded=saved["recorded"], quote=q)


def summary(rows):
    valid = [r for r in rows if "ret" in r]
    nav = peak = 1.
    mdd = 0.
    for row in valid:
        nav *= 1 + row["ret"]
        peak = max(peak, nav)
        mdd = min(mdd, nav / peak - 1)
    def cum(key):
        return math.prod(1 + r[key] for r in valid) - 1
    return dict(n=len(valid), pre=sum(r["mid"] is not None for r in valid),
                cum=nav - 1, mdd=mdd, open=cum("chosen"), official=cum("official"),
                ask=cum("ask_ret"), t1=cum("t1"), rows=rows[::-1])


def payload(now=None):
    at = sa._ts(now)
    current = max(START, sa.timing(at)["entry"])
    recs = sa.records(sa.N100_PICKS)
    scored = {r["entry"]: r for r in flow.scorecard(at)["rows"]}
    rows = []
    for day in config.market_calendar().sessions_in_range(START, current):
        entry = day.date().isoformat()
        try:
            row = plan(entry, recs, now)
            outcome = scored.get(entry, {})
            if "chosen" in outcome and "recorded" in row:
                base = outcome["chosen"]
                mid = row["mid"]
                opening = outcome["opening"]
                ask = row["quote"]["ap"] if mid else None
                row.update(ret=(1 + base) * opening / mid - 1 if mid else base,
                           ask_ret=(1 + base) * opening / ask - 1 if mid else base,
                           chosen=base, official=outcome["official"], t1=outcome["t1"],
                           early=outcome["early"])
            elif outcome:
                row["note"] = outcome.get("note", "진입 기록 미확인")
        except (ValueError, KeyError, TypeError, OSError, sa.SemiAccelError) as exc:
            row = dict(entry=entry, status="대조 보류", note=str(exc))
        rows.append(row)
    return summary(rows)
