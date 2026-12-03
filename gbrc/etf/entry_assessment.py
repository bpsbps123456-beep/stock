"""Check daily add-to-position conditions for the two ETFs (ETF system §5-2)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from math import isfinite
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from gbrc.config import load_fund_configs

from . import prices, report, storage


HEADING = "### [오늘의 추가 매수 판단]"
BENCHMARKS = ("QQQ", "SOXX")
SHORT_WINDOW = 20
LONG_WINDOW = 60
KRX_SETTLEMENT_MINUTES = 10
US_SETTLEMENT_MINUTES = 20


def _completed_sessions(now: datetime, exchange: str, count: int, buffer: int) -> list[str]:
    import exchange_calendars

    day = now.date()
    calendar = exchange_calendars.get_calendar(
        exchange, start=(day - timedelta(days=150)).isoformat(),
        end=(day + timedelta(days=2)).isoformat(),
    )
    local_day = now.astimezone(calendar.tz).date().isoformat()
    latest = calendar.date_to_session(local_day, direction="previous")
    if now < calendar.session_close(latest) + timedelta(minutes=buffer):
        latest = calendar.previous_session(latest)
    first = calendar.session_offset(latest, 1 - count)
    return [session.date().isoformat() for session in calendar.sessions_in_range(first, latest)]


def _session_closes(
    history: dict[str, dict[str, float]], ticker: str, dates: list[str],
) -> tuple[list[float], str]:
    series = history.get(ticker, {})
    closes = [series.get(day, 0.0) for day in dates]
    missing = [day for day, close in zip(dates, closes) if not isfinite(close) or close <= 0]
    if missing:
        return [], f"{ticker} 종가 {missing[-1]} 등 {len(missing)}거래일 미확인"
    return closes, ""


def _verdict(close: float, ma20: float, ma60: float, upper: float, market: str) -> tuple[str, str]:
    if close < ma20 and (close < ma60 or market == "동반 약세"):
        reason = ("ETF가 20·60일선 아래입니다." if close < ma60 else
                  "ETF가 20일선 아래이고 미국 기술주·반도체도 동반 약세입니다.")
        return "매수 신중", f"{reason} 먼저 20일선 회복을 확인합니다."
    if close > upper:
        return "관망", f"20일 상단선({upper:,.0f}원)을 넘었습니다. 상단선 안으로 돌아오는지 확인합니다."
    if close > ma20 >= ma60 and market == "동반 강세":
        return "매수 검토", "ETF의 상승 추세를 미국 기술주·반도체가 함께 뒷받침합니다."
    if close <= ma20:
        return "관망", "ETF가 20일선 위로 회복하는지 확인합니다."
    if ma20 < ma60:
        return "관망", "ETF의 20일선이 60일선을 회복하는지 확인합니다."
    return "관망", "미국 기술주·반도체가 함께 20일선 위에 오르는지 확인합니다."


def unavailable(reason: str) -> dict[str, str]:
    return {"status": "unavailable", "reason": reason}


def evaluate(target_date: str, now: datetime, root: Path) -> dict[str, Any]:
    krx_days = _completed_sessions(now, "XKRX", LONG_WINDOW, KRX_SETTLEMENT_MINUTES)
    us_days = _completed_sessions(now, "XNYS", SHORT_WINDOW, US_SETTLEMENT_MINUTES)
    funds = load_fund_configs()
    tickers = [fund.listing_ticker for fund in funds.values()]
    end = (date.fromisoformat(max(krx_days[-1], us_days[-1])) + timedelta(days=1)).isoformat()
    history = prices.download_closes([*tickers, *BENCHMARKS], min(krx_days[0], us_days[0]), end)
    result: dict[str, Any] = {"krx_close_date": krx_days[-1], "us_close_date": us_days[-1]}

    market_gaps = {}
    for ticker in BENCHMARKS:
        closes, missing = _session_closes(history, ticker, us_days)
        if missing:
            return {**result, **unavailable(missing)}
        market_gaps[ticker] = (closes[-1] / mean(closes) - 1) * 100
    market = "혼조"
    if all(gap > 0 for gap in market_gaps.values()):
        market = "동반 강세"
    elif all(gap < 0 for gap in market_gaps.values()):
        market = "동반 약세"

    readings = {}
    ready = 0
    for alias, fund in funds.items():
        closes, missing = _session_closes(history, fund.listing_ticker, krx_days)
        if missing:
            readings[alias] = {"verdict": "자료 대기", "reason": missing}
            continue
        close = closes[-1]
        recent = closes[-SHORT_WINDOW:]
        ma20, ma60 = mean(recent), mean(closes)
        upper = ma20 + 2 * pstdev(recent)
        verdict, reason = _verdict(close, ma20, ma60, upper, market)
        snapshots = storage.load_fund_snapshots(fund.snapshot_ticker, target_date, root)
        cash_regime, cash_note = report.classify_cash_regime(snapshots, target_date)
        readings[alias] = {
            "verdict": verdict, "reason": reason, "close": close,
            "ma20": ma20, "ma60": ma60, "upper20": upper,
            "return_5d_pct": (close / closes[-6] - 1) * 100,
            "cash_regime": cash_regime, "cash_note": cash_note,
        }
        ready += 1

    if ready == 0:
        status = "unavailable"
    else:
        status = "ready" if ready == len(funds) else "partial"
    return {**result, "status": status, "market": market, "market_gaps_pct": market_gaps,
            "funds": readings}


def render(assessment: dict[str, Any]) -> list[str]:
    lines = [HEADING, ""]
    if "krx_close_date" in assessment:
        lines.extend([
            f"확정 종가 기준 · 한국 {assessment['krx_close_date']} · 미국 {assessment['us_close_date']}",
            "",
        ])
    if "reason" in assessment:
        return [*lines, f"**자료 대기** · {assessment['reason']}", ""]
    market_gaps = assessment["market_gaps_pct"]
    lines.append(f"- **미국 시장 {assessment['market']}** · 20일선 대비 "
                 f"QQQ {market_gaps['QQQ']:+.1f}% · SOXX {market_gaps['SOXX']:+.1f}%")
    for alias, fund in load_fund_configs().items():
        reading = assessment["funds"][alias]
        lines.append(f"- **{fund.display_name} ({fund.snapshot_ticker}) · {reading['verdict']}** "
                     f"· {reading['reason']}")
        if "close" in reading:
            lines.append(f"  - 종가 {reading['close']:,.0f}원 · 5거래일 {reading['return_5d_pct']:+.1f}% "
                         f"· 20일선 {reading['ma20']:,.0f}원 · 60일선 {reading['ma60']:,.0f}원")
            lines.append(f"  - 운용사 현금(공시) {reading['cash_regime']} · {reading['cash_note']}")
    return [*lines, ""]
