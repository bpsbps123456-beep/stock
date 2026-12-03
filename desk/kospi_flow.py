"""Check and log the KOSPI foreign-investor reversal observation (desk §18)."""

from __future__ import annotations

import argparse
import json
from datetime import time
from pathlib import Path
from statistics import mean

import exchange_calendars
import pandas as pd
import requests

from gbrc import kospi_market as market

from . import config
from .common import write_once


SEOUL = "Asia/Seoul"
START = pd.Timestamp("2026-12-04")
DAILY_FLOW_READY = time(20, 10)
HORIZONS = (5, 10)
OBSERVATIONS = config.CACHE / "kospi_flow" / "observations"
SOURCE_ERRORS = (requests.RequestException, ValueError, KeyError, SyntaxError, TypeError)


def latest_day(calendar, now: pd.Timestamp) -> pd.Timestamp:
    local = now.tz_convert(SEOUL)
    day = pd.Timestamp(local.date())
    last = calendar.date_to_session(day, direction="previous")
    if last == day and local.time() < DAILY_FLOW_READY:
        return calendar.previous_session(last)
    return last


def inspect_day(prices: pd.DataFrame, flows: pd.DataFrame, window: pd.DatetimeIndex) -> dict:
    day = window[-1]
    closes = prices.loc[window[0]:day, "close"]
    needed = window[-(market.SELL_STREAK + 1):]
    foreign = flows.loc[needed[0]:day, "foreign_krw"]
    if len(closes) != market.PRICE_WINDOW or closes.isna().any() or not closes.index.equals(window):
        raise ValueError("최근 20거래일의 지수 일봉과 거래일 달력이 일치하지 않습니다")
    if len(foreign) != market.SELL_STREAK + 1 or foreign.isna().any() or not foreign.index.equals(needed):
        raise ValueError("해당 거래일과 직전 3거래일의 수급을 모두 확인해야 합니다")

    drawdown = market.peak_drawdown(closes)
    low_zone = bool(market.in_low_zone(drawdown).iloc[-1])
    reversal = bool(market.foreign_turn(foreign).iloc[-1])
    return {
        "date": day.date().isoformat(),
        "close": float(closes.iloc[-1]),
        "peak_close20": float(closes.max()),
        "drawdown20_pct": float(drawdown.iloc[-1] * 100),
        "foreign_krw": {when.date().isoformat(): int(value) for when, value in foreign.items()},
        "institution_krw": int(flows.loc[day, "institution_krw"]),
        "low_zone": low_zone,
        "foreign_turn": reversal,
        "signal": low_zone and reversal,
    }


def lock_observation(directory: Path, row: dict, calendar, now: pd.Timestamp) -> tuple[str, dict]:
    day = pd.Timestamp(row["date"])
    if day < START:
        return "시행 전", row
    local = now.tz_convert(SEOUL)
    if pd.Timestamp.combine(day.date(), DAILY_FLOW_READY).tz_localize(SEOUL) > local:
        return "일별 수급 대기", row
    path = directory / f"{row['date']}.json"
    opened = calendar.session_open(calendar.next_session(day)).tz_convert(SEOUL)
    if local < opened:
        write_once(path, {**row, "checked_at": local.isoformat(), "next_open_at": opened.isoformat()})
    if path.exists():
        return "기록됨", json.loads(path.read_text(encoding="utf-8"))
    return "개장 전 기록 마감", row


def score_observation(row: dict, prices: pd.DataFrame, calendar, through: pd.Timestamp) -> dict:
    day = pd.Timestamp(row["date"])
    future = calendar.sessions_window(day, max(HORIZONS) + 1)[1:]
    scores = {}
    for horizon in HORIZONS:
        expected = future[:horizon]
        exit_day = expected[-1]
        result = {"date": exit_day.date().isoformat(), "return_pct": None, "status": "종가 대기"}
        if exit_day <= through:
            actual = prices.loc[day + pd.Timedelta(days=1):exit_day]
            if actual.index.equals(expected):
                result["return_pct"] = float(100 * (actual["close"].iloc[-1] / actual["open"].iloc[0] - 1))
                result["status"] = "채점"
            else:
                result["status"] = "가격 미확인"
        scores[f"d{horizon}"] = result
    return {"date": row["date"], "signal": row["signal"], **scores}


def summarize(scores: list[dict]) -> dict:
    stats = {}
    for horizon in HORIZONS:
        key = f"d{horizon}"
        finished = [row[key]["return_pct"] for row in scores if row[key]["status"] == "채점"]
        pending = sum(row[key]["status"] == "종가 대기" for row in scores)
        stats[key] = {
            "scored": len(finished),
            "mean_pct": mean(finished) if finished else None,
            "positive": sum(value > 0 for value in finished),
            "pending": pending,
            "missing": len(scores) - len(finished) - pending,
        }
    return stats


def check() -> dict:
    directory = config.record_dir(OBSERVATIONS)
    records = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*.json"))}
    now = pd.Timestamp.now(tz=SEOUL)
    today = now.normalize().tz_localize(None)
    calendar = exchange_calendars.get_calendar(
        "XKRX", start=min(START, today - pd.Timedelta(days=60)), end=today + pd.Timedelta(days=40),
    )
    day = latest_day(calendar, now)
    window = calendar.sessions_window(day, -market.PRICE_WINDOW)
    first = min(window[0], pd.Timestamp(min(records, default=day.date().isoformat())))
    key = day.date().isoformat()
    error = None
    with requests.Session() as session:
        session.headers.update(market.HEADERS)
        prices = market.fetch_prices(session, first, day)
        row = records.get(key)
        status = "기록됨"
        if row is None:
            try:
                flows = market.fetch_flows(session, window[-(market.SELL_STREAK + 1)], day)
                row = inspect_day(prices, flows, window)
            except SOURCE_ERRORS as exc:
                status, error = "자료 미확인", str(exc)
            else:
                status, row = lock_observation(directory, row, calendar, pd.Timestamp.now(tz=SEOUL))
                if status == "기록됨":
                    records[key] = row

    scored = [score_observation(row, prices, calendar, day) for row in records.values() if row["low_zone"]]
    eligible_days = calendar.sessions_in_range(START, day) if day >= START else []
    missing = [date.date().isoformat() for date in eligible_days if date.date().isoformat() not in records]
    return {
        "date": key, "status": status, "observation": row, "error": error,
        "recorded": len(records), "unrecorded_dates": missing,
        "in_zone": summarize(scored), "signals": summarize([row for row in scored if row["signal"]]),
        "scores": sorted(scored, key=lambda row: row["date"]),
    }


def print_report(result: dict) -> None:
    print(f"{result['date']} 코스피 외국인 순매수 전환 관찰 | {result['status']}")
    row = result["observation"]
    if row:
        signal = "켜짐" if row["signal"] else "꺼짐"
        print(f"{signal} | 종가 {row['close']:,.2f}, 20일 고점 대비 {row['drawdown20_pct']:+.2f}%")
        flows = " / ".join(f"{day[5:]} {value / 1e8:+,.0f}" for day, value in row["foreign_krw"].items())
        print(f"외국인 순매수(억원) {flows} | 당일 기관 {row['institution_krw'] / 1e8:+,.0f}억원")
    if result["error"]:
        print(result["error"])
    print(f"전방 기록 {result['recorded']}일 | 미기록 {len(result['unrecorded_dates'])}일")
    for label, key in (("전환 발생", "signals"), ("저점권 전체", "in_zone")):
        for horizon in HORIZONS:
            stat = result[key][f"d{horizon}"]
            avg = "—" if stat["mean_pct"] is None else f"{stat['mean_pct']:+.2f}%"
            print(f"{label} D+{horizon} {avg} | 상승 {stat['positive']}/{stat['scored']}, 대기 {stat['pending']}, 가격 미확인 {stat['missing']}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="평가일별 채점과 미기록 날짜 포함")
    args = parser.parse_args(argv)
    try:
        result = check()
    except SOURCE_ERRORS as exc:
        print(f"코스피 수급 점검 자료 미확인 ({exc})")
        return 1
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print_report(result)
    return int(result["error"] is not None)
