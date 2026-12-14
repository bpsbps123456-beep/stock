"""Completed regular-session prices for the daily defensive paper account (§3.3)."""

from __future__ import annotations

from datetime import datetime, timedelta
import json

import requests

from . import config, daily_defense as daily, defensive_screener as sip
from .common import write_once

START_MINUTES = 15
SOURCE = "alpaca_sip_raw_1min"
WAIT = timedelta(minutes=20)


def window(day):
    cal = config.market_calendar()
    return (cal.session_open(day).to_pydatetime() + timedelta(minutes=START_MINUTES),
            cal.session_close(day).to_pydatetime())


def fetch(day, symbols):
    """Aggregate only regular SIP minutes after activation, excluding the closing auction."""
    begin, end = window(day)
    key, secret = sip._alpaca_credentials()
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    aliases = {tk.replace("-", "."): tk for tk in symbols}
    params = dict(symbols=",".join(aliases), timeframe="1Min", adjustment="raw", asof="-",
                  feed="sip", start=begin.isoformat(), end=(end - timedelta(seconds=1)).isoformat(),
                  limit=10000)
    series = {tk: {} for tk in symbols}
    while True:
        response = requests.get(sip.ALPACA_BARS_URL, params=params, headers=headers, timeout=20)
        response.raise_for_status()
        page = response.json()
        for name, bars in (page.get("bars") or {}).items():
            if name not in aliases:
                continue
            for b in bars:
                t = datetime.fromisoformat(b["t"].replace("Z", "+00:00"))
                if begin <= t < end and all(daily.positive(b[k]) for k in ("h", "c", "v")):
                    series[aliases[name]][t] = (b["h"], b["c"])
        token = page.get("next_page_token")
        if not token:
            break
        if params.get("page_token") == token:
            raise daily.Unavailable("1분봉 다음 페이지를 확인하지 못했습니다.")
        params["page_token"] = token
    result = {}
    for tk, bars in series.items():
        if not bars or min(bars) >= begin + timedelta(minutes=5) or max(bars) < end - timedelta(minutes=5):
            raise daily.Unavailable(f"{day} {tk} 정규장 앞뒤 1분봉 확인 대기")
        result[tk] = dict(high=max(x[0] for x in bars.values()), last=bars[max(bars)][1],
                          count=len(bars))
    return result


def settlement(signal, now=None):
    """One immutable price record per signal. A retry cannot overwrite it."""
    day = signal["session"]
    path = daily.folder() / "fills" / (day + ".json")
    real = config.real_record(path)
    symbols = sorted(r["ticker"] for r in signal["names"])
    now = now or datetime.now(config.NY)
    if signal["late"] or now < window(day)[1] + WAIT:
        raise daily.Unavailable(f"{day} 방어 익절 정산 대기 · 정규장 마감 20분 뒤 확인합니다.")
    try:
        if not path.exists() and not real.exists():
            fresh = dict(session=day, signal=signal["sha256"], source=SOURCE,
                         start_minutes=START_MINUTES, bars=fetch(day, symbols))
            fresh["sha256"] = daily.signature(fresh)
            write_once(path, fresh)
        record = json.loads((path if path.exists() else real).read_bytes())
        if (record["session"] != day or record["signal"] != signal["sha256"]
                or record["source"] != SOURCE or record["start_minutes"] != START_MINUTES
                or record["sha256"] != daily.signature(record) or sorted(record["bars"]) != symbols
                or any(not (daily.positive(b["high"]) and daily.positive(b["last"]) and
                            b["high"] >= b["last"] and b["count"] > 0)
                       for b in record["bars"].values())):
            raise ValueError
        return record["bars"]
    except daily.Unavailable:
        raise
    except Exception as exc:
        raise daily.Unavailable(f"{day} 미국 정규장 1분봉과 방어 명단 확인 대기") from exc


def reached(high, limit):
    """Requiring one cent of penetration is a simulation convention, not a fill guarantee."""
    return high + 1e-10 >= limit + 0.01
