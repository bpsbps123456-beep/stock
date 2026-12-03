"""Price inputs for the news-shock short study (fetched only after events_frozen.json exists).

Daily OHLC (split/dividend adjusted) and 1-hour bars come from yfinance and are cached under
../cache/ (git-ignored). Run: py code/prices.py  — it refuses to run before the event freeze.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / "cache"
FROZEN = ROOT / "events_frozen.json"

# Fixed by PREREG.md: theme -> primary proxy basket (1x short), actual inverse instrument (long).
THEME_PROXY = {
    "SEMIS": ["SOXX"],
    "MEMORY": ["MU"],
    "AI_BIGTECH": ["QQQ"],
    "SOFTWARE": ["IGV"],
    "AI_INFRA": ["CRWV", "ORCL", "NBIS"],
    "CRYPTO": ["IBIT"],
    "QUANTUM": ["IONQ", "RGTI", "QBTS"],
    "AI_POWER": ["OKLO", "CEG", "VST"],
    "BROAD_MARKET": ["SPY"],
    "EV_TSLA": ["TSLA"],
}
THEME_INVERSE = {"SEMIS": "SOXS", "AI_BIGTECH": "SQQQ", "CRYPTO": "SBIT", "BROAD_MARKET": "SPXU", "EV_TSLA": "TSLQ"}
REFERENCE_24H = "BTC-USD"
DAILY_START, END = "2025-09-01", "2026-12-05"
HOURLY_START = "2025-12-15"


def proxies_for(event: dict) -> list[str]:
    if event["theme"] == "OTHER":
        return [event["other_proxy"].strip().upper()]
    return THEME_PROXY[event["theme"]]


def needed_tickers(events: list[dict]) -> tuple[list[str], list[str]]:
    daily = {REFERENCE_24H, *THEME_INVERSE.values()}
    hourly = {REFERENCE_24H}
    for e in events:
        for t in proxies_for(e):
            daily.add(t)
            hourly.add(t)
    return sorted(daily), sorted(hourly)


def _save(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path)


def fetch() -> None:
    if not FROZEN.exists():
        sys.exit("events_frozen.json 없음: 사건 목록을 고정한 뒤에 가격을 받는다 (PREREG.md)")
    events = json.loads(FROZEN.read_text(encoding="utf-8"))["events"]
    daily, hourly = needed_tickers(events)
    CACHE.mkdir(exist_ok=True)
    for t in daily:
        d = yf.download(t, start=DAILY_START, end=END, auto_adjust=True, progress=False, multi_level_index=False)
        if d.empty:
            print("daily missing", t)
            continue
        _save(d[["Open", "High", "Low", "Close", "Volume"]], CACHE / f"d_{t}.csv")
    for t in hourly:
        h = yf.download(t, start=HOURLY_START, end=END, interval="1h", auto_adjust=True, progress=False,
                        multi_level_index=False, prepost=False)
        if h.empty:
            print("hourly missing", t)
            continue
        h.index = h.index.tz_convert("UTC")
        _save(h[["Open", "High", "Low", "Close"]], CACHE / f"h_{t}.csv")
    print("daily", len(daily), "hourly", len(hourly))


def load_daily(t: str) -> pd.DataFrame | None:
    p = CACHE / f"d_{t}.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, index_col=0, parse_dates=True)
    d.index = pd.DatetimeIndex(d.index).normalize()
    return d.dropna(subset=["Open"])


def load_hourly(t: str) -> pd.DataFrame | None:
    p = CACHE / f"h_{t}.csv"
    if not p.exists():
        return None
    h = pd.read_csv(p, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True)
    return h.dropna(subset=["Open"])


if __name__ == "__main__":
    fetch()
