"""2nd study inputs (PREREG_v2.md): long daily history for 200-day filters and 1-hour bars with
pre/post-market sessions for premarket entry. Cached under ../cache/ (git-ignored).
Run: py code/v2_prices.py
"""
from __future__ import annotations

import json

import yfinance as yf

from prices import CACHE, FROZEN, THEME_INVERSE, proxies_for

LONG_START, END = "2024-06-01", "2026-12-05"
HOURLY_START = "2025-12-15"
MARKET = ["SOXX", "SPY", "^VIX"]


def main() -> None:
    events = json.loads(FROZEN.read_text(encoding="utf-8"))["events"]
    syms = sorted({t for e in events for t in proxies_for(e)} | set(THEME_INVERSE.values()) | {"SOXX", "SPY"})
    for t in sorted(set(syms) | set(MARKET)):
        d = yf.download(t, start=LONG_START, end=END, auto_adjust=True, progress=False, multi_level_index=False)
        if d.empty:
            print("daily missing", t)
        else:
            d[["Open", "High", "Low", "Close"]].to_csv(CACHE / f"dl_{t.replace('^', '')}.csv")
    for t in syms:
        h = yf.download(t, start=HOURLY_START, end=END, interval="1h", auto_adjust=False, progress=False,
                        multi_level_index=False, prepost=True)
        if h.empty:
            print("prepost missing", t)
            continue
        h.index = h.index.tz_convert("UTC")
        h[["Open", "High", "Low", "Close"]].to_csv(CACHE / f"hp_{t}.csv")
    print("symbols", len(syms))


if __name__ == "__main__":
    main()
