"""Daily bars 2025-01-02..2026-12-07 for every symbol in the large+mid sample and the S&P 600 roster.

Reuses the prior study's conventions (finviz_rotation_20261119/technicals.py):
Yahoo chart v8 split-adjusted quotes + split events -> split_mult (raw/adjusted), and
Alpaca SIP daily bars (raw + split) for issuers Yahoo no longer publishes.
Caches are written only under cache/build/ of this study.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
ANALYSIS = STUDY.parent
ROT = ANALYSIS / "finviz_rotation_20261119"
sys.path[:0] = [str(ROT)]
import technicals as T  # noqa: E402
import add_midcaps as M  # noqa: E402

CACHE = STUDY / "cache" / "build"
YCACHE = CACHE / "yahoo"
SCACHE = CACHE / "sip"
START, LAST = "2025-01-01", "2026-12-07"
# 05:00 UTC on Dec 8 excludes the Dec 8 session (Yahoo stamps daily bars at the 09:30 ET open).
PERIOD2 = int(pd.Timestamp("2026-12-08T05:00:00", tz="UTC").timestamp())
DROPPED: dict[str, list[str]] = {}
SEC_UA = {"User-Agent": "GBRC-research personal-noncommercial research@example.com"}  # same generic UA as fundamentals.py


def fetch_yahoo(symbol: str) -> str:
    """Return 'ok', 'cached', '404' or 'empty'."""
    YCACHE.mkdir(parents=True, exist_ok=True)
    path = YCACHE / f"{symbol}.json"
    miss = YCACHE / f"{symbol}.missing"
    if path.exists():
        return "cached"
    if miss.exists():
        return miss.read_text()
    params = {"period1": int(pd.Timestamp(START, tz="UTC").timestamp()), "period2": PERIOD2,
              "interval": "1d", "events": "splits"}
    status = "empty"
    for attempt, host in enumerate((T.URL, T.URL.replace("query1", "query2"), T.URL, T.URL)):
        try:
            r = requests.get(host + quote(symbol), params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
            if r.status_code == 404:
                status = "404"
                break
            if r.status_code == 429:
                time.sleep(3 * (attempt + 1))
                continue
            r.raise_for_status()
            payload = r.json()["chart"]["result"][0]
            if payload.get("timestamp"):
                path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
                return "ok"
            status = "empty"
            break
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError):
            time.sleep(1 + attempt)
            continue
    else:
        return "error"
    miss.write_text(status)
    return status


def read_yahoo(symbol: str):
    path = YCACHE / f"{symbol}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    date = pd.to_datetime(data["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
    q = data["indicators"]["quote"][0]
    bars = pd.DataFrame({k: q.get(k) for k in ("open", "high", "low", "close", "volume")},
                        index=date.normalize().tz_localize(None))
    bars = bars.dropna(subset=["open", "close", "volume"])
    bars = bars[~bars.index.duplicated(keep="last")]
    if bars.empty:
        return None
    bad = (bars[["open", "close"]] <= 0).any(axis=1)
    if bad.any():
        # Non-positive quotes (e.g. a zero-volume stub after delisting) are dropped and logged, never filled.
        DROPPED.setdefault(symbol, []).extend(str(d.date()) for d in bars.index[bad])
        bars = bars[~bad]
    factor = pd.Series(1., index=bars.index)
    for event in data.get("events", {}).get("splits", {}).values():
        day = pd.Timestamp(event["date"], unit="s", tz="UTC").tz_convert("America/New_York").date()
        factor.loc[factor.index < pd.Timestamp(day)] *= event["numerator"] / event["denominator"]
    bars["split_mult"] = factor
    return bars.loc[:LAST]


def _alpaca():
    spec = importlib.util.spec_from_file_location("historical_sip_build", ANALYSIS / "alpaca_sip" / "fetch_alpaca.py")
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    return api


def fetch_sip(symbol: str, end: str = LAST):
    """Raw + split-adjusted SIP daily bars (Alpaca). Cached under cache/build/sip/."""
    SCACHE.mkdir(parents=True, exist_ok=True)
    path = SCACHE / f"{symbol}.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    api = _alpaca()
    alp = symbol.replace("-", ".")  # Alpaca class-share notation (CWEN.A)
    params = {"symbols": alp, "start": "2025-01-01", "end": end + "T23:59:59Z", "asof": "-",
              "limit": 10000, "timeframe": "1Day", "feed": "sip"}
    bars = {}
    for adjustment in ("raw", "split"):
        for attempt in range(5):
            try:
                r = requests.get(api.URL, params={**params, "adjustment": adjustment}, headers=api.keys(), timeout=40)
                if r.status_code != 429:
                    break
            except requests.RequestException:
                if attempt == 4:
                    raise
            time.sleep(3 * (attempt + 1))
        if r.status_code in (400, 404, 422):
            return None
        r.raise_for_status()
        data = r.json()
        assert not data.get("next_page_token")
        rows = (data.get("bars") or {}).get(alp)
        if not rows:
            return None
        b = pd.DataFrame(rows)
        b.index = pd.to_datetime(b.t, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
        bars[adjustment] = b.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    out = bars["split"][["open", "high", "low", "close", "volume"]].copy()
    out["split_mult"] = bars["raw"].close / out.close
    out.to_csv(path)
    return out


def prior_sip(symbol: str):
    """Frozen SIP bars written by the prior study (read-only; open/close/volume/split_mult only)."""
    path = T.CACHE.parent / f"sip_{symbol}.csv"
    return pd.read_csv(path, index_col=0, parse_dates=True) if path.exists() else None


def sec_tickers():
    path = CACHE / "sec_tickers_20261208.json"
    if not path.exists():
        r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_UA, timeout=40)
        r.raise_for_status()
        path.write_bytes(r.content)
    rows = json.loads(path.read_bytes()).values()
    by_cik = {}
    for r in rows:
        by_cik.setdefault(str(r["cik_str"]), []).append(r["ticker"].replace(".", "-"))
    return by_cik, {r["ticker"].replace(".", "-"): str(r["cik_str"]) for r in rows}


def fetch_all(symbols, workers=8):
    symbols = sorted(set(symbols))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(symbols, pool.map(fetch_yahoo, symbols)))


if __name__ == "__main__":
    print(fetch_all(sys.argv[1:]))
