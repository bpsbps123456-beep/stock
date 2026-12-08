"""Stream V: independent raw-source fetchers (SEC companyfacts/submissions, Alpaca SIP daily bars).

Written from scratch for verification; does not import the build or test stream code.
Caches under cache/verify/. SEC requests use the generic research User-Agent already used by
finviz_rotation_20261119/fundamentals.py and are paced to <= 5 req/s.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
ROOT = STUDY.parents[3]
CACHE = STUDY / "cache" / "verify"
SEC_UA = {"User-Agent": "GBRC-research personal-noncommercial research@example.com"}
_lock = threading.Lock()
_last = [0.0]


def _sec_get(url):
    for attempt in range(5):
        with _lock:
            wait = 0.2 - (time.monotonic() - _last[0])
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.monotonic()
        try:
            r = requests.get(url, headers=SEC_UA, timeout=60)
            if r.status_code == 404:
                return None
            if r.status_code in (429, 503):
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            time.sleep(2 ** attempt)
    raise RuntimeError(url)


def companyfacts(cik: int) -> dict:
    p = CACHE / "sec" / f"facts_{int(cik)}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        raw = _sec_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json")
        p.write_bytes(raw or b"{}")
    return json.loads(p.read_bytes() or b"{}")


def submissions(cik: int) -> dict:
    p = CACHE / "sec" / f"subm_{int(cik)}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        raw = _sec_get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json")
        p.write_bytes(raw or b"{}")
    return json.loads(p.read_bytes() or b"{}")


def _alpaca_keys():
    env = dict(os.environ)
    path = ROOT / ".env"
    if path.exists():
        for line in open(path, encoding="utf-8-sig"):
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    kid = env.get("ALPACA_KEY_ID") or env.get("APCA_API_KEY_ID")
    sec = env.get("ALPACA_SECRET_KEY") or env.get("APCA_API_SECRET_KEY")
    return {"APCA-API-KEY-ID": kid, "APCA-API-SECRET-KEY": sec}


def sip_daily(symbol: str, asof: str | None = None, start="2025-01-01", end="2026-12-07") -> pd.DataFrame | None:
    """Alpaca SIP daily bars: split-adjusted OHLCV plus raw close (as traded). Cached per (symbol, asof)."""
    tag = f"{symbol}_{asof or 'default'}"
    p = CACHE / "sip" / f"{tag}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        b = pd.read_csv(p, index_col=0, parse_dates=True)
        return None if b.empty else b
    head = _alpaca_keys()
    alp = symbol.replace("-", ".")
    out = {}
    for adj in ("split", "raw"):
        params = {"symbols": alp, "timeframe": "1Day", "start": start, "end": end + "T23:59:59Z",
                  "limit": 10000, "adjustment": adj, "feed": "sip"}
        if asof:
            params["asof"] = asof
        rows, token = [], None
        while True:
            if token:
                params["page_token"] = token
            for attempt in range(8):
                time.sleep(0.35)
                try:
                    r = requests.get("https://data.alpaca.markets/v2/stocks/bars", params=params, headers=head, timeout=40)
                except requests.RequestException:
                    if attempt == 7:
                        raise
                    time.sleep(5 * (attempt + 1))
                    continue
                if r.status_code != 429:
                    break
                time.sleep(3 * (attempt + 1))
            if r.status_code in (400, 404, 422):
                break
            r.raise_for_status()
            data = r.json()
            rows += (data.get("bars") or {}).get(alp) or []
            token = data.get("next_page_token")
            if not token:
                break
        if not rows:
            pd.DataFrame().to_csv(p)
            return None
        b = pd.DataFrame(rows)
        b.index = pd.to_datetime(b.t, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
        out[adj] = b.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    bars = out["split"][["open", "high", "low", "close", "volume"]].copy()
    bars["raw_close"] = out["raw"].close.reindex(bars.index)
    bars["raw_volume"] = out["raw"].volume.reindex(bars.index)
    bars = bars[~bars.index.duplicated(keep="last")]
    bars.to_csv(p)
    return bars
