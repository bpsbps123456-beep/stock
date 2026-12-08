"""FINVIZ-independent US full-universe monthly defensive screener.

Reconstructs both the active §3.1 defensive basket (`current`) and the §3.2
30/40/175 paper alternative (`sma30_40_175`) strictly from completed US regular
closes and point-in-time SEC EDGAR filings (`filed < signal_date`):

1. Universe: Nasdaq public stock screener (common stocks, marketCap >= $1.5B,
   US or blank country; final US domicile verified from SEC business address).
2. Technicals: Alpaca SIP split-adjusted daily bars (250 sessions through
   `signal_date`, plus `signal_date` raw bar for as-traded price & share units).
   - Shared gates: price > $10, prior 63-session mean volume > 500,000,
     relative volume > 1.0, Wilder RSI(14) > 40.
   - `current`: close > SMA(50), close > SMA(200), SMA(20) > SMA(50) (200 sessions).
   - `sma30_40_175`: close > SMA(40), close > SMA(175), SMA(30) > SMA(40) (175 sessions).
3. Fundamentals & issuer dedup (checked in `-rel_vol` rank order until both
   variants fill 7 passing names):
   - SEC EDGAR `submissions` business address in the 50 US states + DC.
   - SEC EDGAR `companyfacts` latest periodic filing (`10-K`/`10-Q` & amendments)
     with `filed < signal_date` and `0 <= (signal_date - period) <= 170` days.
   - As-of market cap > $2B, current ratio > 1.5, and `0 <= debt/equity < 0.5`
     (`current`) or `< 1.0` (`sma30_40_175`).
   - Institutional ownership > 40% (Yahoo Finance latest 13F summary; noted in
     record metadata because free point-in-time historical 13F is unavailable).
   - Distinct SEC issuer CIK dedup on the top-7 ranked tickers (duplicate issuer
     slots remain USD cash, matching `finviz_basket._distinct_issuers`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time as dtime, timedelta
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

from . import config, finviz_basket as basket_store, finviz_trend as trend_store
from .common import read_cache, write_atomic
from .config import market_calendar

SOURCE = "self_screen_sip_sec"
NASDAQ_LIST = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=10000&download=true"
NASDAQ_HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
SEC_HEADERS = {
    "User-Agent": "GBRC-research personal-noncommercial research@example.com",
    "Accept-Encoding": "gzip, deflate",
}
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ALPACA_BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"

UNIVERSE_CACHE = config.CACHE / "us_midcap_universe.json"
SEC_TICKERS_CACHE = config.CACHE / "sec_tickers.json"
SEC_FACTS_DIR = config.CACHE / "sec_facts"
INST_OWN_CACHE = config.CACHE / "inst_own_cache.json"

UNIVERSE_MIN_CAP = 1.5e9       # Slight margin below $2B so historical $2B+ names stay in pool
SCREEN_MIN_CAP = 2.0e9
UNIVERSE_MAX_AGE_H = 24
SEC_TICKERS_MAX_AGE_H = 24
SIP_LOOKBACK_SESSIONS = 250    # >= 200 for SMA200 and full Wilder RSI(14) convergence
SIP_BATCH_SIZE = 38            # 38 * 250 = 9,500 bars < 10,000 page limit
MAX_FILING_AGE_DAYS = 170

NOT_COMMON = re.compile(
    r"Warrant|\bUnits?\b|\bRights?\b|Preferred|\bNotes\b|Debentures|\bETF\b|\bTrust\b",
    re.I,
)
CLEAN_SYMBOL = re.compile(r"^[A-Z]{1,5}(?:-[A-Z])?$")

US_STATES = frozenset({
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
    "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
    "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
    "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
    "DC",
})

PERIODIC_FORMS = frozenset({"10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "20-F/A"})

XBRL_TAGS = frozenset({
    "AssetsCurrent",
    "LiabilitiesCurrent",
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    "Assets",
    "Liabilities",
    "CommonStockSharesOutstanding",
    "EntityCommonStockSharesOutstanding",
    "LongTermDebt",
    "LongTermDebtCurrent",
    "LongTermDebtNoncurrent",
    "ShortTermBorrowings",
    "DebtCurrent",
    "CommercialPaper",
    "ShortTermBankLoansAndNotesPayable",
    "FinanceLeaseLiability",
    "LongTermDebtAndCapitalLeaseObligations",
    "LongTermDebtAndCapitalLeaseObligationsCurrent",
    "LongTermDebtAndCapitalLeaseObligationsNoncurrent",
    "DebtLongtermAndShorttermCombinedAmount",
})

VARIANTS = {
    "current": {
        "short": 20,
        "medium": 50,
        "long": 200,
        "min_sessions": 200,
        "cur_ratio_min": 1.5,
        "debt_eq_max": 0.5,
        "screen_url": basket_store.SCREEN_URL,
        "directory": lambda: basket_store.DIRECTORY,
        "live_source": "finviz_close",
    },
    "sma30_40_175": {
        "short": 30,
        "medium": 40,
        "long": 175,
        "min_sessions": 175,
        "cur_ratio_min": 1.5,
        "debt_eq_max": 1.0,
        "screen_url": trend_store.SCREEN_URL,
        "directory": lambda: trend_store.DIRECTORY,
        "live_source": trend_store.SOURCE,
    },
}

_SEC_LOCK = threading.Lock()
_SEC_LAST_TS = 0.0
_SEC_GAP_SEC = 0.14
_SEC_SESSION = requests.Session()
_SEC_SESSION.headers.update(SEC_HEADERS)
_ALPACA_LOCAL = threading.local()


# ---------------------------------------------------------------------------
# Pure financial & technical math (identical to the validated research specs)
# ---------------------------------------------------------------------------

def wilder_rsi(closes: list[float] | np.ndarray, period: int = 14) -> float | None:
    """Wilder RSI(14) at the final close, matching finviz_rotation technicals.rsi()."""
    arr = np.asarray(closes, dtype=float)
    if len(arr) <= period or not np.all(np.isfinite(arr)):
        return None
    diff = np.diff(arr)
    gains = np.clip(diff, 0.0, None)
    losses = np.clip(-diff, 0.0, None)
    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))
    alpha = 1.0 / period
    for g, l in zip(gains[period:], losses[period:]):
        avg_gain = avg_gain * (1.0 - alpha) + float(g) * alpha
        avg_loss = avg_loss * (1.0 - alpha) + float(l) * alpha
    total = avg_gain + avg_loss
    if total <= 0.0:
        return None
    return 100.0 * avg_gain / total


def debt_ratio(facts: dict[str, float]) -> tuple[float | None, str]:
    """Reconstruct disclosed borrowings / parent equity (same logic as research fundamentals.py)."""
    eq = facts.get("StockholdersEquity")
    if not eq or eq <= 0:
        return None, "missing_equity"
    combined = facts.get("DebtLongtermAndShorttermCombinedAmount")
    tagged = [
        facts.get("LongTermDebtAndCapitalLeaseObligations"),
        facts.get("LongTermDebt"),
    ]
    total_lt = next((v for v in tagged if v is not None), None)
    noncurrent = next(
        (
            facts[k]
            for k in (
                "LongTermDebtAndCapitalLeaseObligationsNoncurrent",
                "LongTermDebtNoncurrent",
            )
            if k in facts
        ),
        None,
    )
    due = next(
        (
            facts[k]
            for k in (
                "LongTermDebtAndCapitalLeaseObligationsCurrent",
                "LongTermDebtCurrent",
            )
            if k in facts
        ),
        None,
    )
    st_parts = [facts.get(k) for k in ("CommercialPaper", "ShortTermBankLoansAndNotesPayable")]
    short = facts.get("ShortTermBorrowings", sum(x for x in st_parts if x is not None))
    if combined is not None:
        debt = combined
    elif total_lt is not None:
        debt = total_lt + max(short, facts.get("DebtCurrent", 0.0) - (due or 0.0))
    elif noncurrent is not None:
        debt = noncurrent + max((due or 0.0) + short, facts.get("DebtCurrent", 0.0))
    else:
        liab = facts.get("Liabilities")
        if liab is not None and 0 <= liab < eq:
            return float(liab / eq), "liabilities_upper_bound"
        return None, "missing_debt"
    if not any(k.startswith("LongTermDebtAndCapitalLeaseObligations") for k in facts):
        debt += facts.get("FinanceLeaseLiability", 0.0)
    return float(debt / eq), "reported_borrowings"


def evaluate_technicals(
    bars: dict[str, tuple[float, float, float]],
    sessions: list[str],
    *,
    split_mult: float = 1.0,
) -> dict[str, Any] | None:
    """Evaluate shared price/volume/RSI gates and both MA variant gates on completed sessions.

    `bars` maps session date string -> (open, close, volume) in split-adjusted units.
    `split_mult` is `raw_close / split_close` on `sessions[-1]` (1.0 if no post-signal split).
    """
    if not bars or not sessions or sessions[-1] not in bars:
        return None
    if not (math.isfinite(split_mult) and split_mult > 0):
        return None

    # Require contiguous sessions from the end (no internal gaps in the trailing window)
    present_days = [d for d in sessions if d in bars]
    if len(present_days) < 175:
        return None
    if present_days != sessions[-len(present_days):]:
        # Allow missing dates only before the last 175 sessions (recent IPOs)
        tail175 = sessions[-175:]
        if not all(d in bars for d in tail175):
            return None
        # Find the longest contiguous suffix
        contig: list[str] = []
        for d in reversed(sessions):
            if d in bars:
                contig.append(d)
            else:
                break
        present_days = list(reversed(contig))

    closes = [bars[d][1] for d in present_days]
    vols = [bars[d][2] for d in present_days]
    if not all(math.isfinite(c) and c > 0 for c in closes):
        return None
    if not all(math.isfinite(v) and v >= 0 for v in vols) or vols[-1] <= 0:
        return None

    # Prior 63 sessions average volume (strictly before signal_date)
    prior_vols = vols[-64:-1]
    if len(prior_vols) < 63:
        return None
    avg_vol_split = fmean(prior_vols)
    if avg_vol_split <= 0:
        return None

    rel_vol = vols[-1] / avg_vol_split
    price_as_traded = closes[-1] * split_mult
    avg_vol_as_traded = avg_vol_split / split_mult

    if price_as_traded <= 10.0 or avg_vol_as_traded <= 500_000.0 or rel_vol <= 1.0:
        return None

    rsi_val = wilder_rsi(closes, 14)
    if rsi_val is None or rsi_val <= 40.0:
        return None

    last_close = closes[-1]
    pass_current = False
    if len(closes) >= 200:
        sma20 = fmean(closes[-20:])
        sma50 = fmean(closes[-50:])
        sma200 = fmean(closes[-200:])
        pass_current = (sma20 > sma50) and (last_close > sma50) and (last_close > sma200)

    sma30 = fmean(closes[-30:])
    sma40 = fmean(closes[-40:])
    sma175 = fmean(closes[-175:])
    pass_alt = (sma30 > sma40) and (last_close > sma40) and (last_close > sma175)

    if not (pass_current or pass_alt):
        return None

    return {
        "close": price_as_traded,
        "split_close": last_close,
        "split_mult": split_mult,
        "volume": vols[-1] / split_mult,
        "avg_vol": avg_vol_as_traded,
        "rel_vol": rel_vol,
        "rsi": rsi_val,
        "pass_current": pass_current,
        "pass_sma30_40_175": pass_alt,
    }


def extract_sec_statements(companyfacts: dict[str, Any], *, min_period: str = "2024-01-01") -> list[dict[str, Any]]:
    """Compress raw SEC EDGAR companyfacts JSON into periodic balance-sheet rows."""
    facts_root = companyfacts.get("facts") or {}
    periods: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    for taxonomy in ("dei", "us-gaap"):
        for tag, concept in (facts_root.get(taxonomy) or {}).items():
            if tag not in XBRL_TAGS:
                continue
            unit = "shares" if "SharesOutstanding" in tag else "USD"
            for obs in (concept.get("units") or {}).get(unit, []):
                form = obs.get("form")
                filed = obs.get("filed")
                end = obs.get("end")
                accn = obs.get("accn")
                val = obs.get("val")
                if (
                    form not in PERIODIC_FORMS
                    or "start" in obs
                    or not filed
                    or not end
                    or not accn
                    or val is None
                    or end < min_period
                    or end > filed
                ):
                    continue
                periods.setdefault((filed, accn), {}).setdefault(end, {})[tag] = float(val)

    rows: list[dict[str, Any]] = []
    for (filed, accn), times in sorted(periods.items()):
        bs_end = max(
            (d for d, v in times.items() if "Assets" in v or "AssetsCurrent" in v),
            default=None,
        )
        if not bs_end:
            continue
        filed_dt = date.fromisoformat(filed)
        period_dt = date.fromisoformat(bs_end)
        if (filed_dt - period_dt).days > MAX_FILING_AGE_DAYS:
            continue
        snap = dict(times[bs_end])
        share_date = max(
            (d for d, v in times.items() if d >= bs_end and "EntityCommonStockSharesOutstanding" in v),
            default=None,
        )
        shares = (
            times[share_date]["EntityCommonStockSharesOutstanding"]
            if share_date
            else snap.get("CommonStockSharesOutstanding")
        )
        rows.append({
            "filed": filed,
            "accession": accn,
            "period": bs_end,
            "share_date": share_date or bs_end,
            "shares": shares,
            "facts": snap,
        })
    return rows


def evaluate_fundamentals(
    profile: dict[str, Any],
    signal_date: str,
    raw_close: float,
    *,
    nasdaq_market_cap: float | None = None,
) -> dict[str, Any] | None:
    """Evaluate point-in-time US domicile, market cap, current ratio, and debt/equity."""
    if not profile:
        return None
    state = (profile.get("business_state") or "").strip().upper()
    if state not in US_STATES:
        return None

    # Strictly earlier filing calendar date so an after-hours filing on signal_date is excluded.
    eligible = [r for r in (profile.get("statements") or []) if r.get("filed") and r["filed"] < signal_date]
    if not eligible:
        return None
    eligible.sort(key=lambda r: (r["filed"], r["period"], r["accession"]))
    latest = eligible[-1]

    sig_dt = date.fromisoformat(signal_date)
    period_dt = date.fromisoformat(latest["period"])
    age = (sig_dt - period_dt).days
    if not (0 <= age <= MAX_FILING_AGE_DAYS):
        return None

    facts = latest.get("facts") or {}
    ca = facts.get("AssetsCurrent")
    cl = facts.get("LiabilitiesCurrent")
    if ca is None or cl is None or cl <= 0:
        return None
    cur_ratio = float(ca / cl)

    de, debt_method = debt_ratio(facts)
    if de is None or not math.isfinite(de) or de < 0:
        return None

    shares = latest.get("shares")
    if shares and shares > 0 and raw_close > 0:
        mcap = float(shares * raw_close)
        cap_source = "sec_shares_x_close"
    elif nasdaq_market_cap and nasdaq_market_cap > 0:
        mcap = float(nasdaq_market_cap)
        cap_source = "nasdaq_fallback"
    else:
        return None

    if mcap <= SCREEN_MIN_CAP:
        return None

    return {
        "business_state": state,
        "filed": latest["filed"],
        "period": latest["period"],
        "current_ratio": cur_ratio,
        "debt_equity": de,
        "debt_method": debt_method,
        "market_cap": mcap,
        "cap_source": cap_source,
    }


def dedup_by_cik(ranked: list[str], ticker_to_cik: dict[str, int]) -> list[str]:
    """Keep first symbol per distinct SEC issuer CIK; duplicates become empty cash slots."""
    seen: set[int] = set()
    held: list[str] = []
    for sym in ranked:
        cik = int(ticker_to_cik.get(sym, 0))
        if cik <= 0:
            raise basket_store.BasketError(f"SEC 발행사 식별자를 확인할 수 없습니다: {sym}")
        if cik not in seen:
            held.append(sym)
            seen.add(cik)
    return held


# ---------------------------------------------------------------------------
# External data adapters (Nasdaq, Alpaca SIP, SEC EDGAR, Yahoo 13F summary)
# ---------------------------------------------------------------------------

def _alpaca_credentials() -> tuple[str, str]:
    env = dict(os.environ)
    dotenv = config.ROOT / ".env"
    if dotenv.exists():
        for line in dotenv.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip("\"'"))
    key = env.get("ALPACA_KEY_ID") or env.get("APCA_API_KEY_ID") or ""
    secret = env.get("ALPACA_SECRET_KEY") or env.get("APCA_API_SECRET_KEY") or ""
    if not (key and secret):
        raise basket_store.BasketError("Alpaca API 키(.env)가 없어 월말 SIP 일봉을 조회할 수 없습니다")
    return key, secret


def _sec_get(url: str) -> bytes | None:
    """Rate-limited SEC EDGAR GET (<= ~7 req/s, keep-alive) with transient backoff."""
    global _SEC_LAST_TS
    for attempt in range(4):
        with _SEC_LOCK:
            wait = _SEC_GAP_SEC - (time.monotonic() - _SEC_LAST_TS)
            if wait > 0:
                time.sleep(wait)
            _SEC_LAST_TS = time.monotonic()
        try:
            resp = _SEC_SESSION.get(url, timeout=30)
            if resp.status_code == 404:
                return None
            if resp.status_code in (429, 500, 502, 503, 504):
                if attempt == 3:
                    resp.raise_for_status()
                time.sleep(1.5 * (2**attempt))
                continue
            resp.raise_for_status()
            return resp.content
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(1.5 * (2**attempt))
    return None


def load_us_universe(*, force: bool = False, cache_path: Path = UNIVERSE_CACHE) -> dict[str, dict[str, Any]]:
    """Fetch Nasdaq public screener common stocks (US or blank country, mcap >= $1.5B)."""
    cached = None if force else read_cache(cache_path)
    if cached and time.time() - cached.get("epoch", 0) < UNIVERSE_MAX_AGE_H * 3600:
        syms = cached.get("symbols")
        if isinstance(syms, dict) and len(syms) >= 500:
            return syms

    resp = requests.get(NASDAQ_LIST, headers=NASDAQ_HEADERS, timeout=30)
    resp.raise_for_status()
    rows = ((resp.json().get("data") or {}).get("rows")) or []
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        raw_sym = (row.get("symbol") or "").strip().upper()
        if not raw_sym or "^" in raw_sym or "/" in raw_sym:
            continue
        sym = raw_sym.replace(".", "-")
        if not CLEAN_SYMBOL.fullmatch(sym):
            continue
        country = (row.get("country") or "").strip()
        if country not in ("United States", ""):
            continue
        name = (row.get("name") or "").strip()
        if NOT_COMMON.search(name):
            continue
        mc_str = str(row.get("marketCap") or "").replace(",", "").strip()
        try:
            mc = float(mc_str)
        except ValueError:
            continue
        if not (math.isfinite(mc) and mc >= UNIVERSE_MIN_CAP):
            continue
        out[sym] = {
            "name": name,
            "country": country,
            "market_cap": mc,
            "sector": (row.get("sector") or "").strip(),
        }

    if len(out) < 500:
        raise basket_store.BasketError("미국 중대형주 목록을 정상적으로 불러오지 못했습니다")
    write_atomic(cache_path, {"epoch": time.time(), "count": len(out), "symbols": out}, indent=None)
    return out


def load_sec_tickers(*, force: bool = False, cache_path: Path = SEC_TICKERS_CACHE) -> dict[str, int]:
    """Return mapping of normalized ticker (e.g. BRK-B) -> SEC CIK integer."""
    cached = None if force else read_cache(cache_path)
    if cached and time.time() - cached.get("epoch", 0) < SEC_TICKERS_MAX_AGE_H * 3600:
        mapping = cached.get("tickers")
        if isinstance(mapping, dict) and len(mapping) >= 1000:
            return {k: int(v) for k, v in mapping.items()}

    raw = _sec_get(SEC_TICKERS_URL)
    if not raw:
        raise basket_store.BasketError("SEC 발행사 목록을 불러오지 못했습니다")
    data = json.loads(raw.decode("utf-8"))
    mapping = {
        str(r["ticker"]).upper().replace(".", "-"): int(r["cik_str"])
        for r in data.values()
        if r.get("ticker") and r.get("cik_str")
    }
    write_atomic(cache_path, {"epoch": time.time(), "tickers": mapping}, indent=None)
    return mapping


def load_sec_profile(cik: int, signal_date: str, *, cache_dir: Path = SEC_FACTS_DIR) -> dict[str, Any] | None:
    """Fetch and cache compressed SEC business address + periodic balance-sheet rows for `cik`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"CIK{cik:010d}.json"
    cached = read_cache(path)
    if cached and str(cached.get("fetched_date", "")) >= signal_date:
        return cached

    sub_raw = _sec_get(SEC_SUBMISSIONS_URL.format(cik=cik))
    if not sub_raw:
        return None
    sub = json.loads(sub_raw.decode("utf-8"))
    biz = ((sub.get("addresses") or {}).get("business")) or {}
    state = (biz.get("stateOrCountry") or "").strip().upper()
    entity_name = (sub.get("name") or "").strip()

    statements: list[dict[str, Any]] = []
    if state in US_STATES:
        facts_raw = _sec_get(SEC_FACTS_URL.format(cik=cik))
        if facts_raw:
            statements = extract_sec_statements(json.loads(facts_raw.decode("utf-8")))

    profile = {
        "cik": int(cik),
        "entity_name": entity_name,
        "business_state": state,
        "fetched_date": date.today().isoformat(),
        "statements": statements,
    }
    write_atomic(path, profile, indent=None)
    return profile


def _alpaca_bars_batch(
    symbols: list[str],
    first: str,
    last: str,
    cutoff: datetime,
    *,
    adjustment: str,
    headers: dict[str, str],
) -> dict[str, dict[str, tuple[float, float, float]]]:
    """Fetch one batch of Alpaca SIP daily bars with full pagination & retry."""
    vendor = {s.replace("-", "."): s for s in symbols}
    end = min(datetime.combine(date.fromisoformat(last) + timedelta(days=1), dtime.min, config.NY), cutoff)
    params: dict[str, Any] = {
        "symbols": ",".join(vendor),
        "timeframe": "1Day",
        "start": first,
        "end": end.isoformat(),
        "adjustment": adjustment,
        "asof": "-",
        "feed": "sip",
        "limit": 10000,
    }
    sess = getattr(_ALPACA_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        _ALPACA_LOCAL.session = sess
    out: dict[str, dict[str, tuple[float, float, float]]] = {}
    while True:
        data = None
        for attempt in range(4):
            try:
                resp = sess.get(ALPACA_BARS_URL, headers=headers, params=params, timeout=30)
                if resp.status_code in (429, 500, 502, 503, 504):
                    if attempt == 3:
                        resp.raise_for_status()
                    time.sleep(1.5 * (2**attempt))
                    continue
                resp.raise_for_status()
                data = resp.json()
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (2**attempt))
        if not data:
            break
        for name, bars in (data.get("bars") or {}).items():
            sym = vendor.get(name)
            if not sym:
                continue
            bucket = out.setdefault(sym, {})
            for r in bars:
                day = datetime.fromisoformat(r["t"].replace("Z", "+00:00")).astimezone(config.NY).date().isoformat()
                if first <= day <= last and r["v"] > 0 and r["c"] > 0:
                    bucket[day] = (float(r["o"]), float(r["c"]), float(r["v"]))
        token = data.get("next_page_token")
        if not token:
            break
        params["page_token"] = token
    return out


def fetch_sip_bars(
    symbols: list[str],
    first: str,
    last: str,
    cutoff: datetime,
    *,
    adjustment: str = "split",
    batch_size: int = SIP_BATCH_SIZE,
    workers: int = 6,
) -> dict[str, dict[str, tuple[float, float, float]]]:
    """Fetch Alpaca SIP daily bars for `symbols` across parallel batches."""
    if not symbols:
        return {}
    key, secret = _alpaca_credentials()
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    batches = [symbols[i : i + batch_size] for i in range(0, len(symbols), batch_size)]
    merged: dict[str, dict[str, tuple[float, float, float]]] = {}

    def run(chunk: list[str]) -> dict[str, dict[str, tuple[float, float, float]]]:
        return _alpaca_bars_batch(chunk, first, last, cutoff, adjustment=adjustment, headers=headers)

    if len(batches) == 1 or workers <= 1:
        for chunk in batches:
            merged.update(run(chunk))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(run, batches):
                merged.update(part)
    return merged


def institutional_ownership(symbol: str, *, cache: dict[str, Any] | None = None) -> float | None:
    """Read institutional ownership ratio (0..1+) via yfinance (latest 13F summary)."""
    if cache is not None and symbol in cache:
        val = cache[symbol]
        return float(val) if isinstance(val, (int, float)) and math.isfinite(val) else None

    import yfinance as yf

    val: float | None = None
    try:
        tk = yf.Ticker(symbol)
        info = tk.info or {}
        raw = info.get("heldPercentInstitutions")
        if isinstance(raw, (int, float)) and math.isfinite(raw):
            val = float(raw)
        else:
            mh = getattr(tk, "major_holders", None)
            if mh is not None and not mh.empty:
                for key in ("institutionsPercentHeld", "institutionsFloatPercentHeld"):
                    if key in mh.index:
                        v = float(mh.loc[key].iloc[0])
                        if math.isfinite(v):
                            val = v
                            break
    except Exception:
        val = None

    if cache is not None:
        cache[symbol] = val
    return val


def _load_inst_cache(path: Path = INST_OWN_CACHE) -> dict[str, Any]:
    today = date.today().isoformat()
    cached = read_cache(path)
    if cached and cached.get("date") == today and isinstance(cached.get("values"), dict):
        return dict(cached["values"])
    return {}


def _save_inst_cache(values: dict[str, Any], path: Path = INST_OWN_CACHE) -> None:
    write_atomic(path, {"date": date.today().isoformat(), "values": values}, indent=None)


# ---------------------------------------------------------------------------
# End-to-end screening & month-basket freezing
# ---------------------------------------------------------------------------

def screen_both(
    signal_date: str,
    now: datetime | None = None,
    *,
    universe: dict[str, dict[str, Any]] | None = None,
    ticker_to_cik: dict[str, int] | None = None,
    bars_fetcher=None,
    profile_loader=None,
    inst_loader=None,
) -> dict[str, dict[str, Any]]:
    """Run the full US defensive screener for `signal_date` and return both variants."""
    now = now or datetime.now(config.NY)
    if now.tzinfo is None:
        raise basket_store.BasketError("수집 시각에 시간대가 필요합니다")
    cal = market_calendar()
    if not cal.is_session(signal_date):
        raise basket_store.BasketError(f"{signal_date}은 미국 정규 거래일이 아닙니다")
    start_window, _ = basket_store._window(signal_date)
    if now < start_window:
        raise basket_store.BasketError(f"{signal_date} 정규장 마감 후 25분이 지나야 집계할 수 있습니다")

    start_sess = cal.session_offset(signal_date, 1 - SIP_LOOKBACK_SESSIONS)
    sessions = cal.sessions_in_range(start_sess, signal_date).strftime("%Y-%m-%d").tolist()
    cutoff = now - timedelta(minutes=16)

    uni = universe if universe is not None else load_us_universe()
    symbols = sorted(uni)
    fetch = bars_fetcher or fetch_sip_bars
    split_bars = fetch(symbols, sessions[0], signal_date, cutoff, adjustment="split")

    # Quick pre-filter on split-adjusted bars (allowing price > 2 before raw split adjustment)
    pre_candidates: list[str] = []
    for sym in symbols:
        sb = split_bars.get(sym)
        if not sb or signal_date not in sb or len(sb) < 175:
            continue
        if sb[signal_date][1] <= 2.0:
            continue
        pre_candidates.append(sym)

    # First pass with split_mult=1.0 to narrow to real technical passers (typically 60..200 names),
    # then verify exact as-traded split multiplier on signal_date via raw SIP bars.
    rough_pass: list[str] = []
    for sym in pre_candidates:
        if evaluate_technicals(split_bars[sym], sessions, split_mult=1.0) is not None:
            rough_pass.append(sym)

    raw_bars = (
        fetch(rough_pass, signal_date, signal_date, cutoff, adjustment="raw", batch_size=100)
        if rough_pass
        else {}
    )

    tech_rows: list[tuple[str, dict[str, Any]]] = []
    for sym in rough_pass:
        sb = split_bars[sym]
        split_close = sb[signal_date][1]
        rb = (raw_bars.get(sym) or {}).get(signal_date)
        split_mult = (rb[1] / split_close) if (rb and rb[1] > 0 and split_close > 0) else 1.0
        feat = evaluate_technicals(sb, sessions, split_mult=split_mult)
        if feat is not None:
            tech_rows.append((sym, feat))

    # Exact FINVIZ sort order: relative volume descending, then symbol ascending
    tech_rows.sort(key=lambda item: (-item[1]["rel_vol"], item[0]))

    cik_map = ticker_to_cik if ticker_to_cik is not None else load_sec_tickers()
    get_profile = profile_loader or load_sec_profile
    inst_cache = _load_inst_cache() if inst_loader is None else None
    get_inst = inst_loader or (lambda s: institutional_ownership(s, cache=inst_cache))

    ranked: dict[str, list[str]] = {"current": [], "sma30_40_175": []}
    picked_meta: dict[str, list[dict[str, Any]]] = {"current": [], "sma30_40_175": []}
    checked_sec = 0

    try:
        for sym, feat in tech_rows:
            need_cur = len(ranked["current"]) < 7 and feat["pass_current"]
            need_alt = len(ranked["sma30_40_175"]) < 7 and feat["pass_sma30_40_175"]
            if not (need_cur or need_alt):
                if len(ranked["current"]) >= 7 and len(ranked["sma30_40_175"]) >= 7:
                    break
                continue

            cik = cik_map.get(sym)
            if not cik:
                continue
            checked_sec += 1
            profile = get_profile(cik, signal_date)
            fund = evaluate_fundamentals(
                profile,
                signal_date,
                feat["close"],
                nasdaq_market_cap=uni[sym].get("market_cap"),
            )
            if fund is None or fund["current_ratio"] <= 1.5:
                continue

            hit_cur = need_cur and 0.0 <= fund["debt_equity"] < 0.5
            hit_alt = need_alt and 0.0 <= fund["debt_equity"] < 1.0
            if not (hit_cur or hit_alt):
                continue

            inst = get_inst(sym)
            if inst is None or inst <= 0.40:
                continue

            detail = {
                "symbol": sym,
                "cik": cik,
                "close": round(feat["close"], 4),
                "rel_vol": round(feat["rel_vol"], 4),
                "avg_vol": round(feat["avg_vol"], 1),
                "rsi": round(feat["rsi"], 2),
                "current_ratio": round(fund["current_ratio"], 3),
                "debt_equity": round(fund["debt_equity"], 4),
                "debt_method": fund["debt_method"],
                "inst_own": round(inst, 4),
                "market_cap": round(fund["market_cap"], 0),
                "filed": fund["filed"],
                "period": fund["period"],
                "state": fund["business_state"],
            }
            if hit_cur:
                ranked["current"].append(sym)
                picked_meta["current"].append(detail)
            if hit_alt:
                ranked["sma30_40_175"].append(sym)
                picked_meta["sma30_40_175"].append(detail)
            if len(ranked["current"]) >= 7 and len(ranked["sma30_40_175"]) >= 7:
                break
    finally:
        if inst_cache is not None and inst_loader is None:
            try:
                _save_inst_cache(inst_cache)
            except OSError:
                pass

    effective_date = cal.next_session(signal_date).date().isoformat()
    captured_at = now.isoformat(timespec="seconds")
    out: dict[str, dict[str, Any]] = {}
    for key, spec in VARIANTS.items():
        top7 = ranked[key][:7]
        held = dedup_by_cik(top7, cik_map)
        out[key] = {
            "source": SOURCE,
            "variant": key,
            "signal_date": signal_date,
            "effective_date": effective_date,
            "captured_at": captured_at,
            "screen_url": spec["screen_url"],
            "ranked_symbols": top7,
            "symbols": held,
            "cash_slots": 7 - len(held),
            "universe_size": len(symbols),
            "technical_pass_count": len(tech_rows),
            "sec_checked_count": checked_sec,
            "metrics": picked_meta[key][:7],
            "evidence": (
                f"{signal_date} 미국장 확정 종가 기준 자체 전종목 스크리너 "
                "(Nasdaq 미국 보통주 + Alpaca SIP 일봉 + SEC EDGAR 공시일<기준일 재무·본사주소 + Yahoo 최신 13F 기관보유)"
            ),
        }
    return out


def due_months(now: datetime | None = None) -> list[tuple[str, str]]:
    """Return `(signal_date, effective_date)` pairs whose signal session has closed (+25m).

    Checks:
    1. The current calendar month (catches up automatically if the PC was off at month-end).
    2. The upcoming month once this month's final session has closed + 25 minutes.
    """
    now = now or datetime.now(config.NY)
    if now.tzinfo is None:
        raise basket_store.BasketError("수집 시각에 시간대가 필요합니다")
    local_day = now.astimezone(config.NY).date()
    candidates: list[tuple[str, str]] = []
    seen: set[str] = set()

    cur_first = local_day.replace(day=1)
    nxt_first = (local_day.replace(day=28) + timedelta(days=4)).replace(day=1)
    for first_of_month in (cur_first, nxt_first):
        signal, effective = basket_store.month_dates(first_of_month)
        month_key = effective[:7]
        if month_key in seen:
            continue
        start_window, _ = basket_store._window(signal)
        if now >= start_window:
            candidates.append((signal, effective))
            seen.add(month_key)
    return candidates


def capture_missing(
    now: datetime | None = None,
    *,
    current_dir: Path | None = None,
    trend_dir: Path | None = None,
    screener=None,
) -> dict[str, dict[str, Any]]:
    """Ensure both `current` and `sma30_40_175` baskets are frozen for every due month.

    Fast path: returns `{}` immediately with zero network calls when all due months
    already have valid frozen files.
    """
    now = now or datetime.now(config.NY)
    dirs = {
        "current": current_dir or basket_store.DIRECTORY,
        "sma30_40_175": trend_dir or trend_store.DIRECTORY,
    }
    saved: dict[str, dict[str, Any]] = {}
    run_screen = screener or screen_both

    for signal, effective in due_months(now):
        missing_variants = []
        for key, spec in VARIANTS.items():
            existing = basket_store.load_basket(
                effective,
                dirs[key],
                screen_url=spec["screen_url"],
                live_source=spec["live_source"],
            )
            if existing is None:
                missing_variants.append(key)
        if not missing_variants:
            continue

        records = run_screen(signal, now)
        for key in missing_variants:
            spec = VARIANTS[key]
            frozen = basket_store._freeze(
                records[key],
                dirs[key],
                screen_url=spec["screen_url"],
                live_source=spec["live_source"],
            )
            saved[f"{effective[:7]}:{key}"] = frozen
    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="자체 미국 전종목 월간 방어 스크리너")
    parser.add_argument("--month", help="대상 월 YYYY-MM (예: 2026-12). 생략 시 누락된 현재·다음 달 자동 처리")
    parser.add_argument("--dry-run", action="store_true", help="파일을 저장하지 않고 결과만 출력")
    args = parser.parse_args(argv)

    now = datetime.now(config.NY)
    if args.month:
        signal, effective = basket_store.month_dates(args.month + "-01")
        records = screen_both(signal, now)
        if not args.dry_run:
            for key, spec in VARIANTS.items():
                basket_store._freeze(
                    records[key],
                    spec["directory"](),
                    screen_url=spec["screen_url"],
                    live_source=spec["live_source"],
                )
        print(json.dumps(records, ensure_ascii=False, indent=2))
        return 0

    if args.dry_run:
        out = {}
        for signal, effective in due_months(now):
            out[effective[:7]] = screen_both(signal, now)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    saved = capture_missing(now)
    if not saved:
        print("이미 이번 달(및 수집 가능한 다음 달) 방어 명단이 모두 고정되어 있습니다.")
    else:
        print(json.dumps(saved, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
