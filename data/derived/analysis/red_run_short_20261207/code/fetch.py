"""연속 음봉 숏 연구(2026-12-07) 원자료 받기.

24시간 봉 = 한국 낮(미국 야간 20:00~04:00 ET, Alpaca BOATS = Blue Ocean ATS 체결) + 미국 프리·정규·애프터(04:00~20:00 ET, SIP 통합 체결).
트레이딩뷰 24시간 차트와 같은 세션 구성이다. 비트코인은 24/7 현물(Alpaca crypto BTC/USD)도 받는다.
2025-06-01~12-31은 지표 예열과 보조 확인에만 쓰고, 판정은 2026-01-02~12-04(마지막 완료 세션)다.

결과(Git 제외 cache/):
  sip_5Min.parquet, boats_5Min.parquet : symbol, start(UTC), open, high, low, close, volume, trades
  crypto_5Min.parquet                  : BTC/USD 같은 형식
  vix_daily.parquet                    : ^VIX 일봉(yfinance, 지난 완료 종가만 필터에 씀)
사용: py fetch.py
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / "cache"
sys.path.insert(0, str(HERE.parents[1] / "alpaca_sip"))
from fetch_alpaca import ET, URL, Pace, keys  # noqa: E402

SYMBOLS = ("SOXX", "SOXL", "SOXS", "SMH", "QQQ", "SQQQ", "SPY", "IBIT", "BITX", "SBIT")
START = pd.Timestamp("2025-06-01 00:00", tz=ET)
CUTOFF = pd.Timestamp("2026-12-04 20:00", tz=ET)   # 금요일 애프터 끝 = 마지막 완료 세션의 끝
CRYPTO_URL = "https://data.alpaca.markets/v1beta3/crypto/us/bars"


def _get(session, url, params, headers, pace):
    for attempt in range(8):
        pace.wait()
        try:
            r = session.get(url, params=params, headers=headers, timeout=60)
        except requests.exceptions.RequestException:
            time.sleep(3 + 3 * attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 + 3 * attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"재시도 초과: {params.get('symbols')}")


# 미국 주식 23시간 거래(거래소 야간 세션 21:00~04:00 ET) 시작: 2026-12-06(일) 밤. 그 뒤 야간은 SIP 에 실린다(Blue Ocean SOXL·SOXS 체결 0건).
SIP_NIGHT_FROM = pd.Timestamp("2026-12-06 20:00", tz=ET)


def download(url, symbols, feed, headers, pace, name):
    params = {"symbols": ",".join(symbols), "timeframe": "5Min",
              "start": START.tz_convert("UTC").isoformat(),
              "end": (CUTOFF - pd.Timedelta(minutes=5)).tz_convert("UTC").isoformat(),
              "limit": 10000, "sort": "asc"}
    if feed:
        params.update(feed=feed, adjustment="split")
    rows = []
    with requests.Session() as s:
        while True:
            page = _get(s, url, params, headers, pace)
            for sym, bars in (page.get("bars") or {}).items():
                rows.extend({"symbol": sym, **b} for b in bars)
            token = page.get("next_page_token")
            if not token:
                break
            if token == params.get("page_token"):
                raise ValueError("같은 페이지 토큰 반복")
            params["page_token"] = token
    d = pd.DataFrame(rows).rename(columns={"t": "start", "o": "open", "h": "high", "l": "low",
                                           "c": "close", "v": "volume", "n": "trades"})
    d["start"] = pd.to_datetime(d["start"], utc=True)
    d = d.drop(columns=[c for c in ("vw",) if c in d]).sort_values(["symbol", "start"])
    d = d.drop_duplicates(["symbol", "start"])
    loc = d["start"].dt.tz_convert(ET)
    mins = loc.dt.hour * 60 + loc.dt.minute
    if feed == "sip":            # 프리·정규·애프터만(야간은 BOATS가 맡는다). 23시간 거래 시작 뒤 야간은 SIP 를 남긴다
        d = d[((mins >= 240) & (mins < 1200)) | (loc >= SIP_NIGHT_FROM)]
    elif feed == "boats":        # 야간만
        d = d[(mins >= 1200) | (mins < 240)]
    bad = ~((d.low > 0) & (d.low <= d[["open", "close"]].min(axis=1)) & (d.high >= d[["open", "close"]].max(axis=1)))
    if bad.any():
        print(f"{name}: OHLC 이상 {int(bad.sum())}봉 제거", flush=True)
        d = d[~bad]
    d.to_parquet(CACHE / f"{name}.parquet")
    print(f"{name}: {len(d):,}봉, {d.symbol.nunique()}종목", flush=True)
    return d


def vix():
    import yfinance as yf
    v = yf.download("^VIX", start="2025-01-01", end="2026-12-05", interval="1d", auto_adjust=False, progress=False)
    if isinstance(v.columns, pd.MultiIndex):
        v.columns = v.columns.get_level_values(0)
    v = v[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
    v.index = pd.to_datetime(v.index).date
    v.index.name = "date"
    v.to_parquet(CACHE / "vix_daily.parquet")
    print(f"vix: {len(v)}일", flush=True)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    headers, pace = keys(), Pace(3.0)
    suffix = ""
    if len(sys.argv) > 1 and sys.argv[1] == "2025a":
        # 2025 하락장 확인용(2026-12-07 사용자 요청 "작년 큰 하락장에서도"): 2024-11-01~2025-06-01, 별도 파일.
        # 2024-11~12 는 지표 예열에만 쓴다. engine.set_era("2025a") 가 읽는다.
        START = pd.Timestamp("2024-11-01 00:00", tz=ET)
        CUTOFF = pd.Timestamp("2025-06-01 00:00", tz=ET)
        suffix = "_2025a"
    with ThreadPoolExecutor(3) as ex:
        jobs = [ex.submit(download, URL, SYMBOLS, "sip", headers, pace, "sip_5Min" + suffix),
                ex.submit(download, URL, SYMBOLS, "boats", headers, pace, "boats_5Min" + suffix),
                ex.submit(download, CRYPTO_URL, ("BTC/USD",), None, headers, pace, "crypto_5Min" + suffix)]
        for j in jobs:
            j.result()
    if not suffix:
        vix()
