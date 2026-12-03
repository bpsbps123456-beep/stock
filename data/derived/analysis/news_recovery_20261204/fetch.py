"""Download the frozen news, broker-action and Micron bar snapshots without bundling raw articles."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from time import sleep

import pandas as pd
import requests
import yfinance as yf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from premarket_recovery_20261204 import backtest as base  # noqa: E402

CACHE = HERE / "cache"
SYMBOLS = ("MU", "SNDK", "NVDA", "AMD", "AVGO", "TSM")
NEWS_URL = "https://data.alpaca.markets/v1beta1/news"


def news(headers, pace):
    params = dict(symbols=",".join(SYMBOLS), start=base.FIRST.isoformat(), end=base.CUTOFF.isoformat(),
                  sort="asc", limit=50, include_content="false")
    articles = {}
    seen = set()
    with requests.Session() as session:
        while True:
            for attempt in range(5):
                pace.wait()
                try:
                    res = session.get(NEWS_URL, headers=headers, params=params, timeout=35)
                    if res.status_code != 429 and res.status_code < 500:
                        res.raise_for_status()
                        break
                except (requests.ConnectionError, requests.Timeout):
                    if attempt == 4:
                        raise
                sleep(1 + 2 * attempt)
            else:
                raise RuntimeError("Historical news pagination did not complete")
            page = res.json()
            for article in page["news"]:
                fields = ("id", "symbols", "created_at", "updated_at", "source", "headline", "summary", "url")
                articles[article["id"]] = {key: article.get(key) for key in fields}
            token = page.get("next_page_token")
            if not token:
                break
            if token in seen:
                raise ValueError("Repeated article pagination token")
            seen.add(token)
            params["page_token"] = token
    (CACHE / "news.json").write_text(json.dumps(list(articles.values()), ensure_ascii=False), encoding="utf-8")
    return f"news={len(articles)}, pages={len(seen) + 1}"


def ratings():
    pieces = []
    for sym in SYMBOLS:
        frame = yf.Ticker(sym).upgrades_downgrades
        if frame is None or frame.empty:
            raise ValueError(f"No analyst history returned for {sym}")
        frame = frame.reset_index()
        frame["GradeDate"] = pd.to_datetime(frame.GradeDate, utc=True)
        subset = frame[frame.GradeDate.between(base.FIRST, base.CUTOFF)].copy()
        if subset.empty:
            raise ValueError(f"No in-period analyst coverage for {sym}")
        subset["symbol"] = sym
        pieces.append(subset)
    result = pd.concat(pieces, ignore_index=True)
    result.to_parquet(CACHE / "ratings.parquet", index=False)
    return f"broker-rows={len(result)}"


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    headers, pace = base.keys(), base.Pace()
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(news, headers, pace), pool.submit(ratings),
                pool.submit(base.download, "sip", "5Min", headers, pace, symbols=("MU",),
                            start=base.FIRST.isoformat(), cutoff=base.CUTOFF, destination=CACHE),
                pool.submit(base.download, "sip", "1Day", headers, pace, symbols=(*SYMBOLS, "SOXX", "QQQ"),
                            start=base.FIRST.isoformat(), cutoff=base.CUTOFF.tz_convert(base.ET).normalize(),
                            destination=CACHE)]
        for job in jobs:
            print(job.result())
    (CACHE / "retrieved_at.txt").write_text(pd.Timestamp.now(tz="UTC").isoformat(), encoding="utf-8")
