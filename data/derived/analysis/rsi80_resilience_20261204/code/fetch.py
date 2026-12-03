"""SOXL·SOXS·SOXX 1분봉 받기: SIP(04:00~20:00 ET)와 BOATS(주간거래 20:00~04:00 ET). Alpaca 키는 저장소 루트 .env.

실행: py data/derived/analysis/rsi80_resilience_20261204/code/fetch.py
결과: ../cache/sip_1Min.parquet, ../cache/boats_1Min.parquet (Git 제외)
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parents[1]
sys.path.insert(0, str(ANALYSIS))
sys.path.insert(0, str(ANALYSIS / "alpaca_sip"))
from fetch_alpaca import Pace, keys  # noqa: E402
from market_recovery_20261204.study import download  # noqa: E402

SYMBOLS = ("SOXL", "SOXS", "SOXX")
START = "2025-12-15T00:00:00Z"            # RSI 준비용으로 2주 앞에서 시작
CUTOFF = pd.Timestamp("2026-12-03T01:00:00Z")   # 12/2 애프터마켓 끝(20:00 ET)

if __name__ == "__main__":
    cache = HERE.parent / "cache"
    cache.mkdir(exist_ok=True)
    headers, pace = keys(), Pace()
    for feed in ("boats", "sip"):
        download(feed, "1Min", headers, pace, symbols=SYMBOLS, start=START, cutoff=CUTOFF, destination=cache)
