"""SOXL·SOXS 1분봉(SIP, 04:00~20:00 ET, 분할 반영)을 받는다. Alpaca 키는 저장소 루트 .env.

실행: py data/derived/analysis/move_odds_20261204/code/fetch.py            (2025-01-01 ~ 지금-16분)
결과: ../cache/<SYM>.parquet — ET 시각 인덱스(봉 시작), Open·High·Low·Close·Volume·Trades·VWAP (Git 제외)
무료 키는 15분 지난 SIP만 주므로 끝을 16분 전으로 둔다. 다시 돌리면 통째로 새로 받는다.
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "alpaca_sip"))
from fetch_alpaca import ET, Pace, keys, one  # noqa: E402

SYMBOLS = ("SOXL", "SOXS")
START = "2025-01-01"

if __name__ == "__main__":
    out = HERE.parent / "cache"
    out.mkdir(exist_ok=True)
    start = pd.Timestamp(START, tz=ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    end = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=16)).floor("min").strftime("%Y-%m-%dT%H:%M:%SZ")
    head, pace = keys(), Pace()
    for sym in SYMBOLS:
        s, n = one(sym, start, end, head, pace, str(out))
        print(s, n, start, "->", end, flush=True)
