"""Alpaca SIP 30분봉(04:00~20:00 ET, 분할 반영)을 520종목 받는다.

30분봉 두 개로 정규장 60분봉(09:30 기준)과 확장거래 60분봉(정시 기준)을 모두 정확히 만들 수 있다.
구간: 2026-05-01 ~ 2026-12-07(끝 포함). 결과: ../cache/m30/<TICKER>.parquet (Git 제외)
사용: py code/fetch.py
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "alpaca_sip"))
from fetch_alpaca import ET, Pace, keys, one  # noqa: E402  (연구 공용 Alpaca 도구)
from universe import all_symbols, ticker  # noqa: E402

CACHE = HERE.parent / "cache" / "m30"
START, END = "2026-05-01", "2026-12-08"  # END는 포함 안 함


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp(START, tz=ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    end = pd.Timestamp(END, tz=ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    head, pace = keys(), Pace()
    todo = [ticker(s) for s in all_symbols() if not (CACHE / f"{ticker(s)}.parquet").exists()]
    print(f"{len(todo)} symbols {start} -> {end}", flush=True)
    empty = []
    with ThreadPoolExecutor(24) as ex:  # 응답이 느려(요청당 수십 초) 동시 요청을 늘린다. 속도 한도는 Pace(초당 3회)가 지킨다
        for sym, n in ex.map(lambda s: one(s, start, end, head, pace, str(CACHE), timeframe="30Min"), todo):
            if n == 0:
                empty.append(sym)
    print("empty:", empty, flush=True)
    (CACHE / "_empty.txt").write_text("\n".join(empty), encoding="utf-8")


if __name__ == "__main__":
    main()
