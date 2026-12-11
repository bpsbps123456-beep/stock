"""공용 SIP 캐시 이후의 3거래일과 칼만 2026년 초 예열의 빈 구간을 받는다."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve()
CANDS = HERE.parents[2]
ROOT = HERE.parents[7]
sys.path.insert(0, str(ROOT / "data/derived/analysis/alpaca_sip"))
from fetch_alpaca import ET, Pace, keys, one

SYMBOLS = ("AMD", "ARM", "DELL", "INTC", "SNDK", "STX", "WDC")
WINDOWS = (
    ("desk-seven-overnight-limit2-tp1", "sip_dec08_10", "2026-12-08", "2026-12-11"),
    ("desk-seven-kalman-240m", "sip_warmup", "2025-11-01", "2025-12-10"),
)


def utc(date):
    return pd.Timestamp(date, tz=ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    headers, pace = keys(), Pace()
    with ThreadPoolExecutor(8) as pool:
        tasks = []
        for candidate, name, start, stop in WINDOWS:
            out = CANDS / candidate / "cache" / name
            out.mkdir(parents=True, exist_ok=True)
            for symbol in SYMBOLS:
                if not (out / f"{symbol}.parquet").exists():
                    tasks.append(pool.submit(one, symbol, utc(start), utc(stop), headers, pace, out))
        for task in tasks:
            symbol, rows = task.result()
            if not rows:
                raise RuntimeError(f"{symbol}: SIP 응답에 시세가 없다")
            print(symbol, rows, flush=True)


if __name__ == "__main__":
    main()
