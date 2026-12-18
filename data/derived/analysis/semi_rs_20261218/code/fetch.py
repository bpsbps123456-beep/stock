"""Alpaca SIP 5분봉(04:00~20:00 ET, 분할 반영)을 한 번에 받아 같은 조정 기준으로 고정한다.
사용: py code/fetch.py 2026-05-01 2026-12-18 [접미사]   (끝 날짜 미포함)  → cache/sip5m<접미사>/<TICKER>.parquet"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(FOLDER, "../../../.."))
sys.path.insert(0, os.path.join(ROOT, "data/derived/analysis/alpaca_sip"))
sys.path.insert(0, HERE)
import fetch_alpaca as fa  # noqa: E402
from universe import universe, BENCH  # noqa: E402

if __name__ == "__main__":
    a, b = sys.argv[1], sys.argv[2]
    out = os.path.join(FOLDER, "cache/sip5m" + (sys.argv[3] if len(sys.argv) > 3 else ""))
    os.makedirs(out, exist_ok=True)
    start = pd.Timestamp(a, tz=fa.ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    end = pd.Timestamp(b, tz=fa.ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    syms = sorted(universe()) + BENCH
    todo = [s for s in syms if not os.path.exists(os.path.join(out, f"{s}.parquet"))]
    head, pace = fa.keys(), fa.Pace()
    print(f"{len(todo)}종목 {start} → {end}", flush=True)
    with ThreadPoolExecutor(6) as ex:
        for sym, n in ex.map(lambda s: fa.one(s, start, end, head, pace, out, timeframe="5Min"), todo):
            print(sym, n, flush=True)
