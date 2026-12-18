"""Alpaca SIP 일봉 — 유니버스 거름(가격·DV20)과 상장 폐지 종목 찾기에 쓴다.
일봉은 여러 종목을 한 쪽(10,000봉)에 묶어 준다.
사용: py fetch_daily.py          → ../../cache/alp1d_wide.parquet(분할 반영; DV20용 — 거래량×VWAP은 분할에 불변)
      py fetch_daily.py raw      → ../../cache/alp1d_wide_raw.parquet(분할 미반영; 가격 문턱 $5·$1은 그날 실제 가격으로)"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.dirname(HERE)
F = os.path.dirname(W)
ROOT = os.path.abspath(os.path.join(F, "../../../.."))
sys.path.insert(0, os.path.join(ROOT, "data/derived/analysis/alpaca_sip"))
sys.path.insert(0, HERE)
import fetch_alpaca as fa  # noqa: E402
from fetch_wide import get  # noqa: E402

START, END = "2025-02-01T05:00:00Z", "2026-12-18T15:00:00Z"   # DV20 앞 자료를 위해 2월부터

if __name__ == "__main__":
    raw = len(sys.argv) > 1 and sys.argv[1] == "raw"
    syms = pd.read_csv(os.path.join(W, "inputs", "symbols.csv"))["symbol"].tolist()
    head, pace = fa.keys(), fa.Pace()
    rows = []
    for i in range(0, len(syms), 100):
        chunk = syms[i:i + 100]
        params = {"symbols": ",".join(chunk), "timeframe": "1Day", "start": START, "end": END, "limit": 10000,
                  "adjustment": "raw" if raw else "split", "feed": "sip"}
        token = None
        while True:
            if token:
                params["page_token"] = token
            j = get(params, head, pace)
            for s, b in (j.get("bars") or {}).items():
                for x in b:
                    rows.append((s, x["t"][:10], x["o"], x["h"], x["l"], x["c"], x["v"], x.get("vw"), x.get("n")))
            token = j.get("next_page_token")
            if not token:
                break
        print(i + len(chunk), len(rows), flush=True)
    d = pd.DataFrame(rows, columns=["symbol", "date", "Open", "High", "Low", "Close", "Volume", "VWAP", "Trades"])
    d = d.drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    d.to_parquet(os.path.join(F, "cache", "alp1d_wide_raw.parquet" if raw else "alp1d_wide.parquet"), index=False)
    print("끝", d.symbol.nunique(), len(d))
