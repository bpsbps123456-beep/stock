"""Yahoo 60분봉이 시장 전체에서 빠진 날을 Alpaca SIP 30분봉으로 바꾼다(2026-12-19 확인).
  - 조기 폐장 4일(2025-07-03·11-28·12-24, 2026-11-27): Yahoo는 12:30~13:00 봉이 없다(봉 3개).
  - 2026-11-05: Yahoo는 12:30 봉이 없고 11:30 봉이 짧다(Alpaca에는 그날 정상 거래).
하루 창으로 여러 종목을 묶으면 한 쪽에 들어간다. 결과 ../../cache/alp30m_patch.parquet(긴 표)"""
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

DAYS = {"2025-07-03": "13:00", "2025-11-28": "13:00", "2025-12-24": "13:00", "2026-11-05": "16:00", "2026-11-27": "13:00"}

if __name__ == "__main__":
    s = pd.read_csv(os.path.join(W, "inputs", "symbols.csv"))
    have = set(x[:-8] for x in os.listdir(os.path.join(F, "cache", "yf60m_wide")) if x.endswith(".parquet"))
    syms = sorted(have | {"AZPN", "CHAC", "COEP", "GV", "IAC", "PHH", "RDUS", "RSLS", "SWIN"})
    head, pace = fa.keys(), fa.Pace()
    rows, req = [], 0
    for day, close in DAYS.items():
        a = pd.Timestamp(f"{day} 09:30", tz=fa.ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        b = pd.Timestamp(f"{day} {close}", tz=fa.ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        for i in range(0, len(syms), 200):
            params = {"symbols": ",".join(syms[i:i + 200]), "timeframe": "30Min", "start": a, "end": b, "limit": 10000,
                      "adjustment": "split", "feed": "sip"}
            token = None
            while True:
                if token:
                    params["page_token"] = token
                j = get(params, head, pace)
                req += 1
                for sym, bars in (j.get("bars") or {}).items():
                    for x in bars:
                        rows.append((sym, x["t"], x["o"], x["h"], x["l"], x["c"], x["v"]))
                token = j.get("next_page_token")
                if not token:
                    break
        print(day, len(rows), "요청", req, flush=True)
    d = pd.DataFrame(rows, columns=["symbol", "t", "Open", "High", "Low", "Close", "Volume"])
    d["t"] = pd.to_datetime(d["t"], utc=True).dt.tz_convert(fa.ET)
    d = d.drop_duplicates(["symbol", "t"]).sort_values(["symbol", "t"]).reset_index(drop=True)
    d.to_parquet(os.path.join(F, "cache", "alp30m_patch.parquet"), index=False)
    print("끝", d.symbol.nunique(), len(d), "요청", req)
