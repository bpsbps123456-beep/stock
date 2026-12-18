"""상장 폐지·티커 변경 종목(Alpaca 비활성, 거래소 NASDAQ) 중 기간 안에 거래됐고 NALL 조건(종가 ≥ $1, DV20 ≥ $1M)을
5세션 이상 만족한 실제 주식만 Alpaca SIP 30분봉으로 받는다. Yahoo는 이 종목들의 자료를 주지 않는다.
ETF·티커 재사용(BKCH·VOLT 등 이름이 ETF)은 뺀다. 결과 ../../cache/alp30m_delisted/<TICKER>.parquet"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.dirname(HERE)
F = os.path.dirname(W)
ROOT = os.path.abspath(os.path.join(F, "../../../.."))
sys.path.insert(0, os.path.join(ROOT, "data/derived/analysis/alpaca_sip"))
import fetch_alpaca as fa  # noqa: E402

OUT = os.path.join(F, "cache", "alp30m_delisted")


def candidates():
    s = pd.read_csv(os.path.join(W, "inputs", "symbols.csv"))
    inact = set(s[s.src == "nasdaq_inactive"].symbol)
    names = s.set_index("symbol")["name"].fillna("")
    d = pd.read_parquet(os.path.join(F, "cache", "alp1d_wide.parquet"))
    d = d[d.symbol.isin(inact)].copy()
    d["dv"] = d.Volume * d.VWAP.fillna(d.Close)
    days = sorted(pd.read_parquet(os.path.join(F, "cache", "alp1d_wide.parquet"), filters=[("symbol", "==", "SPY")]).date)
    out = []
    for sym, g in d.groupby("symbol"):
        if any(k in names[sym] for k in ("ETF", "Trust", "Fund")):
            continue
        g = g.set_index("date").reindex(days)
        dv20 = g["dv"].fillna(0).rolling(20, min_periods=1).median()
        ok = (g["Close"] >= 1) & (dv20 >= 1e6) & (g.index >= "2025-03-03")
        if ok.sum() >= 5:
            out.append(sym)
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    syms = candidates()
    print(len(syms), syms, flush=True)
    start = pd.Timestamp("2025-03-01", tz=fa.ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    end = pd.Timestamp("2026-12-18 10:00", tz=fa.ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    head, pace = fa.keys(), fa.Pace()
    for s in syms:
        if not os.path.exists(os.path.join(OUT, f"{s}.parquet")):
            print(fa.one(s, start, end, head, pace, OUT, timeframe="30Min"), flush=True)
