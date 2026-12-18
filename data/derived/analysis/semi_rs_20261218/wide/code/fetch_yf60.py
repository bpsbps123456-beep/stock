"""Yahoo 60분봉(정규장, 09:30 기준, 분할 반영·배당 미반영 auto_adjust=False) — 신호와 시가 체결에 쓴다.
Alpaca 분봉은 종목마다 약 2주씩 끊어 주어(쪽당 30분봉 ~430개) 4,000종목이면 15시간이 걸린다(2026-12-19 확인).
Yahoo는 종목당 한 번에 730일을 준다. 상장 폐지 종목은 Yahoo에 없어 Alpaca 30분봉으로 따로 받는다(fetch_delisted.py).
사용: py fetch_yf60.py → ../../cache/yf60m_wide/<TICKER>.parquet (ET 시각 인덱스, Open·High·Low·Close·Volume)"""
import os
import sys
import time

import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.dirname(HERE)
F = os.path.dirname(W)
OUT = os.path.join(F, "cache", "yf60m_wide")
START, END = "2025-03-01", "2026-12-19"   # 끝 날짜 미포함 → 12/18 장중 봉까지 온다(12/18 봉은 시가만 쓴다)


def save(sym, df):
    df = df.dropna(how="all")
    if df.empty:
        return 0
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = df.index.tz_convert("America/New_York")
    df.to_parquet(os.path.join(OUT, f"{sym}.parquet"))
    return len(df)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    s = pd.read_csv(os.path.join(W, "inputs", "symbols.csv"))
    syms = s[s.src != "nasdaq_inactive"]["symbol"].tolist()
    miss_p = os.path.join(OUT, "_missing.txt")
    for rnd in range(3):
        todo = [x for x in syms if not os.path.exists(os.path.join(OUT, f"{x}.parquet"))]
        print(f"회차 {rnd}: {len(todo)}종목", flush=True)
        if not todo:
            break
        for i in range(0, len(todo), 40):
            chunk = todo[i:i + 40]
            for attempt in range(4):
                try:
                    d = yf.download(chunk, start=START, end=END, interval="60m", prepost=False, auto_adjust=False,
                                    group_by="ticker", threads=True, progress=False)
                    break
                except Exception as e:  # noqa: BLE001
                    print("오류", e, flush=True)
                    time.sleep(20 * (attempt + 1))
            else:
                continue
            got = 0
            for x in chunk:
                try:
                    got += save(x, d[x]) > 0
                except KeyError:
                    pass
            print(i + len(chunk), "/", len(todo), "받음", got, flush=True)
            time.sleep(1.0)
        time.sleep(30)
    left = [x for x in syms if not os.path.exists(os.path.join(OUT, f"{x}.parquet"))]
    open(miss_p, "w").write("\n".join(left))
    print("끝 없음", len(left), flush=True)
