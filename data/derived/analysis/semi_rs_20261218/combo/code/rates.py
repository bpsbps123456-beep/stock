"""10세대 입력: 금리 경로·변동성 일별 종가(yfinance). 출력 ../results/rates.csv. 실행: py -W ignore rates.py
ZQZ27·ZQM27: 2027년 12월·6월 연방기금 선물(100 − 가격 = 시장이 보는 그달 평균 금리 %). ^IRX·2YY=F·^FVX·^TNX: 13주·2년·5년·10년 금리 %."""
import os

import pandas as pd
import yfinance as yf

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "rates.csv")
SYM = {"ZQZ27.CBT": "ff_dec27", "ZQM27.CBT": "ff_jun27", "ZQF27.CBT": "ff_jan27", "2YY=F": "y2", "^IRX": "m3", "^FVX": "y5", "^TNX": "y10", "^VIX": "vix", "DX-Y.NYB": "dxy", "TLT": "tlt", "QQQ": "qqq", "SPY": "spy", "SOXX": "soxx"}

d = yf.download(list(SYM), start="2025-09-01", end="2026-12-25", progress=False, auto_adjust=True)["Close"].rename(columns=SYM)[list(SYM.values())]
for c in ("ff_dec27", "ff_jun27", "ff_jan27"):
    d[c] = 100 - d[c]
d = d[d.spy.notna()]
d.index = d.index.strftime("%Y-%m-%d")
d.to_csv(OUT, float_format="%.5f", index_label="date")
print(d.shape, d.index[0], d.index[-1], "결측", d.isna().sum().to_dict())
print(d.resample("MS").last().round(2).to_string() if hasattr(d.index, "freq") else d.iloc[::21].round(2).to_string())
