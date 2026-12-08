"""Download split-adjusted daily Open/Close (auto_adjust=False, like desk.marketdata) for SOXX and the
balance FINVIZ monthly basket names into cache/core_topn/extra_prices (switch-path stream only)."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E  # noqa: E402

OUT = os.path.join(E.C.CACHE, "core_topn", "extra_prices")
BASKETS = os.path.join(E.C.ROOT, "data/derived/analysis/finviz_size_20261120/monthly_baskets.csv")


def basket_table():
    b = pd.read_csv(BASKETS).query("recipe == 'balance' and size == 'published'")
    return b


def main():
    import yfinance as yf
    b = basket_table()
    syms = sorted({s for x in b.executable.dropna() for s in x.split("|")} | {"SOXX"})
    os.makedirs(OUT, exist_ok=True)
    fr = yf.download(syms, start="2025-06-01", end="2026-12-08", auto_adjust=False, progress=False, threads=True)
    for f in ("Open", "Close", "Adj Close"):
        fr[f].to_csv(os.path.join(OUT, f"{f.replace(' ', '_').lower()}.csv"))
    print(fr["Close"].shape, fr["Close"].index[-1], fr["Close"].isna().sum().sort_values().tail())


if __name__ == "__main__":
    main()
