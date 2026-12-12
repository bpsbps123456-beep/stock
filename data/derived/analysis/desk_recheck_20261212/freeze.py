"""Package the Dec 12 desk quote snapshot with supplementary bars once, before locking."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OLD = HERE.parent / "finviz_rotation_20261119"
sys.path[:0] = [str(ROOT), str(OLD)]
import technicals as tech
import add_midcaps as mid
from desk import strategies as s

TEMP = Path(os.environ["TEMP"]) / "desk_recheck_20261212"


def month_features():
    src = HERE.parent / "finviz_trends_20261120"
    f = pd.concat([pd.read_csv(src / f"features_{p}.csv", float_precision="round_trip")
                   for p in ("h1", "h2")], ignore_index=True)
    dates = f.groupby(f.trade_open.str[:7]).trade_open.min()
    f = f[f.trade_open.isin(dates) & (f.current_ratio > 1.5) & (f.debt_equity >= 0)
          & (f.debt_equity < 1) & (f.rv > 1) & (f.rsi > 40)].copy()
    assert (f.filed < f.signal_close).all() and (f.signal_close < f.trade_open).all()
    gate = (f.close > f.sma150) & f.sma40.notna()
    for tk, group in f[gate].groupby("symbol"):
        if tk in mid.DEALS or tk in tech.SIP_END:
            assert (tech.CACHE.parent / f"sip_{tk}.csv").is_file()
            bars = tech.sip_bars(tk)
        else:
            bars = tech.read_bars(tk)
        sample = bars.loc[group.signal_close]
        np.testing.assert_allclose(sample.close * sample.split_mult, group.close)
        for n in [40, 70, 150]:
            values = (bars.close.rolling(n).mean() * bars.split_mult).loc[group.signal_close]
            if n == 70:
                f.loc[group.index, "sma70"] = values.values
            else:
                np.testing.assert_allclose(values, group[f"sma{n}"])
    return f


def package():
    if (HERE / "inputs_manifest.json").exists():
        raise RuntimeError("Snapshot already locked")
    import yfinance as yf
    frame = {}
    for name in ("open", "close", "adj_close"):
        frame[name] = pd.read_csv(TEMP / f"prices_{name}.csv", index_col=0)
    if not (TEMP / "extra.csv").exists():
        snaps = s.load_fund_snapshots("2ETFQ1", "2026-12-11")
        tickers = {s.yahoo_ticker(k) for snap in snaps.values() for k in s.us_weights(snap)}
        missing = tickers.difference(frame["close"]) | {"0015B0.KS", "COLM", "MRNA", "INSM"}
        yf.download(sorted(missing), start="2025-01-01", end="2026-12-12",
                    auto_adjust=False, threads=6).to_csv(TEMP / "extra.csv")
    extra = pd.read_csv(TEMP / "extra.csv", header=[0, 1], index_col=0)
    for name, df in frame.items():
        frame[name] = df.join(extra[name.replace("_", " ").title()], how="left")
    fill = yf.download(["RGEN", "RMD"], start="2026-11-02", end="2026-12-12",
                       auto_adjust=False, progress=False)
    fill.index = fill.index.strftime("%Y-%m-%d")
    assert fill["Open"].notna().all().all()
    for field in ("open", "close"):
        frame[field] = frame[field].join(fill[field.title()])
    f = month_features()
    for field in ["open", "close", "tradable"]:
        prices = pd.concat([pd.read_csv(folder / f"{field}.csv", index_col=0)
                            for folder in (tech.FROZEN, mid.FROZEN)], axis=1).rename(columns=mid.ALIASES)
        prices = prices.loc[:, ~prices.columns.duplicated()]
        if field == "tradable":
            f["tradable"] = [prices.at[r.trade_open, r.symbol] for r in f.itertuples()]
        else:
            needed = sorted(set(f.symbol) - set(frame[field]))
            frame[field] = frame[field].join(prices[needed], how="left")
    f.to_csv(HERE / "screen.csv", index=False, lineterminator="\n")
    for key, df in frame.items():
        df.to_csv(HERE / f"{key}.csv", index_label="date", lineterminator="\n")
    nav = pd.read_json(ROOT / "data/derived/desk/sim_account_nav.jsonl", lines=True,
                       convert_dates=False)
    nav.loc[nav.date <= "2026-12-11", ["date", "nav_krw", "nav_usd", "reconstructed"]].to_csv(
        HERE / "record.csv", index=False, lineterminator="\n")
    print(len(f), frame["close"].shape, len(frame["close"].QQQ.loc[:"2025-12-31"].dropna()))


if __name__ == "__main__":
    package()
