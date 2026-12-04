"""Extend the validated desk ledger and align it to both Korean ETF closes."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from desk import finviz_basket, strategies
from gbrc.etf.prices import load_close_history

SOURCE = HERE.parent / "desk_etf_validation_20261121" / "results"
START = "2026-09-30"
ANCHOR = "2026-11-19"
LAST_US = "2026-12-03"
LAST_KRX = "2026-12-04"
TICKERS = {"time": "456600.KS", "koact": "0015B0.KS"}


def extend():
    data = pd.read_csv(SOURCE / "daily.csv").query("rule == 'res60' and execution == 'timely'")
    frozen = data.pivot(index="date", columns="strategy", values="krw10")
    basket = finviz_basket.load_basket(ANCHOR)
    symbols = basket["symbols"]
    book = strategies.load_book(extra=["SOXX", *symbols], through=LAST_US)
    assert book.days[-1] == LAST_US
    weekly = strategies.run_model(book)
    weekly_krw = pd.Series(strategies.model_index(book, weekly) / 100, index=weekly.days)
    soxx = book.cls["SOXX"].reindex(book.days)
    average = soxx.rolling(100).mean()
    monthly = basket["effective_date"]
    assert (soxx.loc[monthly:LAST_US] < average.loc[monthly:LAST_US]).all()
    holdings = set(data.query("strategy == 'switch' and date == @ANCHOR").holdings.item().split("|"))
    assert holdings == set(symbols)

    opens = book.opn.loc[monthly, symbols]
    closes = book.cls.loc[monthly:LAST_US, symbols]
    fx = pd.Series(book.fx, index=book.days).loc[closes.index]
    assert (opens > 0).all() and (closes > 0).all().all() and (fx > 0).all()
    basket_krw = ((closes / opens).sum(axis=1) + 7 - len(symbols)) / 7 * fx
    frozen_index = frozen.loc[monthly:ANCHOR, "switch"]
    overlap = basket_krw.loc[monthly:ANCHOR] / basket_krw.at[ANCHOR]
    max_error = (overlap - frozen_index / frozen_index.at[ANCHOR]).abs().max()
    assert max_error < .002, max_error
    print(f"Frozen/live November basket overlap max error: {max_error:.4%}")

    may_hold = basket_krw / basket_krw.at[ANCHOR] * frozen.at[ANCHOR, "switch"]
    values = frozen.loc[START:ANCHOR, ["switch"]].combine_first(may_hold.rename("switch").to_frame())
    values["weekly_zero_cost"] = weekly_krw
    values = values.loc[START:LAST_US]
    values["soxx"] = soxx
    values["soxx_sma100"] = average
    values["status"] = "replay"
    for day in values.index[values.index >= "2026-12-01"]:
        assert finviz_basket.load_basket(day) is None, "A December basket requires repricing the switch"
        values.at[day, "status"] = "hold_november_scenario"
    return values


def pair(values):
    prices = load_close_history(list(TICKERS.values()), START, "2026-12-05")
    krx = pd.DataFrame({key: prices[ticker] for key, ticker in TICKERS.items()}).dropna()
    krx.index = pd.DatetimeIndex(krx.index).strftime("%Y-%m-%d")
    assert krx.index[-1] == LAST_KRX
    old = pd.read_csv(SOURCE / "issuer_closes.csv", index_col="krx_date").loc[START:]
    np.testing.assert_allclose(krx.loc[old.index, old.columns], old, atol=0, rtol=0)
    matched = krx.index.searchsorted(values.index, side="right")
    assert (matched < len(krx)).all()
    aligned = krx.iloc[matched].set_axis(values.index)
    return values.join(aligned).assign(krx_date=krx.index[matched]).rename_axis("us_date")


def main():
    data = pair(extend())
    data.to_csv(HERE / "daily.csv", float_format="%.9f", lineterminator="\n")
    cols = ["switch", "time", "koact", "weekly_zero_cost"]
    windows = {"October": [START, "2026-10-30"], "November": ["2026-10-30", "2026-11-30"],
               "October to November": [START, "2026-11-30"],
               "December hold scenario": ["2026-11-30", LAST_US], "October to latest hold scenario": [START, LAST_US]}
    for name, (start, end) in windows.items():
        sub = data.loc[start:end, cols]
        ret = sub.iloc[-1] / sub.iloc[0] - 1
        drawdown = (sub / sub.cummax() - 1).min()
        print(name, start, end, data.at[start, "krx_date"], data.at[end, "krx_date"])
        print(pd.DataFrame({"return_pct": ret * 100, "mdd_pct": drawdown * 100}).round(3).to_string())


if __name__ == "__main__":
    main()
