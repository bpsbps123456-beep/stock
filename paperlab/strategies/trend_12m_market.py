"""Lee (2026, SSRN 7707479) 12개월 자체 추세 규칙: 시장의 지난 12개월 수익이 0보다 크면 주식, 아니면 단기 국채.

수식
  R_m(t) = P_m(t) / P_m(t - L) - 1        (L = 12개월 ≈ 252거래일)
  R_m(t) > 0 이면 시장 100%, 아니면 현금(단기 국채) 100%
결정은 새 달 첫 거래일 종가, 체결은 다음 날 시가.
"""

from __future__ import annotations

import pandas as pd

from .. import tools

PARAMS = {"lookback": 252, "market": "SPY", "cash": "BIL"}
NEIGHBORS = [{"lookback": 189}, {"lookback": 210}, {"lookback": 231}, {"lookback": 273}, {"lookback": 126}]
MIN_HISTORY = 300


def signal(panel, params: dict) -> pd.DataFrame:
    market, cash = params["market"], params["cash"]
    close = panel.close
    mom = close[market] / close[market].shift(params["lookback"]) - 1
    ready = mom.notna() & close[cash].notna()
    w = pd.DataFrame(0.0, index=close.index, columns=panel.tradable)
    w[market] = (ready & (mom > 0)).astype(float)
    w[cash] = (ready & ~(mom > 0)).astype(float)
    return tools.hold(w, tools.month_start(close.index) & ready.to_numpy())


def reference_signal(panel, params: dict) -> pd.DataFrame:
    close, dates, lookback = panel.close, panel.dates, params["lookback"]
    w = pd.DataFrame(0.0, index=dates, columns=panel.tradable)
    current = None
    for i, day in enumerate(dates):
        new_month = i > 0 and (day.year, day.month) != (dates[i - 1].year, dates[i - 1].month)
        if new_month and i >= lookback:
            now, then = close[params["market"]].iloc[i], close[params["market"]].iloc[i - lookback]
            if now == now and then == then and close[params["cash"]].iloc[i] == close[params["cash"]].iloc[i]:
                current = params["market"] if now / then - 1 > 0 else params["cash"]
        if current is not None:
            w.loc[day, current] = 1.0
    return w
