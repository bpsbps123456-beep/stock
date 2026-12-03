"""Ly (2026, SSRN 7697362) 듀얼 모멘텀: 반도체 ETF와 유틸리티 ETF 중 강한 쪽, 약하면 현금·금.

수식
  R_a(t) = P_a(t) / P_a(t - L) - 1                     (L = 12개월 ≈ 252거래일)
  winner = argmax(R_risky, R_defensive)                 상대 모멘텀
  winner 보유  if R_winner > R_cash                      절대 모멘텀
  아니면 haven 보유 if R_haven > R_cash, 그것도 아니면 cash
결정은 새 달 첫 거래일 종가, 체결은 다음 날 시가, 다음 결정까지 보유.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import tools

PARAMS = {"lookback": 252, "risky": "SMH", "defensive": "XLU", "cash": "BIL", "haven": "GLD"}
NEIGHBORS = [{"lookback": 126}, {"lookback": 189}, {"lookback": 231}, {"lookback": 273}]   # 논문 민감도 6·9개월 + 12개월 ±1개월
MIN_HISTORY = 300


def signal(panel, params: dict) -> pd.DataFrame:
    risky, defensive, cash, haven = (params[k] for k in ("risky", "defensive", "cash", "haven"))
    close = panel.close
    mom = close / close.shift(params["lookback"]) - 1
    winner_is_risky = mom[risky] >= mom[defensive]
    winner_mom = mom[risky].where(winner_is_risky, mom[defensive])
    ready = mom[[risky, defensive, cash, haven]].notna().all(axis=1)
    risk_on = winner_mom > mom[cash]
    haven_on = ~risk_on & (mom[haven] > mom[cash])
    w = pd.DataFrame(0.0, index=close.index, columns=panel.tradable)
    w[risky] = (ready & risk_on & winner_is_risky).astype(float)
    w[defensive] = (ready & risk_on & ~winner_is_risky).astype(float)
    w[haven] = (ready & haven_on).astype(float)
    w[cash] = (ready & ~risk_on & ~haven_on).astype(float)
    return tools.hold(w, tools.month_start(close.index) & ready.to_numpy())


def reference_signal(panel, params: dict) -> pd.DataFrame:
    close, dates, lookback = panel.close, panel.dates, params["lookback"]
    w = pd.DataFrame(0.0, index=dates, columns=panel.tradable)
    current = None
    for i, day in enumerate(dates):
        new_month = i > 0 and (day.year, day.month) != (dates[i - 1].year, dates[i - 1].month)
        if new_month and i >= lookback:
            r = {}
            for role in ("risky", "defensive", "cash", "haven"):
                now, then = close[params[role]].iloc[i], close[params[role]].iloc[i - lookback]
                r[role] = now / then - 1
            if not any(np.isnan(v) for v in r.values()):
                winner = "risky" if r["risky"] >= r["defensive"] else "defensive"
                if r[winner] > r["cash"]:
                    current = params[winner]
                elif r["haven"] > r["cash"]:
                    current = params["haven"]
                else:
                    current = params["cash"]
        if current is not None:
            w.loc[day, current] = 1.0
    return w
