"""Kim의 낮은 VIX 구간 상승 이동평균 교차 상태."""

import numpy as np
import pandas as pd

from .. import tools

PARAMS = {"fast": 50, "slow": 200, "vix_days": 126, "quantile": 0.2}
NEIGHBORS = [{"fast": 35}, {"fast": 65}, {"slow": 150}, {"slow": 250}]
MIN_HISTORY = 220


@tools.on_us_stock_sessions
def signal(panel, params):
    close = panel.close[panel.tradable]
    calm = tools.vix_regime(panel.close["^VIX"], params["vix_days"], params["quantile"], crisis=False)
    in_trend = close.rolling(params["fast"]).mean() > close.rolling(params["slow"]).mean()
    return tools.equal_active(in_trend.mul(calm, axis=0))


@tools.on_us_stock_sessions
def reference_signal(panel, params):
    price = panel.close[panel.tradable].to_numpy()
    vix = panel.close["^VIX"].to_numpy()
    weights = np.zeros_like(price)
    for t in range(max(params["fast"], params["slow"]) - 1, len(price)):
        if not tools.vix_regime_on_day(vix, t, params["vix_days"], params["quantile"], crisis=False):
            continue
        selected = []
        for j in range(price.shape[1]):
            fast = price[t + 1 - params["fast"]:t + 1, j].mean()
            slow = price[t + 1 - params["slow"]:t + 1, j].mean()
            if fast > slow:
                selected.append(j)
        if selected:
            weights[t, selected] = 1 / len(selected)
    return pd.DataFrame(weights, index=panel.dates, columns=panel.tradable)
