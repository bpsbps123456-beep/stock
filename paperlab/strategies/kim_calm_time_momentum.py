"""Kim의 낮은 VIX 구간 양의 시계열 모멘텀 매수."""

import numpy as np
import pandas as pd

from .. import tools

PARAMS = {"lookback": 252, "vix_days": 126, "quantile": 0.2}
NEIGHBORS = [{"lookback": 126}, {"lookback": 189}, {"lookback": 315}, {"lookback": 378}]
MIN_HISTORY = 270


@tools.on_us_stock_sessions
def signal(panel, params):
    close = panel.close[panel.tradable]
    calm = tools.vix_regime(panel.close["^VIX"], params["vix_days"], params["quantile"], crisis=False)
    positive = (close / close.shift(params["lookback"])).gt(1)
    return tools.equal_active(positive.mul(calm, axis=0))


@tools.on_us_stock_sessions
def reference_signal(panel, params):
    price = panel.close[panel.tradable].to_numpy()
    vix = panel.close["^VIX"].to_numpy()
    weights = np.zeros_like(price)
    lag = params["lookback"]
    for t in range(lag, len(price)):
        if not tools.vix_regime_on_day(vix, t, params["vix_days"], params["quantile"], crisis=False):
            continue
        selected = [j for j in range(price.shape[1]) if price[t, j] / price[t - lag, j] - 1 > 0]
        for j in selected:
            weights[t, j] = 1 / len(selected)
    return pd.DataFrame(weights, index=panel.dates, columns=panel.tradable)
