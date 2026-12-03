"""Kim의 위기 구간 볼린저 하단 매수와 중심선 청산."""

import numpy as np
import pandas as pd

from .. import tools

PARAMS = {"period": 20, "width": 2.0, "vix_days": 126, "quantile": 0.8}
NEIGHBORS = [{"period": 15}, {"period": 25}, {"width": 1.5}, {"width": 2.5}]
MIN_HISTORY = 140


@tools.on_us_stock_sessions
def signal(panel, params):
    close = panel.close[panel.tradable]
    history = close.rolling(params["period"])
    center = history.mean()
    lower = center - params["width"] * history.std(ddof=0)
    crisis = tools.vix_regime(panel.close["^VIX"], params["vix_days"], params["quantile"], crisis=True)
    valid = lower.notna().mul(crisis, axis=0)
    active = tools.long_until_exit(valid & close.lt(lower), ~valid | close.ge(center))
    return tools.equal_active(active)


@tools.on_us_stock_sessions
def reference_signal(panel, params):
    price = panel.close[panel.tradable].to_numpy()
    vix = panel.close["^VIX"].to_numpy()
    weights = np.zeros_like(price)
    active = np.zeros(price.shape[1], dtype=bool)
    n = params["period"]
    for t in range(n - 1, len(price)):
        if not tools.vix_regime_on_day(vix, t, params["vix_days"], params["quantile"], crisis=True):
            active[:] = False
            continue
        for j in range(price.shape[1]):
            past = price[t - n + 1:t + 1, j]
            if not np.isfinite(past).all():
                active[j] = False
                continue
            center = past.sum() / n
            dispersion = np.sqrt(sum((x - center) ** 2 for x in past) / n)
            if price[t, j] >= center:
                active[j] = False
            elif price[t, j] < center - params["width"] * dispersion:
                active[j] = True
        if active.any():
            weights[t, active] = 1 / active.sum()
    return pd.DataFrame(weights, index=panel.dates, columns=panel.tradable)
