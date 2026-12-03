"""Kim의 위기 구간 RSI 매수 다리. 기간·문턱은 초록 기반의 사전 설정이다."""

import numpy as np
import pandas as pd

from .. import tools

PARAMS = {"period": 14, "entry": 30, "exit": 50, "vix_days": 126, "quantile": 0.8}
NEIGHBORS = [{"period": 10}, {"period": 19}, {"entry": 24}, {"entry": 36}]
MIN_HISTORY = 140


def _wilder_rsi(close, period):
    change = close.diff()
    gain, loss = change.clip(lower=0), (-change).clip(lower=0)
    seed_g = gain.rolling(period).mean().to_numpy()
    seed_l = loss.rolling(period).mean().to_numpy()
    gain, loss = gain.to_numpy(), loss.to_numpy()
    result = np.full(gain.shape, np.nan)
    smooth_g = np.full(gain.shape[1], np.nan)
    smooth_l = smooth_g.copy()
    for i in range(period, len(close)):
        initialized = np.isfinite(smooth_g)
        smooth_g = np.where(initialized, ((period - 1) * smooth_g + gain[i]) / period, seed_g[i])
        smooth_l = np.where(initialized, ((period - 1) * smooth_l + loss[i]) / period, seed_l[i])
        total = smooth_g + smooth_l
        result[i] = np.divide(100 * smooth_g, total, out=np.full_like(total, 50), where=total != 0)
    return pd.DataFrame(result, index=close.index, columns=close.columns)


@tools.on_us_stock_sessions
def signal(panel, params):
    close = panel.close[panel.tradable]
    crisis = tools.vix_regime(panel.close["^VIX"], params["vix_days"], params["quantile"], crisis=True)
    rsi = _wilder_rsi(close, params["period"])
    valid = rsi.notna().mul(crisis, axis=0)
    active = tools.long_until_exit(valid & rsi.lt(params["entry"]), ~valid | rsi.ge(params["exit"]))
    return tools.equal_active(active)


@tools.on_us_stock_sessions
def reference_signal(panel, params):
    price = panel.close[panel.tradable].to_numpy()
    vix = panel.close["^VIX"].to_numpy()
    period = params["period"]
    positions = np.zeros(price.shape, dtype=float)
    count = np.zeros(price.shape[1], dtype=int)
    gains = np.zeros(price.shape[1])
    losses = np.zeros(price.shape[1])
    active = np.zeros(price.shape[1], dtype=bool)
    for t in range(1, len(price)):
        crisis = tools.vix_regime_on_day(vix, t, params["vix_days"], params["quantile"], crisis=True)
        for j in range(price.shape[1]):
            delta = price[t, j] - price[t - 1, j]
            if not np.isfinite(delta):
                gains[j] = losses[j] = count[j] = 0
                active[j] = False
                continue
            up, down = max(delta, 0), max(-delta, 0)
            count[j] += 1
            if count[j] <= period:
                gains[j] += up / period
                losses[j] += down / period
                if count[j] < period:
                    continue
            else:
                gains[j] += (up - gains[j]) / period
                losses[j] += (down - losses[j]) / period
            total = gains[j] + losses[j]
            rsi = 100 * gains[j] / total if total else 50
            if not crisis or rsi >= params["exit"]:
                active[j] = False
            elif rsi < params["entry"]:
                active[j] = True
        if active.any():
            positions[t, active] = 1 / active.sum()
    return pd.DataFrame(positions, index=panel.dates, columns=panel.tradable)
