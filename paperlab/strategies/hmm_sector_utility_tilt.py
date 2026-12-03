"""주식·국채 3상태 HMM과 조건부 효용으로 60/40 안에서 한 섹터를 선택한다."""

import numpy as np
import pandas as pd

from .. import tools

PARAMS = {"window": 126, "tilt": 0.20, "gamma": 5.0, "equity": "SPY", "bonds": "IEF"}
NEIGHBORS = [{"window": 95}, {"window": 158}, {"tilt": 0.15}, {"tilt": 0.25}]
MIN_HISTORY = 150


def signal(panel, params):
    names = panel.tradable
    equity, debt = (names.index(params[k]) for k in ("equity", "bonds"))
    sectors = sorted((j for j in range(len(names)) if j not in (equity, debt)), key=names.__getitem__)
    returns = panel.close[names].pct_change(fill_method=None).to_numpy()
    decisions = pd.DataFrame(0.0, index=panel.dates, columns=names)
    rebalance = tools.month_start(panel.dates)
    window, tilt = params["window"], params["tilt"]
    for t in np.flatnonzero(rebalance):
        history = returns[t - window + 1:t + 1]
        if t < window or not np.isfinite(history[:, [equity, debt]]).all():
            rebalance[t] = False
            continue
        core = history[:, [equity, debt]]
        posterior, next_state = tools.gaussian_regimes(core, 3)
        days = (posterior / posterior.sum(axis=0)) @ next_state
        base = 0.6 * core[:, 0] + 0.4 * core[:, 1]
        valid = [j for j in sectors if np.isfinite(history[:, j]).all()]
        alternatives = base[:, None] + tilt * (history[:, valid] - core[:, :1])
        candidates = np.column_stack((base, alternatives))
        means = days @ candidates
        variances = days @ ((candidates - means) ** 2)
        utilities = means - params["gamma"] * variances / 2
        selected = np.flatnonzero(utilities >= np.max(utilities) - 1e-12)[0]
        decisions.iat[t, equity] = 0.60
        decisions.iat[t, debt] = 0.40
        if selected:
            decisions.iat[t, equity] -= tilt
            decisions.iat[t, valid[selected - 1]] = tilt
    return tools.hold(decisions, rebalance)


def reference_signal(panel, params):
    names = panel.tradable
    eq = names.index(params["equity"])
    bond = names.index(params["bonds"])
    sector_indices = sorted((k for k in range(len(names)) if k not in (eq, bond)), key=names.__getitem__)
    price = panel.close[names].to_numpy()
    weights = np.zeros_like(price)
    held = np.zeros(len(names))
    width = params["window"]
    for day, date in enumerate(panel.dates):
        if day >= width and date.month != panel.dates[day - 1].month:
            past = price[day - width:day + 1]
            core_returns = np.empty((width, 2))
            for j, symbol in enumerate((eq, bond)):
                core_returns[:, j] = past[1:, symbol] / past[:-1, symbol] - 1
            if np.isfinite(core_returns).all():
                posterior, forecast = tools.gaussian_regimes_reference(core_returns, 3)
                day_mass = np.zeros(width)
                for state in range(3):
                    day_mass += forecast[state] * posterior[:, state] / sum(posterior[:, state])
                base = 0.60 * core_returns[:, 0] + 0.40 * core_returns[:, 1]
                scores = []
                for j in [None] + sector_indices:
                    candidate = base.copy()
                    if j is not None:
                        own = past[1:, j] / past[:-1, j] - 1
                        if not np.isfinite(own).all():
                            continue
                        candidate += params["tilt"] * (own - core_returns[:, 0])
                    mean = sum(day_mass * candidate)
                    variance = sum(day_mass * (candidate - mean) ** 2)
                    scores.append((j, mean - params["gamma"] * variance / 2))
                best = max(utility for _, utility in scores)
                chosen = next(j for j, utility in scores if utility >= best - 1e-12)
                held[:] = 0
                held[eq], held[bond] = 0.60, 0.40
                if chosen is not None:
                    held[eq] -= params["tilt"]
                    held[chosen] = params["tilt"]
        weights[day] = held
    return pd.DataFrame(weights, index=panel.dates, columns=names)
