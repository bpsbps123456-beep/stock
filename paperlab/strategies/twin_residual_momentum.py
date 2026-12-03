"""전월의 동일 잔차로 기하누적 수익과 고유 변동성을 구한다."""
import numpy as np

from .. import tools

PARAMS = {"fraction": 0.10, "min_days": 15}
NEIGHBORS = [{"fraction": q} for q in (0.05, 0.08, 0.12, 0.15)]
MIN_HISTORY = 65


def month_stat(returns, market, minimum, momentum):
    finite = np.isfinite(returns) & np.isfinite(market[:, None])
    n = finite.sum(axis=0)
    denom = np.maximum(n, 1)
    x = np.where(finite, market[:, None], 0)
    y = np.where(finite, returns, 0)
    dx = np.where(finite, x - x.sum(axis=0) / denom, 0)
    dy = np.where(finite, y - y.sum(axis=0) / denom, 0)
    xx = (dx * dx).sum(axis=0)
    slope = np.divide((dx * dy).sum(axis=0), xx, out=np.zeros_like(xx), where=xx > 0)
    resid = dy - slope * dx
    if momentum:
        stat = np.prod(1 + resid, axis=0) - 1
        stat[(resid <= -1).any(axis=0)] = np.nan
    else:
        stat = np.sqrt((resid**2).sum(axis=0) / np.maximum(n - 1, 1))
    return np.where((n >= minimum) & (xx > 0), stat, np.nan)


def ranked_residuals(panel, params, mode):
    prices = panel.close[panel.tradable]
    returns = prices.pct_change(fill_method=None).to_numpy()
    market = panel.close["SPY"].pct_change(fill_method=None).to_numpy()
    starts = np.flatnonzero(tools.month_start(panel.dates))
    history, rows = [], []
    for start, end in zip(starts[:-1], starts[1:]):
        stat = month_stat(returns[start:end], market[start:end], params["min_days"], mode == "simom")
        score = stat if mode == "simom" else -stat
        if mode == "transitory":
            months = params["forecast_months"]
            score = np.mean(history[-months:], axis=0) - stat if len(history) >= months else np.full_like(stat, np.nan)
        history.append(stat)
        valid = prices.iloc[end].notna().to_numpy()
        rows.append(tools.rank_fraction(np.where(valid, score.round(12), np.nan), params["fraction"]))
    return tools.weights_from_decisions(panel, starts[1:], rows)


def reference_residuals(panel, params, mode):
    prices = panel.close[panel.tradable].to_numpy()
    market = panel.close["SPY"].to_numpy()
    histories = [[] for _ in panel.tradable]
    previous = None
    starts, rows = [], []
    for i in range(1, len(market)):
        if panel.dates[i].month == panel.dates[i-1].month:
            continue
        if previous is not None:
            scores = []
            for j in range(len(histories)):
                y = prices[previous:i,j] / prices[previous-1:i-1,j] - 1
                x = market[previous:i] / market[previous-1:i-1] - 1
                good = np.isfinite(x) & np.isfinite(y)
                stat = np.nan
                if good.sum() >= params["min_days"] and np.ptp(x[good]) > 0:
                    X = np.column_stack([np.ones(good.sum()), x[good]])
                    beta = np.linalg.lstsq(X, y[good], rcond=None)[0]
                    errors = y[good] - X @ beta
                    if mode == "simom":
                        if np.min(errors) > -1:
                            stat = np.prod(1+errors)-1
                    else:
                        stat = np.std(errors, ddof=1)
                score = stat if mode == "simom" else -stat
                if mode == "transitory":
                    months = params["forecast_months"]
                    prev = histories[j][-months:]
                    score = sum(prev) / months - stat if len(prev) == months else np.nan
                    histories[j].append(stat)
                if np.isfinite(prices[i,j]):
                    scores.append((j, round(score, 12)))
            starts.append(i)
            rows.append(tools.reference_fraction(scores, len(histories), params["fraction"]))
        previous = i
    return tools.weights_from_decisions(panel, starts, rows)


def signal(panel, params):
    return ranked_residuals(panel, params, "simom")


def reference_signal(panel, params):
    return reference_residuals(panel, params, "simom")
