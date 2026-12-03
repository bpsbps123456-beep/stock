"""코퓰러 잔차, NIG 문턱, 두 HMM으로 가족 비중을 정하는 매수 다리 실험.

형성 종료 → 형성 모형을 고정한 보정 거래(결정일 시가까지) → 결정일 종가의 신호.
초록에 없는 모형·설정은 동일 이름의 설계도에 명시했다.
"""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import combinations
from math import floor, sqrt

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri, stdtr

from .. import tools

PARAMS = {"formation": 126, "calibration": 63, "top_n": 6, "threshold_scale": 1.0}
NEIGHBORS = [{"formation": 95}, {"formation": 158}, {"threshold_scale": 0.75}, {"threshold_scale": 1.25}]
MIN_HISTORY = 194
COST = 0.0005
GRID = [(first / 4, (total - first) / 4) for total in range(5) for first in range(total + 1)]


@dataclass
class Copula:
    sorted_x: np.ndarray
    sorted_y: np.ndarray
    rho: float
    medians: np.ndarray | None
    center: float = 0.0
    scale: float = 1.0


@dataclass
class Pair:
    x: int
    y: int
    fit: Copula
    entry: float
    exit_: float
    state: int = 0


def _percentile(sorted_x, values):
    left = np.searchsorted(sorted_x, values, side="left")
    right = np.searchsorted(sorted_x, values, side="right")
    return (left + right + 1) / (2 * (len(sorted_x) + 1))


def _forecast(model, values):
    u = _percentile(model.sorted_x, values)
    if model.medians is not None:
        return model.medians[(4 * u).astype(int)]
    v = ndtr(model.rho * ndtri(u))
    return np.interp(v, np.linspace(0, 1, len(model.sorted_y)), model.sorted_y)


def _fit(x, y, family):
    sx, sy = np.sort(x), np.sort(y)
    if sx[0] == sx[-1] or sy[0] == sy[-1]:
        return None
    u = _percentile(sx, x)
    if family == 0:
        rho = np.corrcoef(ndtri(u), ndtri(_percentile(sy, y)))[0, 1]
        model = Copula(sx, sy, np.clip(rho, -0.95, 0.95), None)
    else:
        bins = (4 * u).astype(int)
        medians = [np.median(y[bins == k]) if np.any(bins == k) else np.median(y) for k in range(4)]
        model = Copula(sx, sy, 0.0, np.asarray(medians))
    residual = y - _forecast(model, x)
    lag = residual[:-1] - residual[:-1].mean()
    change = np.diff(residual)
    change -= change.mean()
    cross = lag @ lag
    if cross <= 1e-20:
        return None
    slope = (lag @ change) / cross
    error = change - slope * lag
    standard_error = np.sqrt(error @ error / ((len(lag) - 2) * cross))
    if standard_error <= 0 or slope / standard_error >= -2.86:
        return None
    model.center, model.scale = residual.mean(), residual.std()
    return model


def _states(z, entry, exit_):
    """각 방향의 마지막 진입이 마지막 청산보다 뒤에 있는지로 보유 상태를 계산한다."""
    day = np.arange(len(z))
    high = np.asarray(entry).reshape(-1, 1)
    low = np.asarray(exit_).reshape(-1, 1)
    bad = ~np.isfinite(z)
    long_start = np.maximum.accumulate(np.where(z <= -high, day, -1), axis=1)
    long_stop = np.maximum.accumulate(np.where((z >= -low) | bad, day, -1), axis=1)
    other_start = np.maximum.accumulate(np.where(z >= high, day, -1), axis=1)
    other_stop = np.maximum.accumulate(np.where((z <= low) | bad, day, -1), axis=1)
    return (long_start > long_stop).astype(int) - (other_start > other_stop)


def _calibrate(z, rx, ry, multiplier):
    entry = np.repeat(np.array([1.0, 1.5, 2.0]) * multiplier, 2)
    exit_ = np.tile([0.0, 0.5], 3)
    paths = _states(z, entry, exit_)
    cost = np.abs(np.diff(paths, axis=1, prepend=0)) * COST
    cost[:, -1] += np.abs(paths[:, -1]) * COST
    net = 0.5 * paths * (ry - rx) - cost
    n = len(z)
    mean = net.mean(axis=1)
    loc = n * mean / (1 + n)
    alpha = 2 + n / 2
    beta = 0.0001 + ((net - mean[:, None]) ** 2).sum(axis=1) / 2 + n * mean ** 2 / (2 * (1 + n))
    probability = stdtr(2 * alpha, loc / np.sqrt(beta / (alpha * (1 + n))))
    probability[~np.any(paths != 0, axis=1)] = 0
    best = np.argmax(probability)
    if probability[best] <= 0.60:
        return None
    active = paths[best]
    long_net = np.where(active > 0, ry, np.where(active < 0, rx, 0.0)) - cost[best]
    return entry[best], exit_[best], long_net


def _regime_weights(market):
    p, q = tools.gaussian_regimes(market[:, None], 2)
    v, u = tools.gaussian_regimes(np.abs(market[:, None]), 2)
    past = (p[:-2, :, None] * v[:-2, None, :]).reshape(len(market) - 2, 4)
    future = np.outer(q, u).ravel()
    return (past / past.sum(axis=0)) @ future


def _refit(t, symbols, returns, open_, turnover, market, params):
    n, m = params["formation"], params["calibration"]
    stop = t - m - 1
    past = returns[stop - n:stop]
    liquidity = turnover[stop - 20:stop].mean(axis=0)
    valid = np.isfinite(liquidity) & np.isfinite(past).all(axis=0)
    liquid = sorted(np.flatnonzero(valid), key=lambda j: (-liquidity[j], symbols[j]))[:params["top_n"]]
    selected = sorted(liquid, key=symbols.__getitem__)
    families = [[], []]
    gains = np.zeros((m, 2))
    for x, y in combinations(selected, 2):
        test = returns[stop:t - 1, [x, y]]
        prices = open_[stop + 1:t + 1, [x, y]]
        if not (np.isfinite(test).all() and np.isfinite(prices).all() and np.all(prices > 0)):
            continue
        rx, ry = (prices[1:] / prices[:-1] - 1).T
        for k in range(2):
            model = _fit(past[:, x], past[:, y], k)
            if model is None:
                continue
            z = (test[:, 1] - _forecast(model, test[:, 0]) - model.center) / model.scale
            fit = _calibrate(z, rx, ry, params["threshold_scale"])
            if fit is not None:
                h, b, pnl = fit
                families[k].append(Pair(x, y, model, h, b))
                gains[:, k] += pnl
    if not any(families):
        return families, (0.0, 0.0)
    gains /= [max(1, len(group)) for group in families]
    mass = _regime_weights(market[stop:t + 1])
    alternatives = gains @ np.asarray(GRID).T
    means = mass @ alternatives
    variance = mass @ ((alternatives - means) ** 2)
    utilities = means - 2.5 * variance
    winner = np.flatnonzero(utilities >= utilities.max() - 1e-12)[0]
    return families, GRID[winner]


def signal(panel, params):
    names = panel.tradable
    close = panel.close[names]
    returns = close.pct_change(fill_method=None).to_numpy()
    open_ = panel.open[names].to_numpy()
    turnover = (close * panel.volume[names]).to_numpy()
    market = panel.close["SPY"].pct_change(fill_method=None).to_numpy()
    weights = np.zeros_like(returns)
    dates = np.flatnonzero(tools.month_start(panel.dates))
    warmup = params["formation"] + params["calibration"] + 2
    for t, end in zip(dates, np.append(dates[1:], len(returns))):
        if t < warmup or not np.isfinite(market[t - params["calibration"] - 1:t + 1]).all():
            continue
        groups, allocations = _refit(t, names, returns, open_, turnover, market, params)
        for family, allocation in zip(groups, allocations):
            if not family or allocation == 0:
                continue
            unit = allocation / len(family)
            for pair in family:
                x, y = returns[t:end, pair.x], returns[t:end, pair.y]
                z = (y - _forecast(pair.fit, x) - pair.fit.center) / pair.fit.scale
                z[~np.isfinite(x) | ~np.isfinite(y)] = np.nan
                sides = _states(z, pair.entry, pair.exit_)[0]
                weights[t:end, pair.y] += unit * (sides == 1)
                weights[t:end, pair.x] += unit * (sides == -1)
    return pd.DataFrame(weights, index=panel.dates, columns=names)


# 대조 구현은 경험분포·조건부 중앙값·DF·NIG·국면배분·각 날짜 주문을 별도로 계산한다.
def _rank_one(sorted_values, value):
    a, b = bisect_left(sorted_values, value), bisect_right(sorted_values, value)
    return (a + (b - a + 1) / 2) / (len(sorted_values) + 1)


def _predict_one(model, x):
    u = _rank_one(model.sorted_x, x)
    if model.medians is not None:
        return model.medians[int(4 * u)]
    point = ndtr(model.rho * ndtri(u)) * (len(model.sorted_y) - 1)
    lower = floor(point)
    fraction = point - lower
    upper = min(lower + 1, len(model.sorted_y) - 1)
    return model.sorted_y[lower] * (1 - fraction) + model.sorted_y[upper] * fraction


def _reference_fit(x, y, family):
    sx, sy = sorted(x), sorted(y)
    if sx[0] == sx[-1] or sy[0] == sy[-1]:
        return None
    ranks = [_rank_one(sx, value) for value in x]
    if family == 0:
        a = ndtri(ranks)
        b = ndtri([_rank_one(sy, value) for value in y])
        a -= a.mean()
        b -= b.mean()
        rho = np.dot(a, b) / sqrt(np.dot(a, a) * np.dot(b, b))
        model = Copula(sx, sy, max(-0.95, min(0.95, rho)), None)
    else:
        bins = [[], [], [], []]
        for i, u in enumerate(ranks):
            bins[int(4 * u)].append(y[i])
        medians = [np.median(group) if group else np.median(y) for group in bins]
        model = Copula(sx, sy, 0.0, medians)
    residual = np.array([b - _predict_one(model, a) for a, b in zip(x, y)])
    lag = residual[:-1]
    if np.sum((lag - lag.mean()) ** 2) <= 1e-20:
        return None
    design = np.column_stack((np.ones(len(lag)), lag))
    changes = residual[1:] - lag
    intercept, slope = np.linalg.lstsq(design, changes, rcond=None)[0]
    error = changes - intercept - slope * lag
    error_var = np.dot(error, error) / (len(lag) - 2)
    standard_error = sqrt(error_var / ((lag - lag.mean()) ** 2).sum())
    if standard_error <= 0 or slope / standard_error >= -2.86:
        return None
    model.center = np.mean(residual)
    model.scale = sqrt(np.mean((residual - model.center) ** 2))
    return model


def _next_side(previous, z, h, b):
    if not np.isfinite(z):
        return 0
    if z <= -h:
        return 1
    if z >= h:
        return -1
    if (previous == 1 and z >= -b) or (previous == -1 and z <= b):
        return 0
    return previous


def _reference_threshold(z, rx, ry, scale):
    winning, highest = None, 0.60
    for level in (1, 1.5, 2):
        h = level * scale
        for b in (0.0, 0.5):
            old = 0
            net = np.zeros(len(z))
            long = np.zeros(len(z))
            for j, score in enumerate(z):
                side = _next_side(old, score, h, b)
                cost = COST * abs(old - side)
                net[j] = side * (ry[j] - rx[j]) / 2 - cost
                long[j] = (ry[j] if side == 1 else rx[j] if side == -1 else 0) - cost
                old = side
            net[-1] -= COST * abs(old)
            long[-1] -= COST * abs(old)
            n = len(net)
            k = n + 1
            mu = net.sum() / k
            shape = 2 + n / 2
            # 정규-역감마 완전제곱식: βn = β0 + (Σx² − κn μn²)/2
            rate = 0.0001 + (np.dot(net, net) - k * mu * mu) / 2
            prob = stdtr(2 * shape, mu / sqrt(rate / (shape * k)))
            if np.any(net) and prob > highest:
                winning, highest = (h, b, long), prob
    return winning


def _reference_refit(t, names, r, opens, dollars, market, params):
    count, width = params["calibration"], params["formation"]
    s = t - count - 1
    ranks = []
    for j, ticker in enumerate(names):
        history = r[s - width:s, j]
        cash_volume = dollars[s - 20:s, j]
        if np.isfinite(history).all() and np.isfinite(cash_volume).all():
            ranks.append((-np.mean(cash_volume), ticker, j))
    chosen = sorted((j for _, _, j in sorted(ranks)[:params["top_n"]]), key=names.__getitem__)
    groups = [[], []]
    book = [[], []]
    for first, x in enumerate(chosen):
        for y in chosen[first + 1:]:
            xr, yr = r[s:t - 1, x], r[s:t - 1, y]
            ox, oy = opens[s + 1:t + 1, x], opens[s + 1:t + 1, y]
            if not (np.isfinite(xr).all() and np.isfinite(yr).all() and np.isfinite(ox).all()
                    and np.isfinite(oy).all() and min(ox) > 0 and min(oy) > 0):
                continue
            rx, ry = ox[1:] / ox[:-1] - 1, oy[1:] / oy[:-1] - 1
            for k in range(2):
                model = _reference_fit(r[s - width:s, x], r[s - width:s, y], k)
                if model is None:
                    continue
                z = [(b - _predict_one(model, a) - model.center) / model.scale for a, b in zip(xr, yr)]
                result = _reference_threshold(z, rx, ry, params["threshold_scale"])
                if result is not None:
                    h, b, pnl = result
                    groups[k].append(Pair(x, y, model, h, b))
                    book[k].append(pnl)
    if not any(groups):
        return groups, (0.0, 0.0)
    obs = market[s:t + 1, None]
    history1, next1 = tools.gaussian_regimes_reference(obs, 2)
    history2, next2 = tools.gaussian_regimes_reference(abs(obs), 2)
    mass = np.zeros(count)
    for i in range(2):
        for j in range(2):
            joint = history1[:count, i] * history2[:count, j]
            mass += next1[i] * next2[j] * joint / sum(joint)
    first, second = [np.mean(group, axis=0) if group else np.zeros(count) for group in book]
    scores = []
    for a, b in GRID:
        values = a * first + b * second
        mean = np.dot(mass, values)
        var = np.dot(mass, (values - mean) ** 2)
        scores.append(mean - 5 * var / 2)
    best = max(scores)
    return groups, GRID[next(i for i, value in enumerate(scores) if value >= best - 1e-12)]


def reference_signal(panel, params):
    names = panel.tradable
    prices = panel.close[names].to_numpy()
    opens = panel.open[names].to_numpy()
    dollars = prices * panel.volume[names].to_numpy()
    returns = np.full_like(prices, np.nan)
    returns[1:] = prices[1:] / prices[:-1] - 1
    spy = panel.close["SPY"].to_numpy()
    market = np.r_[np.nan, spy[1:] / spy[:-1] - 1]
    out = np.zeros_like(prices)
    groups, budgets = ([], []), (0, 0)
    for t, day in enumerate(panel.dates):
        if t and day.month != panel.dates[t - 1].month:
            groups, budgets = ([], []), (0, 0)
            s = t - params["calibration"] - 1
            if s > params["formation"] and np.isfinite(market[s:t + 1]).all():
                groups, budgets = _reference_refit(t, names, returns, opens, dollars, market, params)
        for pairs, budget in zip(groups, budgets):
            for pair in pairs:
                a, b = returns[t, pair.x], returns[t, pair.y]
                if not np.isfinite(a) or not np.isfinite(b):
                    pair.state = 0
                    continue
                z = (b - _predict_one(pair.fit, a) - pair.fit.center) / pair.fit.scale
                pair.state = _next_side(pair.state, z, pair.entry, pair.exit_)
                if pair.state:
                    asset = pair.y if pair.state == 1 else pair.x
                    out[t, asset] += budget / len(pairs)
    return pd.DataFrame(out, index=panel.dates, columns=names)
