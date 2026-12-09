"""일봉 백테스트. 종가까지 본 정보로 정한 비중을 다음 날 시가에 체결한다.

날짜 d의 수익은 '시가 d -> 시가 d+1'이고, 그때 들고 있는 비중은 d-1 종가에 정한 값이다.
비용은 바뀐 비중의 절댓값 합 x 한쪽 비용이다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import Panel


def open_to_open(panel: Panel, tickers: list[str]) -> pd.DataFrame:
    opens = panel.open.reindex(columns=tickers)
    return (opens.shift(-1) / opens - 1).iloc[:-1]


def clean_weights(panel: Panel, weights: pd.DataFrame, long_only: bool, max_gross: float) -> pd.DataFrame:
    w = weights.reindex(index=panel.dates, columns=panel.tradable).astype(float)
    w = w.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if long_only:
        w = w.clip(lower=0.0)
    gross = w.abs().sum(axis=1)
    scale = (max_gross / gross).where(gross > max_gross, 1.0)
    return w.mul(scale, axis=0)


def simulate(panel: Panel, weights: pd.DataFrame, cost_per_side: float = config.COST_PER_SIDE,
             long_only: bool = True, max_gross: float = 1.0) -> pd.DataFrame:
    w = clean_weights(panel, weights, long_only, max_gross)
    r = open_to_open(panel, panel.tradable)
    held = w.shift(1).reindex(r.index).fillna(0.0)
    held = held.where(r.notna(), 0.0)             # 시가가 없는 날은 못 들고 있다
    turnover = held.diff().abs().sum(axis=1)
    turnover.iloc[0] = held.iloc[0].abs().sum()
    gross = (held * r.fillna(0.0)).sum(axis=1)
    cost = turnover * cost_per_side
    return pd.DataFrame({"gross": gross, "cost": cost, "net": gross - cost, "turnover": turnover,
                         "exposure": held.abs().sum(axis=1)})


def benchmark(panel: Panel, kind: str) -> pd.Series:
    """equal_weight(거래 종목 같은 비중, 매일 맞춤) | ticker:<심볼> | cash"""
    r = open_to_open(panel, panel.tradable)
    if kind == "cash":
        return pd.Series(0.0, index=r.index)
    if kind == "equal_weight":
        return r.mean(axis=1, skipna=True).fillna(0.0)
    if kind.startswith("ticker:"):
        symbol = kind.split(":", 1)[1]
        return open_to_open(panel, [symbol])[symbol].fillna(0.0)
    raise ValueError(f"알 수 없는 기준: {kind}")


def total(series: pd.Series) -> float:
    return float((1.0 + series).prod() - 1.0) if len(series) else 0.0


def excess_without_best_weeks(net: pd.Series, bench: pd.Series, k: int = 3) -> float:
    """2026 전체 초과 수익에서 초과가 가장 컸던 주 k개를 뺀 값(몇 주에 몰린 수익 걸러내기, 2026-12-09)."""
    days = windows(net.index)["full"]
    s, b = net.reindex(days).fillna(0.0), bench.reindex(days).fillna(0.0)
    week = days.isocalendar().year.astype(str).str.cat(days.isocalendar().week.astype(str).str.zfill(2), sep="-")
    week = pd.Series(week.to_numpy(), index=days)
    weekly = pd.Series({w: total(s[week == w]) - total(b[week == w]) for w in week.unique()})
    keep = ~week.isin(weekly.nlargest(k).index)
    return total(s[keep]) - total(b[keep])


def max_drawdown(series: pd.Series) -> float:
    if not len(series):
        return 0.0
    curve = (1.0 + series).cumprod()
    return float((curve / curve.cummax().clip(lower=1.0) - 1.0).min())


def windows(index: pd.DatetimeIndex) -> dict[str, pd.DatetimeIndex]:
    """평가 구간별 날짜. 모두 2026년 안이다."""
    year = index[(index >= config.EVAL_START) & (index < config.EVAL_END)]
    out = {
        "full": year,
        "h1": year[year < config.HALF_SPLIT],
        "h2": year[year >= config.HALF_SPLIT],
        "recent": year[year >= config.RECENT_START],
    }
    for q, (a, b) in enumerate((("01-01", "04-01"), ("04-01", "07-01"), ("07-01", "10-01"), ("10-01", "12-32")), 1):
        out[f"q{q}"] = year[(year >= f"2026-{a}") & (year.strftime("%m-%d") < b)]
    for i, crash in enumerate(config.CRASHES, 1):
        after = index[index > crash["trough"]][: config.REBOUND_DAYS]
        out[f"crash{i}_decline"] = index[(index > crash["peak"]) & (index <= crash["trough"])]
        out[f"crash{i}_rebound"] = after
        out[f"crash{i}_episode"] = out[f"crash{i}_decline"].append(after)
    return out


def summarize(strategy: pd.DataFrame, bench: pd.Series) -> dict:
    """구간별 전략·기준·초과 수익과 낙폭."""
    net = strategy["net"]
    out = {}
    for name, days in windows(net.index).items():
        s, b = net.reindex(days).dropna(), bench.reindex(days).dropna()
        out[name] = {"days": int(len(s)), "strategy": total(s), "benchmark": total(b),
                     "excess": total(s) - total(b), "mdd": max_drawdown(s), "mdd_benchmark": max_drawdown(b)}
    full = windows(net.index)["full"]
    s = strategy.reindex(full)
    diff = (s["net"] - bench.reindex(full)).dropna()
    out["activity"] = {
        "avg_exposure": float(s["exposure"].mean()), "avg_daily_turnover": float(s["turnover"].mean()),
        "days_differs": int((diff.abs() > 1e-9).sum()), "trade_days": int((s["turnover"] > 1e-9).sum()),
        "cost_total": float(s["cost"].sum()),
    }
    return out


def bootstrap_p(excess: pd.Series, n: int = config.BOOTSTRAP_N, block: int = config.BOOTSTRAP_BLOCK,
                seed: int = 20261204) -> float:
    """초과 수익 평균이 0 이하인데 우연히 이만큼 나올 확률(블록 부트스트랩, 한쪽)."""
    values = excess.dropna().to_numpy()
    if len(values) < 2 * block:
        return 1.0
    observed = values.mean()
    centered = values - observed
    rng = np.random.default_rng(seed)
    size = len(values)
    blocks = int(np.ceil(size / block))
    starts = rng.integers(0, size, (n, blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % size
    means = centered[idx.reshape(n, -1)[:, :size]].mean(axis=1)
    return float((means >= observed).mean())
