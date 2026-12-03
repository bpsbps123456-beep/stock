"""전략 코드가 함께 쓰는 작은 도구. 모두 '그날까지 아는 정보'만 쓴다.

월말 여부는 다음 거래일을 봐야 알 수 있으므로 쓰지 않는다. 대신 '새 달의 첫 거래일'에 결정한다
(그날 종가까지 보고 정해 다음 날 시가에 체결).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def month_start(index: pd.DatetimeIndex) -> np.ndarray:
    """새 달의 첫 거래일이면 True. 자료의 맨 첫날은 False(앞 달을 모른다)."""
    months = index.year * 12 + index.month
    out = np.zeros(len(index), dtype=bool)
    out[1:] = months[1:] != months[:-1]
    return out


def week_start(index: pd.DatetimeIndex) -> np.ndarray:
    """새 주의 첫 거래일이면 True."""
    weeks = index.isocalendar().week.to_numpy() + index.isocalendar().year.to_numpy() * 100
    out = np.zeros(len(index), dtype=bool)
    out[1:] = weeks[1:] != weeks[:-1]
    return out


def every_n(index: pd.DatetimeIndex, n: int) -> np.ndarray:
    """자료 첫날부터 n거래일마다 True(자르는 위치와 무관하게 같은 날이 나온다)."""
    out = np.zeros(len(index), dtype=bool)
    out[::n] = True
    return out


def hold(decisions: pd.DataFrame, decide: np.ndarray) -> pd.DataFrame:
    """결정일의 비중을 다음 결정일까지 그대로 든다. 첫 결정일 전은 0."""
    kept = decisions.where(pd.Series(decide, index=decisions.index), np.nan)
    return kept.ffill().fillna(0.0)


def on_us_stock_sessions(function):
    """VIX만 관측된 증시 휴장일은 지표 창에서 빼고 직전 주식 결정을 유지한다."""
    from functools import wraps

    @wraps(function)
    def weights(panel, params):
        dates = panel.dates
        stock_quote = panel.close[panel.tradable].notna().any(axis=1)
        auxiliary_only = ~stock_quote & panel.close["^VIX"].notna()
        if not auxiliary_only.any():
            return function(panel, params)
        from exchange_calendars import get_calendar
        from .data import Panel

        # 실제 거래일의 결측은 보존한다. 새 상장 종목의 데이터 공백과 휴장일이 다르다.
        calendar = get_calendar("XNYS", start=f"{dates[0].year-1}-01-01", end=f"{dates[-1].year+1}-12-31")
        keep = ~auxiliary_only | dates.isin(calendar.sessions)
        if keep.all():
            return function(panel, params)
        stocks = Panel({key: frame.loc[keep] for key, frame in panel.fields.items()}, panel.tradable)
        return function(stocks, params).reindex(dates, method="ffill").fillna(0.0)

    return weights


def vix_regime(vix, window, quantile, *, crisis):
    """당일 VIX를 어제까지의 분위수와 비교한다. 결측·준비 구간은 거래하지 않는다."""
    threshold = vix.shift(1).rolling(window).quantile(quantile)
    return vix.ge(threshold) if crisis else vix.le(threshold)


def vix_regime_on_day(values, i, window, quantile, *, crisis):
    """날짜별 대조 구현. 당일 VIX는 분위수의 표본 밖이다."""
    if i < window or not np.isfinite(values[i]):
        return False
    sample = values[i - window:i]
    if not np.isfinite(sample).all():
        return False
    threshold = np.quantile(sample, quantile)
    return values[i] >= threshold if crisis else values[i] <= threshold


def equal_active(active):
    """해당 일자의 모든 활성 종목에 같은 비중을 준다. 공집합은 전액 현금이다."""
    return active.div(active.sum(axis=1).clip(lower=1), axis=0).astype(float)


def long_until_exit(entry, exit_):
    """진입 후 청산일까지 보유한다. 두 사건이 동시에 일어나면 청산이 우선한다."""
    orders = pd.DataFrame(np.nan, index=entry.index, columns=entry.columns)
    return orders.mask(entry, 1.0).mask(exit_, 0.0).ffill().fillna(0.0)


def gaussian_regimes(observations, states):
    """대각 가우스 HMM을 과거 한 창에 적합해 평활확률과 다음 상태확률을 돌려준다."""
    x = np.asarray(observations, dtype=float)
    n = len(x)
    order = np.argsort(x[:, 0], kind="stable")
    labels = np.empty(n, dtype=int)
    labels[order] = np.arange(n) * states // n
    mass = np.eye(states)[labels]
    prior = np.ones((states, states)) + 4 * np.eye(states)
    jumps = prior.copy()
    np.add.at(jumps, (labels[:-1], labels[1:]), 1)
    floor = np.maximum(x.var(axis=0) * 0.05, 1e-12)
    for step in range(3):  # 초기 적합 뒤 Baum–Welch 두 번
        transition = jumps / jumps.sum(axis=1, keepdims=True)
        sizes = mass.sum(axis=0)[:, None]
        means = mass.T @ x / sizes
        squared = (x[:, None, :] - means) ** 2
        variance = np.maximum((mass[:, :, None] * squared).sum(axis=0) / sizes, floor)
        log_density = -0.5 * (np.log(variance) + squared / variance).sum(axis=2)
        density = np.exp(log_density - log_density.max(axis=1, keepdims=True))
        alpha, beta = np.ones_like(mass), np.ones_like(mass)
        alpha[0] = density[0] / density[0].sum()
        for day in range(1, n):
            forward = (alpha[day - 1] @ transition) * density[day]
            alpha[day] = forward / forward.sum()
        for day in range(n - 2, -1, -1):
            back = transition @ (density[day + 1] * beta[day + 1])
            beta[day] = back / back.sum()
        mass = alpha * beta
        mass /= mass.sum(axis=1, keepdims=True)
        if step < 2:
            pair = alpha[:-1, :, None] * transition * (density[1:] * beta[1:])[:, None, :]
            pair /= pair.sum(axis=(1, 2), keepdims=True)
            jumps = prior + pair.sum(axis=0)
    return mass, alpha[-1] @ transition


def gaussian_regimes_reference(observations, states):
    """독립 대조식. 각 방출의 우도·순방향·역방향·상태 간 이동을 직접 계산한다."""
    x = np.asarray(observations, dtype=float)
    n, dimensions = x.shape
    ranking = sorted(range(n), key=lambda i: x[i, 0])
    labels = np.zeros(n, dtype=int)
    for rank, day in enumerate(ranking):
        labels[day] = rank * states // n
    probability = np.eye(states)[labels]
    pseudocount = np.ones((states, states)) + 4 * np.eye(states)
    counts = pseudocount.copy()
    for a, b in zip(labels[:-1], labels[1:]):
        counts[a, b] += 1
    for iteration in range(3):
        trans = counts / counts.sum(axis=1)[:, None]
        loglik = np.zeros((n, states))
        for k in range(states):
            weights = probability[:, k]
            for j in range(dimensions):
                series = x[:, j]
                mean = np.average(series, weights=weights)
                deviations = (series - mean) ** 2
                var = max(np.average(deviations, weights=weights), series.var() * 0.05, 1e-12)
                loglik[:, k] -= (np.log(var) + deviations / var) / 2
        emissions = np.exp(loglik - np.max(loglik, axis=1)[:, None])
        filt = np.zeros((n, states))
        filt[0] = emissions[0] / sum(emissions[0])
        for day in range(1, n):
            for b in range(states):
                filt[day, b] = emissions[day, b] * np.dot(filt[day - 1], trans[:, b])
            filt[day] /= sum(filt[day])
        # 역방향 평활을 조건부 P(S_d=a | S_{d+1}=b, x_1…x_d)로 전개한다.
        probability[-1] = filt[-1]
        counts = pseudocount.copy()
        for day in range(n - 2, -1, -1):
            joint = filt[day, :, None] * trans
            joint *= probability[day + 1] / joint.sum(axis=0)
            probability[day] = joint.sum(axis=1)
            counts += joint
    next_state = np.array([np.dot(filt[-1], trans[:, b]) for b in range(states)])
    return probability, next_state


def rank_fraction(scores, fraction):
    """유효 점수의 상위 ceil(n×fraction)개. 동점은 입력 열 순서."""
    score = np.asarray(scores, dtype=float)
    valid = np.flatnonzero(np.isfinite(score))
    size = int(np.ceil(len(valid) * fraction))
    order = valid[np.argsort(-score[valid], kind="stable")[:size]]
    weights = np.zeros(len(score))
    if size:
        weights[order] = 1 / size
    return weights


def reference_fraction(pairs, count, fraction):
    """(열 번호, 점수) 목록의 순서를 명시해 기준 비중을 구한다."""
    rows = [(j, v) for j, v in pairs if np.isfinite(v)]
    rows.sort(key=lambda pair: (-pair[1], pair[0]))
    size = int(np.ceil(len(rows) * fraction))
    weights = np.zeros(count)
    for j, _ in rows[:size]:
        weights[j] = 1 / size
    return weights


def weights_from_decisions(panel, positions, rows):
    """결정일 행만 받아 비중을 다음 결정일까지 유지한다."""
    out = pd.DataFrame(0.0, index=panel.dates, columns=panel.tradable)
    if len(positions):
        out.iloc[positions] = np.asarray(rows)
        decision = np.zeros(len(out), dtype=bool)
        decision[positions] = True
        return hold(out, decision)
    return out


def _download_filing_classes():
    """전년 말까지 제출된 10-K/Q의 원본 헤더에서 SIC와 사업장 주를 뽑는다."""
    import os
    import tempfile
    from pathlib import Path

    import requests

    from .config import CACHE

    folder = CACHE / "edgar_industry"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "filing_classes_2024_2025_v1.csv"
    if target.is_file():
        return target
    # Loughran–McDonald 10-X Header Data 1993–2025. 원본 공개 공시일 기준.
    url = "https://drive.usercontent.google.com/download?id=1wCuNXNYxZkN6UU2Wbi3_xgMNohRWVrHa&export=download&confirm=t"
    columns = ["filing_firm_cik", "filing_date", "cd_central_index_key",
               "cd_standard_industrial_classification", "ba_state", "g_conformed_submission_type"]
    maps = {2024: "245baeb8c869fb5539f147cf54fbb7044e464081",
            2025: "7883b83389836f9bba9bdfe53031467235746334"}
    keep = []
    with requests.get(url, stream=True, timeout=(15, 180)) as response:
        response.raise_for_status()
        for chunk in pd.read_csv(response.raw, usecols=columns, dtype=str, encoding="latin1", chunksize=100000):
            dates = chunk.filing_date.str.replace("-", "", regex=False)
            valid = (dates.between("20230101", "20251220") &
                     chunk.g_conformed_submission_type.isin(["10-K", "10-Q"]) &
                     (chunk.filing_firm_cik.str.lstrip("0") == chunk.cd_central_index_key.str.lstrip("0")))
            if valid.any():
                keep.append(chunk.loc[valid].assign(date=dates[valid]))
    filings = pd.concat(keep).sort_values("date")
    filings["CIK"] = filings.filing_firm_cik.astype(int)
    output = []
    for year, revision in maps.items():
        # 배정 이전에 공개된 SEC 종목 코드·거래소 연결표를 해당 연도 버전으로 고정한다.
        source = f"https://raw.githubusercontent.com/jadchaar/sec-cik-mapper/{revision}/mappings/stocks/mappings.csv"
        tickers = pd.read_csv(source)
        prior = filings[filings.date.between(f"{year-1}1221", f"{year}1220")]
        prior = prior.drop_duplicates("CIK", keep="last")
        joined = tickers.merge(prior, on="CIK")
        joined["year"] = year + 1
        joined["ticker"] = joined.Ticker.str.replace(".", "-", regex=False)
        joined["sic2"] = pd.to_numeric(joined.cd_standard_industrial_classification,
                                       errors="coerce").floordiv(100).astype("Int64")
        joined = joined.rename(columns={"Exchange": "exchange", "ba_state": "state"})
        output.append(joined[["year", "ticker", "sic2", "state", "exchange", "date", "CIK"]])
    result = pd.concat(output)
    if result.groupby("year").ticker.nunique().min() < 1000:
        raise ValueError("공시 분류 표본이 불완전하다")
    with tempfile.NamedTemporaryFile(dir=folder, delete=False, mode="w", encoding="utf-8", newline="") as fh:
        result.to_csv(fh, index=False)
        staged = Path(fh.name)
    os.replace(staged, target)
    return target


from functools import lru_cache


@lru_cache(maxsize=1)
def filing_classes():
    """(적용 연도, 종목) → 직전 연도 12월 20일 이전 공시의 업종·주소·거래소."""
    frame = pd.read_csv(_download_filing_classes(), dtype={"sic2": str}).drop_duplicates(["year", "ticker"])
    frame["state"] = frame.state.str.strip()
    return {(r.year, r.ticker): (r.sic2, r.state, r.exchange) for r in frame.itertuples()}
