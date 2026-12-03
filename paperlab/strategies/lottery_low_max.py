"""Bradrania·Gao §3/§4. 전월 최대 일수익이 작은 나스닥 주식의 매수 다리."""
import numpy as np

from .. import tools

PARAMS = {"fraction": 0.10}
NEIGHBORS = [{"fraction": q} for q in (0.05, 0.08, 0.12, 0.15)]
MIN_HISTORY = 65

# 표 1 패널 A, 미국 WVS 신뢰 응답 평균. HQ 주별 WVS 지역.
REGIONS = (
    ("ME NH VT MA RI CT", [0.331, 0.433, 0.425, 0.415, 0.487]),
    ("NY PA NJ", [0.364, 0.405, 0.389, 0.362, 0.416]),
    ("DE MD DC VA WV NC SC GA FL", [0.246, 0.311, 0.382, 0.342, 0.359]),
    ("KY TN MS AL", [0.263, 0.214, 0.231, 0.291, 0.271]),
    ("OK TX AR LA", [0.417, 0.313, 0.378, 0.299, 0.367]),
    ("WI MI IL IN OH", [0.394, 0.406, 0.389, 0.350, 0.396]),
    ("MO ND SD NE KS MN IA", [0.315, 0.472, 0.407, 0.514, 0.504]),
    ("MT WY NV UT CO AZ NM ID", [0.275, 0.367, 0.434, 0.394, 0.382]),
    ("OR WA", [0.508, 0.458, 0.531, 0.573, 0.429]),
    ("CA", [0.346, 0.333, 0.421, 0.421, 0.387]),
)
SURVEYS = [1995, 1999, 2006, 2011, 2017]
HIGH_TRUST = {state for states, survey in REGIONS
              if survey[-1] > np.median(np.interp(range(1995, 2018), SURVEYS, survey))
              for state in states.split()}


def eligible(year, symbol, conditioned):
    record = tools.filing_classes().get((year, symbol))
    return bool(record and record[2] == "Nasdaq" and (not conditioned or record[1] in HIGH_TRUST))


def monthly_max_weights(panel, params, conditioned):
    close = panel.close[panel.tradable]
    ret = close.pct_change(fill_method=None)
    dates = panel.dates
    starts = np.flatnonzero(tools.month_start(dates))
    rows = []
    for start, end in zip(starts[:-1], starts[1:]):
        scores = -ret.iloc[start:end].max().to_numpy()
        valid = [eligible(dates[end].year, symbol, conditioned) for symbol in panel.tradable]
        scores[~(np.asarray(valid) & close.iloc[end].notna().to_numpy())] = np.nan
        rows.append(tools.rank_fraction(scores, params["fraction"]))
    return tools.weights_from_decisions(panel, starts[1:], rows)


def monthly_max_reference(panel, params, conditioned):
    prices = panel.close[panel.tradable].to_numpy()
    starts, rows = [], []
    prev_start = None
    for i in range(1, len(prices)):
        if panel.dates[i].month == panel.dates[i-1].month:
            continue
        if prev_start is not None:
            scores = []
            for j, ticker in enumerate(panel.tradable):
                if not eligible(panel.dates[i].year, ticker, conditioned) or not np.isfinite(prices[i, j]):
                    continue
                returns = [prices[d, j] / prices[d-1, j] - 1 for d in range(prev_start, i)
                           if np.isfinite(prices[d, j]) and np.isfinite(prices[d-1, j])]
                if returns:
                    scores.append((j, -max(returns)))
            starts.append(i)
            rows.append(tools.reference_fraction(scores, len(panel.tradable), params["fraction"]))
        prev_start = i
    return tools.weights_from_decisions(panel, starts, rows)


def signal(panel, params):
    return monthly_max_weights(panel, params, False)


def reference_signal(panel, params):
    return monthly_max_reference(panel, params, False)
