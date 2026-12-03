"""Rivet. 2자리 SIC 평균을 뺀 12−1 모멘텀에서 변동성 상위 꼬리를 감점한다."""
import numpy as np
import pandas as pd

from .. import tools

PARAMS = {"lookback": 252, "skip": 21, "vol_days": 63, "every": 10, "top": 25,
          "vol_tail": 0.20, "penalty": 0.50}
NEIGHBORS = [{"top": n} for n in (15, 20, 30, 35)]
MIN_HISTORY = 280


def industry_labels(year, tickers):
    records = tools.filing_classes()
    return [records.get((year, t), (None,))[0] for t in tickers]


def signal(panel, params):
    p = params
    close = panel.close[panel.tradable]
    mom = close.shift(p["skip"]) / close.shift(p["lookback"]) - 1
    vol = close.pct_change(fill_method=None).rolling(p["vol_days"]).std()
    starts = np.flatnonzero(tools.every_n(panel.dates, p["every"]))
    rows = []
    for i in starts:
        labels = industry_labels(panel.dates[i].year, panel.tradable)
        frame = pd.DataFrame({"mom": mom.iloc[i], "vol": vol.iloc[i], "industry": labels})
        frame = frame.loc[close.iloc[i].notna()].dropna()
        centered = frame.mom - frame.groupby("industry").mom.transform("mean")
        n_high = int(np.ceil(len(frame)*p["vol_tail"]))
        high = frame.vol.rank(method="first", ascending=False) <= n_high
        penalty = centered.std() if len(frame) > 1 else 0.0
        scores = (centered - p["penalty"]*penalty*high).round(12)
        winners = scores.nlargest(p["top"]).index
        w = np.zeros(len(close.columns))
        if len(winners):
            w[close.columns.get_indexer(winners)] = 1/len(winners)
        rows.append(w)
    return tools.weights_from_decisions(panel, starts, rows)


def reference_signal(panel, params):
    p = params
    price = panel.close[panel.tradable].to_numpy()
    starts, rows = [], []
    for i in range(0, len(price), p["every"]):
        w = np.zeros(len(panel.tradable))
        candidates = []
        if i >= max(p["lookback"], p["vol_days"]):
            groups = industry_labels(panel.dates[i].year, panel.tradable)
            for j, group in enumerate(groups):
                series = price[i-p["vol_days"]:i+1,j]
                r = series[1:]/series[:-1]-1
                mom = price[i-p["skip"],j]/price[i-p["lookback"],j]-1
                if pd.notna(group) and np.isfinite(mom) and np.isfinite(r).all():
                    candidates.append((j, group, mom, np.std(r, ddof=1)))
        if candidates:
            centered = {j: m-np.mean([v for _, g, v, _ in candidates if g == group])
                        for j, group, m, _ in candidates}
            sd = np.std(list(centered.values()), ddof=1) if len(centered) > 1 else 0
            by_vol = sorted(candidates, key=lambda a: (-a[3], a[0]))
            for j, _, _, _ in by_vol[:int(np.ceil(p["vol_tail"]*len(by_vol)))]:
                centered[j] -= p["penalty"]*sd
            winners = sorted(centered, key=lambda j: (-round(centered[j], 12), j))[:p["top"]]
            for j in winners:
                w[j] = 1/len(winners)
        starts.append(i)
        rows.append(w)
    return tools.weights_from_decisions(panel, starts, rows)
