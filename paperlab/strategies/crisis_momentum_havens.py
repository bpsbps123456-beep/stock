"""Smith의 월별 주식 모멘텀·산업/개별 상한·시장 위험 예산·피난처."""
import numpy as np
import pandas as pd

from .. import tools
from .industry_neutral_vol_tilt import industry_labels

PARAMS = {"top": 15, "vol_days": 63, "single_cap": 0.10, "group_cap": 0.20,
          "brake_ratio": 2.0, "brake_scale": 0.5, "tail": 0.10}
NEIGHBORS = [{"top": k} for k in (10, 12, 18, 20)]
MIN_HISTORY = 280
MONTHS = (21, 63, 126, 252)
HAVENS = ("IEF", "GLD")


def distribute(raw, caps, budget):
    """상한에 닿은 비중을 확정하고 남은 비중을 다시 비례 배분한다."""
    raw, caps = np.asarray(raw), np.asarray(caps)
    total = min(budget, caps.sum())
    out = np.zeros(len(raw))
    live = np.ones(len(raw), dtype=bool)
    while live.any() and total > 1e-14:
        idx = np.flatnonzero(live)
        proposed = total * raw[idx] / raw[idx].sum()
        clipped = proposed >= caps[idx]
        if not clipped.any():
            out[idx] = proposed
            break
        full = idx[clipped]
        out[full] = caps[full]
        total -= out[full].sum()
        live[full] = False
    return out


def signal(panel, params):
    p = params
    tickers = [t for t in panel.tradable if t not in HAVENS]
    close = panel.close[tickers]
    momentum = sum(close/close.shift(n)-1 for n in MONTHS[1:])/3
    vol = close.pct_change(fill_method=None).rolling(p["vol_days"]).std()
    market = panel.close["SPY"]
    r = market.pct_change(fill_method=None)
    trend = pd.concat([market/market.shift(n)-1 for n in MONTHS], axis=1)
    budget = (trend > 0).sum(axis=1)/len(MONTHS)
    baseline_vol = r.rolling(252).std()
    brake = r.rolling(21).std() > p["brake_ratio"]*baseline_vol
    budget = budget.where(~brake, p["brake_scale"]*budget)
    corr = r.rolling(p["vol_days"]).corr(panel.close["IEF"].pct_change(fill_method=None))
    starts = np.flatnonzero(tools.month_start(panel.dates))
    rows = []
    for i in starts:
        w = pd.Series(0.0, index=panel.tradable)
        if np.isfinite(baseline_vol.iloc[i]) and trend.iloc[i].notna().all() and np.isfinite(corr.iloc[i]):
            group = industry_labels(panel.dates[i].year, tickers)
            frame = pd.DataFrame({"mom":momentum.iloc[i], "vol":vol.iloc[i], "industry":group}).dropna()
            frame = frame.loc[frame.vol > 0]
            rank = frame.vol.rank(method="first", ascending=False)
            keep = frame[rank > int(np.ceil(len(frame)*p["tail"]))]
            selected = keep.nlargest(p["top"], "mom")
            if len(selected):
                raw = 1/selected.vol
                groups = raw.groupby(selected.industry)
                caps = (p["single_cap"]*groups.size()).clip(upper=p["group_cap"])
                shares = distribute(groups.sum().to_numpy(), caps.to_numpy(), 1.0)
                for (label, members), weight in zip(groups, shares):
                    name_caps = np.full(len(members), p["single_cap"])
                    w.loc[members.index] = budget.iloc[i]*distribute(members.to_numpy(), name_caps, weight)
            haven = "GLD" if corr.iloc[i] > 0 else "IEF"
            if haven in w.index and np.isfinite(panel.close[haven].iloc[i]):
                w[haven] = max(0.0, 1-w.sum())
        rows.append(w.to_numpy())
    return tools.weights_from_decisions(panel, starts, rows)


def clipped_scalar(raw, caps, budget):
    """기준식 x_j=min(cap_j, λ raw_j)를 이분법으로 푼다."""
    if not raw:
        return []
    target = min(sum(caps), budget)
    lo, hi = 0.0, max(c/v for c,v in zip(caps,raw))
    for _ in range(60):
        mid = (lo+hi)/2
        if sum(min(c, mid*v) for c,v in zip(caps,raw)) < target:
            lo = mid
        else:
            hi = mid
    return [min(c, hi*v) for c,v in zip(caps,raw)]


def reference_signal(panel, params):
    p = params
    prices = panel.close[panel.tradable].to_numpy()
    market = panel.close["SPY"].to_numpy()
    bond = panel.close["IEF"].to_numpy()
    starts, rows = [], []
    for i in range(1, len(market)):
        if panel.dates[i].month == panel.dates[i-1].month:
            continue
        starts.append(i)
        w = np.zeros(len(panel.tradable))
        rows.append(w)
        if i < 252:
            continue
        m = market[i-252:i+1]
        b = bond[i-p["vol_days"]:i+1]
        if not np.isfinite(m).all() or not np.isfinite(b).all():
            continue
        market_r = m[1:]/m[:-1]-1
        bond_r = b[1:]/b[:-1]-1
        corr = np.corrcoef(market_r[-len(bond_r):], bond_r)[0,1]
        if not np.isfinite(corr):
            continue
        stock_budget = sum(m[-1] > m[-n-1] for n in MONTHS) / 4
        if np.std(market_r[-21:], ddof=1) > p["brake_ratio"]*np.std(market_r, ddof=1):
            stock_budget *= p["brake_scale"]
        groups = industry_labels(panel.dates[i].year, panel.tradable)
        names = []
        for j, ticker in enumerate(panel.tradable):
            if ticker in HAVENS or pd.isna(groups[j]):
                continue
            momentum = sum(prices[i,j]/prices[i-n,j]-1 for n in MONTHS[1:])/3
            hist = prices[i-p["vol_days"]:i+1,j]
            sd = np.std(hist[1:]/hist[:-1]-1, ddof=1)
            if np.isfinite(momentum) and np.isfinite(sd) and sd > 0:
                names.append((j, momentum, sd, groups[j]))
        names.sort(key=lambda x:(-x[2],x[0]))
        eligible = names[int(np.ceil(len(names)*p["tail"])):]
        selected = sorted(eligible, key=lambda x:(-x[1],x[0]))[:p["top"]]
        grouped = {}
        for j, _, sd, group in selected:
            grouped.setdefault(group,[]).append((j,1/sd))
        raw = [sum(v for _,v in members) for members in grouped.values()]
        caps = [min(p["group_cap"], len(members)*p["single_cap"]) for members in grouped.values()]
        for members, weight in zip(grouped.values(), clipped_scalar(raw,caps,1.0)):
            part = clipped_scalar([v for _,v in members], [p["single_cap"]]*len(members), weight)
            for (j,_), amount in zip(members,part):
                w[j] = stock_budget*amount
        haven = "GLD" if corr > 0 else "IEF"
        if haven in panel.tradable:
            j = panel.tradable.index(haven)
            if np.isfinite(prices[i,j]):
                w[j] = max(0.0, 1-sum(w))
    return tools.weights_from_decisions(panel, starts, rows)
