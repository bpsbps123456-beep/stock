"""Feng 등. 지난 달 일수익 변동성으로 위험을 맞춘 롱온리 모멘텀 ETF."""
import numpy as np

from .. import tools

PARAMS = {"asset": "MTUM", "target": 0.15, "min_days": 15}
NEIGHBORS = [{"target": n} for n in (0.10,0.12,0.18,0.20)]
MIN_HISTORY = 65


def scaled_weights(panel, p, warning):
    asset = p["asset"]
    close = panel.close[asset]
    ret = close.pct_change(fill_method=None)
    starts = np.flatnonzero(tools.month_start(panel.dates))
    rows = []
    if warning:
        market = panel.close["SPY"]
        annual_variance = 252*market.pct_change(fill_method=None).rolling(126).var()
    for k,i in enumerate(starts):
        w = np.zeros(len(panel.tradable))
        if k:
            last = ret.iloc[starts[k-1]:i].dropna()
            vol = np.sqrt(252)*last.std() if len(last)>=p["min_days"] else np.nan
            exposure = min(1.0,p["target"]/vol) if np.isfinite(vol) and vol>0 else 0.0
            if warning:
                expected = np.nan
                if k>=24 and np.isfinite(market.iloc[starts[k-24]-1]) and np.isfinite(market.iloc[i-1]):
                    bear = float(market.iloc[i-1] < market.iloc[starts[k-24]-1])
                    expected = 0.01973-0.397*bear*annual_variance.iloc[i-1]
                if not np.isfinite(expected):
                    exposure = 0
                elif expected < 0:
                    exposure *= p["warning_scale"]
            if np.isfinite(close.iloc[i]):
                w[panel.tradable.index(asset)] = exposure
        rows.append(w)
    return tools.weights_from_decisions(panel,starts,rows)


def scaled_reference(panel, p, warning):
    asset = p["asset"]
    price = panel.close[asset].to_numpy()
    if warning:
        market = panel.close["SPY"].to_numpy()
    rows, starts = [], []
    for i in range(1,len(price)):
        if panel.dates[i].month == panel.dates[i-1].month:
            continue
        w = np.zeros(len(panel.tradable))
        if starts and np.isfinite(price[i]):
            sample = [price[j]/price[j-1]-1 for j in range(starts[-1],i)
                      if np.isfinite(price[j]) and np.isfinite(price[j-1])]
            sd = np.std(sample,ddof=1)*np.sqrt(252) if len(sample)>=p["min_days"] else np.nan
            amount = min(1.0,p["target"]/sd) if np.isfinite(sd) and sd>0 else 0.0
            if warning:
                if len(starts)<24:
                    amount = 0
                else:
                    window = market[i-127:i]
                    old = market[starts[-24]-1]
                    if not np.isfinite(window).all() or not np.isfinite(old):
                        amount = 0
                    else:
                        r = window[1:]/window[:-1]-1
                        var = sum((v-r.mean())**2 for v in r)/(len(r)-1)
                        mean = 0.01973
                        if window[-1]/old-1 < 0:
                            mean -= 0.397*252*var
                        if mean < 0:
                            amount *= p["warning_scale"]
            w[panel.tradable.index(asset)] = amount
        starts.append(i)
        rows.append(w)
    return tools.weights_from_decisions(panel,starts,rows)


def signal(panel, params):
    return scaled_weights(panel,params,False)


def reference_signal(panel, params):
    return scaled_reference(panel,params,False)
