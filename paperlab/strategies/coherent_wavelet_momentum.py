"""웨이블릿 종류·비교 계열이 비공개인 초록의 인과적 Haar semblance 대용식."""
import numpy as np

from .. import tools

PARAMS = {"lookback": 252, "skip": 21, "path": 126, "winner_share": 0.2, "coherent_share": 0.5}
NEIGHBORS = [{"path": n} for n in (84, 100, 151, 168)]
MIN_HISTORY = 280
SCALES = (2, 4, 8, 16)


def vector_semblance(prices):
    logp = np.log(prices)
    good = np.isfinite(logp).all(axis=0)
    sums = np.vstack([np.zeros(logp.shape[1]), np.cumsum(np.nan_to_num(logp), axis=0)])
    levels = []
    for k in SCALES:
        h = (sums[2*k:] - 2*sums[k:-k] + sums[:-2*k])/k
        old, new = h[:-k], h[k:]
        denom = np.sqrt((old**2).sum(axis=0)*(new**2).sum(axis=0))
        levels.append(np.divide((old*new).sum(axis=0), denom, out=np.full_like(denom, np.nan),
                                where=denom > 1e-18))
    return np.where(good, np.mean(levels, axis=0), np.nan)


def signal(panel, params):
    p = params
    prices = panel.close[panel.tradable].to_numpy()
    starts = np.flatnonzero(tools.month_start(panel.dates))
    rows = []
    for i in starts:
        stop = i-p["skip"]+1
        w = np.zeros(len(panel.tradable))
        if i >= p["lookback"] and stop >= p["path"]:
            strength = prices[stop-1]/prices[i-p["lookback"]]-1
            score = vector_semblance(prices[stop-p["path"]:stop])
            good = np.isfinite(score) & np.isfinite(prices[i])
            pool = tools.rank_fraction(np.where(good, strength, np.nan), p["winner_share"]) > 0
            w = tools.rank_fraction(np.where(pool, np.round(score,10), np.nan), p["coherent_share"])
        rows.append(w)
    return tools.weights_from_decisions(panel, starts, rows)


def reference_signal(panel, params):
    p = params
    dates = panel.dates
    prices = panel.close[panel.tradable].to_numpy()
    rows, starts = [], []
    for i in range(1,len(dates)):
        if dates[i].month == dates[i-1].month:
            continue
        pool = []
        last = i-p["skip"]
        if i >= p["lookback"] and last+1 >= p["path"]:
            for j in range(len(panel.tradable)):
                history = prices[last+1-p["path"]:last+1,j]
                momentum = prices[last,j]/prices[i-p["lookback"],j]-1
                if not np.isfinite(momentum) or not np.isfinite(prices[i,j]) or not np.isfinite(history).all():
                    continue
                logp = np.log(history)
                scores = []
                for k in SCALES:
                    # Haar 필터의 앞 절반은 음, 뒤 절반은 양. valid 모드만 사용.
                    avg = np.convolve(logp, np.ones(k)/k, mode="valid")
                    h = avg[k:]-avg[:-k]
                    x, y = h[k:], h[:-k]
                    denom = np.linalg.norm(x)*np.linalg.norm(y)
                    if denom > 1e-18:
                        scores.append(np.dot(x,y)/denom)
                if len(scores) == len(SCALES):
                    pool.append((j, momentum, round(sum(scores)/len(scores),10)))
        ordered = sorted(pool, key=lambda row:(-row[1],row[0]))
        top = ordered[:int(np.ceil(len(ordered)*p["winner_share"]))]
        rows.append(tools.reference_fraction([(j,c) for j,_,c in top],len(panel.tradable),p["coherent_share"]))
        starts.append(i)
    return tools.weights_from_decisions(panel, starts, rows)
