"""Sitha Mohan. 과거 같은 역월만 보고 특징을 만들고 이전 연도까지의 자료로 연 1회 학습."""
import numpy as np
from scipy.special import expit

from .. import tools

PARAMS = {"fraction": 0.10, "min_years": 2}
NEIGHBORS = [{"fraction": q} for q in (0.05, 0.08, 0.12, 0.15)]
MIN_HISTORY = 560


def vector_features(prices, dates, minimum):
    starts = np.r_[0, np.flatnonzero(tools.month_start(dates))]
    ends = np.r_[starts[1:]-1, len(dates)-1]
    values = prices[ends]
    past_return = np.full_like(values, np.nan)
    past_return[1:] = values[1:]/values[:-1]-1
    features = np.full((*past_return.shape,3),np.nan)
    targets = np.full_like(values,np.nan)
    months = dates[starts].month.to_numpy()
    for k in range(1,len(starts)):
        earlier = past_return[:k][months[:k] == months[k]]
        finite = np.isfinite(earlier)
        n = finite.sum(axis=0)
        good = (n >= minimum) & np.isfinite(prices[starts[k]])
        if good.any():
            a = earlier[:,good]
            counts = n[good]
            mean = np.nansum(a,axis=0)/counts
            win = (a>0).sum(axis=0)/counts
            sd = np.sqrt(np.nansum((a-mean)**2,axis=0)/(counts-1))
            features[k,good] = np.column_stack((mean,win,-sd)).round(10)
        valid = np.isfinite(past_return[k]) & np.isfinite(prices[starts[k]])
        if valid.any():
            realized = past_return[k,valid]
            targets[k,valid] = realized > realized.mean()
    return starts, features, targets


def scalar_features(prices, dates, minimum):
    starts = [0]
    for i in range(1,len(dates)):
        if dates[i].month != dates[i-1].month:
            starts.append(i)
    ending = [s-1 for s in starts[1:]]+[len(dates)-1]
    features = np.full((len(starts),prices.shape[1],3),np.nan)
    targets = np.full(features.shape[:2],np.nan)
    observations = {}
    for k in range(1,len(starts)):
        i = starts[k]
        month = dates[i].month
        realized = []
        for j in range(prices.shape[1]):
            old = observations.setdefault((month,j),[])
            if len(old) >= minimum and np.isfinite(prices[i,j]):
                average = sum(old)/len(old)
                variance = sum((v-average)**2 for v in old)/(len(old)-1)
                features[k,j] = [round(average,10),round(sum(v>0 for v in old)/len(old),10),
                                 round(-np.sqrt(variance),10)]
            y = prices[ending[k],j]/prices[ending[k-1],j]-1
            if np.isfinite(y):
                old.append(y)
                if np.isfinite(prices[i,j]):
                    realized.append((j,y))
        if realized:
            threshold = sum(v for _,v in realized)/len(realized)
            for j,v in realized:
                targets[k,j] = int(v>threshold)
    return np.asarray(starts), features, targets


def standardize(features):
    result = features.copy()
    for slab in result:
        good = np.isfinite(slab).all(axis=1)
        if good.any():
            x = slab[good]
            deviation = x.std(axis=0)
            slab[good] = np.round((x-x.mean(axis=0))/np.where(deviation>1e-12,deviation,1.0),8)
    return result


def train(x, y, kind):
    """두 구현이 같은 수학적 추정기를 개별 적합한다. 입력 행은 날짜·종목 순."""
    if not len(y) or np.unique(y).size < 2:
        return None
    if kind == "logistic":
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(C=1.0,solver="lbfgs",max_iter=300)
    elif kind == "boost":
        from sklearn.ensemble import GradientBoostingClassifier

        model = GradientBoostingClassifier(n_estimators=24, learning_rate=0.08, max_depth=2,
                                           min_samples_leaf=8, random_state=17)
    else:
        rng = np.random.default_rng(17)
        w = rng.normal(0,0.3,(x.shape[1],6))
        v = rng.normal(0,0.3,6)
        b, c = np.zeros(6), 0.0
        for _ in range(80):
            hidden = np.tanh(x@w+b)
            error = (expit(hidden@v+c)-y)/len(y)
            dh = error[:,None]*v*(1-hidden**2)
            dw = x.T@dh + 0.001*w
            dv = hidden.T@error + 0.001*v
            w -= 0.1*dw
            v -= 0.1*dv
            b -= 0.1*dh.sum(axis=0)
            c -= 0.1*error.sum()
        return lambda z: expit(np.tanh(z@w+b)@v+c)
    model.fit(x,y)
    return lambda z: model.predict_proba(z)[:,1]


def season_weights(panel, p, kind):
    prices = panel.close[panel.tradable].to_numpy()
    starts, raw, targets = vector_features(prices,panel.dates,p["min_years"])
    z = standardize(raw)
    years = panel.dates[starts].year.to_numpy()
    last_year, model = None, None
    rows = []
    for k,i in enumerate(starts):
        score = np.full(prices.shape[1],np.nan)
        good = np.isfinite(z[k,:,0])
        if kind == "mean":
            score = raw[k,:,0]
        elif kind == "composite":
            score = z[k].mean(axis=1)
        else:
            if years[k] != last_year:
                known = (years[:,None] < years[k]) & np.isfinite(z[:,:,0]) & np.isfinite(targets)
                model = train(z[known],targets[known],kind)
                last_year = years[k]
            if model is not None and good.any():
                score[good] = model(z[k,good])
        rows.append(tools.rank_fraction(score.round(9), p["fraction"]))
    return tools.weights_from_decisions(panel, starts[1:], rows[1:])


def season_reference(panel, p, kind):
    prices = panel.close[panel.tradable].to_numpy()
    starts,raw,y = scalar_features(prices,panel.dates,p["min_years"])
    z = np.full_like(raw,np.nan)
    for k, slab in enumerate(raw):
        active = [j for j,v in enumerate(slab[:,0]) if np.isfinite(v)]
        for c in range(3):
            if not active:
                continue
            values = slab[active,c]
            center = sum(values)/len(values)
            scale = np.sqrt(sum((v-center)**2 for v in values)/len(values))
            z[k,active,c] = np.round((values-center)/(scale if scale>1e-12 else 1),8)
    rows, completed_x, completed_y = [], [], []
    year = None
    model = None
    for k,i in enumerate(starts):
        if kind not in ("mean","composite") and year != panel.dates[i].year:
            model = train(np.asarray(completed_x),np.asarray(completed_y),kind)
            year = panel.dates[i].year
        eligible = [j for j in range(prices.shape[1]) if np.isfinite(z[k,j,0])]
        if kind == "mean":
            scores = [(j,round(raw[k,j,0],9)) for j in eligible]
        elif kind == "composite":
            scores = [(j,round(sum(z[k,j])/3,9)) for j in eligible]
        elif model is not None and eligible:
            scores = list(zip(eligible,np.round(model(z[k,eligible]),9)))
        else:
            scores = []
        rows.append(tools.reference_fraction(scores,prices.shape[1],p["fraction"]))
        if kind not in ("mean","composite"):
            for j in eligible:
                if np.isfinite(y[k,j]):
                    completed_x.append(z[k,j])
                    completed_y.append(y[k,j])
    return tools.weights_from_decisions(panel, starts[1:], rows[1:])


def signal(panel, params):
    return season_weights(panel, params, "composite")


def reference_signal(panel, params):
    return season_reference(panel, params, "composite")
