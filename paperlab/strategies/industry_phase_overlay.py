"""Ge 제1·2검정의 롱온리 노출 번역. 위상과 상관을 당시 종가 정보로 계산한다."""
import numpy as np

from .. import tools

# 2024-12-20 SEC 10-K/Q, 당시 티커·거래소와 FF49 SIC 코드표의 고정 교집합.
INDUSTRIES = (
    ("CTVA", "AGFY"),  # Agric
    ("ADM", "BG"),  # Food
    ("MNST", "CELH"),  # Soda
    ("KDP", "KO"),  # Beer
    ("MO", "PM"),  # Smoke
    ("HAS", "AOUT"),  # Toys
    ("DIS", "LYV"),  # Fun
    ("NWS", "ACCO"),  # Books
    ("AOS", "CHD"),  # Hshld
    ("CTAS", "DECK"),  # Clths
    ("DGX", "DVA"),  # Hlth
    ("ALGN", "BAX"),  # MedEq
    ("ABBV", "ABT"),  # Drugs
    ("ALB", "APD"),  # Chems
    ("ATR", "AWI"),  # Rubbr
    ("MHK", "AIN"),  # Txtls
    ("MAS", "PH"),  # BldMt
    ("DHI", "J"),  # Cnstr
    ("GLW", "HWM"),  # Steel
    ("AZZ", "GTLS"),  # FabPr
    ("BKR", "CARR"),  # Mach
    ("EMR", "GE"),  # ElcEq
    ("APTV", "BWA"),  # Autos
    ("BA", "HON"),  # Aero
    ("GD", "HII"),  # Ships
    ("AXON", "LMT"),  # Guns
    ("NEM", "AUMN"),  # Gold
    ("FCX", "MLM"),  # Mines
    ("AMR", "ARCH"),  # Coal
    ("APA", "COP"),  # Oil
    ("AEE", "AEP"),  # Util
    ("CHTR", "CMCSA"),  # Telcm
    ("AIHS", "APEI"),  # PerSv
    ("ABNB", "ACN"),  # BusSv
    ("AAPL", "ANET"),  # Hardw
    ("ADBE", "ADSK"),  # Softw
    ("ADI", "AMAT"),  # Chips
    ("A", "AME"),  # LabEq
    ("AVY", "IP"),  # Paper
    ("BALL", "PKG"),  # Boxes
    ("BKNG", "CCL"),  # Trans
    ("CAH", "COR"),  # Whlsl
    ("AMZN", "AZO"),  # Rtail
    ("CMG", "CZR"),  # Meals
    ("AXP", "BAC"),  # Banks
    ("ACGL", "AFL"),  # Insur
    ("CBRE", "INVH"),  # RlEst
    ("AMP", "AMT"),  # Fin
    ("AES", "RSG"),  # Other
)
PARAMS = {"asset":"MTUM", "window":20, "history":12, "scale":0.5, "target":0.15}
NEIGHBORS = [{"scale": n} for n in (0.25,0.35,0.65,0.75)]
MIN_HISTORY = 340


def columns_for(p, phase):
    return [v for pair in INDUSTRIES for v in pair] if phase else list(p["styles"])


def score_panel(raw, phase):
    if phase:
        stock = raw.reshape(len(raw),len(INDUSTRIES),2)
        count = np.isfinite(stock).sum(axis=2)
        industry = np.nansum(stock,axis=2)/np.where(count>0,count,np.nan)
        unit = np.exp(2j*np.pi*np.arange(len(raw))/len(raw))
        z = unit@industry
        active = z[np.isfinite(z) & (np.abs(z)>1e-12)]
        n = len(active)
        if n < 25:
            return np.nan
        return (abs(np.sum(active/np.abs(active)))**2-n)/(n*(n-1))
    good = raw[:,np.isfinite(raw).all(axis=0) & (np.std(raw,axis=0)>1e-12)]
    if good.shape[1]<4:
        return np.nan
    corr = np.corrcoef(good.T)
    return corr[np.triu_indices_from(corr,1)].mean()


def overlay(panel, p, phase):
    symbols = columns_for(p,phase)
    prices = panel.close.reindex(columns=symbols)
    values = prices.pct_change(fill_method=None).to_numpy()
    asset = panel.close[p["asset"]]
    returns = asset.pct_change(fill_method=None)
    starts = np.flatnonzero(tools.month_start(panel.dates))
    rows, stats = [], []
    for k,i in enumerate(starts):
        w = np.zeros(len(panel.tradable))
        score = np.nan
        if i>=p["window"] and (not phase or panel.dates[i].year>=2025):
            score = score_panel(values[i-p["window"]:i],phase)
        if k>=p["history"] and np.isfinite(score) and np.isfinite(asset.iloc[i]):
            prior = stats[-p["history"]:]
            last = returns.iloc[starts[k-1]:i].dropna()
            sd = last.std() if len(last)>=15 else np.nan
            if np.isfinite(prior).all() and np.isfinite(sd) and sd>0:
                exposure = min(1,p["target"]/(np.sqrt(252)*sd))
                if round(score,12)>np.median(prior):
                    exposure *= p["scale"]
                w[panel.tradable.index(p["asset"])] = exposure
        rows.append(w)
        stats.append(round(score,12))
    return tools.weights_from_decisions(panel,starts,rows)


def score_reference(data, phase):
    length = len(data)
    if phase:
        angles = []
        for j in range(0,data.shape[1],2):
            a, b = data[:,j], data[:,j+1]
            series = np.where(np.isfinite(a) & np.isfinite(b),(a+b)/2,
                              np.where(np.isfinite(a),a,b))
            if not np.isfinite(series).all():
                continue
            theta = 2*np.pi*np.arange(length)/length
            x, y = np.dot(series,np.cos(theta)), np.dot(series,np.sin(theta))
            if np.hypot(x,y)>1e-12:
                angles.append(np.arctan2(y,x))
        n = len(angles)
        if n<25:
            return np.nan
        # N^(-1) 보정을 전개한 쌍별 위상 차의 평균.
        diff = np.subtract.outer(angles,angles)
        return (np.cos(diff).sum()-n)/(n*(n-1))
    assets = [v-v.mean() for v in data.T if np.isfinite(v).all() and np.std(v)>1e-12]
    if len(assets)<4:
        return np.nan
    pairs = [np.dot(x,y)/np.sqrt(np.dot(x,x)*np.dot(y,y)) for j,x in enumerate(assets) for y in assets[:j]]
    return sum(pairs)/len(pairs)


def overlay_reference(panel, p, phase):
    quotes = panel.close.reindex(columns=columns_for(p,phase)).to_numpy()
    asset = panel.close[p["asset"]].to_numpy()
    stats, starts, rows = [], [], []
    for i in range(1,len(asset)):
        if panel.dates[i].month == panel.dates[i-1].month:
            continue
        score = np.nan
        # 이전 종가가 없는 첫 수익은 항상 결측이다.
        if i>p["window"] and (not phase or panel.dates[i].year>=2025):
            a = quotes[i-p["window"]-1:i]
            score = score_reference(a[1:]/a[:-1]-1,phase)
        w = np.zeros(len(panel.tradable))
        prev = stats[-p["history"]:]
        if len(prev)==p["history"] and all(np.isfinite(prev)) and np.isfinite(score) and np.isfinite(asset[i]):
            samples = [asset[n]/asset[n-1]-1 for n in range(starts[-1],i)
                       if np.isfinite(asset[n-1]) and np.isfinite(asset[n])]
            if len(samples)>=15:
                sd = np.std(samples,ddof=1)
                if sd>0:
                    amount = min(1,p["target"]/(np.sqrt(252)*sd))
                    threshold = np.median(sorted(prev))
                    if round(score,12)>threshold:
                        amount *= p["scale"]
                    w[panel.tradable.index(p["asset"])] = amount
        starts.append(i)
        stats.append(round(score,12))
        rows.append(w)
    return tools.weights_from_decisions(panel,starts,rows)


def signal(panel, params):
    return overlay(panel,params,True)


def reference_signal(panel, params):
    return overlay_reference(panel,params,True)
