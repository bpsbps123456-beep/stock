"""SOXS 정규장 고점 대비 낙폭 뒤 반등·추가 하락 확률 (BRIEF.md, 사전 등록 01c920b9).

py data/derived/analysis/soxs_drawdown_odds_20261211/code/study.py main     # 본 계산 → results/
py data/derived/analysis/soxs_drawdown_odds_20261211/code/study.py rw 200   # 무작위 걸음 점검(J5) → results/rw_null.json
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[3]
sys.path.insert(0, str(REPO))
CACHE = REPO / "data/derived/analysis/soxs_minute_run_20261211/cache/m1_SOXS.parquet"
RESULTS = ROOT / "results"
ET, KST = "America/New_York", "Asia/Seoul"
NS_MIN = 60_000_000_000
NB = 390                     # 정규장 분 수(반일장 제외), 자리 390 = 종가 경매
END = pd.Timestamp("2026-12-09")

D_GRID = (0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15)
K_GRID = (0.5, 0.75, 1.0, 1.25, 1.5)
U_GRID = (0.0, 0.01, 0.02, 0.03, 0.05)
T_GRID = ("any", "first60")
XS = (0.02, 0.03, 0.05)
RACE_X = (0.02, 0.03)
EXITS = ("close", 0.02, 0.03, 0.05)
SIDES = ("sell", "buy")       # 팔기(−수익), 하따(+수익)
PERIODS = {
    "2026": ("2026-01-01", "2026-12-31"),
    "H1": ("2026-01-01", "2026-06-30"),
    "H2": ("2026-07-01", "2026-12-31"),
    "Q4": ("2026-10-01", "2026-12-31"),
    "2025": ("2025-01-01", "2025-12-31"),
}
FIXED = ["RC", "CONT"] + [f"UP{int(x*100)}" for x in XS] + [f"DN{int(x*100)}" for x in XS] + \
        [f"RACE{int(x*100)}" for x in RACE_X]
B_BOOT = 5000


# ───────────────────────── 자료 ─────────────────────────

def check_manifest():
    from gbrc import manifest
    m = manifest.verify(ROOT / "inputs_manifest.json", REPO)      # 다르면 ManifestMismatch로 멈춤
    return manifest.sha12(m)


def load():
    """정규장(반일장 제외) 날 × 391 자리 배열. 자리 0~389 = 09:30~15:59 봉, 390 = 종가 경매가(o=h=l=c)."""
    d = pd.read_parquet(CACHE)
    d = d[d["feed"] == "sip"].sort_values("start").reset_index(drop=True)
    ns = d["start"].dt.as_unit("ns").astype("int64").to_numpy()
    o, h, lo, c = (d[k].to_numpy(np.float64) for k in ("open", "high", "low", "close"))
    import exchange_calendars as xc
    s = xc.get_calendar("XNYS").schedule.loc["2025-01-01":str(END.date())]
    opens = s["open"].dt.as_unit("ns").astype("int64").to_numpy()
    closes = s["close"].dt.as_unit("ns").astype("int64").to_numpy()
    dates = pd.to_datetime(np.array(s.index.date))
    full = (closes - opens) == NB * NS_MIN
    n = len(dates)
    O, H, L, C = (np.full((n, NB + 1), np.nan) for _ in range(4))
    nbars = np.zeros(n, int)
    for k in range(n):
        a, b = np.searchsorted(ns, [opens[k], closes[k]])
        mi = ((ns[a:b] - opens[k]) // NS_MIN).astype(int)
        if not full[k]:
            continue
        O[k, mi], H[k, mi], L[k, mi], C[k, mi] = o[a:b], h[a:b], lo[a:b], c[a:b]
        nbars[k] = b - a
        j = b                                   # 종가 경매: 종가 시각에 시작하는 봉의 시가, 없으면 직전 봉 종가
        px = o[j] if j < len(ns) and ns[j] == closes[k] else c[b - 1]
        O[k, NB] = H[k, NB] = L[k, NB] = C[k, NB] = px
    # 사전 값 ATR20: 직전 20 정규장일(반일장 포함) (고가−저가)/시가 중앙값
    rng = np.full(n, np.nan)
    for k in range(n):
        a, b = np.searchsorted(ns, [opens[k], closes[k]])
        if b > a:
            rng[k] = (h[a:b].max() - lo[a:b].min()) / o[a]
    atr = pd.Series(rng).shift(1).rolling(20, min_periods=20).median().to_numpy()
    ok = full & (nbars >= 300) & ~np.isnan(O[:, 0]) & ~np.isnan(O[:, NB])
    kst_open = pd.to_datetime(opens).tz_localize("UTC").tz_convert(KST)
    mid = (kst_open.normalize() + pd.Timedelta(days=1)).tz_convert("UTC").as_unit("ns").asi8
    m_mid = ((mid - opens) // NS_MIN).astype(int)                 # 한국 24:00까지 분 수(겨울 30, 여름 90)
    D = dict(dates=dates[ok], O=O[ok], H=H[ok], L=L[ok], C=C[ok], atr=atr[ok], m_mid=m_mid[ok],
             nbars=nbars[ok], open_ns=opens[ok], dropped=[str(x.date()) for x in dates[~ok]])
    finish(D)
    return D


def finish(D):
    """날·자리 표(대조·결과용)를 만든다. D의 O·H·L·C(종가 경매 자리 포함)만 쓴다."""
    O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    n = len(O)
    dates = D["dates"]
    D["n"] = n
    D["close"] = O[:, NB]
    D["month"] = (dates.year - 2025) * 12 + dates.month - 1
    wk = dates.isocalendar()
    D["week"] = (wk.year.to_numpy() * 100 + wk.week.to_numpy()).astype(int)
    Hn = np.where(np.isnan(H), -np.inf, H)
    Ln = np.where(np.isnan(L), np.inf, L)
    D["HM"] = np.maximum.accumulate(Hn[:, :NB], axis=1)                 # 봉 i까지 고점(포함)
    D["LM"] = np.minimum.accumulate(Ln[:, :NB], axis=1)
    # 고점 봉 시각(처음 그 값이 된 봉)
    hit = np.zeros((n, NB), int)
    for k in range(n):
        new = np.r_[True, Hn[k, 1:NB] > D["HM"][k, :-1]]
        idx = np.where(new, np.arange(NB), 0)
        hit[k] = np.maximum.accumulate(idx)
    D["HT"] = hit
    # 다음 실재 봉(자리 ≥ m), 정규장 안(≤389)만
    nxt = np.full((n, NB + 1), -1, int)
    for k in range(n):
        ex = ~np.isnan(O[k, :NB])
        cur = -1
        for m in range(NB - 1, -1, -1):
            if ex[m]:
                cur = m
            nxt[k, m] = cur
    D["nxt"] = nxt
    # 진입 직전까지 고저폭/시가
    prevH = np.concatenate([np.full((n, 1), -np.inf), D["HM"][:, :-1]], axis=1)
    prevL = np.concatenate([np.full((n, 1), np.inf), D["LM"][:, :-1]], axis=1)
    D["RNG"] = np.where(np.isfinite(prevH), (prevH - prevL) / O[:, :1], 0.0)
    # 진입 봉 j(시가 = P0)부터 종가까지의 결과 표
    T = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        P0 = O[:, :NB]
        T["RC"] = C[:, NB:NB + 1] / P0 - 1
        T["CONT"] = (D["close"][:, None] < P0).astype(float)          # BRIEF §4: 1[C < P0], 같음은 0
        T["CONT"] = np.where(np.isnan(P0), np.nan, T["CONT"])
        sufmax = np.maximum.accumulate(Hn[:, ::-1], axis=1)[:, ::-1]
        sufmin = np.minimum.accumulate(Ln[:, ::-1], axis=1)[:, ::-1]
        T["SMX"] = sufmax[:, :NB] / P0 - 1
        D["MAXP"] = sufmax[:, :NB]                                   # 진입 봉부터 종가까지 최고가(가격)
        T["SMN"] = sufmin[:, :NB] / P0 - 1
    FUP, FDN = {}, {}
    tri = np.triu(np.ones((NB, NB + 1), bool))
    for x in XS:
        fu = np.full((n, NB), NB + 1, int)
        fd = np.full((n, NB), NB + 1, int)
        for k in range(n):
            p = O[k, :NB]
            with np.errstate(invalid="ignore"):
                M = (H[k][None, :] >= (p * (1 + x))[:, None]) & tri
                a = M.any(1)
                fu[k] = np.where(a, M.argmax(1), NB + 1)
                M = (L[k][None, :] <= (p * (1 - x))[:, None]) & tri
                a = M.any(1)
                fd[k] = np.where(a, M.argmax(1), NB + 1)
        FUP[x], FDN[x] = fu, fd
        ok = ~np.isnan(O[:, :NB])
        T[f"UP{int(x*100)}"] = np.where(ok, (fu <= NB).astype(float), np.nan)
        T[f"DN{int(x*100)}"] = np.where(ok, (fd <= NB).astype(float), np.nan)
        if x in RACE_X:
            r = np.where(fu < fd, 1.0, np.where(fu > fd, 0.0, 0.5))
            r = np.where((fu > NB) & (fd > NB), np.nan, r)
            T[f"RACE{int(x*100)}"] = np.where(ok, r, np.nan)
    D["T"], D["FUP"], D["FDN"] = T, FUP, FDN
    # 대조 묶음: 같은 달(다른 날 10일 미만이면 직전 달 더함)
    pools = {}
    for mth in np.unique(D["month"]):
        mem = np.flatnonzero(D["month"] == mth)
        if len(mem) - 1 < 10:
            mem = np.concatenate([np.flatnonzero(D["month"] == mth - 1), mem])
        pools[int(mth)] = mem
    D["pools"] = pools
    S = {}
    for key in FIXED:
        v = T[key]
        S[key] = {g: (np.nansum(v[mem], 0), (~np.isnan(v[mem])).sum(0)) for g, mem in pools.items()}
    D["S"] = S


# ───────────────────────── 사건 ─────────────────────────

def detect(D, ref="HIGH", d=0.05, u=0.0, t="any", trig="close", delay=1, k=None):
    """설정 하나의 사건(하루 한 건). 반환 dict(day, sig, j, p0, refv)."""
    O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    HM, HT = D["HM"], D["HT"]
    n = D["n"]
    o0 = O[:, :1]
    dd = (k * D["atr"])[:, None] if k is not None else d
    with np.errstate(invalid="ignore"):
        if trig == "close":
            refv = HM if ref == "HIGH" else np.broadcast_to(o0, HM.shape)
            level = refv * (1 - dd)
            cond = C[:, :NB] <= level
        else:   # 닿음: 직전 봉까지 고점(첫 봉은 시가) 기준 선, 기준가 min(시가, 선)
            prevH = np.concatenate([o0, HM[:, :-1]], axis=1)
            refv = prevH if ref == "HIGH" else np.broadcast_to(o0, HM.shape)
            level = refv * (1 - dd)
            cond = L[:, :NB] <= level
        cond &= (HM / o0 - 1) >= u - 1e-12
        if t == "first60":
            cond &= HT < 60
        cond &= ~np.isnan(O[:, :NB])
    has = cond.any(1)
    sig = np.where(has, cond.argmax(1), -1)
    out = dict(day=[], sig=[], j=[], p0=[], refv=[])
    for kk in np.flatnonzero(has):
        i = sig[kk]
        if trig == "close":
            m = i + delay
            if m >= NB:
                continue
            j = D["nxt"][kk, m]
            if j < 0:
                continue
            p0 = O[kk, j]
        else:
            if i + 1 >= NB:
                continue
            j = D["nxt"][kk, i + 1]
            if j < 0:
                continue
            p0 = min(O[kk, i], level[kk, i])
        out["day"].append(kk); out["sig"].append(i); out["j"].append(j); out["p0"].append(p0)
        out["refv"].append(refv[kk, i])
    dt = dict(day=int, sig=int, j=int, p0=float, refv=float)
    return {key: np.array(v, dtype=dt[key]) for key, v in out.items()}


def path_outcomes(D, k, j0, p0):
    """기준가 p0로 봉 j0부터 종가까지 결과(닿음 방아쇠·검산용)."""
    h, l, o = D["H"][k, j0:], D["L"][k, j0:], D["O"][k, j0:]
    c = D["close"][k]
    r = {"RC": c / p0 - 1, "CONT": float(c < p0)}
    fu, fd = {}, {}
    for x in XS:
        a = np.flatnonzero(h >= p0 * (1 + x))
        b = np.flatnonzero(l <= p0 * (1 - x))
        fu[x] = a[0] if len(a) else 10 ** 6
        fd[x] = b[0] if len(b) else 10 ** 6
        r[f"UP{int(x*100)}"] = float(len(a) > 0)
        r[f"DN{int(x*100)}"] = float(len(b) > 0)
    for x in RACE_X:
        if fu[x] == fd[x] == 10 ** 6:
            r[f"RACE{int(x*100)}"] = np.nan
        else:
            r[f"RACE{int(x*100)}"] = 1.0 if fu[x] < fd[x] else 0.0 if fu[x] > fd[x] else 0.5
    r["SMX"] = np.nanmax(h) / p0 - 1
    r["MAXP"] = np.nanmax(h)
    return r


def outcomes(D, ev, trig="close", with_null=True, vm=False):
    """사건 결과·같은 달 같은 분 대조. 반환 DataFrame."""
    T = D["T"]
    day, j, p0 = ev["day"], ev["j"], ev["p0"]
    rows = {}
    if trig == "close":
        for key in FIXED + ["SMX"]:
            rows[key] = T[key][day, j]
        rows["MAXP"] = D["MAXP"][day, j]
    else:
        res = [path_outcomes(D, a, b, c) for a, b, c in zip(day, j, p0)]
        for key in FIXED + ["SMX", "MAXP"]:
            rows[key] = np.array([r[key] for r in res])
    df = pd.DataFrame(rows)
    df["day"], df["j"], df["p0"], df["refv"] = day, j, p0, ev["refv"]
    df["date"] = D["dates"][day]
    df["week"] = D["week"][day]
    with np.errstate(invalid="ignore", divide="ignore"):
        yh = 0.5 * (ev["refv"] - p0) / p0
        yf = (ev["refv"] - p0) / p0
    # 사건 쪽은 가격으로 비교(고점에 딱 닿음 = 회복, 부동소수 오차 없이)
    df["HALF"] = (df["MAXP"].to_numpy() >= p0 + 0.5 * (ev["refv"] - p0)).astype(float)
    df["FULL"] = (df["MAXP"].to_numpy() >= ev["refv"]).astype(float)
    if not with_null:
        return df
    for key in FIXED:
        s_all = D["S"][key]
        nv = np.empty(len(day))
        for e, (a, m) in enumerate(zip(day, j)):
            g = int(D["month"][a])
            s, c = s_all[g][0][m], s_all[g][1][m]
            own = T[key][a, m]
            if not np.isnan(own):
                s, c = s - own, c - 1
            nv[e] = s / c if c > 0 else np.nan
        df["N_" + key] = nv
    nh, nf = np.empty(len(day)), np.empty(len(day))
    for e, (a, m) in enumerate(zip(day, j)):
        mem = D["pools"][int(D["month"][a])]
        mem = mem[mem != a]
        v = T["SMX"][mem, m]
        v = v[~np.isnan(v)]
        nh[e] = (v >= yh[e] - 1e-12).mean() if len(v) else np.nan
        nf[e] = (v >= yf[e] - 1e-12).mean() if len(v) else np.nan
    df["N_HALF"], df["N_FULL"] = nh, nf
    if vm:
        for key in FIXED:
            df["V_" + key] = np.nan
        for e, (a, m) in enumerate(zip(day, j)):
            mem = D["pools"][int(D["month"][a])]
            mem = mem[(mem != a) & ~np.isnan(T["RC"][mem, m])]
            if len(mem) < 5:
                continue
            pick = mem[np.argsort(np.abs(D["RNG"][mem, m] - D["RNG"][a, m]), kind="stable")[:5]]
            for key in FIXED:
                df.at[e, "V_" + key] = np.nanmean(T[key][pick, m])
    return df


# ───────────────────────── 통계 ─────────────────────────

def boot(eff, wk, seed, B=B_BOOT):
    eff = np.asarray(eff, float)
    ok = ~np.isnan(eff)
    eff, wk = eff[ok], np.asarray(wk)[ok]
    if len(eff) < 3:
        return dict(n=int(len(eff)), mean=float(eff.mean()) if len(eff) else np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    u, inv = np.unique(wk, return_inverse=True)
    s = np.bincount(inv, eff)
    c = np.bincount(inv)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), (B, len(u)))
    means = s[idx].sum(1) / c[idx].sum(1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return dict(n=int(len(eff)), mean=float(eff.mean()), lo=float(np.quantile(means, .025)),
                hi=float(np.quantile(means, .975)), p=float(min(p, 1.0)))


def seed_of(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode())


def in_period(dates, per):
    a, b = PERIODS[per]
    return (dates >= a) & (dates <= b)


def summarize(df, tag, periods=PERIODS, keys=("RC", "CONT", "UP3", "DN3", "RACE3", "HALF", "FULL"), null="N_"):
    out = []
    for per in periods:
        sel = in_period(df["date"], per)
        x = df[sel]
        for key in keys:
            if null + key not in x:
                continue
            eff = x[key] - x[null + key]
            b = boot(eff, x["week"], seed_of(tag, per, key, null))
            out.append(dict(tag=tag, period=per, outcome=key, n=int(x[key].notna().sum()),
                            event=float(x[key].mean()) if len(x) else np.nan,
                            null=float(x.loc[x[key].notna(), null + key].mean()) if len(x) else np.nan,   # 짝지은 대조
                            effect=b["mean"], lo=b["lo"], hi=b["hi"], p=b["p"]))
    return out


def holm(p):
    p = np.asarray(p, float)
    p = np.where(np.isnan(p), 1.0, p)                      # 잴 수 없는 칸은 1로
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


# ───────────────────────── 매매 번역 ─────────────────────────

def trade_returns(D, ev, side, ex, cost=0.0):
    """사건마다 수익(팔기 = −수익). 괄호는 한 봉에 둘 다면 손절 먼저, 갭은 시가 체결."""
    O = D["O"]
    day, j = ev["day"], ev["j"]
    p0 = O[day, j]
    c = D["close"][day]
    if ex == "close":
        r = c / p0 - 1
        r = -r if side == "sell" else r
        return r - 2 * cost
    x = ex
    fu, fd = D["FUP"][x][day, j], D["FDN"][x][day, j]
    out = np.empty(len(day))
    for e in range(len(day)):
        a, b = fu[e], fd[e]
        if side == "buy":        # 목표 +x, 손절 −x
            if b <= NB and b <= a:
                px = min(O[day[e], b], p0[e] * (1 - x))
            elif a <= NB:
                px = max(O[day[e], a], p0[e] * (1 + x))
            else:
                px = c[e]
            out[e] = px / p0[e] - 1
        else:                    # 팔기(숏 대용): 목표 −x, 손절 +x
            if a <= NB and a <= b:
                px = max(O[day[e], a], p0[e] * (1 + x))
            elif b <= NB:
                px = min(O[day[e], b], p0[e] * (1 - x))
            else:
                px = c[e]
            out[e] = -(px / p0[e] - 1)
    return out - 2 * cost


def ref_list():
    refs = [("HIGH", d, None) for d in D_GRID] + [("OPEN", d, None) for d in D_GRID] + \
           [("HIGH", None, k) for k in K_GRID]
    return refs


def ref_name(r):
    ref, d, k = r
    return f"{ref}_k{k:g}" if k is not None else f"{ref}_{d*100:g}"


def trading_grid(D, cost=0.0):
    """2026 날 × 2,000 설정 날별 수익 행렬과 이름."""
    days26 = np.flatnonzero(in_period(D["dates"], "2026"))
    pos = {d: i for i, d in enumerate(days26)}
    cols, names = [], []
    for r in ref_list():
        for u in U_GRID:
            for t in T_GRID:
                ev = detect(D, ref=r[0], d=r[1] or 0, u=u, t=t, k=r[2])
                keep = np.isin(ev["day"], days26)
                ev = {kk: v[keep] for kk, v in ev.items()}
                rows = np.array([pos[d] for d in ev["day"]], int)
                for side in SIDES:
                    for ex in EXITS:
                        col = np.zeros(len(days26))
                        col[rows] = trade_returns(D, ev, side, ex, cost)
                        cols.append(col)
                        names.append(f"{ref_name(r)}|U{u*100:g}|{t}|{side}|{ex if ex == 'close' else 'B' + format(ex*100, 'g')}")
    return np.column_stack(cols), names, days26


def score(r, floor=0.01):
    r = r[r != 0]
    if len(r) < 5:
        return -np.inf
    return r.mean() / max(r.std(ddof=1), floor) * np.sqrt(len(r))


def walk_forward(R, names, days26, D):
    dates = D["dates"][days26]
    months = dates.year * 100 + dates.month
    res = []
    for mth in range(4, 13):
        cur = 202600 + mth
        tr = (months >= 202600 + mth - 3) & (months < cur)
        te = months == cur
        sc = np.array([score(R[tr, c]) for c in range(R.shape[1])])
        best = int(np.argmax(sc))
        r = R[te, best]
        res.append(dict(month=int(cur), pick=names[best], score=float(sc[best]),
                        trades=int((r != 0).sum()), ret=float(np.prod(1 + r) - 1)))
    tot = float(np.prod([1 + x["ret"] for x in res]) - 1)
    q4 = float(np.prod([1 + x["ret"] for x in res if x["month"] >= 202610]) - 1)
    return dict(months=res, total=tot, q4=q4)


# ───────────────────────── 실행 ─────────────────────────

def primary_events(D, d, trig="close", delay=1):
    return detect(D, ref="HIGH", d=d, u=0.0, t="any", trig=trig, delay=delay)


def main():
    RESULTS.mkdir(exist_ok=True)
    man = check_manifest()
    D = load()
    info = dict(days=int(D["n"]), dropped=D["dropped"], days2026=int(in_period(D["dates"], "2026").sum()),
                manifest=man)
    # 검산: 표와 경로 계산이 같은지(무작위 300 자리)
    rng = np.random.default_rng(7)
    bad = 0
    for _ in range(300):
        k = rng.integers(D["n"]); j = rng.integers(NB)
        if np.isnan(D["O"][k, j]):
            continue
        r = path_outcomes(D, k, j, D["O"][k, j])
        for key in FIXED:
            a, b = r[key], D["T"][key][k, j]
            if not (np.isnan(a) and np.isnan(b)) and abs(a - b) > 1e-12:
                bad += 1
    info["table_vs_path_mismatch"] = bad
    assert bad == 0, bad

    summ, prim = [], []
    # 1) 본 묶음(J1~J4) + 견고(J6)
    for d in D_GRID:
        ev = primary_events(D, d)
        df = outcomes(D, ev, vm=True)
        df["D"] = d
        prim.append(df)
        tag = f"P|HIGH_{d*100:g}"
        summ += summarize(df, tag)
        summ += summarize(df, tag + "|VM", keys=("RC", "CONT", "UP3", "DN3", "RACE3"), null="V_")
        for delay in (2, 5):
            e2 = primary_events(D, d, delay=delay)
            summ += summarize(outcomes(D, e2), f"{tag}|delay{delay}", keys=("RC", "CONT", "RACE3"))
        e3 = primary_events(D, d, trig="touch")
        summ += summarize(outcomes(D, e3, trig="touch"), f"{tag}|touch", keys=("RC", "CONT", "RACE3"))
        # 시각대
        for lab, a, b in (("0930", 0, 60), ("1030", 60, 150), ("1200", 150, 270), ("1400", 270, NB)):
            summ += summarize(df[(df["j"] >= a) & (df["j"] < b)], f"{tag}|tod{lab}",
                              periods={"2026": PERIODS["2026"], "Q4": PERIODS["Q4"]}, keys=("RC", "CONT", "UP3", "DN3"))
        # 한국 시간 손 대응 가능(진입이 한국 24:00 전)
        man_ = df[df["j"] < D["m_mid"][df["day"]]]
        summ += summarize(man_, f"{tag}|manual", keys=("RC", "CONT", "UP3", "DN3"))
        print("primary", d, len(df), flush=True)
    P = pd.concat(prim, ignore_index=True)
    P.to_csv(RESULTS / "events_primary.csv", index=False, float_format="%.6g")

    # 2) 서술 칸: U·T·OPEN·변동 단위 (종가 확인, 1분 지연)
    for r in ref_list():
        for u in U_GRID:
            for t in T_GRID:
                if r[0] == "HIGH" and r[2] is None and u == 0 and t == "any":
                    continue
                ev = detect(D, ref=r[0], d=r[1] or 0, u=u, t=t, k=r[2])
                summ += summarize(outcomes(D, ev), f"S|{ref_name(r)}|U{u*100:g}|{t}",
                                  keys=("RC", "CONT", "UP3", "DN3", "RACE3", "HALF", "FULL"))
        print("desc", ref_name(r), flush=True)
    S = pd.DataFrame(summ)
    S.to_csv(RESULTS / "summary.csv", index=False, float_format="%.6g")

    # 3) 판정 J1~J4·J6 (J5는 rw)
    J = judge(S)
    # 4) 매매 번역 2,000설정 · PBO · 이동 전방 · 비용
    from gbrc import overfit
    R, names, days26 = trading_grid(D)
    np.save(RESULTS / "grid_2026.npy", R)
    sc = np.array([score(R[:, c]) for c in range(R.shape[1])])
    chosen = int(np.argmax(sc))
    live = np.flatnonzero((R != 0).sum(0) >= 5)                    # 2026 사건 5건 이상 설정만 PBO·DSR에
    Rl = R[:, live]
    ch_l = int(np.flatnonzero(live == chosen)[0])
    line = overfit.report_line(Rl, ch_l, generation=2)
    pbo = overfit.cscv_pbo(Rl, 8)
    eff = overfit.effective_trials(Rl)
    dsr = overfit.deflated_sharpe(Rl[:, ch_l], overfit._metric(Rl, "sharpe"), eff)
    info["grid_live"] = int(len(live))
    top = []
    for c in np.argsort(-sc)[:20]:
        r = R[:, c]
        top.append(dict(name=names[c], score=float(sc[c]), trades=int((r != 0).sum()),
                        total=float(np.prod(1 + r) - 1), mean=float(r[r != 0].mean())))
    wf = walk_forward(R, names, days26, D)
    costs = {}
    for cost in (0.001, 0.0025):
        Rc, _, _ = trading_grid(D, cost)
        costs[str(cost)] = dict(chosen_total=float(np.prod(1 + Rc[:, chosen]) - 1),
                                wf=walk_forward(Rc, names, days26, D))
    # 본 묶음 규칙: 직전 3개월 RC 효과가 가장 낮은 D → 팔기·종가
    wf_p = wf_primary(P, D)
    # 5) 한국 자정 손절
    kst = midnight_stop(D)
    out = dict(info=info, judge=J, overfit=dict(line=line, pbo=pbo, eff=eff, dsr=dsr, chosen=names[chosen],
               chosen_total=float(np.prod(1 + R[:, chosen]) - 1), top20=top),
               wf=wf, wf_primary=wf_p, costs=costs, midnight_stop=kst)
    (RESULTS / "main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(J, ensure_ascii=False, indent=1, default=float)[:3000])
    print(line)


def judge(S):
    def get(tag, per, key):
        r = S[(S.tag == tag) & (S.period == per) & (S.outcome == key)]
        return r.iloc[0] if len(r) else None
    ps = [get(f"P|HIGH_{d*100:g}", "2026", "RC")["p"] for d in D_GRID]
    adj = holm(ps)
    res = {}
    for i, d in enumerate(D_GRID):
        tag = f"P|HIGH_{d*100:g}"
        rc, ct, rc3 = get(tag, "2026", "RC"), get(tag, "2026", "CONT"), get(tag, "2026", "RACE3")
        h1, h2, q4 = get(tag, "H1", "RC"), get(tag, "H2", "RC"), get(tag, "Q4", "RC")
        rob = [get(f"{tag}|{v}", "2026", "RC") for v in ("touch", "delay2", "delay5")] + [get(f"{tag}|VM", "2026", "RC")]
        sgn = lambda x: None if x is None or pd.isna(x["effect"]) else float(np.sign(x["effect"]))
        down = dict(
            J1=bool(rc["effect"] < 0 and rc["hi"] < 0 and adj[i] < 0.05 and ct["effect"] > 0),
            J2=bool(h1["effect"] < 0 and h2["effect"] < 0),
            J3=bool(q4["effect"] < 0),
            J4=bool(rc3["event"] < 0.5 and rc3["effect"] < 0),
            J6=bool(all(sgn(x) == -1 for x in rob)))
        up = dict(
            J1=bool(rc["effect"] > 0 and rc["lo"] > 0 and adj[i] < 0.05 and ct["effect"] < 0),
            J2=bool(h1["effect"] > 0 and h2["effect"] > 0),
            J3=bool(q4["effect"] > 0),
            J4=bool(rc3["event"] > 0.5 and rc3["effect"] > 0),
            J6=bool(all(sgn(x) == 1 for x in rob)))
        res[f"{d*100:g}"] = dict(n=int(rc["n"]), rc_event=rc["event"], rc_null=rc["null"], rc_eff=rc["effect"],
                                 lo=rc["lo"], hi=rc["hi"], p=rc["p"], p_holm=float(adj[i]),
                                 cont=ct["event"], cont_null=ct["null"], race3=rc3["event"], race3_null=rc3["null"],
                                 h1=h1["effect"], h2=h2["effect"], q4=q4["effect"], q4_n=int(q4["n"]),
                                 robust=[None if x is None else x["effect"] for x in rob],
                                 down=down, up=up)
    return res


def wf_primary(P, D):
    P = P.copy()
    P["ym"] = P["date"].dt.year * 100 + P["date"].dt.month
    P["eff"] = P["RC"] - P["N_RC"]
    res = []
    for mth in range(4, 13):
        cur = 202600 + mth
        tr = P[(P.ym >= cur - 3) & (P.ym < cur)]
        g = tr.groupby("D")["eff"].agg(["mean", "count"])
        g = g[g["count"] >= 5]
        if not len(g):
            continue
        d = float(g["mean"].idxmin())
        te = P[(P.ym == cur) & (P.D == d)]
        r = -te["RC"].to_numpy()
        res.append(dict(month=cur, D=d, trades=int(len(r)), ret=float(np.prod(1 + r) - 1),
                        eff_next=float(te["eff"].mean()) if len(te) else np.nan))
    tot = float(np.prod([1 + x["ret"] for x in res]) - 1)
    q4 = float(np.prod([1 + x["ret"] for x in res if x["month"] >= 202610]) - 1)
    return dict(months=res, total=tot, q4=q4)


def midnight_stop(D):
    """한국 24:00까지 정규장 고점 H_mid로 선 = H_mid(1−D). 그 뒤 닿으면 min(시가, 선) 청산 대 종가까지 보유."""
    out = {}
    for d in D_GRID:
        rows = []
        for k in range(D["n"]):
            mm = int(D["m_mid"][k])
            if mm <= 0 or mm >= NB:
                continue
            j = D["nxt"][k, mm]
            if j < 0:
                continue
            hmid = D["HM"][k, mm - 1]
            level = hmid * (1 - d)
            if D["O"][k, j] <= level:
                continue                                   # BRIEF §8: 24:00에 이미 선 아래면 제외(손으로 대응 몫)
            pm = D["O"][k, j]
            hit = np.flatnonzero(D["L"][k, j:NB + 1] <= level)
            hold = D["close"][k] / pm - 1
            if len(hit):
                b = j + hit[0]
                stop = min(D["O"][k, b], level) / pm - 1
            else:
                stop = hold
            rows.append(dict(date=D["dates"][k], week=D["week"][k], hit=bool(len(hit)), stop=stop, hold=hold,
                             diff=stop - hold))
        df = pd.DataFrame(rows)
        res = {}
        for per in PERIODS:
            x = df[in_period(df["date"], per)]
            h = x[x.hit]
            b = boot(h["diff"], h["week"], seed_of("mid", d, per)) if len(h) >= 3 else dict(mean=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
            res[per] = dict(days=int(len(x)), hits=int(len(h)), diff_mean_hit=b["mean"], lo=b["lo"], hi=b["hi"], p=b["p"],
                            hold_total=float(np.prod(1 + x["hold"]) - 1), stop_total=float(np.prod(1 + x["stop"]) - 1))
        out[f"{d*100:g}"] = res
    return out


# ───────────────────────── 무작위 걸음 (J5) ─────────────────────────

def synth(D, seed):
    """날마다 자리 m에 같은 대조 묶음 다른 날의 같은 분 봉을 복원 추출해 이어 붙인 가짜 날."""
    O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    n = D["n"]
    prevc = np.concatenate([O[:, :1], C[:, :NB]], axis=1)             # 자리 m의 기준(직전 봉 종가, 첫 봉은 시가)
    base = np.where(np.isnan(prevc), O, prevc)
    ro, rh, rl, rc = O / base, H / base, L / base, C / base
    rng = np.random.default_rng(seed)
    S = {k: np.full_like(O, np.nan) for k in "OHLC"}
    for k in range(n):
        mem = D["pools"][int(D["month"][k])]
        mem = mem[mem != k]
        donor = mem[rng.integers(0, len(mem), NB + 1)]
        cols = np.arange(NB + 1)
        a_o, a_h, a_l, a_c = ro[donor, cols], rh[donor, cols], rl[donor, cols], rc[donor, cols]
        a_o[0] = 1.0
        miss = np.isnan(a_c)
        a_c_f = np.where(miss, 1.0, a_c)
        a_c_f[NB] = 1.0 if np.isnan(a_c[NB]) else a_c[NB]
        pc = D["O"][k, 0] * np.concatenate([[1.0], np.cumprod(a_c_f)[:-1]])
        S["O"][k] = np.where(miss, np.nan, pc * a_o)
        S["H"][k] = np.where(miss, np.nan, pc * np.maximum(a_h, np.maximum(a_o, a_c_f)))
        S["L"][k] = np.where(miss, np.nan, pc * np.minimum(a_l, np.minimum(a_o, a_c_f)))
        S["C"][k] = np.where(miss, np.nan, pc * a_c_f)
        px = pc[NB] * a_c_f[NB]
        S["O"][k, NB] = S["H"][k, NB] = S["L"][k, NB] = S["C"][k, NB] = px
    G = dict(dates=D["dates"], O=S["O"], H=S["H"], L=S["L"], C=S["C"], atr=D["atr"], m_mid=D["m_mid"])
    finish(G)
    return G


def rw(reps=200):
    check_manifest()
    D = load()
    keys = ("RC", "CONT", "UP3", "DN3", "RACE3")
    acc = {f"{d*100:g}": {k: [] for k in keys} for d in D_GRID}
    for r in range(reps):
        G = synth(D, seed_of("rw", r))
        for d in D_GRID:
            df = outcomes(G, primary_events(G, d))
            x = df[in_period(df["date"], "2026")]
            for k in keys:
                acc[f"{d*100:g}"][k].append(float((x[k] - x["N_" + k]).mean()))
        print("rw", r, flush=True)
    S = pd.read_csv(RESULTS / "summary.csv")
    out = {}
    for d in D_GRID:
        dk = f"{d*100:g}"
        out[dk] = {}
        for k in keys:
            v = np.array(acc[dk][k])
            real = S[(S.tag == f"P|HIGH_{dk}") & (S.period == "2026") & (S.outcome == k)]["effect"].iloc[0]
            out[dk][k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), q05=float(np.quantile(v, .05)),
                              q95=float(np.quantile(v, .95)), real=float(real),
                              pct_real=float((v <= real).mean()),
                              unbiased=bool(abs(v.mean()) < 3 * v.std(ddof=1) / np.sqrt(len(v))))
    (RESULTS / "rw_null.json").write_text(json.dumps(dict(reps=reps, res=out), ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    print(json.dumps(out, indent=1)[:2500])
    final()


def final():
    """J1~J6 묶음 판정과 문턱(BRIEF §6). J5 = 무작위 걸음 편향 없음 + 실제 효과가 가짜 분포 5백분위 아래(거울은 95 위)."""
    M = json.loads((RESULTS / "main.json").read_text(encoding="utf-8"))
    W = json.loads((RESULTS / "rw_null.json").read_text(encoding="utf-8"))["res"]
    out = {}
    for side, cmp in (("down", lambda q: q < 0.05), ("up", lambda q: q > 0.95)):
        ok = {}
        for dk, v in M["judge"].items():
            w = W[dk]["RC"]
            g = dict(v[side])
            g["J5"] = bool(w["unbiased"] and cmp(w["pct_real"]))
            ok[dk] = dict(gates=g, all=bool(all(g.values())))
        ds = sorted(ok, key=float)
        thr = None
        for i, dk in enumerate(ds):
            if all(ok[x]["all"] for x in ds[i:]):
                thr = dk
                break
        out[side] = dict(per_D=ok, threshold=thr)
    (RESULTS / "judgement.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("threshold down", out["down"]["threshold"], "up", out["up"]["threshold"])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    if cmd == "main":
        main()
    elif cmd == "rw":
        rw(int(sys.argv[2]) if len(sys.argv) > 2 else 200)
    elif cmd == "final":
        final()
