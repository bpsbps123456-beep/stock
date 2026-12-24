"""사용자 편 반론 검증(사후 탐색, 후보 추천 아님). 입력 methods.csv·bench.csv·bars1d(QQQ). 출력 ../../results/verify/advocate.json
실행: py -W ignore advocate.py <repro|n2|family|axis|cadence|state|power 모양 우위 시작번호 개수|collect>   (한 조각 1분 이내)"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "2"
import glob
import json
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata, spearmanr

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import adapt as a  # noqa: E402

R, T, K, SEL, WEEK, MONTH, NAMES, DATES = a.R, a.T, a.K, a.SEL, a.WEEK, a.MONTH, a.NAMES, a.R0.index
LS = (5, 10, 21, 42, 63)
OUT = os.path.join(a.RES, "verify", "advocate.json")
TMP = os.path.join(tempfile.gettempdir(), "advocate_parts")
os.makedirs(TMP, exist_ok=True)
SCH = dict(a.SCH)
SCH["2w"] = [np.arange(p, T, 10) for p in range(10)]
S0 = int(np.where(SEL["H2"])[0][0])
I0 = int(np.where(DATES >= "2026-03-30")[0][0])
REAL = {"A": ("best", "week", 1), "B": ("best", "week", 4), "Am": ("best", "month", 1), "Bm": ("best", "month", 4), "D": ("drop", "week", 1), "Dm": ("drop", "month", 1)}


def posmap(kind, slots):
    """[위상, 칸, T] 그날 쓰는 결정 위치(없으면 -1)"""
    o = []
    for d in SCH[kind]:
        l = a.last_dec(d)
        o.append([np.where(l - j >= 0, d[np.maximum(l - j, 0)], -1) for j in range(slots)])
    return np.array(o)


PM = {}


def pm(kind, slots):
    if (kind, slots) not in PM:
        PM[kind, slots] = posmap(kind, slots)
    return PM[kind, slots]


def gains(X, rules, days, ls=LS, strata=None, want_w=False):
    """X [S,T,K] → {규칙: [S, L×위상, 날]} 기준선(고르게 섞기) 대비 하루 초과. 점수가 없으면 0(고르게 섞기).
    strata: 층마다 층 안 1위를 고르고 층은 고르게."""
    S, _, k = X.shape
    c = np.concatenate([np.zeros((S, 1, k)), np.cumsum(np.log1p(X), 1)], 1)
    E = X - X.mean(2, keepdims=True)
    Ed = E[:, days]
    si = np.arange(S)[:, None]
    o = {r: [] for r in rules}
    W = {r: np.zeros((S, len(days), k)) for r in rules} if want_w else None
    for L in ls:
        z = np.full(X.shape, np.nan)
        s = np.arange(L + 1, T)
        z[:, s] = c[:, s - 1] - c[:, s - 1 - L]
        ok = np.arange(T) > L
        groups = [np.arange(k)] if strata is None else [np.where(strata == u)[0] for u in np.unique(strata)]
        zz = np.where(np.isfinite(z), z, 0)
        best = [g[zz[:, :, g].argmax(2)] for g in groups]
        keep = None
        if any(v[0] == "drop" for v in rules.values()):
            keep = (np.argsort(np.argsort(-zz, 2), 2) < k - k // 4) / (k - k // 4)
        for r, (mode, kind, slots) in rules.items():
            for p in pm(kind, slots):
                g = np.zeros((S, len(days)))
                for q in p:
                    q = q[days]
                    good = (q >= 0) & ok[np.maximum(q, 0)]
                    qq = np.maximum(q, 0)
                    if mode == "drop":
                        w = keep[:, qq]
                        g += np.where(good, (w * Ed).sum(2), 0) / slots
                        if want_w:
                            W[r] += np.where(good[None, :, None], w, 1 / k) / slots
                    else:
                        for b, gr in zip(best, groups):
                            m = b[:, qq]
                            g += np.where(good, Ed[si, np.arange(len(days)), m], 0) / slots / len(groups)
                            if want_w:
                                W[r][si, np.arange(len(days)), m] += np.where(good, 1 / slots / len(groups), 0)
                                W[r] += np.where(good, 0, 1 / slots / len(groups) / k)[None, :, None]
                o[r].append(g)
    n = {r: len(v) for r, v in o.items()}
    o = {r: np.stack(v, 1) for r, v in o.items()}
    return (o, {r: W[r] / n[r] for r in W}) if want_w else o


def weekly(g, days):
    w = WEEK[days]
    st = np.where(np.r_[True, w[1:] != w[:-1]])[0]
    return np.add.reduceat(g, st, axis=-1) * 100


def summ(g, days):
    """g [행, 날]"""
    o = {}
    for k in ("H2", "N2w"):
        m = SEL[k][days]
        w = weekly(g[:, m], days[m])
        o[k] = {"T": float(w.mean()), "win": float((w > 0).mean()), "win_worst": float((w > 0).mean(1).min()), "T_worst_phase": float(w.mean(1).min()), "T_wo_best2": float(np.sort(w, 1)[:, :-2].mean())}
    return o


H2 = np.where(SEL["H2"])[0]


def shuffled(X, n, rng, split=False):
    """5진입일 묶음 섞기. split=True면 7/1 앞과 뒤를 따로 섞는다(2분기 큰 장세가 하반기에 섞여 들지 않게)."""
    def one(i, j):
        b = [np.arange(x, min(x + 5, j)) for x in range(i, j, 5)]
        return [b[x] for x in rng.permutation(len(b))]
    out = np.empty((n,) + X.shape)
    for i in range(n):
        p = one(I0, S0) + one(S0, T) if split else one(I0, T)
        out[i] = X[np.concatenate([np.arange(I0)] + p)]
    return out


def run(X, rules, n, rng, ls=LS, strata=None, split=(False, True), batch=50):
    """실제 T·승률과 주 순서 섞기 백분위(원래 방식, 하반기 안에서만 섞는 방식)"""
    g = gains(X[None], rules, H2, ls, strata)
    o = {r: summ(g[r][0], H2) for r in rules}
    for sp in split:
        t = {r: [] for r in rules}
        for i in range(0, n, batch):
            q = gains(shuffled(X, min(batch, n - i), rng, sp), rules, H2, ls, strata)
            for r in rules:
                t[r].append(q[r].mean(1).sum(1) * 100 / 26)
        for r in rules:
            v = np.concatenate(t[r])
            o[r]["N2_within" if sp else "N2"] = {"pct": float((v < o[r]["H2"]["T"]).mean() * 100), "mean": float(v.mean()), "q95": float(np.quantile(v, .95)), "n": len(v)}
    return o


def spread_b(X, days):
    """X [S,T,K] 달별 평균 초과수익의 흩어짐"""
    E = (X - X.mean(2, keepdims=True))[:, days]
    m0 = E.mean(1, keepdims=True)
    v = 0
    for u in np.unique(MONTH[days]):
        m = MONTH[days] == u
        v = v + m.sum() * ((E[:, m].mean(1, keepdims=True) - m0) ** 2).sum((1, 2))
    return v


def alive(X, days, n, rng):
    v0 = spread_b(X[None], days)[0]
    x = X[days]
    b = [np.arange(i, min(i + 5, len(x))) for i in range(0, len(x), 5)]
    Y = np.empty((n, T, X.shape[1]))
    Y[:] = X
    for i in range(n):
        Y[i, days] = x[np.concatenate([b[j] for j in rng.permutation(len(b))])]
    v = spread_b(Y, days)
    return {"ratio": float(v0 / v.mean()), "pct": float((v < v0).mean() * 100)}


STRONG = ["E1", "E2", "E3", "E6"]
DIP = ["E4", "E5"]
ix = lambda pre, sell=None: [i for i, m in enumerate(NAMES) if m[:2] in pre and (sell is None or m.endswith(sell))]
SC = [f"S{i}" for i in range(1, 7)]


def fam6():
    return [ix(g, s) for g in (STRONG, DIP, SC) for s in ("1000", "NEXT")]


def fam_corr(k=6):
    """1~6월 초과수익 상관으로 묶음(하반기는 안 봄)"""
    m = DATES <= "2026-06-30"
    E = (R - R.mean(1, keepdims=True))[m]
    d = 1 - np.corrcoef(E.T)
    np.fill_diagonal(d, 0)
    f = fcluster(linkage(squareform((d + d.T) / 2, checks=False), "average"), k, "maxclust")
    return [np.where(f == u)[0].tolist() for u in np.unique(f)]


agg = lambda gs: np.stack([R[:, g].mean(1) for g in gs], 1)


STRATA = np.array([("E" if m[0] == "E" else "S") + m.split("|")[1] for m in NAMES])


def p_repro(rng):
    S = json.load(open(os.path.join(a.RES, "summary.json"), encoding="utf-8"))["rules"] | {k: v for k, v in json.load(open(os.path.join(a.RES, "add.json"), encoding="utf-8"))["rules"].items()}
    g = gains(R[None], REAL, H2)
    o = {}
    for r in REAL:
        s = summ(g[r][0], H2)
        o[r] = {"mine": s["H2"]["T"], "file": S[r]["H2"]["T"], "win": s["H2"]["win"]}
        assert abs(o[r]["mine"] - o[r]["file"]) < 1e-9, (r, o[r])
    m = np.unique(MONTH)
    M = np.array([[np.prod(1 + R[MONTH == u, i]) - 1 for i in range(K)] for u in m])
    rk = np.array([rankdata(-x) for x in M])
    nx = [float(rk[i + 1][M[i].argmax()]) for i in range(len(m) - 1)]
    h1, h2 = nx[:6], nx[6:]
    # 균등 무작위(1~24)일 때 정확한 확률
    def dist(n):
        p = np.array([1.])
        for _ in range(n):
            p = np.convolve(p, np.r_[0, np.ones(24) / 24])
        return p
    d6, d5 = dist(6), dist(5)
    P = np.random.default_rng(1).permuted(np.tile(np.array(nx), (200000, 1)), axis=1)
    rho = [float(spearmanr(M[i], M[i + 1])[0]) for i in range(len(m) - 1)]
    q = pd.read_parquet(os.path.join(a.A_, "..", "cache", "adapt", "bars1d.parquet"))
    q = q[q.symbol == "QQQ"].sort_values("t")
    q = pd.Series(q.c.to_numpy(), index=q.t.dt.strftime("%Y-%m-%d"))
    qr = q.pct_change()
    o["months"] = [{"month": u, "best": NAMES[M[i].argmax()], "next_rank": nx[i] if i < len(nx) else None, "rank_corr_next": rho[i] if i < len(rho) else None, "qqq_ret": float(a.cum(qr[qr.index.str[:7] == u])),
                    "qqq_vol_day": float(qr[qr.index.str[:7] == u].std() * 100), "method_sd": float(M[i].std() * 100), "lead_over_median": float((M[i].max() - np.median(M[i])) * 100)} for i, u in enumerate(m)]
    o["rank_test"] = {"H1_mean": float(np.mean(h1)), "H2_mean": float(np.mean(h2)), "P(6개 평균<=H1 | 무작위)": float(d6[:int(sum(h1)) + 1].sum()), "P(5개 평균<=12.6 | 무작위)": float(d5[:int(sum(h2)) + 1].sum()),
                      "5개 평균의 무작위 95% 아래쪽 경계": float(np.searchsorted(np.cumsum(d5), .05) / 5), "전후반 차이 순열 p(한쪽)": float(((P[:, 6:].mean(1) - P[:, :6].mean(1)) >= np.mean(h2) - np.mean(h1) - 1e-12).mean()),
                      "rho_H1": float(np.mean(rho[:6])), "rho_H2": float(np.mean(rho[6:]))}
    # 5월 한 달(S3 +112%)이 묶음 섞기 기준을 올리는지 보려고 하루 흩어짐도 적는다
    o["qqq_from"] = q.index[0]
    return o


def p_n2(rng):
    o = run(R, {r: REAL[r] for r in ("A", "B", "Am", "Bm", "D", "Dm")}, 1500, rng)
    lay = {r: REAL[r] for r in ("A", "B", "Am", "Bm")}
    o["layer"] = run(R, lay, 1500, rng, strata=STRATA)
    g, W = gains(R[None], lay, H2, strata=STRATA, want_w=True)
    for r in lay:
        G = W[r][0].T @ R[H2] * 100 / 26
        n1 = []
        for _ in range(4000):
            p = np.arange(K)
            for u in np.unique(STRATA):
                j = np.where(STRATA == u)[0]
                p[j] = rng.permutation(j)
            n1.append(G[np.arange(K), p].sum())
        o["layer"][r]["N1_strata_pct"] = float((np.array(n1) < G.trace() - 1e-12).mean() * 100)
        m = pd.Series(g[r][0].mean(0) * 100).groupby(MONTH[H2]).sum()
        o["layer"][r]["months_pp"] = {k: float(v) for k, v in m.items()}
        o["layer"][r]["T_by_L"] = dict(zip(map(str, LS), (g[r][0].sum(1) * 100 / 26).reshape(5, -1).mean(1).tolist()))
    return o


def p_family(rng):
    o = {}
    st = np.array([("E" if m[0] == "E" else "S") + m.split("|")[1] for m in NAMES])
    for nm, gs in (("뜻으로 묶은 6가족", fam6()), ("1~6월 상관으로 묶은 6가족", fam_corr())):
        X = agg(gs)
        rl = {r: REAL[r] for r in ("A", "B", "Am", "Bm", "D")}
        o[nm] = {"members": [[NAMES[i] for i in g] for g in gs], "base_vs_24mix": a.tstat(X.mean(1) - R.mean(1), SEL["H2"]), "alive": alive(X, H2, 1000, rng), "rules": run(X, rl, 400, rng)}
        E = X - X.mean(1, keepdims=True)
        c = np.corrcoef(E[H2].T)
        o[nm]["mean_abs_corr"] = float(np.abs(c[np.triu_indices(len(gs), 1)]).mean())
    o["층 안에서만 1위(저녁·스캔×매도 4층은 고르게)"] = {"rules": run(R, {r: REAL[r] for r in ("A", "B", "Am", "Bm")}, 300, rng, strata=st)}
    return o


def axes():
    return {"당일 10시 대 밤새": [ix(STRONG + DIP + SC, "1000"), ix(STRONG + DIP + SC, "NEXT")], "저녁 강세 대 저녁 급락": [ix(STRONG), ix(DIP)], "저녁 고르기 대 개장 스캔": [ix(STRONG + DIP), ix(SC)],
            "강세·급락 × 당일·밤새(저녁 4칸)": [ix(g, s) for g in (STRONG, DIP) for s in ("1000", "NEXT")]}


def p_axis(rng):
    o = {}
    for nm, gs in axes().items():
        X = agg(gs)
        o[nm] = {"alive": alive(X, H2, 1000, rng), "alive_all": alive(X, np.arange(T), 1000, rng), "rules": run(X, {r: REAL[r] for r in ("A", "B", "Am", "Bm")}, 400, rng)}
        if len(gs) == 2:
            d = pd.Series((X[:, 0] - X[:, 1]) * 100).groupby(MONTH).mean()
            v = d.to_numpy()
            o[nm]["month_diff_day_pp"] = {k: float(x) for k, x in d.items()}
            o[nm]["same_sign_next_month"] = {"1~6월→": int((np.sign(v[:6]) == np.sign(v[1:7])).sum()), "of": 6, "7~11월→": int((np.sign(v[6:11]) == np.sign(v[7:12])).sum()), "of2": 5}
    return o


def p_cadence(rng):
    o = {"2주마다(L 5개 평균)": run(R, {"A2w": ("best", "2w", 1), "B2w": ("best", "2w", 4), "D2w": ("drop", "2w", 1)}, 400, rng)}
    o["창 126일(첫 4진입일은 고르게)"] = run(R, {f"{r}{k}": (m, k, s) for r, m, s in (("A", "best", 1), ("B", "best", 4), ("D", "drop", 1)) for k in ("week", "2w", "month")}, 200, rng, ls=(126,))
    return o


def p_state(rng):
    """따라가기 A(L 5·10·21, 위상 5 평균)의 주간 초과를 미리 아는 상태로 가를 수 있나. 기준은 7/1 앞에서만 정함."""
    days = np.arange(27, T)
    g = gains(R[None], {"A": REAL["A"]}, days, (5, 10, 21))["A"][0].mean(0)
    w = WEEK[days]
    st = np.where(np.r_[True, w[1:] != w[:-1]])[0]
    y = np.add.reduceat(g, st) * 100
    first = days[st]
    q = pd.read_parquet(os.path.join(a.A_, "..", "cache", "adapt", "bars1d.parquet"))
    q = q[q.symbol == "QQQ"].sort_values("t")
    q = pd.Series(q.c.to_numpy(), index=q.t.dt.strftime("%Y-%m-%d"))
    r = np.log(q).diff()
    prev = lambda s: s.shift(1).reindex(DATES).to_numpy()
    c = np.vstack([np.zeros(K), np.cumsum(np.log1p(R), 0)])
    z21 = np.full((T, K), np.nan)
    s = np.arange(22, T)
    z21[s] = c[s - 1] - c[s - 22]
    srt = np.sort(z21, 1)
    full = np.r_[np.zeros(27), g]
    cg = np.r_[0, np.cumsum(full)]
    rec = np.array([cg[t - 1] - cg[max(t - 22, 27)] if t > 32 else np.nan for t in range(T)])
    lag = np.full(T, np.nan)
    for t in range(43, T):
        lag[t] = spearmanr(z21[t], z21[t - 21])[0]
    states = {"QQQ 20일선 이격": prev(q / q.rolling(20).mean() - 1), "QQQ 21일 수익": prev(q / q.shift(21) - 1), "QQQ 21일 변동성": prev(r.rolling(21).std()), "방법 간 21일 성적 흩어짐": z21.std(1),
              "1위와 가운데의 21일 차이": srt[:, -1] - np.median(z21, 1), "최근 21일 따라가기 성적": rec, "직전 두 21일 순위 상관": lag}
    pre = DATES[first] < "2026-07-01"
    o = {"weeks_pre": int(pre.sum()), "weeks_H2": int((~pre).sum()), "A_pre": float(y[pre].mean()), "A_H2": float(y[~pre].mean()), "states": {}}
    mx = []
    n = 4000
    P = np.array([rng.permutation((~pre).sum()) for _ in range(n)])
    null = np.zeros((len(states), n))
    for i, (nm, v) in enumerate(states.items()):
        x = v[first]
        ok = np.isfinite(x)
        a1, a2 = ok & pre, ok & ~pre
        r1, r2 = spearmanr(x[a1], y[a1])[0], spearmanr(x[a2], y[a2])[0]
        th = np.median(x[a1])
        hi = y[a1 & (x > th)].mean() > y[a1 & (x <= th)].mean()
        on = (x > th) == hi
        yy = y[~pre]
        oo = on[~pre]
        gate = float((yy * oo).mean())
        null[i] = (yy * oo[P]).mean(1)
        o["states"][nm] = {"rho_pre": float(r1), "rho_H2": float(r2), "n_pre": int(a1.sum()), "켜는 쪽": "클 때" if hi else "작을 때", "pre_on": float(y[a1 & on].mean()), "pre_off": float(y[a1 & ~on].mean()),
                           "H2_on_weeks": int(oo.sum()), "H2_on": float(yy[oo].mean()) if oo.any() else None, "H2_off": float(yy[~oo].mean()) if (~oo).any() else None, "gated_T": gate, "pct_vs_shuffled_gate": float((null[i] < gate - 1e-12).mean() * 100)}
        mx.append(((gate - null[i].mean()) / null[i].std()) if null[i].std() > 0 else 0)
    zmax = max(mx)
    nz = (null - null.mean(1, keepdims=True)) / np.where(null.std(1, keepdims=True) > 0, null.std(1, keepdims=True), 1)
    o["best_z"] = float(zmax)
    o["best_p_after_7_tries"] = float((nz.max(0) >= zmax).mean())
    o["direction_kept"] = int(sum(np.sign(v["rho_pre"]) == np.sign(v["rho_H2"]) for v in o["states"].values()))
    return o


def p_why(rng):
    """1~6월이 달랐던 까닭: 따라가기 A의 주간 초과가 몇 주에 몰렸나, 1위의 다음 달 순위가 날짜를 섞어도 나오는가"""
    days = np.arange(27, T)
    g = gains(R[None], {"A": REAL["A"]}, days, (5, 10, 21))["A"][0].mean(0)
    pre = days < S0
    o = {}
    for nm, m in (("2/10~6/30", pre), ("7/1~12/22", ~pre)):
        w = weekly(g[m], days[m])
        o[nm] = {"from": DATES[days[m][0]], "weeks": len(w), "mean": float(w.mean()), "median": float(np.median(w)), "win": float((w > 0).mean()), "wo_best2": float(np.sort(w)[:-2].mean()), "months": {k: float(v) for k, v in pd.Series(g[m] * 100).groupby(MONTH[days[m]]).sum().items()}}
    lr = np.log1p(R)
    ms = np.unique(MONTH)

    def nr(Y, i, j):
        M = np.array([Y[MONTH == u].sum(0) for u in ms[i:j + 1]])
        return np.mean([rankdata(-M[x + 1])[M[x].argmax()] for x in range(len(M) - 1)])
    for nm, i, j in (("1위의 다음 달 순위 1~6월", 0, 6), ("1위의 다음 달 순위 7~11월", 6, 11)):
        d = np.where((MONTH >= ms[i]) & (MONTH <= ms[j]))[0]
        b = [d[x:x + 5] for x in range(0, len(d), 5)]
        real, v = nr(lr, i, j), []
        for _ in range(2000):
            Y = lr.copy()
            Y[d] = lr[np.concatenate([b[x] for x in rng.permutation(len(b))])]
            v.append(nr(Y, i, j))
        v = np.array(v)
        o[nm] = {"real": float(real), "섞었을 때 평균": float(v.mean()), "5%": float(np.quantile(v, .05)), "95%": float(np.quantile(v, .95)), "P(섞은 값<=실제)": float((v <= real + 1e-12).mean())}
    return o


def p_power(rng, shape, delta, start, n, nperm=100):
    """진짜로 달마다 바뀌는 모의 자료. 바탕: 방법별 평균 우위를 없앤 실제 수익에서 5일 묶음을 겹침 허용으로 다시 뽑음(7/1 앞뒤 따로).
    겹침 없이 섞으면 합이 0으로 묶여 '많이 오른 것은 곧 진다'가 억지로 생겨(첫 시도에서 확인) 쓰지 않는다.
    one: 달마다 무작위 1개가 하루 +delta. six: 무작위 6개 +delta, 다른 6개 −delta."""
    ew = R.mean(1, keepdims=True)
    E = R - ew
    B = E.copy()
    B[:S0] -= E[:S0].mean(0)
    B[S0:] -= E[S0:].mean(0)
    B = B + ew
    rl = {r: REAL[r] for r in ("A", "B", "D")}
    rows = []
    t0 = time.time()
    for i in range(n):
        g = np.random.default_rng([20261225, {"one": 1, "six": 2}[shape], int(delta * 100), start + i])
        X = np.concatenate([B[(g.integers(lo, hi - 4, (hi - lo) // 5 + 1)[:, None] + np.arange(5)).ravel()[:hi - lo]] for lo, hi in ((0, S0), (S0, T))])
        for u in np.unique(MONTH):
            p = g.permutation(K)
            m = MONTH == u
            if shape == "one":
                X[np.ix_(m, p[:1])] += delta / 100
            else:
                X[np.ix_(m, p[:6])] += delta / 100
                X[np.ix_(m, p[6:12])] -= delta / 100
        q, W = gains(X[None], rl, H2, want_w=True)
        N = gains(shuffled(X, nperm, g), rl, H2)
        N_ = gains(shuffled(X, nperm, g, True), rl, H2)
        rec = {}
        base = X[H2].mean(1).sum() * 100 / 26
        for r in rl:
            s = summ(q[r][0], H2)
            t = s["H2"]["T"]
            G = W[r][0].T @ X[H2] * 100 / 26
            n1 = np.array([G[np.arange(K), g.permutation(K)].sum() for _ in range(400)]) - base
            n2 = N[r].mean(1).sum(1) * 100 / 26
            c1 = (n1 < t).mean() >= (.99 if r == "D" else .975)
            c2 = (n2 < t).mean() >= .95
            c5 = s["H2"]["win"] >= .55 and s["H2"]["win_worst"] >= .45
            c2w = (N_[r].mean(1).sum(1) * 100 / 26 < t).mean() >= .95
            rec[r + "_within"] = bool(c2w)
            rec[r] = [t, bool(c1), bool(c2), bool(c1 and c2 and s["N2w"]["T"] > 0 and s["H2"]["T_wo_best2"] > 0 and c5), s["H2"]["win"], bool(c5)] + (q[r][0].sum(1) * 100 / 26).reshape(5, 5).mean(1).tolist()
        al = alive(X, H2, 200, g)
        rec["spread"] = [al["ratio"], al["pct"] >= 95]
        M = np.array([np.log1p(X[MONTH == u]).sum(0) for u in np.unique(MONTH)[6:]])
        rec["next_rank"] = float(np.mean([rankdata(-M[j + 1])[M[j].argmax()] for j in range(5)]))
        rows.append(rec)
    return {"shape": shape, "delta": delta, "rows": rows, "sec": time.time() - t0}


def collect():
    o = {}
    for nm in ("repro", "n2", "family", "axis", "cadence", "state", "why"):
        o[nm] = json.load(open(os.path.join(TMP, nm + ".json"), encoding="utf-8"))
    P = {}
    for f in glob.glob(os.path.join(TMP, "power_*.json")):
        d = json.load(open(f, encoding="utf-8"))
        P.setdefault((d["shape"], d["delta"]), []).extend(d["rows"])
    o["power"] = {}
    for (sh, de), rows in sorted(P.items()):
        e = {"n_sim": len(rows), "spread_detect": float(np.mean([r["spread"][1] for r in rows])), "P(흩어짐 비율<=실제 0.806)": float(np.mean([r["spread"][0] <= .80643 for r in rows])), "spread_ratio": float(np.mean([r["spread"][0] for r in rows])), "winner_next_month_rank": float(np.mean([r["next_rank"] for r in rows]))}
        for r in "ABD":
            z = np.array([x[r] for x in rows], float)
            e[r] = {"T_mean": z[:, 0].mean(), "T_sd": z[:, 0].std(), "N1_detect": z[:, 1].mean(), "N2_detect": z[:, 2].mean(), "N2_within_detect": np.mean([x[r + "_within"] for x in rows]), "pass_1to5": z[:, 3].mean(), "win_mean": z[:, 4].mean(), "win_crit5": z[:, 5].mean(), "T_by_L": dict(zip(map(str, LS), z[:, 6:].mean(0).tolist()))}
            e[r] = {k: (float(v) if not isinstance(v, dict) else v) for k, v in e[r].items()}
        o["power"][f"{sh}|{de}"] = e
    hit, tot = [], 0

    def walk(x, path):
        nonlocal tot
        if isinstance(x, dict):
            if "N2_within" in x:
                tot += 1
                for q in ("N2", "N2_within"):
                    if x[q]["pct"] >= 95:
                        hit.append([path, q, x[q]["pct"], x["H2"]["T"], x["N2w"]["T"]])
            else:
                for k, v in x.items():
                    walk(v, path + "/" + k)
    for b in ("family", "axis", "cadence"):
        walk(o[b], b)
    o["시도 중 주 순서 섞기 95 이상"] = {"시도": tot, "목록": hit}
    cnt = {"가족": 10, "층 안": 4, "큰 축": 16, "2주": 3, "126일": 9, "시장 상태": 7}
    o["tries"] = {**cnt, "합계": sum(cnt.values()), "L 따로 세면": 10 * 5 + 4 * 5 + 16 * 5 + 3 * 5 + 9 + 7 * 3, "검정력 모의 조건(설정 아님)": len(o["power"])}
    o["note"] = "모두 결과를 본 뒤 만든 사후 탐색. 새 후보가 아니라 다음에 볼 거리로만 쓴다."
    json.dump(o, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(o["power"], ensure_ascii=False, indent=0)[:9000], o["tries"])


if __name__ == "__main__":
    t0 = time.time()
    c = sys.argv[1]
    if c == "collect":
        collect()
        sys.exit()
    rng = np.random.default_rng(20261225 + len(c))
    if c == "power":
        r = p_power(rng, sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
        json.dump(r, open(os.path.join(TMP, f"power_{sys.argv[2]}_{sys.argv[3]}_{sys.argv[4]}.json"), "w", encoding="utf-8"))
        print(sys.argv[2:], round(r["sec"], 1))
        sys.exit()
    r = globals()["p_" + c](rng)
    json.dump(r, open(os.path.join(TMP, c + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps(r, ensure_ascii=False, indent=None))
    print("초", round(time.time() - t0, 1))
