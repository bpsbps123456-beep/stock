"""9세대 갈아타기 — 주 계산(BRIEF.md). 입력 ../results/methods.csv(24칸), methods_p0/p1.csv, bench.csv. 출력 ../results/summary.json, daily.csv, choices.csv
실행: py -W ignore adapt.py [반복 수, 기본 2000]   (약 1분)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import lfilter
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
A_ = os.path.dirname(HERE)
RES = os.path.join(A_, "results")
sys.path.insert(0, os.path.abspath(os.path.join(A_, "..", "..", "..", "..", "..")))
from gbrc import overfit  # noqa: E402

LS, SEED = (5, 10, 21, 42, 63), 20261225
WINS = {"H2": ("2026-07-01", "2026-12-22"), "N2w": ("2026-11-02", "2026-12-22"), "Q3": ("2026-07-01", "2026-09-30"), "Q4": ("2026-10-01", "2026-12-22"), "H1": ("2026-04-09", "2026-06-30")}
R0 = pd.read_csv(os.path.join(RES, "methods.csv"), index_col=0)
B0 = pd.read_csv(os.path.join(RES, "bench.csv"), index_col=0)
NAMES = [c for c in R0.columns if c not in ("CASH", "QQQ")]
DATES = pd.to_datetime(R0.index)
T, K = len(R0), len(NAMES)
R = R0[NAMES].to_numpy()
SEL = {k: (R0.index >= a) & (R0.index <= b) for k, (a, b) in WINS.items()}
ORD = np.array([d.toordinal() for d in DATES])
WEEK = (ORD - 1) // 7                                    # 월~일 달력 주
MONTH = np.array([d.strftime("%Y-%m") for d in DATES])


def schedules(kind):
    """위상별 [결정 위치 목록]. week: 시작 요일 5개, month: 21거래일 주기 21개."""
    if kind == "week":
        out = []
        for w in range(5):
            k = (ORD - 1 - w) // 7
            out.append(np.where(np.r_[True, k[1:] != k[:-1]])[0])
        return out
    return [np.arange(p, T, 21) for p in range(21)]


SCH = {k: schedules(k) for k in ("week", "month")}


def last_dec(dec):
    """각 진입일의 가장 최근 결정 번호(없으면 −1)."""
    return np.searchsorted(dec, np.arange(T), side="right") - 1


LD = {k: [last_dec(d) for d in v] for k, v in SCH.items()}


def scores(X):
    """[L][T, K] 결정 위치 s에서 쓸 수 있는 최근 L진입일(s−L−1..s−2) 로그 수익 합. 모자라면 NaN."""
    c = np.vstack([np.zeros(X.shape[1]), np.cumsum(np.log1p(X), 0)])
    out = []
    for L in LS:
        z = np.full(X.shape, np.nan)
        s = np.arange(L + 1, len(X))
        z[s] = c[s - 1] - c[s - 1 - L]
        out.append(z)
    return out


def onehot_weights(pick, kind, slots, k):
    """pick: 결정 위치별 고른 방법(−1 없음). 반환 [위상][T, K] 비중. slots칸이면 결정마다 한 칸씩."""
    out = []
    for dec, ld in zip(SCH[kind], LD[kind]):
        w = np.zeros((T, k))
        ch = pick[dec]
        ok = np.ones(T, bool)
        for j in range(slots):
            q = ld - j
            g = np.where(q >= 0, ch[np.maximum(q, 0)], -1)
            if j == 0:
                ok &= g >= 0
            hit = g >= 0
            w[np.arange(T)[hit], g[hit]] += 1 / slots
            w[~hit] += 1 / slots / k                  # 결정이 아직 없던 옛 칸은 고르게 섞기(우열에 영향 없음)
        w[~ok] = np.nan
        out.append(w)
    return out


def argbest(z, sign=1):
    ok = np.isfinite(z).all(1)
    return np.where(ok, np.where(ok[:, None], sign * z, 0).argmax(1), -1)


def hold(W, kind):
    """결정 위치에서 정한 비중 W[T, K]를 다음 결정까지 들고 간다. 반환 [위상][T, K]."""
    out = []
    for dec, ld in zip(SCH[kind], LD[kind]):
        w = W[dec][np.maximum(ld, 0)].copy()
        w[ld < 0] = np.nan
        out.append(w)
    return out


def hedge(X, L, sig):
    k = X.shape[1]
    lam = 2 ** (-1 / L)
    z = (X - X.mean(1, keepdims=True)) / sig
    S = lfilter([1.], [1., -lam], z, axis=0)
    eta = .5 * np.sqrt(2 * np.log(k) * (1 - lam))
    W = np.full(X.shape, np.nan)
    s = np.arange(L + 1, len(X))
    e = eta * S[s - 2]
    e = np.exp(e - e.max(1, keepdims=True))
    W[s] = e / e.sum(1, keepdims=True)
    return W


def rules(X, sig, which=("A", "B", "Am", "Bm", "C", "H", "R", "A0")):
    """{규칙: [L][위상][T, K] 비중}. 현금은 비중 합이 1보다 작은 것으로 나타난다."""
    k = X.shape[1]
    Z = scores(X)
    out = {r: [] for r in which}
    for i, z in enumerate(Z):
        b = argbest(z)
        for r, kind, sl in (("A", "week", 1), ("B", "week", 4), ("Am", "month", 1), ("Bm", "month", 4)):
            if r in out:
                out[r].append(onehot_weights(b, kind, sl, k))
        if "R" in out:
            out["R"].append(onehot_weights(argbest(z, -1), "week", 1, k))
        if "C" in out:
            n = max(1, k // 4)
            W = np.full(X.shape, np.nan)
            ok = np.isfinite(z).all(1)
            W[ok] = (np.argsort(np.argsort(-z[ok], 1), 1) < n) / n
            out["C"].append(hold(W, "week"))
        if "H" in out:
            out["H"].append(hold(hedge(X, LS[i], sig), "week"))
        if "A0" in out:
            W = np.full(X.shape, np.nan)
            ok = b >= 0
            W[ok] = 0
            W[np.where(ok)[0], b[ok]] = z[ok].max(1) > 0
            out["A0"].append(hold(W, "week"))
    return out


def state_rule(X):
    """Z: QQQ 20일선 위/아래(진입 전날 종가) 상태에서 최근 126진입일(≤D−2) 같은 상태 평균 1위."""
    d = pd.read_parquet(os.path.join(A_, "..", "cache", "adapt", "bars1d.parquet"))
    q = d[d.symbol == "QQQ"].sort_values("t")
    q = pd.Series(q.c.to_numpy(), index=q.t.dt.strftime("%Y-%m-%d"))
    up = (q > q.rolling(20).mean()).shift(1).reindex(R0.index).to_numpy(bool)
    b = np.full(T, -1)
    for s in range(12, T):
        a = np.arange(max(0, s - 127), s - 1)
        a = a[up[a] == up[s]]
        if len(a) >= 10:
            b[s] = X[a].mean(0).argmax()
    return [onehot_weights(b, "week", 1, X.shape[1])], up


def wk(x, sel):
    """달력 주별 합(%p)."""
    return pd.Series(x[sel]).groupby(WEEK[sel]).sum().to_numpy() * 100


cum = lambda x: float(np.prod(1 + x) - 1) * 100


def tstat(diff, sel):
    return float(wk(diff, sel).mean())


def evaluate(Ws, X, ew):
    """Ws [L][위상][T,K]. 하루 수익(L×위상), 평균 비중, 요약."""
    r = np.array([[np.where(np.isfinite(w).all(1), np.nansum(w * X, 1), np.nan) for w in p] for p in Ws])
    wb = np.mean([np.mean(p, 0) for p in Ws], 0)
    avg = r.reshape(-1, T).mean(0)
    o = {}
    for k, s in SEL.items():
        if not np.isfinite(avg[s]).all():
            continue
        D = np.array([wk(x - ew, s) for x in r.reshape(-1, T)])
        wa = wk(avg - ew, s)
        m = pd.Series((avg - ew)[s]).groupby(MONTH[s]).sum() * 100
        n = int(s.sum()) / D.shape[1]
        tilt = float(((wb[s].mean(0) - wb[s].mean(0).sum() / X.shape[1]) * X[s].mean(0)).sum() * 100 * n)
        o[k] = {"T": float(D.mean()), "T_L": {str(L): float(D[i * len(Ws[0]):(i + 1) * len(Ws[0])].mean()) for i, L in enumerate(LS[:len(Ws)])}, "weeks": int(D.shape[1]),
                "win_mean": float((D > 0).mean()), "win_worst": float((D > 0).mean(1).min()), "win_best": float((D > 0).mean(1).max()), "T_worst": float(D.mean(1).min()), "T_best": float(D.mean(1).max()),
                "avg_win_weeks": int((wa > 0).sum()), "avg_median": float(np.median(wa)), "avg_worst_week": float(wa.min()), "avg_best_week": float(wa.max()),
                "T_wo_best2": float(np.mean([np.sort(x)[:-2].mean() for x in D])), "months": {a: float(b) for a, b in m.items()},
                "tilt": tilt, "timing": float(D.mean()) - tilt, "abs_week_pos": float(np.mean([(wk(x, s) > 0).mean() for x in r.reshape(-1, T)])),
                "abs_median_week": float(np.mean([np.median(wk(x, s)) for x in r.reshape(-1, T)])), "cum_mean": float(np.mean([cum(x[s]) for x in r.reshape(-1, T)])),
                "sd_day": float(np.mean([x[s].std(ddof=1) for x in r.reshape(-1, T)]) * 100)}
    return o, r, wb, avg


def null_names(wb, X, sel, n, rng, strata=None):
    """N1: 방법 이름을 섞는다(L·위상에 같은 섞기). 비중 평균에 대해 선형이라 한 번에 계산."""
    k = X.shape[1]
    s = sel
    nw = len(np.unique(WEEK[s]))
    G = wb[s].T @ X[s] * 100 / nw                       # [가진 방법, 실제 방법] 주당 기여
    base = X[s].mean(1).sum() * 100 / nw
    out = np.empty(n)
    for i in range(n):
        if strata is None:
            p = rng.permutation(k)
        else:
            p = np.arange(k)
            for u in np.unique(strata):
                j = np.where(strata == u)[0]
                p[j] = rng.permutation(j)
        out[i] = G[np.arange(k), p].sum() - base
    return out


def ic(X, H):
    """이어짐: 결정 위치 s마다 최근 L 성적 순위와 다음 H진입일(s..s+H−1) 성적 순위의 상관. [L] 평균(H2 안에서 시작)."""
    Z = scores(X)
    c = np.vstack([np.zeros(X.shape[1]), np.cumsum(np.log1p(X), 0)])
    s = np.where(SEL["H2"])[0]
    s = s[s + H <= T]
    f = rankdata(c[s + H] - c[s], axis=1)
    f = (f - f.mean(1, keepdims=True)) / f.std(1, keepdims=True)
    o = []
    for z in Z:
        a = rankdata(z[s], axis=1)
        a = (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)
        o.append((a * f).mean(1).mean())
    return np.array(o)


def fast_T(X, rs):
    """N2용: 규칙별 H2 T(비중 텐서를 만들지 않고)."""
    Z = scores(X)
    s = SEL["H2"]
    nw = len(np.unique(WEEK[s]))
    ew = X.mean(1)
    t = np.arange(T)
    o = {r: 0. for r in rs}
    for z in Z:
        b = argbest(z)
        for r in rs:
            if r == "C":
                ok = np.isfinite(z).all(1)
                w = np.zeros(X.shape)
                w[ok] = np.argsort(np.argsort(-z[ok], 1), 1) < X.shape[1] // 4
                w /= X.shape[1] // 4
                o[r] += np.mean([((w[d][np.maximum(l, 0)] * X).sum(1) - ew)[s].sum() for d, l in zip(SCH["week"], LD["week"])])
                continue
            kind, sl = {"A": ("week", 1), "B": ("week", 4), "Am": ("month", 1), "Bm": ("month", 4)}[r]
            v = 0.
            for d, l in zip(SCH[kind], LD[kind]):
                ch = b[d]
                for j in range(sl):
                    g = np.where(l - j >= 0, ch[np.maximum(l - j, 0)], -1)
                    v += np.where(g >= 0, X[t, np.maximum(g, 0)] - ew, 0)[s].sum() / sl
            o[r] += v / len(SCH[kind])
    return {r: v / len(Z) * 100 / nw for r, v in o.items()}


def practical(pick, kind, slots, P0, P1, ewp):
    """실행 판: 칸마다 전날 방법이 NEXT였으면 P1, 아니면 P0. [위상][T]"""
    nxt = np.array([n.endswith("NEXT") for n in NAMES_])
    t = np.arange(T)
    out = []
    for dec, ld in zip(SCH[kind], LD[kind]):
        ch, r = pick[dec], np.zeros(T)
        for j in range(slots):
            q = ld - ((ld - j) % slots)                 # 칸 j가 마지막으로 바뀐 결정
            m = np.where(q >= 0, ch[np.maximum(q, 0)], -1)
            prev = np.r_[-1, m[:-1]]
            v = np.where((prev >= 0) & nxt[np.maximum(prev, 0)], P1[t, np.maximum(m, 0)], P0[t, np.maximum(m, 0)])
            r += np.where(m >= 0, v, ewp) / slots
        out.append(r)
    return out


NAMES_ = NAMES


def main(n=2000):
    rng = np.random.default_rng(SEED)
    h1 = (R0.index <= "2026-06-30")
    sig = R[h1].std(0, ddof=1)
    ew = R.mean(1)
    S = {"rules": {}, "null": {}, "judge": {}, "menu": {}, "fixed": {}}
    W = rules(R, sig)
    W["Z"], up = state_rule(R)
    daily = {"EWM": ew, "TAB": R[:, NAMES.index("E1|NEXT")], "EW100": B0.EW_NEXT.to_numpy(), "QQQ": B0.QQQ.to_numpy()}
    avgs, mats = {}, []
    st = np.array([("E" if a[0] == "E" else "S") + a.split("|")[1] for a in NAMES])
    for r, w in W.items():
        S["rules"][r], rr, wb, avg = evaluate(w, R, ew)
        daily[r] = avg
        avgs[r] = wb
        for i in range(len(rr)):
            mats.append((f"{r}|L{LS[i]}" if r != "Z" else "Z", rr[i].mean(0)))
        for k in ("H2", "N2w"):
            if k not in S["rules"][r]:
                continue
            t0 = S["rules"][r][k]["T"]
            a, b = null_names(wb, R, SEL[k], n, rng), null_names(wb, R, SEL[k], n, rng, st)
            S["null"][f"N1|{r}|{k}"] = {"T": t0, "pct": float((a < t0).mean() * 100), "sd": float(a.std()), "q975": float(np.quantile(a, .975)), "pct_strata": float((b < t0).mean() * 100)}
    # N2 주 순서 섞기
    i0 = int(np.where(R0.index >= "2026-03-30")[0][0])
    blocks = [np.arange(i, min(i + 5, T)) for i in range(i0, T, 5)]
    rs = ("A", "B", "Am", "Bm", "C")
    real = fast_T(R, rs)
    for r in rs:
        assert abs(real[r] - S["rules"][r]["H2"]["T"]) < 1e-9, (r, real[r], S["rules"][r]["H2"]["T"])
    sh = {r: [] for r in rs}
    ics = {5: [], 21: []}
    for _ in range(n):
        o = np.concatenate([np.arange(i0)] + [blocks[j] for j in rng.permutation(len(blocks))])
        z = fast_T(R[o], rs)
        for r in rs:
            sh[r].append(z[r])
        if len(ics[5]) < 500:
            for H in ics:
                ics[H].append(ic(R[o], H))
    for r in rs:
        a = np.array(sh[r])
        S["null"][f"N2|{r}|H2"] = {"T": real[r], "pct": float((a < real[r]).mean() * 100), "mean": float(a.mean()), "sd": float(a.std()), "q95": float(np.quantile(a, .95))}
    S["persistence"] = {}
    for H in ics:
        a, z = ic(R, H), np.array(ics[H])
        S["persistence"][f"next{H}"] = {"ic_L": dict(zip(map(str, LS), a.tolist())), "ic_mean": float(a.mean()), "null_mean": float(z.mean()), "pct_vs_shuffle": float((z.mean(1) < a.mean()).mean() * 100),
                                        "pct_L": dict(zip(map(str, LS), ((z < a).mean(0) * 100).tolist()))}
    # 고정 비교
    s0 = int(np.where(SEL["H2"])[0][0])
    fz = [int(z[s0].argmax()) for z in scores(R)]
    fx = R[:, fz].mean(1)
    daily["FIX0630"] = fx
    S["fixed"]["6/30 1위 고정"] = {"methods": [NAMES[i] for i in fz], **{k: {"T": tstat(fx - ew, SEL[k]), "T_each": [tstat(R[:, i] - ew, SEL[k]) for i in fz]} for k in ("H2", "N2w", "Q3", "Q4")}}
    for nm in ("TAB", "EW100", "QQQ"):
        S["fixed"][nm] = {k: {"T": tstat(daily[nm] - ew, SEL[k]), "win": float((wk(daily[nm] - ew, SEL[k]) > 0).mean())} for k in ("H2", "N2w", "Q3", "Q4")}
    for i, m in enumerate(NAMES):
        S["menu"][m] = {k: {"T": tstat(R[:, i] - ew, SEL[k]), "cum": cum(R[SEL[k], i]), "week_pos": float((wk(R[:, i], SEL[k]) > 0).mean())} for k in SEL} | {"months": {a: cum(R[MONTH == a, i]) for a in np.unique(MONTH)}}
    S["menu"]["EWM"] = {k: {"cum": cum(ew[SEL[k]]), "week_pos": float((wk(ew, SEL[k]) > 0).mean())} for k in SEL} | {"months": {a: cum(ew[MONTH == a]) for a in np.unique(MONTH)}}
    # 실행 판
    P0, P1 = (pd.read_csv(os.path.join(RES, f"methods_p{v}.csv"), index_col=0)[NAMES].to_numpy() for v in (0, 1))
    nx = np.array([a.endswith("NEXT") for a in NAMES])
    ewp = np.where(nx, P1, P0).mean(1)
    S["practical"] = {}
    for r, (kind, sl) in {"A": ("week", 1), "B": ("week", 4), "Am": ("month", 1), "Bm": ("month", 4)}.items():
        x = np.array([practical(argbest(z), kind, sl, P0, P1, ewp) for z in scores(R)]).reshape(-1, T)
        S["practical"][r] = {k: {"T": float(np.mean([tstat(v - ewp, SEL[k]) for v in x])), "win_mean": float(np.mean([(wk(v - ewp, SEL[k]) > 0).mean() for v in x])), "cum_mean": float(np.mean([cum(v[SEL[k]]) for v in x])), "ewm_cum": cum(ewp[SEL[k]])} for k in ("H2", "N2w", "Q3", "Q4")}
    # 메뉴를 바꿔 본 값
    S["submenu"] = {}
    ev = [i for i, a in enumerate(NAMES) if a[0] == "E"]
    new = [i for i, a in enumerate(NAMES) if a[:2] in ("E2", "E3", "E4", "E5", "E6")]
    for nm, ix in (("손으로 되는 판(저녁 12칸)", ev), ("처음 보는 10칸", new)):
        X = R[:, ix]
        w = rules(X, sig[ix], ("A", "B", "Am", "Bm"))
        S["submenu"][nm] = {}
        for r in w:
            o, _, wb, _ = evaluate(w[r], X, X.mean(1))
            S["submenu"][nm][r] = {k: {"T": o[k]["T"], "win_mean": o[k]["win_mean"], "cum_mean": o[k]["cum_mean"], "ewm_cum": cum(X.mean(1)[SEL[k]]), "N1pct": float((null_names(wb, X, SEL[k], n, rng) < o[k]["T"]).mean() * 100)} for k in ("H2", "N2w", "Q3", "Q4") if k in o}
    rnd = {r: [] for r in ("A", "B")}
    for _ in range(500):
        z = fast_T(R[:, np.sort(rng.permutation(K)[:12])], ("A", "B"))
        for r in rnd:
            rnd[r].append(z[r])
    S["submenu"]["무작위 12칸 500개"] = {r: {"pos": float((np.array(v) > 0).mean()), "median": float(np.median(v))} for r, v in rnd.items()}
    # 판정
    for r in ("A", "B"):
        h, l = S["rules"][r]["H2"], S["rules"][r]["N2w"]
        c = {"1 이름 섞기 97.5": S["null"][f"N1|{r}|H2"]["pct"] >= 97.5, "2 주 순서 섞기 95": S["null"][f"N2|{r}|H2"]["pct"] >= 95, "3 11월 이후 > 0": l["T"] > 0, "4 좋은 2주 빼도 > 0": h["T_wo_best2"] > 0,
             "5 이긴 주 55%/45%": h["win_mean"] >= .55 and h["win_worst"] >= .45, "6 6/30 1위 고정보다": h["T"] > S["fixed"]["6/30 1위 고정"]["H2"]["T"], "7 실행 판 > 0": S["practical"][r]["H2"]["T"] > 0}
        S["judge"][r] = {k: bool(v) for k, v in c.items()} | {"n_pass": int(sum(c.values()))}
    H = np.array([m[1] for m in mats]).T[SEL["H2"]]
    bi = int(np.argmax([cum(H[:, j]) for j in range(H.shape[1])]))
    S["overfit"] = {"best": mats[bi][0], "n": len(mats), "line": overfit.report_line(H, bi, 9)}
    pd.DataFrame(daily, index=R0.index).to_csv(os.path.join(RES, "daily.csv"), float_format="%.8f")
    Zs = scores(R)
    pd.DataFrame({f"L{L}": [NAMES[b] if b >= 0 else "" for b in argbest(z)] for L, z in zip(LS, Zs)}, index=R0.index).to_csv(os.path.join(RES, "choices.csv"))
    json.dump(S, open(os.path.join(RES, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    show(S)


def show(S):
    f = lambda x: f"{x:+.2f}"
    for r, o in S["rules"].items():
        print(f"{r:3}", " | ".join(f"{k} T{f(o[k]['T'])} 승{o[k]['win_mean']:.0%}({o[k]['win_worst']:.0%}~{o[k]['win_best']:.0%}) 누적{o[k]['cum_mean']:+.1f}" for k in ("H2", "N2w", "Q3", "Q4") if k in o),
              f"| 좋은2주뺌 {f(o['H2']['T_wo_best2'])} 기움 {f(o['H2']['tilt'])} 때맞춤 {f(o['H2']['timing'])}" if "H2" in o else "")
    print({k: (round(v["T"], 2), round(v["pct"], 1), round(v.get("pct_strata", -1), 1)) for k, v in S["null"].items()})
    print("이어짐", json.dumps(S["persistence"], ensure_ascii=False))
    print("고정", json.dumps(S["fixed"], ensure_ascii=False)[:1500])
    print("실행", json.dumps(S["practical"], ensure_ascii=False)[:1500])
    print("메뉴 바꿈", json.dumps(S["submenu"], ensure_ascii=False)[:2500])
    print("판정", json.dumps(S["judge"], ensure_ascii=False))
    print(S["overfit"])


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
