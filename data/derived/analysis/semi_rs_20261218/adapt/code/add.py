"""덧붙임(BRIEF_add.md): 덜어내기 D·Dm, 뒤처질 때만 F·Fm, 달마다 바뀌는가, 달 1위의 다음 달 순위. 출력 ../results/add.json. 실행: py -W ignore add.py"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import adapt as a

R, T, K, SEL, WEEK, MONTH, LS = a.R, a.T, a.K, a.SEL, a.WEEK, a.MONTH, a.LS
S0 = int(np.where(SEL["H2"])[0][0])
E1 = a.NAMES.index("E1|NEXT")
RS = ("A", "B", "Am", "Bm", "C")
STRATA = np.array([x[0] + x.split("|")[1] for x in a.NAMES])     # 저녁/스캔 × 파는 시각


def drop_w(z):
    """하위 4분의 1을 뺀 고른 비중(결정 위치별)."""
    k = z.shape[1]
    W = np.full(z.shape, np.nan)
    ok = np.isfinite(z).all(1)
    keep = np.argsort(np.argsort(-z[ok], 1), 1) < k - k // 4
    W[ok] = keep / keep.sum(1, keepdims=True)
    return W


def f_paths(X, z, dec):
    """뒤처질 때만: 시작 방법마다 [시작, T] 고른 방법. 7/1부터, 정해진 결정일에만 점검한다. 메뉴 평균 = 방법별 최근 L일 복리 수익의 평균."""
    k = X.shape[1]
    cur, thr = np.arange(k), np.log(np.exp(z).mean(1))
    out = np.full((k, T), -1)
    dset = set(dec.tolist())
    for s in range(S0, T):
        if s in dset and np.isfinite(z[s]).all():
            cur = np.where(z[s][cur] < thr[s], z[s].argmax(), cur)
        out[:, s] = cur
    return out


def f_weights(X, kind, start=None):
    Ws = []
    for z in a.scores(X):
        p = []
        for dec in a.SCH[kind]:
            q = f_paths(X, z, dec)
            q = q if start is None else q[[start]]
            w = np.full((T, X.shape[1]), np.nan)
            w[S0:] = 0
            for row in q:
                w[np.arange(S0, T), row[S0:]] += 1 / len(q)
            p.append(w)
        Ws.append(p)
    return Ws


def f_T(X):
    """N2용 빠른 F·Fm의 H2 T. 결정일 사이 구간은 누적합 차이로 더한다(f_paths와 같은 값, main에서 assert)."""
    assert SEL["H2"][S0:].all()
    c = np.vstack([np.zeros(X.shape[1]), np.cumsum(X - X.mean(1, keepdims=True), 0)])
    nw, k, o = len(np.unique(WEEK[SEL["H2"]])), X.shape[1], {"F": [], "Fm": []}
    for z in a.scores(X):
        z = z[S0:]
        best, thr = z.argmax(1), np.log(np.exp(z).mean(1))
        for r, kind in (("F", "week"), ("Fm", "month")):
            for dec in a.SCH[kind]:
                cur, tot, prev = np.arange(k), np.zeros(k), S0
                for d in dec[dec >= S0]:
                    tot += c[d][cur] - c[prev][cur]
                    cur = np.where(z[d - S0][cur] < thr[d - S0], best[d - S0], cur)
                    prev = d
                o[r].append((tot + c[T][cur] - c[prev][cur]).mean())
    return {r: float(np.mean(v)) * 100 / nw for r, v in o.items()}


def d_T(X):
    ew, o = X.mean(1), {}
    s = SEL["H2"]
    nw = len(np.unique(WEEK[s]))
    for r, kind in (("D", "week"), ("Dm", "month")):
        v = []
        for z in a.scores(X):
            W = np.nan_to_num(drop_w(z))
            v += [((W[d][np.maximum(l, 0)] * X).sum(1) - ew)[s].sum() for d, l in zip(a.SCH[kind], a.LD[kind])]
        o[r] = float(np.mean(v)) * 100 / nw
    return o


def spread(X, g):
    """방법×달(주) 초과수익 평균의 흩어짐: Σ n_g·(달 평균 − 전체 평균)²"""
    Z = X - X.mean(1, keepdims=True)
    m = Z.mean(0)
    return sum((g == u).sum() * ((Z[g == u].mean(0) - m) ** 2).sum() for u in np.unique(g))


def shuffle_T(job):
    """한 묶음의 주 순서 섞기. split이면 7/1 앞뒤를 따로 섞는다(2분기 장세가 7월 이후 자리로 들어오지 않게, 설명용)."""
    seed, n, i0, split = job
    rng, out = np.random.default_rng(seed), []
    blk = lambda lo, hi: [np.arange(i, min(i + 5, hi)) for i in range(lo, hi, 5)]
    parts = [blk(i0, S0), blk(S0, T)] if split else [blk(i0, T)]
    for _ in range(n):
        X = R[np.concatenate([np.arange(i0)] + [b[j] for b in parts for j in rng.permutation(len(b))])]
        out.append({**d_T(X), **f_T(X), **(a.fast_T(X, RS) if split else {})})
    return out


def main(n=2000):
    rng = np.random.default_rng(a.SEED + 1)
    ew = R.mean(1)
    W = {"D": [a.hold(drop_w(z), "week") for z in a.scores(R)], "Dm": [a.hold(drop_w(z), "month") for z in a.scores(R)], "F": f_weights(R, "week"), "Fm": f_weights(R, "month"),
         "F_tab": f_weights(R, "week", E1), "Fm_tab": f_weights(R, "month", E1)}
    out = {"rules": {}, "null": {}}
    for r, w in W.items():
        if r[0] == "F":                                  # 시작 방법마다 따로 이긴 주를 세지 않고 비중 평균으로 본다. 단일 경로 승률은 _tab에서.
            pass
        out["rules"][r], _, wb, avg = a.evaluate(w, R, ew)
        for k in ("H2", "N2w"):
            t0 = out["rules"][r][k]["T"]
            out["null"][f"N1|{r}|{k}"] = {"T": t0, "pct": float((a.null_names(wb, R, SEL[k], n, rng) < t0).mean() * 100),
                                           "pct_strata": float((a.null_names(wb, R, SEL[k], n, rng, STRATA) < t0).mean() * 100)}
    i0 = int(np.where(a.R0.index >= "2026-03-30")[0][0])
    real = {**d_T(R), **f_T(R)}
    for r in real:
        assert abs(real[r] - out["rules"][r]["H2"]["T"]) < 1e-9, (r, real[r], out["rules"][r]["H2"]["T"])
    real.update(a.fast_T(R, RS))
    with ProcessPoolExecutor(4) as ex:
        for nm, split in (("N2", False), ("N2split", True)):
            jobs = [([a.SEED + 1, split, c], n // 4, i0, split) for c in range(4)]
            sh = pd.DataFrame([v for part in ex.map(shuffle_T, jobs) for v in part])
            for r in sh:
                out["null"][f"{nm}|{r}|H2"] = {"T": real[r], "pct": float((sh[r] < real[r]).mean() * 100), "mean": float(sh[r].mean()), "n": len(sh)}
    # 전제 점검
    out["alive"] = {}
    for nm, lo in (("7/1~12/22", "2026-07-01"), ("1/2~12/22", "2026-01-02")):
        s = a.R0.index >= lo
        X, gm, gw = R[s], MONTH[s], WEEK[s]
        b = [np.arange(i, min(i + 5, len(X))) for i in range(0, len(X), 5)]
        vm = [spread(X[np.concatenate([b[j] for j in rng.permutation(len(b))])], gm) for _ in range(n)]
        vw = [spread(X[rng.permutation(len(X))], gw) for _ in range(n)]
        m0, w0 = spread(X, gm), spread(X, gw)
        out["alive"][nm] = {"month_ratio": float(m0 / np.mean(vm)), "month_pct": float((np.array(vm) < m0).mean() * 100), "week_ratio": float(w0 / np.mean(vw)), "week_pct": float((np.array(vw) < w0).mean() * 100)}
    # 달 1위의 다음 달
    ms = np.unique(MONTH)
    M = np.array([[a.cum(R[MONTH == m, i]) for i in range(K)] for m in ms])
    rk = np.array([(-x).argsort().argsort() + 1 for x in M])
    out["months"] = [{"month": ms[i], "best": a.NAMES[M[i].argmax()], "best_ret": float(M[i].max()), "median": float(np.median(M[i])), "tab_rank": int(rk[i][E1]), "tab_ret": float(M[i][E1]),
                      "next_rank": int(rk[i + 1][M[i].argmax()]) if i + 1 < len(ms) else None, "next_ret": float(M[i + 1][M[i].argmax()]) if i + 1 < len(ms) else None,
                      "bottom6_next_below_half": float((rk[i + 1][rk[i] > K - 6] > K // 2).mean()) if i + 1 < len(ms) else None,
                      "top6_next_above_half": float((rk[i + 1][rk[i] <= 6] <= K // 2).mean()) if i + 1 < len(ms) else None} for i in range(len(ms))]
    json.dump(out, open(os.path.join(a.RES, "add.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    f = lambda x: f"{x:+.2f}"
    for r, o in out["rules"].items():
        print(f"{r:6}", " | ".join(f"{k} T{f(o[k]['T'])} 승{o[k]['win_mean']:.0%}({o[k]['win_worst']:.0%}~{o[k]['win_best']:.0%}) 누적{o[k]['cum_mean']:+.1f}" for k in ("H2", "N2w", "Q3", "Q4")), f"좋은2주뺌 {f(o['H2']['T_wo_best2'])} 기움 {f(o['H2']['tilt'])} 때 {f(o['H2']['timing'])}")
    print({k: (round(v["T"], 2), round(v["pct"], 1)) for k, v in out["null"].items()})
    print(json.dumps(out["alive"], ensure_ascii=False))
    for m in out["months"]:
        print(m)


if __name__ == "__main__":
    main(*(int(x) for x in sys.argv[1:]))
