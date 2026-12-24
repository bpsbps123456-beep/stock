"""덜어내기 D·꼴찌 따라가기 R 반박 점검. 출력 ../../results/verify/drop_check.json (부분별로 채움)
실행: py -W ignore drop_check.py main | null <n빼기 섞기> | rules <시드> <반복> | final"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"
import itertools
import json
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(HERE))
import adapt as a  # noqa: E402
import add as ad  # noqa: E402

OUT = os.path.join(a.RES, "verify", "drop_check.json")
a.SEL['H1'] = (a.R0.index >= '2026-04-14') & (a.R0.index <= '2026-06-30')   # 63일 점수가 모든 시작 요일에서 나오는 첫날부터
R, T, K, SEL, WEEK, MONTH, LS, NM = a.R, a.T, a.K, a.SEL, a.WEEK, a.MONTH, a.LS, a.NAMES
IDX = a.R0.index
H2 = SEL["H2"]
S0 = int(np.where(H2)[0][0])
I0 = int(np.where(IDX >= "2026-03-30")[0][0])
BL = [np.arange(i, min(i + 5, T)) for i in range(I0, T, 5)]
SIG = R[IDX <= "2026-06-30"].std(0, ddof=1)
NX = np.array([m.endswith("NEXT") for m in NM])


def save(d):
    o = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    o.update(d)
    json.dump(o, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def shuf(rng):
    return np.concatenate([np.arange(I0)] + [BL[j] for j in rng.permutation(len(BL))])


def nw(s):
    return len(np.unique(WEEK[s]))


def keep_w(z, n):
    W = np.full(z.shape, np.nan)
    ok = np.isfinite(z).all(1)
    k = np.argsort(np.argsort(-z[ok], 1), 1) < z.shape[1] - n
    W[ok] = k / k.sum(1, keepdims=True)
    return W


def drop_paths(X, n, kind="week", pay=None):
    """[L, 위상, T] 하루 차이(빼고 고르게 − 전부 고르게)"""
    P = X if pay is None else pay
    ew = P.mean(1)
    return np.array([[(w * P).sum(1) - ew for w in a.hold(keep_w(z, n), kind)] for z in a.scores(X)])


def Tof(d, s):
    return float(d[..., s].sum(-1).mean() * 100 / nw(s))


def fastD(X, n, s=H2):
    ew, v = X.mean(1), []
    for z in a.scores(X):
        W = np.nan_to_num(keep_w(z, n))
        v += [((W[d][np.maximum(l, 0)] * X).sum(1) - ew)[s].sum() for d, l in zip(a.SCH["week"], a.LD["week"])]
    return float(np.mean(v)) * 100 / nw(s)


def weeks(d, s):
    return np.array([a.wk(x, s) for x in d.reshape(-1, T)])


def desc(d, s=H2):
    D = weeks(d, s)
    x = a.wk(d.reshape(-1, T).mean(0), s)
    srt = np.sort(D, 1)[:, ::-1]
    n = D.shape[1]
    return {"T": float(D.mean()), "win": float((D > 0).mean()), "win_worst": float((D > 0).mean(1).min()), "avg_path_win": f"{int((x > 0).sum())}/{n}",
            "wo_best1": float(srt[:, 1:].mean()), "wo_best2": float(srt[:, 2:].mean()), "wo_best3": float(srt[:, 3:].mean()),
            "wo_best3_worst3": float(srt[:, 3:-3].mean()) if n > 8 else None, "wo_worst2": float(srt[:, :-2].mean()),
            "avg_path_t": float(x.mean() / (x.std(ddof=1) / np.sqrt(n))), "avg_path_week_sd": float(x.std(ddof=1)),
            "median_week_avg_path": float(np.median(x)), "months": {m: float(d[..., s & (MONTH == m)].sum(-1).mean() * 100) for m in np.unique(MONTH[s])}}


def wbar(X, n):
    return np.mean([w for z in a.scores(X) for w in a.hold(keep_w(z, n), "week")], 0)


def n1(wb, X, s, perms):
    G = wb[s].T @ X[s] * 100 / nw(s)
    k = X.shape[1]
    base = X[s].mean(1).sum() * 100 / nw(s)
    return G[np.arange(k)[None], perms].sum(1) - base


def perms(kind, n, rng):
    if kind == "free":
        return np.array([rng.permutation(K) for _ in range(n)])
    out = []
    for _ in range(n):
        if kind == "pair":                               # 고르기 12개 이름만 섞고 매도 시각은 유지
            q = rng.permutation(12)
            out.append(np.stack([2 * q, 2 * q + 1], 1).ravel())
        else:
            g = NX.astype(int) if kind == "exit" else NX * 2 + np.array([m[0] == "E" for m in NM])
            p = np.arange(K)
            for u in np.unique(g):
                j = np.where(g == u)[0]
                p[j] = rng.permutation(j)
            out.append(p)
    return np.array(out)


def static(X, ix):
    k = np.ones(X.shape[1], bool)
    k[list(ix)] = False
    return X[:, k].mean(1) - X.mean(1)


def part_main():
    rng = np.random.default_rng(1)
    o, d6 = {}, drop_paths(R, 6)
    assert abs(Tof(d6, H2) - 0.209368057) < 1e-6
    ew = R.mean(1)
    # ① 뺀 방법별 기여: D의 차이 = Σ_뺀 방법 −(1/24+…)… = −(1/18)·Σ_뺀(r−ew)
    dw = np.zeros((T, K))
    for z in a.scores(R):
        for w in a.hold(keep_w(z, 6), "week"):
            dw += np.nan_to_num(w == 0) / 25
    con = {k: -(dw[s] * (R[s] - ew[s][:, None])).sum(0) / 18 * 100 / nw(s) for k, s in SEL.items() if k in ("H2", "N2w", "Q3", "Q4")}
    assert abs(con["H2"].sum() - Tof(d6, H2)) < 1e-9
    h1 = IDX <= "2026-06-30"
    ex = (R - ew[:, None])
    rk = lambda s: (-ex[s].sum(0)).argsort().argsort() + 1
    rh1, rq2, rh2 = rk(h1), rk(h1 & (IDX >= "2026-04-01")), rk(H2)
    order = np.argsort(-con["H2"])
    o["1_contrib"] = [{"method": NM[i], "contrib_H2": float(con["H2"][i]), "contrib_N2w": float(con["N2w"][i]), "dropped_share_H2": float(dw[H2, i].mean()), "dropped_share_Jul": float(dw[MONTH == "2026-07", i].mean()),
                       "rank_1to6": int(rh1[i]), "rank_Q2": int(rq2[i]), "rank_H2": int(rh2[i]), "excess_wk_H2": float(ex[H2, i].sum() * 100 / 26)} for i in order]
    o["1_dropped_NEXT_share"] = {"H2": float(dw[H2][:, NX].sum() / dw[H2].sum()), "H1_window": float(dw[SEL["H1"]][:, NX].sum() / dw[SEL["H1"]].sum())}
    loo = {}
    def red(ix):
        c = [i for i in range(K) if i not in ix]
        q = drop_paths(R[:, c], 6)
        q5 = drop_paths(R[:, c], len(c) // 4)
        return {"drop6": Tof(q, H2), "drop_quarter": Tof(q5, H2), "drop6_N2w": Tof(q, SEL["N2w"])}
    nmi = NM.index
    for lab, ix in {"E2N": ["E2|NEXT"], "S2N": ["S2|NEXT"], "E3N": ["E3|NEXT"], "E4N": ["E4|NEXT"], "S2N+E3N": ["S2|NEXT", "E3|NEXT"], "E2N+S2N": ["E2|NEXT", "S2|NEXT"], "E2N+S2N+E3N": ["E2|NEXT", "S2|NEXT", "E3|NEXT"],
                    "E2 두 칸": ["E2|NEXT", "E2|1000"]}.items():
        loo[lab] = red([nmi(x) for x in ix])
    one = [red([i])["drop6"] for i in range(K)]
    loo["하나씩 뺀 24개 범위"] = {"min": min(one), "min_method": NM[int(np.argmin(one))], "max": max(one)}
    r2 = [red(list(rng.permutation(K)[:2]))["drop6"] for _ in range(60)]
    loo["무작위 2개 뺀 60개"] = {"median": float(np.median(r2)), "p5": float(np.quantile(r2, .05)), "share_below_E2N+S2N": float((np.array(r2) < loo["E2N+S2N"]["drop6"]).mean())}
    for lab, ix in (("다음 날 시가 12칸", np.where(NX)[0]), ("24:00 매도 12칸", np.where(~NX)[0])):
        q = drop_paths(R[:, ix], 3)
        loo[lab + "만, 하위 3개"] = {k: Tof(q, SEL[k]) for k in ("H2", "N2w", "Q3", "Q4")}
    o["1_remove_from_menu"] = loo
    z0 = a.scores(R)
    st = {}
    fz = [np.argsort(z[S0])[:6] for z in z0]
    x = np.mean([static(R, f) for f in fz], 0)
    st["6/30까지 최근 L일 하위 6개 고정 제외(L평균)"] = {k: a.tstat(x, SEL[k]) for k in ("H2", "N2w", "Q3", "Q4")} | {"methods": {str(L): [NM[i] for i in f] for L, f in zip(LS, fz)}, "each": {str(L): a.tstat(static(R, f), H2) for L, f in zip(LS, fz)}}
    f = np.argsort(np.log1p(R[:S0 - 1]).sum(0))[:6]
    st["1/2~6/29 전체 하위 6개 고정 제외"] = {k: a.tstat(static(R, f), SEL[k]) for k in ("H2", "N2w", "Q3", "Q4")} | {"methods": [NM[i] for i in f]}
    f = np.argsort(ex[H2].sum(0))[:6]
    st["사후 하위 6개 제외(미리 알 수 없음)"] = {k: a.tstat(static(R, f), SEL[k]) for k in ("H2", "N2w", "Q3", "Q4")} | {"methods": [NM[i] for i in f]}
    st["다음 날 시가 매도 12칸 통째 제외"] = {k: a.tstat(static(R, np.where(NX)[0]), SEL[k]) for k in ("H2", "N2w", "Q3", "Q4", "H1")}
    o["1_static"] = st
    # ② 개수·L·요일
    g = {}
    for n in (1, 2, 3, 4, 6, 8, 9, 12, 15, 18, 23):
        d = drop_paths(R, n)
        wb = wbar(R, n)
        P = perms("free", 4000, np.random.default_rng(5))
        g[n] = {k: Tof(d, SEL[k]) for k in ("H2", "N2w", "Q3", "Q4")} | {"win": desc(d)["win"], "win_worst": desc(d)["win_worst"], "wo_best2": desc(d)["wo_best2"], "t": desc(d)["avg_path_t"], "N1pct": float((n1(wb, R, H2, P) < Tof(d, H2)).mean() * 100),
                "by_L": {str(L): Tof(d[i], H2) for i, L in enumerate(LS)}, "by_weekday": {w: Tof(d[:, i], H2) for i, w in enumerate("월화수목금")},
                "neg_cells": int((d[:, :, H2].sum(-1) < 0).sum())}
    o["2_grid"] = g
    o["2_D6_LxPhase"] = {str(L): [Tof(d6[i, p], H2) for p in range(5)] for i, L in enumerate(LS)}
    # ③
    o["3_D6"] = {"H2": desc(d6), "N2w": desc(d6, SEL["N2w"]), "Q4": desc(d6, SEL["Q4"])}
    xa = a.wk(d6.reshape(-1, T).mean(0), H2)
    wl = [str(IDX[H2][WEEK[H2] == u][0]) for u in np.unique(WEEK[H2])]
    o["3_weeks_avg_path"] = dict(zip(wl, xa.round(3).tolist()))
    sg = np.random.default_rng(2).choice([-1, 1], (20000, 26))
    o["3_signflip_p"] = float(((sg * xa).mean(1) >= xa.mean()).mean())
    rb = np.random.default_rng(3)
    bs = []
    for _ in range(5000):
        i = np.concatenate([np.arange(s, s + 3) % 26 for s in rb.integers(0, 26, 9)])[:26]
        bs.append(xa[i].mean())
    o["3_block_boot_CI90"] = np.quantile(bs, [.05, .95]).tolist()
    # R
    def rp(X):
        t = np.arange(T)
        e = X.mean(1)
        return np.array([[(np.nan_to_num(w) * X).sum(1) - e for w in a.onehot_weights(a.argbest(z, -1), "week", 1, X.shape[1])] for z in a.scores(X)])
    dr = rp(R)
    o["R"] = {"H2": desc(dr), "N2w": desc(dr, SEL["N2w"]), "Q3": Tof(dr, SEL["Q3"]), "Q4": Tof(dr, SEL["Q4"]), "H1": Tof(dr, SEL["H1"]), "by_L": {str(L): Tof(dr[i], H2) for i, L in enumerate(LS)}}
    wbR = np.mean([np.nan_to_num(w) for z in z0 for w in a.onehot_weights(a.argbest(z, -1), "week", 1, K)], 0)
    c = (wbR[H2] * ex[H2]).sum(0) * 100 / 26
    o["R"]["contrib_top"] = {NM[i]: [float(c[i]), float(wbR[H2, i].mean())] for i in np.argsort(c)[:6]}
    o["R"]["removed"] = {l: Tof(rp(np.delete(R, [nmi(x) for x in ix], 1)), H2) for l, ix in {"E2N": ["E2|NEXT"], "E2N+S2N": ["E2|NEXT", "S2|NEXT"], "S2N+E3N": ["S2|NEXT", "E3|NEXT"], "E2N+S2N+E3N": ["E2|NEXT", "S2|NEXT", "E3|NEXT"]}.items()}
    xr = a.wk(dr.reshape(-1, T).mean(0), H2)
    o["R"]["wo_worst_weeks_avg_path"] = {str(n): float(np.sort(xr)[n:].mean()) for n in (1, 2, 3)}
    o["R"]["signflip_p"] = float(((sg * xr).mean(1) <= xr.mean()).mean())
    # ④ 이름 섞기 여러 방식, 크기 불변성
    wb = wbar(R, 6)
    f4 = {}
    for kd in ("free", "pair", "exit", "strata"):
        P = perms(kd, 10000, np.random.default_rng(7))
        for k in ("H2", "N2w", "H1"):
            v = n1(wb, R, SEL[k], P)
            t0 = Tof(d6, SEL[k])
            f4[f"{kd}|{k}"] = {"pct": float((v < t0).mean() * 100), "sd": float(v.std()), "z": float((t0 - v.mean()) / v.std())}
    P = perms("free", 10000, np.random.default_rng(7))
    wd = dw / 6                                          # 뺀 6개만 든 묶음
    tb = float((wd[H2] * ex[H2]).sum() * 100 / 26)
    v = n1(wd, R, H2, P)
    f4["뺀 6개만 들기"] = {"T": tb, "ratio_to_D": tb / Tof(d6, H2), "pct": float((v < tb).mean() * 100)}
    f4["한 경로에서 비교 상대와 겹치는 비중"] = 18 / 24
    f4["하루 추적오차 sd %p"] = float(np.mean([x[H2].std() for x in d6.reshape(-1, T)]) * 100)
    dabs = np.array([x + ew for x in d6.reshape(-1, T)])
    f4["누적 H2 %"] = {"D 평균": float(np.mean([a.cum(x[H2]) for x in dabs])), "EWM": a.cum(ew[H2]), "QQQ": a.cum(a.R0.QQQ.to_numpy()[H2]), "E1|NEXT": a.cum(R[H2, nmi("E1|NEXT")])}
    f4["1천만원 기준 원/주"] = Tof(d6, H2) / 100 * 1e7
    f4["80% 검정력에 필요한 주당 %p(한쪽 5%)"] = float(2.486 * xa.std(ddof=1) / np.sqrt(26))
    pk = pd.read_csv(os.path.join(a.RES, "picks.csv"))
    pk = pk[pk.entry >= "2026-07-01"]
    f4["하루 서로 다른 종목 수(24칸 전부)"] = float(pk.groupby("entry").ticker.nunique().mean())
    kp = a.hold(keep_w(z0[1], 6), "week")[0]
    st_ = pk.groupby(["entry", "method"]).ticker.apply(set).to_dict()
    f4["하루 서로 다른 종목 수(D, L10 월요일)"] = float(np.mean([len(set().union(*[st_.get((IDX[t], NM[i]), set()) for i in np.where(kp[t] > 0)[0]])) for t in np.where(H2)[0]]))
    o["4_size"] = f4
    # ⑤ 손으로 하는 판
    P1 = pd.read_csv(os.path.join(a.RES, "methods_p1.csv"), index_col=0)[NM].to_numpy()
    P0 = pd.read_csv(os.path.join(a.RES, "methods_p0.csv"), index_col=0)[NM].to_numpy()
    ev = lambda e: [i for i, m in enumerate(NM) if m[0] == "E" and m.endswith(e)]
    sc = lambda e: [i for i, m in enumerate(NM) if m[0] == "S" and m.endswith(e)]
    allp = np.array(list(itertools.permutations(range(6))))
    f5 = {}
    for lab, ix in (("저녁6|다음날 시가", ev("NEXT")), ("저녁6|24:00", ev("1000")), ("스캔6|다음날 시가", sc("NEXT")), ("스캔6|24:00", sc("1000"))):
        X = R[:, ix]
        for n in (1, 2, 3, 5):
            d = drop_paths(X, n)
            v = n1(wbar(X, n), X, H2, allp)
            pr = (P1 if "다음날" in lab else P0)[:, ix]
            q = desc(d)
            sh = [fastD(X[shuf(rng)], n) for _ in range(300)] if lab.startswith("저녁") and n < 3 else None
            f5[f"{lab}|하위 {n}개 빼기"] = {k: Tof(d, SEL[k]) for k in ("H2", "N2w", "Q3", "Q4", "H1")} | {k: q[k] for k in ("win", "win_worst", "wo_best2", "avg_path_t", "avg_path_win", "months")} | {"N1pct_720": float((v < q["T"] - 1e-12).mean() * 100),
                "N2pct_300": None if sh is None else float((np.array(sh) < q["T"]).mean() * 100), "practical_H2": Tof(drop_paths(X, n, pay=pr), H2), "cum": float(np.mean([a.cum((x + X.mean(1))[H2]) for x in d.reshape(-1, T)])), "ew_cum": a.cum(X.mean(1)[H2]),
                "cum_N2w": float(np.mean([a.cum((x + X.mean(1))[SEL["N2w"]]) for x in d.reshape(-1, T)])), "by_L": {str(L): Tof(d[i], H2) for i, L in enumerate(LS)}}
    # E2|NEXT를 저녁 메뉴에서 빼면
    ix = [i for i in ev("NEXT") if NM[i] != "E2|NEXT"]
    f5["저녁6|다음날 시가에서 E2 제외한 5개|하위 1개 빼기"] = {k: Tof(drop_paths(R[:, ix], 1), SEL[k]) for k in ("H2", "N2w", "Q3", "Q4")}
    o["5_hand"] = f5
    # ⑦ 1~6월
    f7 = {}
    for n in (3, 6, 9, 12):
        d = drop_paths(R, n)
        f7[f"D{n}|4/14~6/30"] = Tof(d, SEL["H1"])
    f7["D6 4/14~6/30"] = desc(d6, SEL["H1"])
    fl = {}
    for i, L in enumerate(LS):
        s = (np.arange(T) >= L + 6) & h1
        fl[str(L)] = {"from": IDX[s][0], "T": Tof(d6[i], s), "win": float((weeks(d6[i], s) > 0).mean())}
    f7["D6 L별 가능한 첫날~6/30"] = fl
    f7["저녁6|다음날|하위1"] = f5["저녁6|다음날 시가|하위 1개 빼기"]["H1"]
    P = perms("free", 10000, np.random.default_rng(8))
    f7["N1pct"] = {str(n): float((n1(wbar(R, n), R, SEL["H1"], P) < Tof(drop_paths(R, n), SEL["H1"])).mean() * 100) for n in (3, 6, 9, 12)}
    c1 = -(dw[SEL["H1"]] * ex[SEL["H1"]]).sum(0) / 18 * 100 / nw(SEL["H1"])
    f7["contrib_top"] = {NM[i]: float(c1[i]) for i in np.argsort(-c1)[:5]}
    f7["dropped_E2N_S2N_share"] = [float(dw[SEL["H1"], nmi(m)].mean()) for m in ("E2|NEXT", "S2|NEXT")]
    f7["R"] = desc(dr, SEL["H1"])
    o["7_H1"] = f7
    save(o)


def part_null(n):
    rng = np.random.default_rng(11)
    ns = (3, 6, 9, 12)
    real = {k: fastD(R, k) for k in ns}
    sh = {k: [] for k in ns}
    for _ in range(n):
        X = R[shuf(rng)]
        for k in ns:
            sh[k].append(fastD(X, k))
    save({"2_N2": {str(k): {"T": real[k], "pct": float((np.array(v) < real[k]).mean() * 100), "mean": float(np.mean(v)), "sd": float(np.std(v)), "n": n} for k, v in sh.items()}})


RL = ("A", "B", "Am", "Bm", "C", "H", "R", "Z", "A0", "D", "Dm", "F", "Fm")
qq = a.state_rule(R)[1]


def F_T(X, Z):
    """뒤처질 때만: L×위상×시작 한꺼번에"""
    ew, o = X.mean(1), {}
    k = X.shape[1]
    for r, kind in (("F", "week"), ("Fm", "month")):
        ds = np.zeros((T, len(a.SCH[kind])), bool)
        for p, d in enumerate(a.SCH[kind]):
            ds[d, p] = True
        ds[S0] = True
        cur = np.broadcast_to(np.arange(k), (len(Z), ds.shape[1], k)).copy()
        tot = 0.
        for s in range(S0, T):
            if ds[s].any():
                zz = np.array([z[s] for z in Z])
                b, m = zz.argmax(1), zz.mean(1)
                val = np.take_along_axis(zz, cur.reshape(len(Z), -1), 1).reshape(cur.shape)
                cur = np.where((val < m[:, None, None]) & ds[s][None, :, None], b[:, None, None], cur)
            if H2[s]:
                tot += X[s][cur].mean() - ew[s]
        o[r] = tot * 100 / nw(H2)
    return o


def Z_T(X):
    b = np.full(T, -1)
    for s in range(S0 - 6, T):
        q = np.arange(max(0, s - 127), s - 1)
        q = q[qq[q] == qq[s]]
        if len(q) >= 10:
            b[s] = X[q].mean(0).argmax()
    ew, t = X.mean(1), np.arange(T)
    v = []
    for d, l in zip(a.SCH["week"], a.LD["week"]):
        g = b[d][np.maximum(l, 0)]
        v.append(np.where(g >= 0, X[t, np.maximum(g, 0)] - ew, 0)[H2].sum())
    return np.mean(v) * 100 / nw(H2)


def allT(X):
    o = a.fast_T(X, ("A", "B", "Am", "Bm", "C"))
    Z = a.scores(X)
    ew, t = X.mean(1), np.arange(T)
    v = {r: [] for r in ("R", "A0", "H", "D", "Dm")}
    sig = X[IDX <= "2026-06-30"].std(0, ddof=1)
    for i, z in enumerate(Z):
        lo, hi = a.argbest(z, -1), a.argbest(z)
        wh, wd = np.nan_to_num(a.hedge(X, LS[i], sig)), np.nan_to_num(keep_w(z, 6))
        for d, l in zip(a.SCH["week"], a.LD["week"]):
            l = np.maximum(l, 0)
            v["R"].append((X[t, lo[d][l]] - ew)[H2].sum())
            g = hi[d][l]
            on = np.nan_to_num(z[d][l][t, g]) > 0
            v["A0"].append((X[t, g] * on - ew)[H2].sum())
            v["H"].append(((wh[d][l] * X).sum(1) - ew)[H2].sum())
            v["D"].append(((wd[d][l] * X).sum(1) - ew)[H2].sum())
        for d, l in zip(a.SCH["month"], a.LD["month"]):
            v["Dm"].append(((wd[d][np.maximum(l, 0)] * X).sum(1) - ew)[H2].sum())
    o.update({r: float(np.mean(x)) * 100 / nw(H2) for r, x in v.items()})
    o.update(F_T(X, Z))
    o["Z"] = Z_T(X)
    return np.array([o[r] for r in RL])


def part_rules(seed, n):
    rng = np.random.default_rng(seed)
    real = allT(R)
    S = {**json.load(open(os.path.join(a.RES, "summary.json"), encoding="utf-8"))["rules"], **json.load(open(os.path.join(a.RES, "add.json"), encoding="utf-8"))["rules"]}
    for r, v in zip(RL, real):
        assert abs(v - S[r]["H2"]["T"]) < 1e-6, (r, v, S[r]["H2"]["T"])
    np.save(os.path.join(os.environ["TEMP"], f"dropchk_{seed}.npy"), np.array([allT(R[shuf(rng)]) for _ in range(n)]))


def maxcorr(real, nul):
    """단계 없는 최소 p(Westfall–Young)와 표준화 최댓값 보정"""
    n = len(nul)
    m, s = nul.mean(0), nul.std(0)
    zr, zn = (real - m) / s, (nul - m) / s
    p1 = np.array([(1 + (nul[:, j] >= real[j]).sum()) / (n + 1) for j in range(nul.shape[1])])
    rk = nul.argsort(0).argsort(0)
    pn = ((n - rk) / n).min(1)
    j = int(np.argmin(p1))
    return {"best": RL[j], "p_single": dict(zip(RL, p1.round(4).tolist())), "p_corrected_minp": float((1 + (pn <= p1[j]).sum()) / (n + 1)), "best_z": RL[int(zr.argmax())], "p_corrected_maxz": float((1 + (zn.max(1) >= zr.max()).sum()) / (n + 1)),
            "p_corrected_rawT": float((1 + (nul.max(1) >= real.max()).sum()) / (n + 1)), "best_rawT": RL[int(real.argmax())], "D_maxz_p": float((1 + (zn.max(1) >= zr[RL.index("D")]).sum()) / (n + 1)), "n": n}


def part_final():
    fs = [os.path.join(os.environ["TEMP"], f"dropchk_{s}.npy") for s in (101, 102, 103, 104)]
    nul = np.concatenate([np.load(f) for f in fs if os.path.exists(f)])
    real = allT(R)
    lo = maxcorr(-real, -nul)
    o = {"rules": list(RL), "N2_주순서": maxcorr(real, nul), "N2_주순서_나쁜쪽": {k: lo[k] for k in ("best", "p_single", "p_corrected_minp", "p_corrected_maxz")}}
    W = a.rules(R, SIG)
    W["Z"] = a.state_rule(R)[0]
    W["D"], W["Dm"] = ([a.hold(keep_w(z, 6), k) for z in a.scores(R)] for k in ("week", "month"))
    W["F"], W["Fm"] = ad.f_weights(R, "week"), ad.f_weights(R, "month")
    wb = {r: np.mean([np.mean(p, 0) for p in W[r]], 0) for r in RL}
    for kd in ("free", "pair", "strata"):
        P = perms(kd, 10000, np.random.default_rng(21))
        nul1 = np.stack([n1(wb[r], R, H2, P) for r in RL], 1)
        o[f"N1_{kd}"] = maxcorr(real, nul1)
    # 주 재추출(평균 0으로 맞춤), 3주 묶음, 학생화 최댓값
    ew = R.mean(1)
    x = np.stack([a.wk(np.nansum(wb[r] * R, 1) - ew, H2) for r in RL], 1)
    t0 = x.mean(0) / (x.std(0, ddof=1) / np.sqrt(26))
    c = x - x.mean(0)
    rng = np.random.default_rng(31)
    tb = []
    for _ in range(10000):
        i = np.concatenate([np.arange(s, s + 3) % 26 for s in rng.integers(0, 26, 9)])[:26]
        y = c[i]
        tb.append(y.mean(0) / (y.std(0, ddof=1) / np.sqrt(26)))
    tb = np.array(tb)
    j = RL.index("D")
    o["주 재추출"] = {"t": dict(zip(RL, t0.round(2).tolist())), "D_single_p": float((tb[:, j] >= t0[j]).mean()), "D_corrected_p": float((tb.max(1) >= t0[j]).mean()), "R_single_p_low": float((tb[:, RL.index("R")] <= t0[RL.index("R")]).mean()),
                  "R_corrected_p_low": float((tb.min(1) <= t0[RL.index("R")]).mean())}
    save({"6_selection": o})
    for f in fs:
        if os.path.exists(f):
            os.remove(f)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "main":
        part_main()
    elif c == "null":
        part_null(int(sys.argv[2]))
    elif c == "rules":
        part_rules(int(sys.argv[2]), int(sys.argv[3]))
    else:
        part_final()
