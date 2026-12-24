"""결론 문장·코드 해석 점검(읽기 전용). 출력 ../../results/verify/critic.json. 실행: py -W ignore critic.py"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "2"
import json
import sys
import time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import adapt as a  # noqa: E402
import add as b  # noqa: E402

t00 = time.time()
R, T, K, NAMES, SEL, WEEK = a.R, a.T, a.K, a.NAMES, a.SEL, a.WEEK
ew = R.mean(1)
rng = np.random.default_rng(7)
nx = np.array([n.endswith("NEXT") for n in NAMES])
eve = np.array([n[0] == "E" for n in NAMES])
E1 = NAMES.index("E1|NEXT")
Z = a.scores(R)
S0 = b.S0
O = {}
wkT = lambda x, k: float(a.wk(x, SEL[k]).mean())
WN = ("H2", "N2w", "Q3", "Q4")


def paths(Ws, X=R):
    return np.array([np.nansum(w * X, 1) for p in Ws for w in p])


def summ(P, ref=ew):
    o = {}
    for k in WN:
        D = np.array([a.wk(x - ref, SEL[k]) for x in P])
        o[k] = {"T": float(D.mean()), "win": float((D > 0).mean()), "win_worst": float((D > 0).mean(1).min())}
    return o


# 1. 빈 칸(고르게 섞기로 채운 몫)이 판정 구간에 얼마나 있나
fill = {}
for r, kind, sl in (("A", "week", 1), ("B", "week", 4), ("Am", "month", 1), ("Bm", "month", 4)):
    v = []
    for z in Z:
        pk = a.argbest(z)
        v.append(float(np.mean([np.mean([np.where(l - j >= 0, pk[d][np.maximum(l - j, 0)], -1)[SEL["H2"]] < 0 for j in range(sl)]) for d, l in zip(a.SCH[kind], a.LD[kind])])))
    fill[r] = dict(zip(map(str, a.LS), v))
O["fill_share_H2"] = fill

# 2. F의 비교 기준과 7/1 즉시 교체
def f_var(X, bench_log_ew, at_s0, kind):
    r = []
    e = X.mean(1)
    zb = [q[:, 0] for q in a.scores(e[:, None])]
    for i, z in enumerate(a.scores(X)):
        for dec in a.SCH[kind]:
            cur = np.arange(K)
            ds = set(dec.tolist()) | ({S0} if at_s0 else set())
            x = np.zeros(T)
            for s in range(S0, T):
                if s in ds:
                    m = zb[i][s] if bench_log_ew else z[s].mean()
                    cur = np.where(z[s][cur] < m, z[s].argmax(), cur)
                x[s] = X[s, cur].mean()
            r.append(x)
    return np.array(r)
O["F_variants"] = {f"{kind}|기준={'고르게섞기수익' if g else '방법별로그평균(코드)'}|7/1즉시교체={bool(s)}": {k: wkT(f_var(R, g, s, kind).mean(0) - ew, k) for k in WN}
                   for kind in ("week", "month") for g in (0, 1) for s in (1, 0)}

# 3. D: 층 안 이름 섞기, 상시 기움/때, 고정 덜어내기, 손으로 되는 판, 층별 비중
st = np.array([("E" if n[0] == "E" else "S") + n.split("|")[1] for n in NAMES])
WD = [a.hold(b.drop_w(z), "week") for z in Z]
wD = np.mean([np.mean(p, 0) for p in WD], 0)
PD = paths(WD)
O["D"] = {"summary": summ(PD), "strata_pct": {}}
for k in ("H2", "N2w"):
    t0 = wkT(PD.mean(0) - ew, k)
    O["D"]["strata_pct"][k] = {"all": float((a.null_names(wD, R, SEL[k], 4000, rng) < t0).mean() * 100), "strata": float((a.null_names(wD, R, SEL[k], 4000, rng, st) < t0).mean() * 100),
                               "exit_only": float((a.null_names(wD, R, SEL[k], 4000, rng, nx.astype(int)) < t0).mean() * 100)}
fx = np.array([(b.drop_w(z)[S0] * R).sum(1) for z in Z])
O["D"]["6/30 하위 6개 고정 제외"] = summ(fx)
O["D"]["dropped_0630"] = {str(L): [NAMES[i] for i in np.where(b.drop_w(z)[S0] == 0)[0]] for L, z in zip(a.LS, Z)}
O["D"]["mean_weight_x24"] = {NAMES[i]: round(float(wD[SEL["H2"]].mean(0)[i] * 24), 2) for i in range(K)}
X = R[:, eve]
ze = a.scores(X)
W3 = [a.hold(b.drop_w(z), "week") for z in ze]
O["D"]["저녁12칸 하위3개 제외(저녁 고르게 섞기 대비)"] = summ(paths(W3, X), X.mean(1))
O["R_layer_share_NEXT_H2"] = float(np.mean([np.mean([w[SEL["H2"]][:, nx].sum(1).mean() for w in a.onehot_weights(a.argbest(z, -1), "week", 1, K)]) for z in Z]))
O["A_layer_share_NEXT_H2"] = float(np.mean([np.mean([w[SEL["H2"]][:, nx].sum(1).mean() for w in a.onehot_weights(a.argbest(z), "week", 1, K)]) for z in Z]))

# 4. 지금 규칙(E1|NEXT) 대비 — 사용자가 실제로 비교할 상대
tab = R[:, E1]
WA = [a.onehot_weights(a.argbest(z), "week", 1, K) for z in Z]
WB = [a.onehot_weights(a.argbest(z), "week", 4, K) for z in Z]
O["vs_tab"] = {"A": summ(paths(WA), tab), "B": summ(paths(WB), tab), "D": summ(PD, tab), "EWM": summ(ew[None], tab)}
# 지금 규칙이 하위 6개일 때 쉬기(그 주는 고르게 섞기/현금)
g = {}
for i, L in enumerate(a.LS):
    out6 = b.drop_w(Z[i])[:, E1] == 0
    P, share, nxt = [], [], []
    for d, l in zip(a.SCH["week"], a.LD["week"]):
        q = out6[d][np.maximum(l, 0)]
        P.append(np.where(q, 0, tab))
        share.append([q[SEL[k]].mean() for k in WN])
        nxt.append([(tab - ew)[SEL["H2"] & q].mean() * 100, (tab - ew)[SEL["H2"] & ~q].mean() * 100])
    g[str(L)] = {"out_share": dict(zip(WN, np.mean(share, 0).round(3).tolist())), "tab_excess_day_when_bottom6": float(np.mean([x[0] for x in nxt])), "tab_excess_day_otherwise": float(np.mean([x[1] for x in nxt])),
                 "pause_cash_vs_tab_T": {k: float(np.mean([wkT(p - tab, k) for p in P])) for k in WN}}
O["tab_pause"] = g

# 5. 2분기 → 7월 이후: 방법 성적이 뒤집혔나
i0 = int(np.where(a.R0.index >= "2026-03-30")[0][0])
Y = R - ew[:, None]
h1, h2 = np.arange(i0, S0), np.where(SEL["H2"])[0]
c0 = float(np.corrcoef(Y[h1].mean(0), Y[h2].mean(0))[0, 1])
all_ = np.arange(i0, T)
bl = [all_[i:i + 5] for i in range(0, len(all_), 5)]
def split(o):
    n = len(h1)
    return Y[o[:n]].mean(0), Y[o[n:]].mean(0)
cs, ds, ls = [], [], []
lay = lambda m1, m2: float((m2[~nx].mean() - m2[nx].mean()) - (m1[~nx].mean() - m1[nx].mean())) * 100
m1, m2 = split(all_)
for _ in range(4000):
    p, q = split(np.concatenate([bl[j] for j in rng.permutation(len(bl))]))
    cs.append(np.corrcoef(p, q)[0, 1]); ds.append(((p - q) ** 2).sum()); ls.append(lay(p, q))
ls = np.array(ls)
O["halfyear"] = {"corr_3/30-6/30_vs_H2": c0, "corr_pct": float((np.array(cs) < c0).mean() * 100), "sumsq_pct": float((np.array(ds) < ((m1 - m2) ** 2).sum()).mean() * 100),
                 "exit_layer_shift_day_pp": lay(m1, m2), "exit_layer_p_two_sided": float((np.abs(ls) >= abs(lay(m1, m2))).mean()),
                 "n_1000_above_menu": {"before": int((m1[~nx] > 0).sum()), "H2": int((m2[~nx] > 0).sum())}, "n_NEXT_above_menu": {"before": int((m1[nx] > 0).sum()), "H2": int((m2[nx] > 0).sum())}}
mo = a.MONTH
O["exit_layer_month_pp"] = {u: round(float((R[mo == u][:, ~nx].mean(1) - R[mo == u][:, nx].mean(1)).sum() * 100), 2) for u in np.unique(mo)}

# 6. N2를 7월 이후 묶음만 섞어서(앞 자료는 실제 그대로)
bh = [h2[i:i + 5] for i in range(0, len(h2), 5)]
real = {**a.fast_T(R, ("A", "B", "C")), "D": b.d_T(R)["D"]}
sh = {r: [] for r in real}
for _ in range(600):
    Q = R[np.concatenate([np.arange(S0)] + [bh[j] for j in rng.permutation(len(bh))] + [np.arange(h2[-1] + 1, T)])]
    z = {**a.fast_T(Q, ("A", "B", "C")), "D": b.d_T(Q)["D"]}
    for r in real:
        sh[r].append(z[r])
O["N2_only_H2_blocks"] = {r: {"T": real[r], "pct": float((np.array(v) < real[r]).mean() * 100), "null_mean": float(np.mean(v)), "sd": float(np.std(v)), "n": len(v)} for r, v in sh.items()}

# 7. 달 1위 → 다음 달 순위
M = np.array([np.prod(1 + R[mo == u], 0) for u in np.unique(mo)])
rk = np.array([(-x).argsort().argsort() + 1 for x in M])
nr = np.array([rk[i + 1][M[i].argmax()] for i in range(len(M) - 1)])
sd = np.sqrt((K * K - 1) / 12)
low = np.array([(rk[i + 1][rk[i] > 18] > 12).mean() for i in range(len(M) - 1)])
O["month_best_next"] = {"ranks": nr.tolist(), "Jul-Nov": float(nr[6:].mean()), "Jul-Nov 우연 95%폭": [12.5 - 1.96 * sd / 5 ** .5, 12.5 + 1.96 * sd / 5 ** .5], "Jan-Nov": float(nr.mean()),
                        "Jan-Nov 우연 p(한쪽)": float((rng.integers(1, K + 1, (200000, len(nr))).mean(1) <= nr.mean()).mean()), "하위6→다음달 하위절반": {"Jul-Nov": float(low[6:].mean()), "Jan-Nov": float(low.mean())}}

# 8. 평균 대비 폭(이름 섞기 sd로 본 80% 검출 크기, 주당 %p), 손이 가는 양
wA, wB = (np.mean([np.mean(p, 0) for p in W], 0) for W in (WA, WB))
O["detectable_80pct_week_pp"] = {n: float((1.96 + .84) * a.null_names(w, R, SEL["H2"], 2000, rng).std()) for n, w in (("A", wA), ("B", wB), ("D", wD))}
p = pd.read_csv(os.path.join(a.RES, "picks.csv"))
p = p[p.entry >= "2026-07-01"]
O["names_per_day"] = {"24개 전체": float(p.groupby("entry").ticker.nunique().mean()), "저녁 12칸": float(p[p.method.str[0] == "E"].groupby("entry").ticker.nunique().mean())}
bn = a.B0
O["EW100_exit"] = {k: {"EW_NEXT": wkT(bn.EW_NEXT.to_numpy() - ew, k), "EW_1000": wkT(bn.EW_1000.to_numpy() - ew, k), "반반": wkT((bn.EW_NEXT + bn.EW_1000).to_numpy() / 2 - ew, k)} for k in WN}

# 9. 파는 시각 층의 뒤집힘: 갈림 날짜를 고르지 않았을 때, 시장 방향을 뺐을 때, 따라가면
dl = (R[:, ~nx].mean(1) - R[:, nx].mean(1)) * 100
q = a.B0.QQQ.to_numpy() * 100
seg = {"1/2~3/27": np.arange(0, i0), "3/30~6/30": h1, "H2": h2, "11/2~": np.where(SEL["N2w"])[0]}
B1 = np.c_[np.ones(T), q]
co = np.linalg.lstsq(B1, dl, rcond=None)[0]
rs_ = dl - q * co[1]
def shuf(v, idx, f, n=4000):
    bb = [idx[i:i + 5] for i in range(0, len(idx), 5)]
    t0 = f(v[idx])
    return float((np.array([f(v[np.concatenate([bb[j] for j in rng.permutation(len(bb))])]) for _ in range(n)]) >= t0).mean())
def supT(v):
    c = np.cumsum(v - v.mean()); n = len(v); k = np.arange(20, n - 20)
    return np.max(np.abs(c[k - 1]) / np.sqrt(k * (n - k) / n))
half = lambda v: abs(v[len(h1):].mean() - v[:len(h1)].mean())
O["exit_layer"] = {"day_pp": {k: float(dl[i].mean()) for k, i in seg.items()}, "beta_QQQ": float(co[1]), "day_pp_ex_QQQ": {k: float(rs_[i].mean()) for k, i in seg.items()},
                   "p_3/30split": shuf(dl, all_, half), "p_3/30split_exQQQ": shuf(rs_, all_, half), "p_sup_any_split_fullyear": shuf(dl, np.arange(T), supT), "p_sup_exQQQ": shuf(rs_, np.arange(T), supT)}
def follow(v):
    c = np.r_[0, np.cumsum(v)]; r = []
    for L in a.LS:
        for d, l in zip(a.SCH["week"], a.LD["week"]):
            sg = np.array([np.sign(c[s - 1] - c[s - 1 - L]) if s > L else 0 for s in d])
            r.append(sg[np.maximum(l, 0)] * v / 2)
    return np.array(r)
FL = follow(dl)
O["exit_layer_follow_weekly"] = {k: {"T": float(np.mean([pd.Series(x[SEL[k]]).groupby(WEEK[SEL[k]]).sum().mean() for x in FL])), "always_1000": float(pd.Series(dl[SEL[k]] / 2).groupby(WEEK[SEL[k]]).sum().mean())} for k in WN}

# 10. '달마다 바뀌는가' 시험의 힘: 방법×달에 진짜 변화(하루 sd %p)를 더 넣고 95백분위를 넘는 비율(방법별 날짜 묶음을 섞은 자료 위)
Xh, gm = R[h2], a.MONTH[h2]
bb = [np.arange(i, min(i + 5, len(Xh))) for i in range(0, len(Xh), 5)]
mi = np.unique(gm, return_inverse=True)[1]
ind = np.eye(mi.max() + 1)[mi]
n_g = ind.sum(0)[:, None]
def spr(X):
    Zz = X - X.mean(1, keepdims=True)
    return (n_g * ((ind.T @ Zz) / n_g - Zz.mean(0)) ** 2).sum()
assert abs(spr(Xh) - b.spread(Xh, gm)) < 1e-9
perm = lambda: np.concatenate([bb[j] for j in rng.permutation(len(bb))])
pw = {}
for sd_ in (0., .1, .2, .3, .5):
    hit = 0
    for _ in range(150):
        X = Xh[perm()] + (rng.normal(0, sd_ / 100, (n_g.size, K)))[mi]
        hit += np.mean([spr(X[perm()]) < spr(X) for _ in range(150)]) >= .95
    pw[str(sd_)] = hit / 150
O["alive_power_H2_month"] = pw
O["seconds"] = time.time() - t00
json.dump(O, open(os.path.join(a.RES, "verify", "critic.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
def rd(o):
    return round(o, 3) if isinstance(o, float) else {k: rd(v) for k, v in o.items()} if isinstance(o, dict) else [rd(v) for v in o] if isinstance(o, list) else o
for k, v in O.items():
    print(k, json.dumps(rd(v), ensure_ascii=False))
