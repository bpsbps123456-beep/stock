"""덧붙임: 급등 수별 날, 11/24 제외, 손해가 난 시간대(장중/밤), 2026 상반기. robust.json에 더한다."""
import json
from robust_base import *
days, A, S, met = load(); x, rn, r10, rc = (A[k][:, :3] for k in ("x", "r_next", "r_1000", "r_dclose")); R = {}
E = np.mean([x >= h for h in TH], 0); T1 = (E * r10 + (1 - E) * rn).mean(1); base = rn.mean(1); on = A["on3"]; T3 = on * T1 + (1 - on) * base; S1 = ((1 - E) * rn).mean(1)
S["11월 이후, 11/24 제외"] = S["N2w"] & (days != "2026-11-24"); S["11월, 11/24 제외"] = S["11월"] & (days != "2026-11-24")
R["11/24 제외"] = {k: {n: round(cum(v[S[k]]), 1) for n, v in dict(탭=base, T1=T1, T3=T3, S1c=S1).items()} for k in S if "제외" in k}
i = list(days).index("2026-11-24"); R["11/24"] = [[A["ticker"][i, j], round(x[i, j] * 100, 1), round(r10[i, j] * 100, 2), round(rc[i, j] * 100, 2), round(rn[i, j] * 100, 2)] for j in range(3)]
u = x >= .06; n = u.sum(1); g = r10 - rn; tb = {}
for k in ("H2", "7~10월", "N2w"):
    for m in range(4):
        s = S[k] & (n == m); f = lambda M: round(float(g[s][M[s]].mean() * 100), 2) if M[s].any() else None
        tb[f"{k}|급등 {m}개"] = {"일수": int(s.sum()), "급등 (10:00−다음시가)%p": f(u), "비급등": f(~u), "차이 기여 합%p(6% 문턱)": round(float((u * g)[s].sum() / 3 * 100), 1)}
R["급등 수별"] = tb
seg = lambda a, b: (1 + b) / (1 + a) - 1
def tday(v): v = v[np.isfinite(v)]; return [round(float(v.mean() * 100), 2), round(float(v.mean() / v.std(ddof=1) * np.sqrt(len(v))), 2), len(v)]
sg = {}
for k in ("H2", "7~10월", "N2w", "11월", "12월"):
    M = np.where(u, 1., np.nan); q = lambda v: tday(np.nanmean(v * M, 1)[S[k]])
    sg[f"가속 상위 3|{k}"] = {"시가→10:00": q(r10), "10:00→종가": q(seg(r10, rc)), "종가→다음 시가": q(seg(rc, rn))}
p = pd.read_parquet(os.path.join(F, "cache/combo/panel.parquet")); p["x"] = np.expm1(p.ret1)
d = pd.read_parquet(os.path.join(F, "cache/adapt/bars1d.parquet")); d["e"] = d.t.dt.strftime("%Y-%m-%d"); d["rc"] = d.c / d.o - 1
p = p.merge(d[["symbol", "e", "rc"]].rename(columns={"symbol": "ticker"}), on=["ticker", "e"], how="left")
p["a"], p["b"], p["cc"] = p.r_1000, seg(p.r_1000, p.rc), seg(p.rc, p.r_next)
for z in ("a", "b", "cc"): p[z + "x"] = p[z] - p.groupby("e")[z].transform("mean")
for un, N in (("100종목", 100), ("가속 상위 20", 20)):
    for k in ("H2", "7~10월", "N2w", "11월", "12월"):
        h = p[(p["rank"] <= N) & (p.x >= .05) & (p.e >= W[k][0]) & (p.e <= W[k][1])].groupby("e")
        sg[f"{un} +5%↑, 100종목 평균 대비|{k}"] = {a: tday(h[z].mean().to_numpy()) for a, z in (("시가→10:00", "ax"), ("10:00→종가", "bx"), ("종가→다음 시가", "ccx"))}
R["손해 시간대[평균%,t,일수]"] = sg
h1 = p[(p["rank"] <= 3) & (p.e < "2026-07-01")].copy(); h1["E"] = np.mean([h1.x >= h for h in TH], 0)
o = h1.assign(t1=h1.E * h1.r_1000 + (1 - h1.E) * h1.r_next, s1=(1 - h1.E) * h1.r_next).groupby("e")[["r_next", "t1", "s1", "r_1000"]].mean()
R["2026 상반기(10:00 가격)"] = {"일수": len(o), "탭": round(cum(o.r_next), 1), "T1": round(cum(o.t1), 1), "S1c": round(cum(o.s1), 1), "모두 10:00": round(cum(o.r_1000), 1), "T1−탭 t": tday((o.t1 - o.r_next).to_numpy())}
f = OUT + "/robust.json"; J = json.load(open(f, encoding="utf-8")); J["8_덧붙임"] = R; json.dump(J, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for a, b in R.items():
    print("##", a)
    for c_, d_ in (b.items() if isinstance(b, dict) else enumerate(b)): print("  ", c_, json.dumps(d_, ensure_ascii=False))
