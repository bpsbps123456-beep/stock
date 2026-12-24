"""완결성 점검: 담당 사이에 어긋난 값과 권고에 쓸 값을 원자료에서 따로 다시 계산한다(run.py를 부르지 않음). 비용 0%.
출력 ../../results/verify/complete_check.json"""
import json, os
import numpy as np, pandas as pd
X = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); RES = os.path.join(X, "results"); CA = os.path.join(X, "..", "cache")
WIN = {"H2": ("2026-07-01", "2026-12-22"), "N2": ("2026-11-02", "2026-12-22"), "Q3": ("2026-07-01", "2026-09-30"), "Q4": ("2026-10-01", "2026-12-22"),
       "10월": ("2026-10-01", "2026-10-31"), "11월": ("2026-11-01", "2026-11-30"), "12월": ("2026-12-01", "2026-12-22"), "23시간 거래 뒤(12/7~)": ("2026-12-07", "2026-12-22")}
cum = lambda r: (np.prod(1 + np.asarray(r, float)) - 1) * 100
def nw(x, L=5):
    x = np.asarray(x, float); e = x - x.mean(); n = len(x)
    s = e @ e / n + sum(2 * (1 - j / (L + 1)) * (e[j:] @ e[:-j]) / n for j in range(1, L + 1)); return x.mean() / np.sqrt(s / n)
def load(f, cols, syms=None):
    b = pd.read_parquet(os.path.join(CA, "exit", f), columns=["symbol", "t", "v"] + cols)
    if syms is not None: b = b[b.symbol.isin(syms)]
    b = b[b.v > 0]; t = b.t.dt.tz_convert("America/New_York"); b["d"] = t.dt.strftime("%Y-%m-%d"); b["m"] = t.dt.hour * 60 + t.dt.minute
    return b.sort_values(["symbol", "d", "m"])
mem = {v["entry"]: v for v in json.load(open(os.path.join(RES, "members_h2.json"), encoding="utf-8")).values()}
days = sorted(e for e in mem if e <= "2026-12-23")
b = load("bars1m_open.parquet", ["o", "c"]); b = b[(b.m >= 570) & (b.m < 605)]
O = b[b.m < 600].groupby(["symbol", "d"]).o.first().unstack("d")
pv = b.pivot(index=["symbol", "d"], columns="m", values="c").reindex(columns=range(570, 605)).ffill(axis=1)
C31, C35, C1000 = (pv[m].unstack("d") for m in (570, 574, 599))
al = list(O.columns); nx = {e: al[al.index(e) + 1] for e in days}
P = {e: mem[e]["ranking"][:3] for e in days}
# 프리장 창
syms = {s for v in P.values() for s in v}
f = load("bars5m_ext.parquet", ["c", "vw"], syms); f = f[(f.m >= 360) & (f.m < 570)]; f["pv"] = f.vw.fillna(f.c) * f.v; f["w"] = (f.m - 360) // 30
g = f.groupby(["symbol", "d", "w"])[["pv", "v"]].sum(); vw = (g.pv / g.v).unstack("w").reindex(columns=range(7))
def pm(s, d, k, mode):
    a = vw.loc[(s, d)].to_numpy() if (s, d) in vw.index else np.full(7, np.nan)
    for i in ([k] + [j for j in (4, 6) if j > k] if mode == "file" else range(k, 7)):
        if np.isfinite(a[i]): return a[i]
    return O.at[s, d]
rows = []
for e in days:
    n = nx[e]; p = P[e]; m = [s for s in mem[e]["members"]]; o = O[e].reindex(p); r = {"e": e}
    r["P0"] = (O[n].reindex(p) / o - 1).mean(); r["P1"] = (O[n].reindex(p) / C31[e].reindex(p) - 1).mean()
    r["D1_0935"] = (C35[e].reindex(p) / o - 1).mean(); r["D1_1000"] = (C1000[e].reindex(p) / o - 1).mean()
    r["D2_0935"] = (C35[n].reindex(p) / o - 1).mean() if e <= "2026-12-22" else np.nan; r["D2_1000"] = (C1000[n].reindex(p) / o - 1).mean() if e <= "2026-12-22" else np.nan
    for md in ("file", "next30"):
        for nm, k in (("PM_06", 0), ("PM_08", 4), ("PM_09", 6)): r[f"{nm}_{md}"] = np.mean([pm(s, n, k, md) / o[s] - 1 for s in p])
        r["P2_" + md] = np.mean([r[f"{x}_{md}"] for x in ("PM_06", "PM_08", "PM_09")])
    r["EW"] = (O[n].reindex(m) / O[e].reindex(m) - 1).mean(); fm = C31[e].reindex(m) / O[e].reindex(m) - 1
    r["fm_pick"], r["fm_ew"] = fm.reindex(p).mean(), fm.mean(); rows.append(r)
R = pd.DataFrame(rows).set_index("e"); A = R.loc[:"2026-12-22"]; out = {}
D = pd.read_csv(os.path.join(RES, "daily.csv"), index_col=0).loc[A.index]; E = pd.read_csv(os.path.join(RES, "daily_ew.csv"), index_col=0).loc[A.index]
mp = {"P0": "D2_OPEN", "P1": "D2_OPEN|ent0931", "D1_0935": "D1_0935", "D1_1000": "D1_1000", "D2_0935": "D2_0935", "D2_1000": "D2_1000", "PM_06_file": "PM_06", "PM_08_file": "PM_08", "PM_09_file": "PM_09"}
out["max_diff_vs_daily"] = {k: float((A[k] - D[v]).abs().max()) for k, v in mp.items()} | {"EW": float((A.EW - E.D2_OPEN).abs().max())}
sl = lambda w: A.loc[WIN[w][0]:WIN[w][1]]
out["cum"] = {w: {k: cum(sl(w)[k]) for k in ("P0", "P1", "P2_file", "P2_next30", "D1_0935", "D1_1000", "D2_0935", "D2_1000", "EW")} | {"n": len(sl(w))} for w in WIN}
def dif(a, c):
    o = {}
    for w in WIN:
        x = (sl(w)[a] - sl(w)[c]).to_numpy(); o[w] = {"mean_pp": x.mean() * 100, "sd_pp": x.std(ddof=1) * 100, "t": x.mean() / x.std(ddof=1) * np.sqrt(len(x)), "nw_t": nw(x), "n_for_t2": (2 * x.std(ddof=1) / x.mean()) ** 2, "wo3_pp": np.sort(x)[:-3].mean() * 100}
    return o
out["diff"] = {f"{a}-{c}": dif(a, c) for a, c in (("P2_file", "P1"), ("P2_next30", "P1"), ("P2_file", "P0"), ("P0", "P1"), ("D1_1000", "P1"), ("D1_1000", "P0"), ("D1_0935", "P0"), ("D2_0935", "P0"), ("D2_1000", "P0"), ("P0", "EW"), ("fm_pick", "fm_ew"))}
# 프리장 매도가를 x%p 불리하게 하면 P1과 같아지는 폭(누적 기준)
hc = {}
for w in ("H2", "N2", "Q3", "Q4"):
    q = sl(w); hc[w] = next((h / 1000 for h in range(0, 1000) if cum((1 + q.P2_file) * (1 - h / 1e5) - 1) <= cum(q.P1)), None)
out["P2_haircut_equal_P1_pct"] = hc
# 단일 시각 기준 1~4·6
def crit(col, ewcol):
    def dl(w, drop=0):
        x, y = np.log1p(sl(w)[col].to_numpy()), np.log1p(sl(w).P0.to_numpy()); k = np.argsort(-(x - y))[drop:]; return (np.exp(x[k].sum()) - np.exp(y[k].sum())) * 100
    e6 = {w: cum(sl(w)[col]) - cum(E.loc[WIN[w][0]:WIN[w][1], ewcol]) for w in ("H2", "N2")}
    return {**{w: dl(w) for w in ("H2", "N2", "Q3", "Q4")}, "H2_wo3": dl("H2", 3), "N2_wo1": dl("N2", 1), "excess": e6}
out["single_criteria"] = {"D2_1000": crit("D2_1000", "D2_1000"), "PM_06_file": crit("PM_06_file", "PM_06"), "PM_06_next30": crit("PM_06_next30", "PM_06"), "D2_0935": crit("D2_0935", "D2_0935"), "D1_0935": crit("D1_0935", "D1_0935"), "D1_1000": crit("D1_1000", "D1_1000")}
# 실시간 2건의 백분위: 문턱 -0.995 대 실제 값
live = cum(A.P0[-2:]) - cum(A.EW[-2:]); led = [json.loads(l) for l in open(os.path.join(X, "../../../desk/semi_accel/n100/paper_ledger.jsonl"), encoding="utf-8") if l.strip()]
out["live2"] = {"mine": [cum(A.P0[-2:]), cum(A.EW[-2:]), live], "ledger": [cum([l["ret"] for l in led]), cum([l["ew"] for l in led])], "ledger_n": len(led)}
z = R.loc["2026-12-21":"2026-12-23"]; out["live3_if_1223_scored"] = [cum(z.P0), cum(z.EW), cum(z.P0) - cum(z.EW)]
out["pctile2"] = {}
for w in ("H2", "N2"):
    x, y = sl(w).P0.to_numpy(), sl(w).EW.to_numpy(); d = np.array([cum(x[i:i + 2]) - cum(y[i:i + 2]) for i in range(len(x) - 1)])
    out["pctile2"][w] = {"behind": float((d < 0).mean()), "le_live": float((d <= live + 1e-9).mean()), "lt_-0.995": float((d < -.995).mean()), "n": len(d), "between": d[(d > live + 1e-9) & (d < -.995)].tolist()}
# 40건 점검: 다른 난수로 다시
rng = np.random.default_rng(99); out["review40"] = {}
for w in ("H2", "N2"):
    x, y = sl(w).P0.to_numpy(), sl(w).EW.to_numpy(); n = len(x); st = rng.integers(0, n, (20000, 8)); J = ((st[:, :, None] + np.arange(5)) % n).reshape(20000, 40)
    out["review40"][w] = float((np.prod(1 + x[J], 1) <= np.prod(1 + y[J], 1)).mean())
q = [e for e in A.index]; H = A; out["H2_wo_0803"] = cum(H.P0.drop("2026-08-03")) - cum(H.EW.drop("2026-08-03"))
# 첫 1분: 20일 변동성(+결정일 수익)이 가까운 10종목 대조, 일봉으로 따로(결정일 종가까지; 12/18 뒤는 12/18 값)
dd = pd.read_parquet(os.path.join(CA, "alp1d_wide.parquet"), columns=["symbol", "date", "Close"]); allm = {s for v in mem.values() for s in v["members"]}
cl = dd[(dd.date >= "2026-05-01") & dd.symbol.isin(allm)].pivot(index="date", columns="symbol", values="Close"); lr = np.log(cl).diff(); sd = lr.rolling(20, min_periods=15).std(); out["daily_last"] = cl.index[-1]
c1, c2, miss = [], [], 0
for e in A.index:
    i = cl.index.searchsorted(e) - 1; m = mem[e]["members"]; fm = C31[e].reindex(m) / O[e].reindex(m) - 1
    Z = pd.DataFrame({"a": sd.iloc[i].reindex(m), "b": lr.iloc[i].reindex(m)}); miss += int(Z.a.reindex(P[e]).isna().sum()); Z = (Z - Z.mean()) / Z.std(); Z = Z.fillna(0); o1, o2 = [], []
    for s in P[e]:
        c = Z.drop(P[e]); o1.append(fm[(c.a - Z.a[s]).abs().nsmallest(10).index].mean()); o2.append(fm[((c - Z.loc[s]) ** 2).sum(axis=1).nsmallest(10).index].mean())
    c1.append(fm[P[e]].mean() - np.mean(o1)); c2.append(fm[P[e]].mean() - np.mean(o2))
C = pd.DataFrame({"vol": c1, "vol+day": c2}, index=A.index); out["first_min_control"] = {w: {k: [C.loc[a:z, k].mean() * 100, nw(C.loc[a:z, k])] for k in C} for w, (a, z) in WIN.items() if w in ("H2", "N2", "Q3", "Q4")}; out["miss_vol_trades"] = miss
json.dump(out, open(os.path.join(RES, "verify", "complete_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
rd = lambda o: {k: rd(v) for k, v in o.items()} if isinstance(o, dict) else [rd(v) for v in o] if isinstance(o, list) else round(float(o), 3) if isinstance(o, (float, np.floating)) else o
for k, v in rd(out).items():
    print("##", k)
    if isinstance(v, dict): [print("  ", a, c) for a, c in v.items()]
    else: print("  ", v)
