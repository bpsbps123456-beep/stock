"""프리장 '거래 없음'이 실제 무거래인지, 봉이 안 찍힌 것인지 점검 + 09:35 매도 t값. 출력 ../../results/verify/missing_bars_check.json"""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); X = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, os.path.join(X, "code"))
import run as M
p = M.Px(); mem = json.load(open(os.path.join(M.RES, "members_h2.json"), encoding="utf-8"))
ent = {v["entry"]: v for v in mem.values() if v["entry"] <= "2026-12-22"}; days = sorted(ent); out = {}
b = np.isfinite(p.c5)
rows = []
for e in days:
    d = p.di[e] + 1
    for s in ent[e]["ranking"][:3]:
        i = p.si[s]
        for k, a in (("PM_06", 24), ("PM_08", 48), ("PM_09", 60)):
            if not b[i, d, a:a + 6].any():
                rows.append((k, p.days[d], s, int(b[i, d, :66].sum()), float(np.nansum(p.v5[i, d, :66])), bool(b[i, d - 1, a:a + 6].any()) if d else None, float(p.v5[i, d, 66])))
m = pd.DataFrame(rows, columns=["win", "day", "sym", "pre_bars", "pre_vol", "prev_day_had", "v0930"])
out["missing"] = {k: {"n": len(g), "syms": g.sym.value_counts().head(12).to_dict(), "days": g.day.value_counts().head(6).to_dict(), "median_pre_bars": float(g.pre_bars.median())} for k, g in m.groupby("win")}
print(m[m.win == "PM_08"].to_string()); print(m[m.win == "PM_09"].to_string())
ii = [p.si[s] for s in p.sym]; day_cov = b[:, :, 48:54].any(2).mean(0)
out["coverage_0800_by_day_low"] = sorted([(float(c), d) for c, d in zip(day_cov, p.days) if d >= "2026-07-01"])[:6]
R = pd.read_csv(os.path.join(M.RES, "daily.csv"), index_col=0).loc[days]
G = pd.read_csv(os.path.join(M.RES, "trades.csv")); G = G[G.entry <= "2026-12-22"]
for w in ("H2", "N2", "Q3", "Q4"):
    a, z = M.WINS[w]; q = R.loc[a:z]; g = G[(G.entry >= a) & (G.entry <= z)]
    d1 = pd.Series({e: 1 for e in q.index}); r1 = pd.Series([np.nanmean([p.C1[p.si[s], p.di[e], 0] / p.O[p.si[s], p.di[e]] - 1 for s in ent[e]["ranking"][:3]]) for e in q.index], index=q.index)
    x = np.log1p(q["D1_0935"]); y = np.log1p(q[M.BASE]) - np.log1p(q[M.BASE + "|ent0931"])
    out[w] = {"d1_0935_mean_pp": q["D1_0935"].mean() * 100, "t": M.nw_t(q["D1_0935"]), "t_from0931": M.nw_t(q["D1_0935|ent0931"]), "gap_mean_pp": g.gap.mean() * 100,
              "d1_0935_wo3": M.cum(np.sort(q["D1_0935"])[:-3]), "logloss_1min_by_month": y.groupby(y.index.str[:7]).sum().round(4).to_dict(), "logloss_total": y.sum(), "largest3_share": float(np.sort(y)[-3:].sum() / y.sum()),
              "worst_days": y.sort_values(ascending=False).head(3).round(4).to_dict()}
json.dump(out, open(os.path.join(X, "results", "verify", "missing_bars_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, ensure_ascii=False, default=float))
