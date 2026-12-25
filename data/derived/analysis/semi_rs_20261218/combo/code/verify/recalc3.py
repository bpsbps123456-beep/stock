"""3단계: 멤버 차이 원인, 11/27 종가, 9/14 순위 차이, 5분 단위 매도 시각, 뉴스 급등 비교. → results/verify/recalc_extra.json"""
import json, os, sys, collections
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.dont_write_bytecode = True
import recalc as R
J = R.J; out = {}; mem, C, O, X10, M0, M1 = R.load()
aw = pd.read_parquet(J("cache/alp1d_wide_raw.parquet")); sy = pd.read_csv(J("wide/inputs/symbols.csv")); print(sy[sy.symbol.isin(["ECHO", "SATS"])].to_string()); print(aw[aw.symbol.isin(["ECHO", "SATS"])].groupby("symbol").date.agg(["min", "max", "size"]))
nas = set(sy.loc[sy.src.isin(["nasdaq_active", "nasdaq_inactive"]), "symbol"])
ses = sorted(aw.loc[aw.symbol == "SPY", "date"]); ses = [x for x in ses if x >= "2025-11-01"]; aw = aw[aw.symbol.isin(nas) & (aw.date >= "2025-11-01")]
aw["dv"] = (aw.Volume * aw.VWAP.fillna(aw.Close)).where(aw.Volume > 0, 0.); v = aw.pivot(index="date", columns="symbol", values="dv").reindex(ses); cc = aw.pivot(index="date", columns="symbol", values="Close").reindex(ses)
med = v.fillna(0.).where(v.notna().cummax()).rolling(20, min_periods=1).median(); ok = (v > 0).rolling(5).sum() == 5
extra, miss, nd = collections.Counter(), collections.Counter(), 0; diff_h2 = {}
for t, x in mem.items():
    if t not in med.index or x["src"] != "engine": continue
    z = med.loc[t][ok.loc[t] & (cc.loc[t] >= 5)].dropna(); mine = {a for a, _ in sorted(z.items(), key=lambda a: (-a[1], a[0]))[:100]}
    e, m = mine - set(x["members"]), set(x["members"]) - mine; extra.update(e); miss.update(m); nd += bool(e)
    if e and x["entry"] >= "2026-07-01": diff_h2[t] = [sorted(e), sorted(m), [s for s in m if s in x["ranking"][:3]]]
out["멤버"] = {"다른 날": nd, "내게만 있음": extra.most_common(15), "원본에만 있음": miss.most_common(15), "7월 이후 다른 날": len(diff_h2), "그중 원본에만 있는 종목이 상위3": {t: v[2] for t, v in diff_h2.items() if v[2]}, "7월 이후 예": dict(list(diff_h2.items())[:6])}
b = pd.read_parquet(J("cache/exit/bars5m_ext.parquet"), columns=["symbol", "t", "o", "c", "v"]); b["d"] = b.t.dt.strftime("%Y-%m-%d"); b["m"] = b.t.dt.hour * 60 + b.t.dt.minute
q = b[b.d == "2026-11-27"]; a = pd.DataFrame({"12:55봉 종가": q[q.m == 775].set_index("symbol").c, "13:00봉 시가": q[q.m == 780].set_index("symbol").o, "15:55까지 마지막": q[q.m < 960].groupby("symbol").c.last()}); a["일봉"] = C.loc["2026-11-27"].reindex(a.index)
out["11/27 종가"] = {k: {"중앙 bp": round(float((a[k] / a["일봉"] - 1).abs().median() * 1e4), 2), "최대 bp": round(float((a[k] / a["일봉"] - 1).abs().max() * 1e4), 1)} for k in a.columns[:3]}
ent = [(e, s, int(M0.loc[e, s])) for t, x in mem.items() if (e := x["entry"]) >= "2026-07-01" for s in x["ranking"][:3] if M0.loc[e, s] > 0]; out["09:30 첫 봉 없는 진입"] = ent
pn = pd.read_parquet(J("cache/combo/panel.parquet")); rk = {t: g.sort_values("rank").ticker.tolist() for t, g in pn.groupby("t")}
out["9/14 s2"] = pn[(pn.t == "2026-09-14") & (pn["rank"] <= 5)][["ticker", "s2", "r_next", "r_1000"]].round(5).values.tolist()
P = R.build(mem, C, O, X10, rk); b1 = pd.concat([pd.read_parquet(J("cache/exit/bars1m_open.parquet"), columns=["symbol", "t", "c"])]); b1["d"] = b1.t.dt.strftime("%Y-%m-%d"); b1["m"] = b1.t.dt.hour * 60 + b1.t.dt.minute - 570
S = {}
for k in range(26, 37):
    x = b1[(b1.m >= 0) & (b1.m < k)].groupby(["d", "symbol"]).c.last().unstack(); w = R.rules(R.build(mem, C, O, x.combine_first(X10[X10.index < "2026-07-01"]).reindex(index=X10.index, columns=X10.columns), rk)); S[f"{9 + (30 + k) // 60}:{(30 + k) % 60:02d}"] = {n: [R.windows(w[n])[z] for z in ("7월 이후", "11월 이후")] for n in ("T1", "T3")}
out["1분 단위 매도 시각(7월 이후·11월 이후)"] = S
p = pn[pn.e >= "2026-07-01"].copy(); p["ex"] = p.r_next - p.groupby("e").r_next.transform("mean"); p = p[np.expm1(p.ret1) >= .05]; p["k"] = np.where(p.n_pos >= 1, "호재", np.where(p.n_news >= 1, "기타 기사", "없음"))
N = {}
for w, g in (("7~10월", p[p.e < "2026-11"]), ("11월 이후", p[p.e >= "2026-11"]), ("7월 이후", p)):
    d = g.groupby(["e", "k"]).ex.mean().unstack(); d["유"] = g[g.k != "없음"].groupby("e").ex.mean()
    for o_ in ("호재", "유"):
        z = (d["없음"] - d[o_]).dropna(); N[f"{w} 없음−{o_}"] = {"같은 날 짝": len(z), "%p": round(z.mean() * 100, 2), "t": round(z.mean() / z.std() * len(z) ** .5, 2)}
    N[f"{w} 종목평균"] = (g.groupby("k").ex.mean() * 100).round(2).to_dict()
out["뉴스 없는 급등 − 뉴스 있는 급등"] = N
json.dump(out, open(os.path.join(R.CB, "results/verify/recalc_extra.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str); print(json.dumps(out, ensure_ascii=False, indent=0, default=str))
