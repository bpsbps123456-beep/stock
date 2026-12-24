"""완결성 점검 2: 보고에 쓸 보정 숫자(우연히 통과할 확률, 위험 맞춘 비교, 반씩 굴리기, 무작위 3종목, QQQ 대비)를 다른 난수로 다시 잰다. 비용 0%. 출력 ../../results/verify/complete_check2.json"""
import json, os
import numpy as np, pandas as pd
X = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); RES = os.path.join(X, "results")
R = pd.read_csv(os.path.join(RES, "daily.csv"), index_col=0).loc[:"2026-12-22"]; W = pd.read_csv(os.path.join(RES, "daily_ew.csv"), index_col=0).loc[:"2026-12-22"]
S = json.load(open(os.path.join(RES, "summary.json"), encoding="utf-8")); names = [k for k in S["settings"] if k != "D2_OPEN"]
WIN = {"H2": ("2026-07-01", "2026-12-22"), "N2": ("2026-11-02", "2026-12-22"), "Q3": ("2026-07-01", "2026-09-30"), "Q4": ("2026-10-01", "2026-12-22")}
cum = lambda r: (np.prod(1 + np.asarray(r, float)) - 1) * 100
M = {w: np.asarray((R.index >= a) & (R.index <= z)) for w, (a, z) in WIN.items()}; out = {"n_settings": len(S["settings"])}
b = np.log1p(R.D2_OPEN.to_numpy()); D = np.log1p(R[names].to_numpy()) - b[:, None]
def crit(d):
    def dl(w, drop):
        x, y = d[M[w]], b[M[w]]; k = np.argsort(-x, axis=0)[drop:]
        return np.exp(np.take_along_axis(x, k, 0).sum(0) + y[k].sum(0)) - np.exp(y[k].sum(0))
    return dl("H2", 0) > 0, dl("N2", 0) > 0, dl("Q3", 0) > 0, dl("Q4", 0) > 0, dl("H2", 3) > 0, dl("N2", 1) > 0
c = np.array(crit(D)); ex = np.array([all(cum(R.loc[M[w], k]) > cum(W.loc[M[w], k]) for w in ("H2", "N2")) for k in names])
out["pass_1to4"] = [n for n, v in zip(names, c.all(0)) if v]; out["pass_1to4_6"] = [n for n, v in zip(names, c.all(0) & ex) if v]; out["four_windows_pos"] = [n for n, v in zip(names, c[:4].all(0)) if v]
rng = np.random.default_rng(4242); z = np.array([np.array(crit(D * np.repeat(rng.choice([-1., 1.], 25), 5)[:122, None])).all(0) for _ in range(2000)])
out["null_any_pass_5day"] = float(z.any(1).mean()); out["null_mean_count"] = float(z.sum(1).mean())
out["risk_matched_delta"] = {k: {w: cum(R.loc[m, k]) - cum(R.loc[m, "D2_OPEN"] * R.loc[m, k].std() / R.loc[m, "D2_OPEN"].std()) for w, m in M.items()} for k in ("D1_0935", "D1_1000")}
h = lambda x: ((np.prod(1 + x[0::2]) + np.prod(1 + x[1::2])) / 2 - 1) * 100
out["half"] = {w: {k: h(R.loc[m, k].to_numpy()) for k in ("D2_1000", "D2_OPEN")} for w, m in M.items()}
out["vs_QQQ"] = {w: [cum(R.loc[m, "D2_OPEN"]), cum(R.loc[m, "QQQ|D2_OPEN"]), cum(R.loc[m, "D2_OPEN"]) - cum(R.loc[m, "QQQ|D2_OPEN"])] for w, m in M.items()}
q = R.loc["2026-12-21":]; out["live2_QQQ"] = [cum(q.D2_OPEN), cum(q["QQQ|D2_OPEN"])]
# 무작위 3종목
o = pd.read_parquet(os.path.join(X, "..", "cache", "exit", "bars1m_open.parquet"), columns=["symbol", "t", "o", "v"]); t = o.t.dt.tz_convert("America/New_York"); o["d"] = t.dt.strftime("%Y-%m-%d"); mi = t.dt.hour * 60 + t.dt.minute
O = o[(o.v > 0) & (mi >= 570) & (mi < 600)].sort_values("t").groupby(["symbol", "d"]).o.first().unstack("d"); r = O.shift(-1, axis=1) / O - 1
mem = {v["entry"]: v for v in json.load(open(os.path.join(RES, "members_h2.json"), encoding="utf-8")).values()}
RM = np.array([r[e].reindex(mem[e]["members"]).to_numpy() for e in R.index]); B = 5000; pk = np.argpartition(rng.random((B,) + RM.shape), 3, axis=2)[:, :, :3]; RR = RM[np.arange(len(RM))[None, :, None], pk].mean(2)
M["7~10월"] = np.asarray(R.index <= "2026-10-30")
out["random3"] = {w: {"pctile": float((np.prod(1 + RR[:, m], 1) < np.prod(1 + R.D2_OPEN[m])).mean() * 100), "behind_ew": float((np.prod(1 + RR[:, m], 1) <= np.prod(1 + W.D2_OPEN[m])).mean() * 100)} for w, m in M.items()}
json.dump(out, open(os.path.join(RES, "verify", "complete_check2.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
for k, v in out.items(): print(k, v)
