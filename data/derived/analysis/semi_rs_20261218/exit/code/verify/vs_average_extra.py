"""보조: 12/18 이후 실제 표본, 사전 변동성(직전 20세션)으로 맞춘 무작위, 40건 날짜, 겹치지 않는 창."""
import json, os, sys
import numpy as np, pandas as pd
X = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); RES = os.path.join(X, "results")
cum = lambda r, ax=-1: np.prod(1 + np.asarray(r, float), axis=ax) - 1
b = pd.read_parquet(os.path.join(X, "..", "cache", "exit", "bars1m_open.parquet"), columns=["symbol", "t", "o", "v"])
t = b.t.dt.tz_convert("America/New_York"); b["d"] = t.dt.strftime("%Y-%m-%d"); b["m"] = t.dt.hour * 60 + t.dt.minute
O = b[(b.m >= 570) & (b.m < 600) & (b.v > 0)].sort_values(["symbol", "d", "m"]).groupby(["symbol", "d"]).o.first().unstack("d")
R = O.shift(-1, axis=1) / O - 1; days = list(O.columns)          # R[e] = e 시가→다음 시가
mem = sorted(json.load(open(os.path.join(RES, "members_h2.json"), encoding="utf-8")).values(), key=lambda v: v["entry"])
out = {"late": []}
for v in mem:
    if "2026-12-18" <= v["entry"] <= "2026-12-23":
        out["late"].append([v["entry"], R[v["entry"]][v["ranking"][:3]].mean() * 100, R[v["entry"]][v["members"]].mean() * 100])
L = np.array([r[1:] for r in out["late"]]) / 100
for a, z, n in ((0, 3, "12/18-22"), (1, 4, "12/21-23"), (0, 4, "12/18-23")): out[n] = [cum(L[a:z, 0]) * 100, cum(L[a:z, 1]) * 100]
B = 5000; rng = np.random.default_rng(7); res = {}
for w, (a, z) in {"N2": ("2026-11-02", "2026-12-22"), "Q4": ("2026-10-01", "2026-12-22"), "PRE_from_0803": ("2026-08-03", "2026-10-30")}.items():
    vs = [v for v in mem if a <= v["entry"] <= z]; S = np.zeros((B, len(vs))); x, y, tier = [], [], []; miss = 0
    for j, v in enumerate(vs):
        i = days.index(v["entry"]); sd = R.iloc[:, max(0, i - 21):i - 1].std(axis=1, ddof=1)     # 결정일 시가까지 확정된 값만
        s = sd.reindex(v["members"]).to_numpy(); r = R[v["entry"]].reindex(v["members"]).to_numpy(); miss += int(np.isnan(s).sum())
        s = np.where(np.isnan(s), np.nanmedian(s), s); used = np.full((B, 3), -1); rk = s.argsort().argsort()
        for h, k in enumerate(v["ranking"][:3]):
            p = v["members"].index(k); tier.append(rk[p] + 1); near = np.argsort(np.abs(s - s[p])); near = near[near != p][:15]
            c = near[rng.random((B, 15)).argsort(1)]; used[:, h] = c[np.arange(B), (c[:, :, None] == used[:, None, :]).any(2).argmin(1)]
        S[:, j] = r[used].mean(1); x.append(r[[v["members"].index(k) for k in v["ranking"][:3]]].mean()); y.append(r.mean())
    c = cum(S); res[w] = {"n": len(vs), "top3": cum(x) * 100, "ew": cum(y) * 100, "median": float(np.median(c)) * 100, "pctile": float((c < cum(x)).mean() * 100),
                          "behind_ew": float((c <= cum(y)).mean() * 100), "pick_vol_rank_mean": float(np.mean(tier)), "missing_sd": miss}
out["trailing_vol_matched"] = res
sys.path.insert(0, os.path.abspath(os.path.join(X, "..", "..", "..", "..", "..")))
from desk import config
s = [d.date().isoformat() for d in config.market_calendar().sessions_in_range("2026-12-21", "2027-04-30")]
out["record40"] = {"entry": s[39], "exit": s[40]}
json.dump(out, open(os.path.join(RES, "verify", "vs_average_extra.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
