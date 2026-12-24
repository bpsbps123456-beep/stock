"""완결성 점검 3: 보고서 문장 확인 — 7~10월 뒤짐이 매도 시각과 무관한지, 손절·보유의 11월 이후 범위, 첫 1분 몫. 출력 ../../results/verify/complete_check3.json"""
import json, os
import numpy as np, pandas as pd
X = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); RES = os.path.join(X, "results")
R = pd.read_csv(os.path.join(RES, "daily.csv"), index_col=0).loc[:"2026-12-22"]; W = pd.read_csv(os.path.join(RES, "daily_ew.csv"), index_col=0).loc[:"2026-12-22"]
cum = lambda r: float((np.prod(1 + np.asarray(r, float)) - 1) * 100); out = {}
def nw(x, L=5):
    e = x - x.mean(); n = len(x); s = e @ e / n + sum(2 * (1 - j / (L + 1)) * (e[j:] @ e[:-j]) / n for j in range(1, L + 1)); return float(x.mean() / np.sqrt(s / n))
K = ["D1_0935", "D1_0945", "D1_1000", "PM_06", "D2_OPEN", "D2_0935", "D2_1000", "D2_1030"]
for nm, (a, b) in {"7~10월": ("2026-07-01", "2026-10-30"), "7~9월": ("2026-07-01", "2026-09-30"), "10월": ("2026-10-01", "2026-10-30")}.items():
    r, w = R.loc[a:b], W.loc[a:b]; out[nm] = {k: [round(cum(r[k]), 1), round(cum(w[k]), 1), round(cum(r[k]) - cum(w[k]), 1), round(nw((r[k] - w[k]).to_numpy()), 2)] for k in K}
n = R.loc["2026-11-02":]; base = cum(n.D2_OPEN)
out["N2 Δ 보유·손절"] = {k: round(cum(n[k]) - base, 1) for k in R.columns if k in ("H_2", "H_3", "H_5") or k.startswith(("SL", "TR")) or ("_SL" in k)}
out["첫 1분에 산 09:35 매도"] = {w: [round(cum(R.loc[a:b, "D1_0935"]), 1), round(cum(R.loc[a:b, "D1_0935|ent0931"]), 1)] for w, (a, b) in {"H2": ("2026-07-01", "2026-12-22"), "N2": ("2026-11-02", "2026-12-22"), "Q4": ("2026-10-01", "2026-12-22")}.items()}
json.dump(out, open(os.path.join(RES, "verify", "complete_check3.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in out.items(): print(k, v)
