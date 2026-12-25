"""4단계: 급등 종목의 10:00 뒤 손해를 장중(10:00→마감)과 밤사이(마감→다음 시가)로 나눔. → results/verify/recalc_legs.json"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
import recalc as R
mem, C, O, X10, *_ = R.load(); pn = pd.read_parquet(R.J("cache/combo/panel.parquet")); P = R.build(mem, C, O, X10, {t: g.sort_values("rank").ticker.tolist() for t, g in pn.groupby("t")})
P = P[P.e >= "2026-07-01"].copy(); ce = np.array([C.loc[e, s] / O.loc[e, s] for e, s in zip(P.e, P.ticker)])
P["10:00까지"] = P.r_1000; P["10:00→마감"] = ce / (1 + P.r_1000) - 1; P["마감→다음 시가"] = (1 + P.r_next) / ce - 1; L = ["10:00까지", "10:00→마감", "마감→다음 시가"]; out = {}
for nm, k in (("상위3", 3), ("상위20", 20), ("100종목", 999)):
    for w, a, b in (("7~10월", "2026-07", "2026-11"), ("11월 이후", "2026-11", "2027")):
        g = P[(P.e >= a) & (P.e < b)]; x = g[L] - g.groupby("e")[L].transform("mean"); m = (g["rank"] <= k) & (g.ret1 >= .05)
        out[f"{nm}|{w}"] = {"건": int(m.sum()), "그대로%": (g.loc[m, L].mean() * 100).round(2).to_dict(), "100종목 대비%": (x[m].mean() * 100).round(2).to_dict()}
json.dump(out, open(os.path.join(R.CB, "results/verify/recalc_legs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1); print(json.dumps(out, ensure_ascii=False, indent=0))
