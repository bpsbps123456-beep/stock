"""완결성 비평: G9 봉 경계 해석별 재계산(읽기 전용, 새 파일만 씀).
코드 offsets_for = 2분 {0,1} × 3분 {0,1,2} 곱(최대 6가지). BRIEF §3 문구 '2분 이동 1개·3분 이동 2개 ... 경계 3가지'를
한 번에 하나만 옮기는 해석(기본 + 2분+1 + 3분+1 + 3분+2)으로도 잰다. 관문 7개 이상 통과한 후보만."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import finalists as F  # noqa: E402

g = pd.read_csv(HERE.parent / "results" / "gates.csv")
sel = g[g.passed >= 7]
out = []
for _, row in sel.iterrows():
    sp = F.spec_from_id(int(row["id"]))
    lo, hi = F.W["H2"] if row["split"] == "A" else F.W["Q4"]
    used = F.tfs_used(sp)
    cross = F.offsets_for(sp)
    single = [(0, 0, 0)] + ([(0, 1, 0)] if 2 in used else []) + ([(0, 0, 1), (0, 0, 2)] if 3 in used else [])
    res = {}
    for o in sorted(set(cross) | set(single)):
        st = F.wstats(F.sim(sp, offs=o, lo=lo, hi=hi))
        res[str(o)] = dict(n=int(st["n"]), cum=float(st["cum"]), mean=float(st["mean"]) if st["n"] else None)
    cum_cross = [res[str(o)]["cum"] for o in cross]
    cum_single = [res[str(o)]["cum"] for o in single]
    r = dict(split=row["split"], rank=int(row["rank"]), spec=row["spec"], passed=int(row["passed"]),
             gates_off_worst=float(row["off_worst"]), n_cross=len(cross), worst_cross=min(cum_cross), mean_cross=float(np.mean(cum_cross)),
             n_single=len(single), worst_single=min(cum_single), mean_single=float(np.mean(cum_single)),
             G9_cross=min(cum_cross) > 0, G9_single=min(cum_single) > 0, per_offset=res)
    out.append(r)
    print(r["split"], r["rank"], r["spec"], "cross", round(r["worst_cross"], 3), "single", round(r["worst_single"], 3), flush=True)
p = HERE.parent / "verify" / "completeness_g9.json"
json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("saved", p)
