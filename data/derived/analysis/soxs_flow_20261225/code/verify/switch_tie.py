"""쉬기 건당 10건이 갈린 세션의 동시 청산과 12월에 규칙들이 같은 쪽이었는지 본다."""
import json
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parents[2]
s = pd.read_csv(R / "results/switch_side.csv", index_col=0)
c = pd.read_csv(R / "results/closes.csv", index_col=0)
d = pd.read_csv(R / "results/trades.csv")
q = d[(d.case == "lag1") & (d.world == "S") & (d.exit > 0)]
out = {"tie": []}
for day in s.index:
    t = c.close_ns.iloc[c.index.get_loc(day) - 1]
    m = [q[q.exit <= t].sort_values(["exit", "plan"], ascending=[True, a], kind="stable") for a in (True, False)]
    v = [x.ret.tail(10).mean() for x in m]
    if len(m[0]) >= 10 and (v[0] <= 0) != (v[1] <= 0):
        out["tie"].append(dict(day=day, 저장된쪽=int(s.loc[day, "쉬기 건당 10건"]), 평균=v,
                               경계=m[0].tail(11).head(3)[["rule", "entry_kst", "exit_kst", "ret"]].to_dict("records")))
x = s[s.index >= "2026-12-01"]
out["dec_sides"] = {k: "".join(map(str, x[k])) for k in x}
out["dec_days"] = list(x.index)
(R / "results/verify/switch_tie.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
