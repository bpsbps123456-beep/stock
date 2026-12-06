"""계열 'mkt' 요약: 유망 기준 판정·h1 선택 상위 5의 h2·q4(선택편향 공개)."""
import json

import pandas as pd

import engine as E

df = pd.read_parquet(E.RESULTS / "screen_mkt.parquet")
L = pd.read_csv(E.RESULTS / "lift_mkt.csv")
crit = (L.median_h1 > 0) & (L.median_h2 > 0) & (L.median_q4 > 0) & (L.pos_h2 >= 0.55) & (L.n_h2 >= 8)
L["promising"] = crit
nm = ((L.median_h1 > 0).astype(int) + (L.median_h2 > 0) + (L.median_q4 > 0) + (L.pos_h2 >= 0.55) + (L.n_h2 >= 8))
L["n_pass"] = nm
pd.set_option("display.width", 250)
print(L.sort_values("median_h2", ascending=False).round(5).to_string(index=False))
s = df[(df.atom != "ALL") & df.k.isin([3, 4]) & (df.h1_n >= 20)].sort_values("h1_t", ascending=False).head(5)
cols = ["pair", "size", "mode", "red", "entry", "exec", "k", "atom", "exit", "h1_n", "h1_mean", "h1_t", "h2_n", "h2_mean", "q4_mean"]
print(s[cols].to_string(index=False))
out = {"promising": L[crit].to_dict("records"), "near": L[~crit & (nm == 4)].to_dict("records"),
       "h1_top5": s[cols].astype(object).to_dict("records")}
(E.RESULTS / "summary_mkt.json").write_text(json.dumps(out, ensure_ascii=False, default=str, indent=1), encoding="utf-8")
