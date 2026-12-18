"""민감도 칸 전용: 대표 설정에 편도 스프레드 0.1%·0.25%를 물린 초과수익(본값은 0%).

독립 재구현의 종목 목록(results/indep/picks_<연도>.csv)으로 날마다 바뀐 종목 비율 f를 재고,
그날 수익에서 2·f·c를 뺀다(전날과 같은 종목은 시가에 팔고 다시 사지 않는다고 본다). EW는 비용 없이 둔다.
"""
import json
import os

import numpy as np
import pandas as pd

A = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
REP = "S2|60m|W2|K3|TOP"
WINDOWS = {"2026": {"5/8~6/30": ("2026-05-08", "2026-06-30"), "11/2~12/17": ("2026-11-02", "2026-12-17"),
                    "7/1~12/17": ("2026-07-01", "2026-12-17")},
           "2025": {"3/10~12/31": ("2025-03-10", "2025-12-31")}}


def cum(x):
    return float(np.prod(1 + np.asarray(x)) - 1)


out = {"rule": __doc__.strip().splitlines()[2], "windows": {}}
for year, wins in WINDOWS.items():
    ret = pd.read_parquet(os.path.join(A, f"results/indep/returns_{year}.parquet"))
    ret.index = pd.to_datetime(ret.index)
    pk = pd.read_csv(os.path.join(A, f"results/indep/picks_{year}.csv"), parse_dates=["entry_date"])
    pk = pk[pk["held"]]
    sets = pk.groupby("entry_date")["ticker"].apply(frozenset).reindex(ret.index, fill_value=frozenset())
    prev, turn = frozenset(), []
    for s in sets:
        k = max(len(s), len(prev), 1)
        turn.append(len(s - prev) / k if s else (1.0 if prev else 0.0))
        prev = s
    turn = pd.Series(turn, index=ret.index)
    for name, (a, b) in wins.items():
        r, ew, f = ret.loc[a:b, REP], ret.loc[a:b, "EW"], turn.loc[a:b]
        row = {"days": int(len(r)), "mean_turnover": round(float(f.mean()), 3)}
        for c in (0.0, 0.001, 0.0025):
            row[f"excess_pp_c{c * 100:g}%"] = round((cum(r - 2 * f * c) - cum(ew)) * 100, 2)
        out["windows"][f"{year} {name}"] = row
        print(year, name, row)
with open(os.path.join(A, "results/main/spread_sens.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
