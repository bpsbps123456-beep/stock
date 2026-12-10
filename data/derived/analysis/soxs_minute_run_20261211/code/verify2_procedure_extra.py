"""verify2_procedure.json 보탬: 분기별 SOXS·SOXL 보유 수익, 관문 상관을 반영한 조건부 연쇄 기대 통과 수.
사용: py verify2_procedure_extra.py (verify2_procedure.py 뒤)
"""
import json

import numpy as np
import pandas as pd

import engine as E
from verify2_procedure import QW

P = E.ROOT / "verify" / "verify2_procedure.json"
rec = json.load(open(P, encoding="utf-8"))

hold = {}
for sym in ("SOXS", "SOXL"):
    m = E.load_1m(sym)
    for q, (lo, hi) in QW.items():
        sel = np.flatnonzero((m["ns"] >= lo) & (m["ns"] < hi))
        hold[f"{sym}_{q}"] = float(m["c"][sel[-1]] / m["o"][sel[0]] - 1)
rec["hold_by_quarter"] = hold

g = pd.read_csv(E.RESULTS / "gates.csv")
gs = pd.read_csv(E.RESULTS / "gates_sens.csv")
g["score_key"] = g["split"]
allg = pd.concat([g, gs], ignore_index=True)
Gs = [f"G{i}" for i in range(1, 10)]


def chain(d):
    """P(G1) × Π P(Gk | G1): 확인 구간 부호 하나에 묶인 상관을 반영(나머지 사이 독립 가정)."""
    X = d[Gs].astype(float)
    p1 = X.G1.mean()
    if p1 == 0:
        return 0.0
    c = X.loc[X.G1 == 1, Gs[1:]].mean()
    return float(len(d) * p1 * c.prod())


rec["gate_chance"]["chain_given_G1"] = {"all160": chain(allg), "sum_by_key": float(sum(chain(d) for _, d in allg.groupby("score_key"))),
                                        "Bsplit80": chain(allg[allg.score_key.str.startswith("B")])}
json.dump(rec, open(P, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print(hold, rec["gate_chance"]["chain_given_G1"])
