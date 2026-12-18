"""3세대 선택편향 한 줄: 1세대 상위 방향 747개 격자에서 대표 설정(S2|60m|W2|K3|TOP)을 고른 셈으로 잰다.

1세대 analysis.py (5)와 같은 행렬(시가 체결, 51종목, 비용 0%)·같은 함수(gbrc/overfit.py)를 쓴다.
창: 발견 구간 7/1~12/17(1세대 'full'과 같음), 확인 구간 5/7~6/30, 2026 전체 5/7~12/17.
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../../../../.."))
sys.path.insert(0, ROOT)
from gbrc import overfit  # noqa: E402

F = os.path.abspath(os.path.join(HERE, "../../.."))
REP = "S2|60m|W2|K3|TOP"
WINDOWS = {"발견 7/1~12/17": ("2026-07-01", "2026-12-17"),
           "확인 5/7~6/30": ("2026-05-07", "2026-06-30"),
           "2026 전체 5/7~12/17": ("2026-05-07", "2026-12-17")}

m = pd.read_parquet(os.path.join(F, "results/engine/config_returns_u51_open.parquet"))
top = [c for c in m.columns if c.endswith("|TOP")]
assert len(top) == 747 and REP in top, len(top)
out = {"grid": "1세대 상위 방향 747개", "chosen": REP, "generation": 3, "windows": {}}
for name, (a, b) in WINDOWS.items():
    M = m.loc[a:b, top].to_numpy()
    out["windows"][name] = {"rows": int(M.shape[0]),
                            "line": overfit.report_line(M, top.index(REP), generation=3)}
    print(name, out["windows"][name])
with open(os.path.join(F, "accel2/results/main/overfit_line.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
