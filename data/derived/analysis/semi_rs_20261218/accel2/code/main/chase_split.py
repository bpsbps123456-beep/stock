"""사후 점검(설명용, 판정 아님): 2일 상대수익 선두를 쫓을 때 가속 부호로 나누면 어떻게 되나.

사용자 질문(2026-12-18): "이미 너무 올라서 가속도에서는 늦은 종목을 따라붙으면 안 좋은 거지?"
독립 재구현(code/indep/run.py)의 build·signals·backtest를 그대로 쓴다. 점수만 바꾼다.
  - 추격: S0 W2(최근 2세션 60분봉 초과 로그수익 합) 상위 3
  - 감속 선두: 가속 S2 < 0인 종목 중 S0 W2 상위 3
  - 가속 선두: 가속 S2 > 0인 종목 중 S0 W2 상위 3
체결은 대표와 같다(t 종가 판단 → t+1 시가 → t+2 시가, 비용 0%). 이미 본 구간이라 탐색 4개를 더한 셈이다.
"""
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
A = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
sys.path.insert(0, os.path.join(A, "code", "indep"))
import run as I  # noqa: E402

PER = {2026: [("2026-05-08", "2026-12-17"), ("2026-10-01", "2026-12-17"), ("2026-11-02", "2026-12-17")],
       2025: [("2025-03-10", "2025-12-31")]}
out = {"note": __doc__.strip().splitlines()[0], "cost": "0%", "excess_pp_vs_EW": {}}
for year in (2026, 2025):
    D = I.build(year)
    S2, S0 = I.signals(D, "strict")
    V = {"가속 상위3(대표)": S2, "2일 상대수익 상위3(추격)": S0,
         "감속 선두(S2<0 중 2일 상위3)": np.where(S2 < 0, S0, np.nan),
         "가속 선두(S2>0 중 2일 상위3)": np.where(S2 > 0, S0, np.nan)}
    for name, sc in V.items():
        ret, _ = I.backtest(D, sc, S0)
        for a, b in PER[year]:
            out["excess_pp_vs_EW"].setdefault(name, {})[f"{a}~{b}"] = I.period(ret, a, b)["excess_pp"]
for k, v in out["excess_pp_vs_EW"].items():
    print(k, v)
with open(os.path.join(A, "results", "main", "chase_split.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, ensure_ascii=False, indent=1)
