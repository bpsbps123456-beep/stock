"""forward_check.py 결과를 날짜별로 묶어 다시 잰다(같은 날 급락주는 함께 움직여 사건 단위 t가 부풀려진다).

날마다 그날 신호 평균 → 날 평균의 평균·t(날 수 기준), 왕복 비용 0.2%를 뺀 값, 가장 좋은 날 3개를 뺀 값.
    py data/derived/analysis/premarket_shock/code/forward_by_day.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parent.parent / "results"
COST = 0.2
COLS = {"hold15_ret": "바닥 15분", "hold15_stop_ret": "바닥 15분+손절", "open_ret": "시가", "t1000_ret": "10:00"}


def by_day(df: pd.DataFrame, col: str) -> dict:
    x = df.dropna(subset=[col]).groupby("day")[col].mean()
    if len(x) < 3:
        return {"days": int(len(x))}
    t = float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))
    top3 = x.sort_values(ascending=False).index[:3]
    rest = x.drop(top3)
    return {"days": int(len(x)), "day_mean": round(float(x.mean()), 3), "day_t": round(t, 2),
            "after_cost": round(float(x.mean()) - COST, 3), "up_days": int((x > 0).sum()),
            "best3": {d: round(float(x[d]), 2) for d in top3}, "without_best3": round(float(rest.mean()), 3)}


def main() -> dict:
    df = pd.read_csv(RES / "forward_check_20261208.csv")
    out = {}
    for name, sub in {"전체 10/9~12/7": df, "앞 10/9~11/6": df[df.day <= "2026-11-06"],
                      "뒤 11/9~12/7": df[df.day >= "2026-11-09"]}.items():
        out[name] = {label: by_day(sub, col) for col, label in COLS.items()}
    (RES / "forward_by_day_20261208.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1))
