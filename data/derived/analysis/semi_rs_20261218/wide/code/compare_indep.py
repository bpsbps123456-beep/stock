"""독립 재구현(results/indep) 대 주 엔진(results/main) 상위 3 비교 → results/indep/compare_main.json.

두 결과를 다시 만든 뒤에 돌린다. 진입일마다 순위 순서 그대로의 상위 3, 같은 종목 S2 차이, 일수익 차이를 잰다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
UNIVERSES = ("U51", "U115", "N100", "N500", "NLIQ", "NALL")


def top3(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["rank"] <= 3].copy()
    df["entry_date"] = df["entry_date"].astype(str)
    return df


def compare(u: str) -> dict:
    a = top3(RES / "indep" / f"picks_{u}.csv")
    b = top3(RES / "main" / f"picks_{u}.csv")
    ga = a.sort_values(["entry_date", "rank"]).groupby("entry_date")["ticker"].apply(list)
    gb = b.sort_values(["entry_date", "rank"]).groupby("entry_date")["ticker"].apply(list)
    dates = sorted(set(ga.index) | set(gb.index))
    diffs, set_diffs = [], 0
    for d in dates:
        x, y = ga.get(d), gb.get(d)
        if x != y:
            same_set = x is not None and y is not None and set(x) == set(y)
            set_diffs += 0 if same_set else 1
            diffs.append({"entry_date": d, "indep": x, "main": y, "same_set": same_set})
    m = a.merge(b, on=["entry_date", "ticker"], suffixes=("_i", "_m"))
    ds2 = (m["S2_i"] - m["S2_m"]).abs()
    dret = (m["ret_i"] - m["ret_m"]).abs()
    return {
        "n_dates": len(dates),
        "n_ordered_diff": len(diffs),
        "n_set_diff": set_diffs,
        "max_abs_dS2_common": float(ds2.max()) if len(ds2) else None,
        "max_abs_dret_common": float(dret.max()) if len(dret) else None,
        "diffs": diffs[:20],
    }


def main() -> None:
    out = {
        "note": "indep vs main, 순서 있는 상위 3, 진입 2025-03-10..2026-12-17. compare_indep.py가 만든다.",
        "picks": {u: compare(u) for u in UNIVERSES},
    }
    (RES / "indep" / "compare_main.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for u, r in out["picks"].items():
        print(u, r["n_dates"], "ordered_diff", r["n_ordered_diff"], "set_diff", r["n_set_diff"],
              "maxdS2 %.2e" % r["max_abs_dS2_common"], "maxdret %.2e" % r["max_abs_dret_common"])


if __name__ == "__main__":
    main()
