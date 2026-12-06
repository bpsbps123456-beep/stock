"""반 호가 민감도(2026-12-07, 청산·비용·체결 감사). 지형(landscape)은 DEFAULT_COSTS 로 계산됐다. 같은 엔진을
실측 반 호가(results/costs_measured.json)와 실측 2배로 이 프로세스 안에서만 바꿔(engine.load_costs 대체, 파일 수정 없음)
FOCUS40(24h·co·40분 20 base) × k3·4 × 대표 청산의 창별 평균을 다시 잰다. results/costs.json 은 만들지 않는다.
결과: ../results/cost_sensitivity.csv
사용: py cost_sensitivity.py
"""
import json

import numpy as np
import pandas as pd

import engine as E
import scan as S

EXITS = ("C0", "C1", "C2", "K_NEXT", "K_END", "H3", "G|C1", "SL0TP5|C1", "SL5TP5|C1", "SL3TP3|C0")


def run(label, costs):
    E.load_costs = lambda: costs  # noqa: E731  (이 프로세스 안에서만)
    E.exec_arrays.cache_clear()
    rows = []
    for base in S.FOCUS40:
        ev, R, _ = E.exit_matrix(*base)
        sd = ev["sd_entry"].to_numpy()
        for k in (3, 4):
            km = ev["k"].to_numpy() == k
            for x in EXITS:
                r = R[:, E.EXIT_NAMES.index(x)]
                row = dict(zip(("pair", "size", "mode", "red", "entry", "exec"), base), k=k, exit=x, costs=label)
                for w in ("h1", "h2", "q4"):
                    m = km & E.window_mask(sd, w) & ~np.isnan(r)
                    row[f"{w}_n"] = int(m.sum())
                    row[f"{w}_mean"] = float(r[m].mean()) if m.any() else np.nan
                rows.append(row)
    return rows


def main():
    meas = json.loads((E.RESULTS / "costs_measured.json").read_text(encoding="utf-8"))["half_spread"]
    dbl = {s: {p: 2 * v for p, v in d.items()} for s, d in meas.items()}
    default = E.DEFAULT_COSTS
    rows = run("default", default) + run("measured", meas) + run("measured_x2", dbl)
    df = pd.DataFrame(rows)
    df.to_csv(E.RESULTS / "cost_sensitivity.csv", index=False, float_format="%.6g")
    key = ["pair", "size", "mode", "red", "entry", "exec", "k", "exit"]
    p = df.pivot_table(index=key, columns="costs", values=["h1_mean", "h2_mean", "q4_mean"])
    out = {}
    for w in ("h1", "h2", "q4"):
        out[f"measured_minus_default_{w}"] = float((p[(f"{w}_mean", "measured")] - p[(f"{w}_mean", "default")]).median())
        out[f"x2_minus_measured_{w}"] = float((p[(f"{w}_mean", "measured_x2")] - p[(f"{w}_mean", "measured")]).median())
    print(json.dumps(out, indent=1))
    by = df.groupby(["costs", "pair"])[["h1_mean", "h2_mean", "q4_mean"]].median().round(5)
    print(by.to_string())
    print(df[df["exit"].isin(["C0", "C1"])].groupby(["costs", "exit"])[["h1_mean", "h2_mean", "q4_mean"]].median().round(5))


if __name__ == "__main__":
    main()
