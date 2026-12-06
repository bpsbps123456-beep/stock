"""청산별 '아무 봉' 초과를 같은 시각 분포로 다시 잰다(2026-12-07, 청산·비용·체결 감사).
landscape_all 은 모든 봉 평균(시각 무가중)이라, 연속 음봉이 몰리는 시간대 차이가 초과에 섞인다. 여기서는 scan.baseline
(같은 시간대 한국시각 시 분포 가중)으로 CORE 60 base × k3·4 × 대표 청산의 초과를 잰다.
결과: ../results/exit_hourmatched.csv
사용: py exit_hourmatched.py
"""
import numpy as np
import pandas as pd

import engine as E
import scan as S

EXITS = ("C0", "C1", "C2", "K_NEXT", "K_END", "H3", "G|C1", "SL0TP5|C1", "SL0TP8|C2", "SL0TP12|C2",
         "SL5TP5|C1", "SL3TP3|C0", "SL5TP0|C1", "TR3|C1")


def main():
    rows = []
    for base in S.CORE:
        ev, R, _ = S.load(base)
        for k in (3, 4):
            m = ev["k"].to_numpy() == k
            sub = ev[m]
            if len(sub) < 20:
                continue
            for x in EXITS:
                si = E.EXIT_NAMES.index(x)
                r = R[m, si]
                bl = S.baseline(base, x, sub)
                row = dict(zip(("pair", "size", "mode", "red", "entry", "exec"), base), k=k, exit=x)
                for w in ("h1", "h2", "q4"):
                    wm = E.window_mask(sub["sd_entry"].to_numpy(), w) & ~np.isnan(r)
                    row[f"{w}_n"] = int(wm.sum())
                    row[f"{w}_mean"] = float(r[wm].mean()) if wm.any() else np.nan
                    row[f"{w}_base"] = bl[w]
                    row[f"{w}_ex"] = row[f"{w}_mean"] - bl[w]
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(E.RESULTS / "exit_hourmatched.csv", index=False, float_format="%.6g")
    g = df.groupby("exit")
    summ = pd.DataFrame({
        "cells": g.size(),
        "ex_med_h1": g["h1_ex"].median(), "ex_med_h2": g["h2_ex"].median(), "ex_med_q4": g["q4_ex"].median(),
        "ex_pos_h1": g["h1_ex"].apply(lambda s: (s > 0).mean()), "ex_pos_h2": g["h2_ex"].apply(lambda s: (s > 0).mean()),
        "ex_pos_q4": g["q4_ex"].apply(lambda s: (s > 0).mean()),
        "ex_pos_all3": g.apply(lambda q: ((q.h1_ex > 0) & (q.h2_ex > 0) & (q.q4_ex > 0)).mean()),
    }).sort_values("ex_med_h2", ascending=False)
    pd.set_option("display.width", 200)
    print(summ.round(5).to_string())
    print("\n-- 사용자 본안 40분·co·k3/4, C0·C1")
    f = df[(df["size"] == 40) & df["exit"].isin(["C0", "C1"])]
    print(f[["pair", "entry", "exec", "k", "exit", "h1_n", "h1_mean", "h1_ex", "h2_n", "h2_mean", "h2_ex", "q4_mean", "q4_ex"]]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    main()
