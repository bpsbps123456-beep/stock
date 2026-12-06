"""청산 규칙 분석(2026-12-07, 청산·비용·체결 감사). 필터 없는 지형(landscape.parquet)과 '아무 봉' 대조(landscape_all.parquet)로
청산 118개를 계열별로 비교한다. 사건 단위(겹침 허용) 평균이다. 지형은 DEFAULT_COSTS(실측 전 반 호가)로 계산됐다.

결과
  ../results/exit_analysis.csv        청산별 × 범위(ALL_k34 / CORE_k34 / CORE40_k34): 칸 중앙 h1·h2·q4 평균, 세 창 모두 +인 칸 비율,
                                      아무 봉 대비 초과(h1·h2·q4), kst−free 차이, 칸 안 h1→h2 순위 유지
  ../results/exit_c0c1_detail.csv     C0·C1(사용자 지정 청산)의 pair × size × entry × exec × k 칸 전부
  ../results/exit_best_consistent.csv CORE(24h·co·30/40/60) k3·4 에서 h1·h2·q4 평균 > 0 이고 h2 아무 봉 초과 > 0 인 칸
사용: py exit_analysis.py
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
W = ("h1", "h2", "q4", "y2026")


def family(x):
    if re.fullmatch(r"C\d", x):
        return x
    if re.fullmatch(r"H\d+", x):
        return "H"
    if x in ("K_END", "K_NEXT"):
        return x
    if x.startswith("G+SL"):
        return "G+SL"
    if "|" in x and not x.startswith(("SL", "TR")):
        return "SIG_" + x.split("|")[0]
    if x.startswith("TR"):
        return "TR"
    m = re.fullmatch(r"SL(\d+)TP(\d+)\|(C\d)", x)
    sl, tp = int(m.group(1)), int(m.group(2))
    kind = "SLTP" if sl and tp else ("SL" if sl else "TP")
    return f"{kind}|{m.group(3)}"


def main():
    d = pd.read_parquet(RES / "landscape.parquet")
    for c in ("pair", "mode", "red", "entry", "exec", "exit", "atom"):
        d[c] = d[c].astype(str)
    a = pd.read_parquet(RES / "landscape_all.parquet").drop_duplicates(["pair", "size", "mode", "exec", "window", "exit"])
    ap = a.pivot_table(index=["pair", "size", "mode", "exec", "exit"], columns="window", values="mean").reset_index()
    ap.columns = [c if c in ("pair", "size", "mode", "exec", "exit") else f"all_{c}" for c in ap.columns]
    d = d.merge(ap, on=["pair", "size", "mode", "exec", "exit"], how="left")
    for w in W:
        d[f"ex_{w}"] = d[f"{w}_mean"] - d[f"all_{w}"]
    d["fam"] = d["exit"].map(family)

    # kst − free (같은 pair size mode red entry k exit)
    key = ["pair", "size", "mode", "red", "entry", "k", "exit"]
    fr = d[d["exec"] == "free"].set_index(key)
    ks = d[d["exec"] == "kst"].set_index(key)
    j = ks[[f"{w}_mean" for w in W]].join(fr[[f"{w}_mean" for w in W]], lsuffix="_kst", rsuffix="_free", how="inner")
    for w in W:
        j[f"kd_{w}"] = j[f"{w}_mean_kst"] - j[f"{w}_mean_free"]
    j = j.reset_index()

    scopes = {
        "ALL_k34": (d["k"].isin([3, 4])),
        "CORE_k34": (d["k"].isin([3, 4]) & (d["mode"] == "24h") & (d["red"] == "co") & d["size"].isin([30, 40, 60])),
        "CORE40_k34": (d["k"].isin([3, 4]) & (d["mode"] == "24h") & (d["red"] == "co") & (d["size"] == 40)),
    }
    jscope = {
        "ALL_k34": j["k"].isin([3, 4]),
        "CORE_k34": j["k"].isin([3, 4]) & (j["mode"] == "24h") & (j["red"] == "co") & j["size"].isin([30, 40, 60]),
        "CORE40_k34": j["k"].isin([3, 4]) & (j["mode"] == "24h") & (j["red"] == "co") & (j["size"] == 40),
    }
    rows = []
    cell = ["pair", "size", "mode", "red", "entry", "exec", "k"]
    for sc, m in scopes.items():
        g0 = d[m & (d["h2_n"] >= 10) & (d["q4_n"] >= 5)]
        # 칸 안 청산 순위 유지: (base,k) 칸마다 118개 청산을 h1 평균으로 순위 → h2 순위와의 스피어만
        rk = g0.copy()
        rk["r1"] = rk.groupby(cell, observed=True)["h1_mean"].rank(pct=True)
        rk["r2"] = rk.groupby(cell, observed=True)["h2_mean"].rank(pct=True)
        rho = rk.groupby(cell, observed=True)[["r1", "r2"]].corr().unstack().iloc[:, 1]
        for x, g in g0.groupby("exit"):
            r = {"scope": sc, "exit": x, "family": family(x), "cells": len(g),
                 "n_h2_median": float(g["h2_n"].median())}
            for w in W:
                r[f"med_{w}"] = float(g[f"{w}_mean"].median())
                r[f"pos_{w}"] = float((g[f"{w}_mean"] > 0).mean())
            r["pos_h1_h2_q4"] = float(((g["h1_mean"] > 0) & (g["h2_mean"] > 0) & (g["q4_mean"] > 0)).mean())
            for w in ("h1", "h2", "q4", "y2026"):
                r[f"ex_med_{w}"] = float(g[f"ex_{w}"].median())
                r[f"ex_pos_{w}"] = float((g[f"ex_{w}"] > 0).mean())
            r["ex_pos_h1_h2_q4"] = float(((g["ex_h1"] > 0) & (g["ex_h2"] > 0) & (g["ex_q4"] > 0)).mean())
            jj = j[jscope[sc] & (j["exit"] == x)]
            for w in ("h2", "q4", "y2026"):
                r[f"kst_minus_free_{w}"] = float(jj[f"kd_{w}"].median()) if len(jj) else np.nan
            r["kst_pos_h2"] = float((jj["h2_mean_kst"] > 0).mean()) if len(jj) else np.nan
            r["h1h2_rank_rho_scope"] = float(rho.median())
            # 이 청산이 칸에서 h1 상위 10%였을 때 h2 순위(백분위) 중앙값
            top = rk[(rk["exit"] == x) & (rk["r1"] >= 0.9)]
            r["h2_pctrank_when_h1_top10"] = float(top["r2"].median()) if len(top) else np.nan
            r["h2_pctrank_median"] = float(rk.loc[rk["exit"] == x, "r2"].median())
            rows.append(r)
    out = pd.DataFrame(rows).sort_values(["scope", "med_h2"], ascending=[True, False])
    out.to_csv(RES / "exit_analysis.csv", index=False, float_format="%.6g")

    # C0·C1 상세
    cc = d[d["exit"].isin(["C0", "C1"])][cell + ["exit"] + [f"{w}_{s}" for w in W for s in ("n", "mean", "t")]
                                       + [f"all_{w}" for w in W] + [f"ex_{w}" for w in W]]
    cc.sort_values(["exit"] + cell).to_csv(RES / "exit_c0c1_detail.csv", index=False, float_format="%.6g")

    # 일관된 칸
    core = d[scopes["CORE_k34"] & (d["h1_n"] >= 20) & (d["h2_n"] >= 20) & (d["q4_n"] >= 10)]
    best = core[(core["h1_mean"] > 0) & (core["h2_mean"] > 0) & (core["q4_mean"] > 0) & (core["ex_h2"] > 0)
                & (core["ex_h1"] > 0) & (core["ex_q4"] > 0)].copy()
    best["min_t"] = best[["h1_t", "h2_t", "q4_t"]].min(axis=1)
    best = best.sort_values("min_t", ascending=False)
    best[cell + ["exit", "fam", "h1_n", "h1_mean", "h1_t", "h2_n", "h2_mean", "h2_t", "q4_n", "q4_mean", "q4_t",
                 "ex_h1", "ex_h2", "ex_q4", "min_t"]].to_csv(RES / "exit_best_consistent.csv", index=False, float_format="%.6g")
    print("best consistent cells:", len(best), "of", len(core))

    # 화면 요약
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    show = ["exit", "cells", "med_h1", "med_h2", "med_q4", "pos_h1_h2_q4", "ex_med_h1", "ex_med_h2", "ex_med_q4",
            "ex_pos_h2", "kst_minus_free_h2", "h2_pctrank_when_h1_top10"]
    for sc in scopes:
        o = out[out["scope"] == sc]
        fam = o.assign(fam=o["exit"].map(family)).groupby("fam")[show[2:]].median().sort_values("med_h2", ascending=False)
        print(f"\n== {sc}: 계열 중앙(청산 중앙의 중앙), 칸 h1→h2 순위 스피어만 중앙 {o['h1h2_rank_rho_scope'].iat[0]:.3f}")
        print(fam.round(5).to_string())
        print(o[o["exit"].isin(["C0", "C1", "C2", "C4", "K_END", "K_NEXT", "H3", "H6", "G|C1", "SL5TP5|C1", "SL3TP3|C0"])][show]
              .round(5).to_string(index=False))
    print("\n== 최상 일관 칸 상위 15")
    print(best[cell + ["exit", "h1_n", "h1_mean", "h2_mean", "q4_mean", "ex_h2", "min_t"]].head(15).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
