"""7월 이후만 본 순위 기울이기 비교 (2026-12-08, 사용자 "7월 이후로만 비교해 봐요").

run.py와 같은 엔진·변형·비용(10bp)·상한(25%)을 그대로 쓰고, 평가 구간만 7/1 이후로 좁힌다.
  H2  = 07-01~12-07 (run.py와 같음)
  H2A = 07-01~09-30 (하반기 안에서 고르는 구간)
  H2B = 10-01~12-07 (하반기 안에서 확인하는 구간, 고르는 데 쓰지 않음)
순위 섞기 백분위·순위 IC·전환 경로·이동 전방의 H2 값은 run.py가 이미 summary.json에 낸 것을 읽는다.
결과: results/h2_view.json
"""
from __future__ import annotations

import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("rt_run", os.path.join(HERE, "run.py"))
RT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RT)
E = RT.E

E.C.WINDOWS["H2A"] = ("2026-07-01", "2026-09-30")
E.C.WINDOWS["H2B"] = ("2026-10-01", "2026-12-07")
COST = RT.COSTS["10bp"]
WINS = ("H2", "H2A", "H2B", "JUL", "OCTNOV", "REB")


def main():
    book = RT.load_book()
    k0 = E.decision_days(book)
    days = book.days[k0:]
    panel = E.Panel(book)
    decs = E.rule_walk(book, k0, E.rankings(book, k0))
    dec_t = [k - k0 for k in sorted(decs)]

    tg, sims = {}, {}
    for name in RT.VARIANTS:
        tg[name], _ = RT.variant_targets(book, decs, name, 0.25)
        sims[name] = RT.sim(book, panel, tg[name], k0, COST)
    met = {n: {w: E.window_metrics(days, s, w) for w in WINS} for n, s in sims.items()}

    # BASE와 run.py summary의 H2 값이 같은지(같은 엔진을 다시 돌렸는지) 확인
    summ = json.load(open(os.path.join(RT.OUT, "summary.json"), encoding="utf-8"))
    chk = max(abs(met[n]["H2"]["ret"] - summ["variants"][n]["cap25"]["10bp"]["H2"]["ret"]) for n in RT.VARIANTS)
    assert chk < 1e-12, chk

    # 하반기 안 전방: H2A 1위(수익·칼마, REV 제외 26개) → H2B
    cand = RT.CAND
    pick_ret = max(cand, key=lambda n: (met[n]["H2A"]["ret"], -cand.index(n)))
    pick_cal = max(cand, key=lambda n: (met[n]["H2A"]["ret"] / abs(met[n]["H2A"]["mdd"]) if met[n]["H2A"]["mdd"] < 0 else np.inf,
                                        -cand.index(n)))
    ranks_h2 = sorted(RT.VARIANTS, key=lambda n: -met[n]["H2"]["ret"])

    # 쏠림 점검(H2, H2B): run.py concentration 그대로
    conc = {}
    for name in dict.fromkeys(["EQ", "LIN_a2", "GEO_g0.7", "GEO_g0.5", "TOP_k3", "SOFT_t1", "HLIN_a1", "HGEO_g0.8",
                               "REV_a3", pick_ret, pick_cal]):
        if name == "BASE":
            continue
        conc[name] = {w: RT.concentration(book, panel, k0, days, dec_t, sims, name, "BASE", w, tg[name], tg["BASE"], COST)
                      for w in ("H2", "H2B")}

    sh = {n: {w: summ["shuffle_control"][n]["10bp"][w]["percentile"] for w in ("H2", "Q")}
          for n in summ["shuffle_control"]}
    sh_med_vs_base = {n: summ["shuffle_control"][n]["10bp"]["H2"]["shuffle_p50"] > met["BASE"]["H2"]["ret"] for n in sh}
    out = {
        "note": "7/1 이후만 본 비교. 10bp, 종목 상한 25%, USD 시가 체결·종가 평가. H2A로 고르고 H2B로 확인.",
        "windows": {w: E.C.WINDOWS[w] for w in WINS},
        "summary_h2_check_max_abs_diff": chk,
        "metrics": met,
        "h2_rank_order": ranks_h2,
        "base_h2_rank": ranks_h2.index("BASE") + 1,
        "forward_in_h2": {"pick_by_H2A_ret": pick_ret, "pick_by_H2A_calmar": pick_cal,
                          "pick_ret_H2B": met[pick_ret]["H2B"], "pick_cal_H2B": met[pick_cal]["H2B"],
                          "BASE_H2B": met["BASE"]["H2B"],
                          "BASE_H2A_rank": sorted(cand, key=lambda n: -met[n]["H2A"]["ret"]).index("BASE") + 1,
                          "BASE_H2B_rank": sorted(cand, key=lambda n: -met[n]["H2B"]["ret"]).index("BASE") + 1,
                          "n_candidates": len(cand)},
        "shuffle_percentile_H2_Q": sh,
        "shuffle_median_beats_BASE_H2": sh_med_vs_base,
        "rank_diagnostic_H2": summ["rank_diagnostic"]["H2"],
        "rolling_forward_H2": {k: {"H2": v["H2"], "BASE_H2": v["BASE_H2"]} for k, v in summ["rolling_forward"].items()
                               if k.startswith("10bp")},
        "switch_path_H2": {n: summ["switch_path"]["variants"][n]["10bp"]["H2"] for n in summ["switch_path"]["variants"]},
        "concentration": conc,
    }
    with open(os.path.join(RT.OUT, "h2_view.json"), "w", encoding="utf-8") as f:
        json.dump(RT.clean(out) if hasattr(RT, "clean") else out, f, ensure_ascii=False, indent=1, default=float)

    print("BASE H2 rank", out["base_h2_rank"], "/", len(ranks_h2))
    print(f"{'name':11s} {'H2':>6s} {'mdd':>6s} {'7-9월':>6s} {'10월~':>6s} {'JUL':>6s} {'OCTNOV':>6s} {'REB':>6s} {'섞기H2':>6s}")
    for n in ranks_h2:
        x = met[n]
        p = sh.get(n, {}).get("H2")
        print(f"{n:11s} {100*x['H2']['ret']:6.1f} {100*x['H2']['mdd']:6.1f} {100*x['H2A']['ret']:6.1f} {100*x['H2B']['ret']:6.1f} "
              f"{100*x['JUL']['ret']:6.1f} {100*x['OCTNOV']['ret']:6.1f} {100*x['REB']['ret']:6.1f} {'' if p is None else f'{p:6.1f}'}")
    print("forward", json.dumps(out["forward_in_h2"], ensure_ascii=False, default=float))
    print("shuffle median > BASE (H2):", sum(sh_med_vs_base.values()), "/", len(sh_med_vs_base))
    print("rank IC H2", json.dumps(out["rank_diagnostic_H2"], default=float))
    print("rolling", json.dumps(out["rolling_forward_H2"], default=float))
    for n, c in conc.items():
        for w, v in c.items():
            print(f"conc {n:10s} {w:4s} excess {100*v['excess']:+.2f} t {v['weekly_diff_t'] or 0:+.2f} win {100*v['win_week_share']:.0f}% "
                  f"no-top3 {100*v['excess_without_top3_weeks']:+.2f} top {v['top_contributor']} no-top {100*v['excess_without_top_contributor']:+.2f} "
                  f"top3wk {v['top3_weeks']}")


if __name__ == "__main__":
    main()
