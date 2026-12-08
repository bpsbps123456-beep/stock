"""순위 기울이기 — 비용 0% 본값으로 다시 쓴 표와 판정 (2026-12-08).

docs/desk_system.md §1: 연구·백테스트 본값은 거래비용 0%, 편도 0.1%·0.25%는 민감도 칸.
run.py·h2_view.py·nov_view.py는 10bp를 본값으로 냈다. 이 스크립트는 같은 엔진·변형·시드로 0bp 본값의
핵심표·판정(c1~c4)·순위 섞기·쏠림·하반기 안 전방·11월 이후를 한 번에 다시 낸다. 결과: results/zero_cost.json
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
E, S = RT.E, RT.S

E.C.WINDOWS.update({"H2A": ("2026-07-01", "2026-09-30"), "H2B": ("2026-10-01", "2026-12-07"),
                    "NOV": ("2026-11-01", "2026-12-07")})
COST = 0.0
WINS = ("Y26", "SEL", "CONF", "Q", "H2", "H2A", "H2B", "JUL", "OCTNOV", "NOV")


def main():
    book = RT.load_book()
    k0 = E.decision_days(book)
    days = book.days[k0:]
    panel = E.Panel(book)
    decs = E.rule_walk(book, k0, E.rankings(book, k0))
    ks = sorted(decs)
    dec_t = [k - k0 for k in ks]
    summ = json.load(open(os.path.join(RT.OUT, "summary.json"), encoding="utf-8"))

    tg, sims = {}, {}
    for name in RT.VARIANTS:
        tg[name], _ = RT.variant_targets(book, decs, name, 0.25)
        sims[name] = RT.sim(book, panel, tg[name], k0, COST)
    met = {n: {w: E.window_metrics(days, s, w) for w in WINS} for n, s in sims.items()}
    chk = max(abs(met[n]["Y26"]["ret"] - summ["variants"][n]["cap25"]["0bp"]["Y26"]["ret"]) for n in RT.VARIANTS)
    assert chk < 1e-12, chk

    cand = RT.CAND
    final = max(cand, key=lambda n: (met[n]["SEL"]["ret"], -cand.index(n)))
    cal = max(cand, key=lambda n: met[n]["SEL"]["ret"] / abs(met[n]["SEL"]["mdd"]))
    tilt_best = max([n for n in cand if n in RT.TILTS], key=lambda n: met[n]["SEL"]["ret"])
    rank = {w: sorted(RT.VARIANTS, key=lambda n: -met[n][w]["ret"]) for w in WINS}

    # 순위 섞기 0bp: Y26·SEL·CONF·Q·H2는 run.py가 이미 0bp로 냈다. NOV만 새로.
    shuffle = {n: {w: summ["shuffle_control"][n]["0bp"][w] for w in ("Y26", "SEL", "CONF", "Q", "H2")}
               for n in summ["shuffle_control"]}
    perms_by_seed = []
    for seed in range(RT.N_SEEDS):
        rng = np.random.default_rng(seed)
        perms_by_seed.append({k: rng.permutation(7) for k in ks})
    nk = len(panel.keys)
    for name in RT.TILTS:
        T = np.zeros((RT.N_SEEDS, len(ks), nk))
        with RT.stock_cap(0.25):
            for si, perms in enumerate(perms_by_seed):
                for j, k in enumerate(ks):
                    names, r, s, tw = RT.week_info(decs[k])
                    x = RT.raw_weights(name, r, s, tw, perms[k])
                    for key, val in S.project_caps(dict(zip(names, x)), book.sector).items():
                        T[si, j, panel.idx[key]] = val
        arr = RT.win_ret(days, RT.sim_batch(panel, k0, len(days), dec_t, T, COST), "NOV")
        real = met[name]["NOV"]["ret"]
        shuffle[name]["NOV"] = {"real": real, "percentile": RT.pct(real, arr), "shuffle_p50": float(np.median(arr))}

    conc = {}
    for name in dict.fromkeys(["EQ", "HLIN_a1", "LIN_a2", "GEO_g0.7", "TOP_k3", "SOFT_t1", "REV_a3", tilt_best]):
        conc[name] = {w: RT.concentration(book, panel, k0, days, dec_t, sims, name, "BASE", w, tg[name], tg["BASE"], COST)
                      for w in ("CONF", "H2", "NOV")}

    roll = {k: v for k, v in summ["rolling_forward"].items() if k.startswith("0bp")}
    h2a_pick = max(cand, key=lambda n: (met[n]["H2A"]["ret"], -cand.index(n)))

    c1 = met[final]["CONF"]["ret"] > met["BASE"]["CONF"]["ret"] and met[final]["Q"]["ret"] > met["BASE"]["Q"]["ret"]
    c2 = final in shuffle and shuffle[final]["CONF"]["percentile"] >= 90
    c3 = final in conc and conc[final]["CONF"]["excess_without_top3_weeks"] > 0 and conc[final]["CONF"]["excess_without_top_contributor"] > 0
    c4 = all(roll[f"0bp_trail{lb}m"]["H2"]["ret"] > roll[f"0bp_trail{lb}m"]["BASE_H2"]["ret"] for lb in (1, 3))
    label = "채택 후보" if (c1 and c2 and c3 and c4) else ("관찰 후보" if (c1 and c2) else "기각")

    out = {"cost_basis": "0bp (docs/desk_system.md §1)", "check_vs_summary_0bp": chk,
           "finalist": final, "sel_calmar_best": cal, "best_tilt_on_SEL": tilt_best,
           "verdict": {"c1": bool(c1), "c2": bool(c2), "c3": bool(c3), "c4": bool(c4), "label": label,
                       "max_CONF_shuffle_percentile": max(v["CONF"]["percentile"] for v in shuffle.values()),
                       "rolling": {k: {"H2": v["H2"]["ret"], "BASE_H2": v["BASE_H2"]["ret"]} for k, v in roll.items()}},
           "metrics": met, "rank": {w: {"BASE": rank[w].index("BASE") + 1, "top3": rank[w][:3]} for w in WINS},
           "shuffle": shuffle, "concentration": conc,
           "forward_in_h2": {"pick": h2a_pick, "pick_H2B": met[h2a_pick]["H2B"]["ret"], "BASE_H2B": met["BASE"]["H2B"]["ret"]},
           "switch_path_0bp": {n: {w: summ["switch_path"]["variants"][n]["0bp"][w]["ret"] for w in ("Y26", "CONF", "Q", "H2")}
                               for n in ("BASE", "EQ", "HLIN_a1", "LIN_a2", "TOP_k3", "SOFT_t1", "REV_a3")}}
    with open(os.path.join(RT.OUT, "zero_cost.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)

    print("finalist", final, "calmar", cal, "tilt_best", tilt_best, "verdict", out["verdict"])
    print("rank of BASE", {w: out["rank"][w]["BASE"] for w in WINS})
    show = ["BASE", "HLIN_a1", "EQ", "LIN_a2", "GEO_g0.7", "TOP_k3", "TOP_k1", "SOFT_t1", "GEO_g0.5", "REV_a3"]
    print("name       " + " ".join(f"{w:>7s}" for w in WINS) + "  Y26mdd")
    for n in show:
        print(f"{n:10s} " + " ".join(f"{100*met[n][w]['ret']:7.1f}" for w in WINS) + f"  {100*met[n]['Y26']['mdd']:6.1f}")
    for n in ("LIN_a2", "GEO_g0.7", "TOP_k3", "SOFT_t1", "HLIN_a1", "HGEO_g0.8", "TOP_k1", "GEO_g0.5"):
        print("shuffle", n, {w: round(shuffle[n][w]["percentile"], 1) for w in ("Y26", "SEL", "CONF", "Q", "H2", "NOV")})
    print("shuffle median > BASE: H2", sum(shuffle[n]["H2"]["shuffle_p50"] > met["BASE"]["H2"]["ret"] for n in RT.TILTS),
          "NOV", sum(shuffle[n]["NOV"]["shuffle_p50"] > met["BASE"]["NOV"]["ret"] for n in RT.TILTS), "/", len(RT.TILTS))
    for n, c in conc.items():
        for w, v in c.items():
            print(f"conc {n:9s} {w:4s} ex {100*v['excess']:+6.2f} t {v['weekly_diff_t'] or 0:+.2f} no3 {100*v['excess_without_top3_weeks']:+6.2f} "
                  f"top {v['top_contributor']} noTop {100*v['excess_without_top_contributor']:+6.2f}")
    print("H2A pick", out["forward_in_h2"])
    print("switch", json.dumps(out["switch_path_0bp"], default=lambda x: round(100 * x, 1)))
    print("rolling", out["verdict"]["rolling"])


if __name__ == "__main__":
    main()
