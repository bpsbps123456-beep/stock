"""11월 이후만 본 순위 기울이기 비교 (2026-12-08, 사용자 "11월 이후로만 보면 어때?").

run.py와 같은 엔진·변형·비용(10bp)·상한(25%). 평가 구간만 NOV = 11-02~12-07(첫 세션~마지막 세션)로 좁힌다.
순위 섞기 대조(시드 200, run.py와 같은 순열 생성)도 이 구간으로 다시 잰다. 실제 주문 경로는 equity.csv의
전환 경로 곡선(BASE·EQ·HLIN_a1)과 SOXX 100일선 게이트로 확인한다.
결과: results/nov_view.json
"""
from __future__ import annotations

import importlib.util
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("rt_run", os.path.join(HERE, "run.py"))
RT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RT)
E, S = RT.E, RT.S

E.C.WINDOWS["NOV"] = ("2026-11-01", "2026-12-07")
COST = RT.COSTS["10bp"]


def main():
    book = RT.load_book()
    k0 = E.decision_days(book)
    days = book.days[k0:]
    panel = E.Panel(book)
    decs = E.rule_walk(book, k0, E.rankings(book, k0))
    ks = sorted(decs)
    dec_t = [k - k0 for k in ks]

    tg, sims = {}, {}
    for name in RT.VARIANTS:
        tg[name], _ = RT.variant_targets(book, decs, name, 0.25)
        sims[name] = RT.sim(book, panel, tg[name], k0, COST)
    met = {n: E.window_metrics(days, s, "NOV") for n, s in sims.items()}
    order = sorted(RT.VARIANTS, key=lambda n: -met[n]["ret"])

    # 순위 섞기(NOV): run.py와 같은 시드·순열
    perms_by_seed = []
    for seed in range(RT.N_SEEDS):
        rng = np.random.default_rng(seed)
        perms_by_seed.append({k: rng.permutation(7) for k in ks})
    nk = len(panel.keys)
    shuffle = {}
    for name in RT.TILTS:
        T = np.zeros((RT.N_SEEDS, len(ks), nk))
        with RT.stock_cap(0.25):
            for si, perms in enumerate(perms_by_seed):
                for j, k in enumerate(ks):
                    names, r, s, tw = RT.week_info(decs[k])
                    x = RT.raw_weights(name, r, s, tw, perms[k])
                    for key, val in S.project_caps(dict(zip(names, x)), book.sector).items():
                        T[si, j, panel.idx[key]] = val
        cl = RT.sim_batch(panel, k0, len(days), dec_t, T, COST)
        arr = RT.win_ret(days, cl, "NOV")
        shuffle[name] = {"real": met[name]["ret"], "percentile": RT.pct(met[name]["ret"], arr),
                         "shuffle_p50": float(np.median(arr))}
    # 섞기 시뮬레이터가 run.py summary(Y26)와 같은지: NOV 실제 값은 engine.simulate 값이므로 대조만 기록
    base_nov = met["BASE"]["ret"]
    shuffle_med_beats_base = sum(v["shuffle_p50"] > base_nov for v in shuffle.values())

    conc = {n: RT.concentration(book, panel, k0, days, dec_t, sims, n, "BASE", "NOV", tg[n], tg["BASE"], COST)
            for n in ("EQ", "TOP_k3", "GEO_g0.7", "LIN_a2", "SOFT_t1", "HLIN_a1", "REV_a3", order[0])}

    # 순위별 다음 주 수익(11월 결정, 완결 주만)
    rr = pd.read_csv(os.path.join(RT.OUT, "rank_returns.csv"))
    x = rr[(rr.decision_session >= "2026-11-01") & (~rr.partial)]
    by = x.groupby("rank_in7")["next_ret"].mean()
    from scipy import stats
    ics = [stats.spearmanr(g["score"], g["next_ret"]).statistic for _, g in x.groupby("decision_session")]

    # 실제 주문 경로: SOXX 100일선 게이트와 전환 곡선
    eq = pd.read_csv(os.path.join(RT.OUT, "equity.csv"), index_col=0)
    nov = [d for d in days if d >= "2026-11-01"]
    i0 = days.index(nov[0])
    sw = {c.replace("switch_", "").replace("_close_10bp", ""): float(eq[c].iloc[-1] / eq[c].iloc[i0 - 1] - 1)
          for c in eq.columns if c.startswith("switch_")}
    gate = RT.SP.soxx_gate(book, k0)
    gate_on_nov = int(np.asarray(gate[0] if isinstance(gate, tuple) else gate)[i0:].sum())

    out = {"window": E.C.WINDOWS["NOV"], "sessions": len(nov), "first": nov[0], "last": nov[-1],
           "decisions_in_window": [decs[k]["day"] for k in ks if decs[k]["day"] >= "2026-11-01"],
           "metrics": met, "order": order, "base_rank": order.index("BASE") + 1,
           "shuffle": shuffle, "shuffle_median_beats_BASE": shuffle_med_beats_base, "n_tilts": len(shuffle),
           "concentration": conc,
           "rank_next_ret_nov": {int(k): float(v) for k, v in by.items()}, "rank_ic_nov": [float(v) for v in ics],
           "switch_path_nov": sw, "soxx_gate_on_sessions_nov": gate_on_nov}
    with open(os.path.join(RT.OUT, "nov_view.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)

    print("sessions", len(nov), nov[0], nov[-1], "decisions", out["decisions_in_window"])
    print("BASE rank", out["base_rank"], "/", len(order))
    for n in order:
        p = shuffle.get(n, {}).get("percentile")
        print(f"{n:11s} {100*met[n]['ret']:6.1f} mdd {100*met[n]['mdd']:6.1f} {'' if p is None else f'shuf {p:5.1f}'}")
    print("shuffle median > BASE", shuffle_med_beats_base, "/", len(shuffle))
    for n, v in conc.items():
        print(f"conc {n:10s} excess {100*v['excess']:+.2f} t {v['weekly_diff_t'] or 0:+.2f} win {100*v['win_week_share']:.0f}% "
              f"no-top3 {100*v['excess_without_top3_weeks']:+.2f} top {v['top_contributor']} no-top {100*v['excess_without_top_contributor']:+.2f} "
              f"top3wk {v['top3_weeks']} diffs {[round(100*d,2) for d in v['top3_diffs']]} n_weeks {v['n_weeks']}")
    print("rank next ret", {k: round(100 * v, 2) for k, v in out["rank_next_ret_nov"].items()}, "IC", [round(v, 2) for v in ics])
    print("switch NOV", {k: round(100 * v, 2) for k, v in sw.items()}, "gate on sessions", gate_on_nov)


if __name__ == "__main__":
    main()
