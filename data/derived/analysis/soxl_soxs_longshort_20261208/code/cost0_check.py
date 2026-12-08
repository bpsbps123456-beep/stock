"""비용 0% 본값 재판정(AGENTS.md 연구 보고 규칙 '거래 조건': 비용 본값 0%, 스프레드는 민감도 칸으로만).

protocol.md §1 은 연속 음봉 숏 엔진의 실측 반 호가를 본값으로 썼다. AGENTS.md(2026-12-08 사용자 재확인, docs/desk_system.md §1)는
본표·판정·후보 선택을 비용 0% 로 쓰라고 한다. 이 파일은 반 호가를 전부 0 으로 바꾼 세계에서
  1) 숏 사건표(main·aux2025·off10·off20·off30)를 short_leg.build 그대로 다시 만들고
  2) longshort.run_grid 로 29,516 조합 격자를 다시 돌려
  3) 같은 선택(분할 A·B 상위 20, 같은 거래 묶음 하나로) + 사용자 본안 2개의 G1·G2·G3·G5·G6·G8 을 판정한다.
G4(무작위 500벌)·G7(10분 지연+반 호가 3배, 그 자체가 비용 민감도)·탐색 폭(200벌)은 다시 돌리지 않았다(결과 null + 이유).
목표 체결 문턱: 엔진은 h ≥ 목표 × (1 + max(2bp, 반 호가)) — 반 호가 0 이면 2bp 바닥만 남는다(체결 현실성 쪽 규칙이라 그대로).

실행: py cost0_check.py   → ../results/cost0_check.json (캐시: ../cache/cost0_*.parquet)
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import longshort as LS   # noqa: E402  (red_run 엔진 경로를 sys.path 에 넣는다)
import short_leg as SL   # noqa: E402

E = LS.E
RES, CACHE = LS.RES, LS.CACHE

# ---------------------------------------------------------------- 비용 0 세계
_orig_costs = LS._ORIG["load_costs"]()
ZERO = {s: {p: 0.0 for p in v} for s, v in _orig_costs.items()}
ZERO["SOXL"] = {p: 0.0 for p in E.PHASES}
ZERO["SOXS"] = {p: 0.0 for p in E.PHASES}
LS._ORIG["load_costs"] = lambda: dict(ZERO)
LS._ORIG["load_monthly_costs"] = lambda: {}
E.load_costs = LS._costs_with_soxl
E.load_monthly_costs = LS._monthly_with_soxl

SHORT_VARIANTS = {"main": ("live", LS.MAIN_CUTOFF, 0), "aux2025": ("2025a", None, 0),
                  "off10": ("live", LS.MAIN_CUTOFF, 10), "off20": ("live", LS.MAIN_CUTOFF, 20),
                  "off30": ("live", LS.MAIN_CUTOFF, 30)}


def build_shorts():
    out = {}
    for v, (era, cut, off) in SHORT_VARIANTS.items():
        p = CACHE / f"cost0_short_events_{v}.parquet"
        if p.exists() and "--rebuild" not in sys.argv:
            out[v] = pd.read_parquet(p)
            continue
        SL.world(era, cut, off)
        E.exec_arrays.cache_clear()
        SL.bind_v3()
        assert float(np.abs(SL.V3.HS).max()) == 0.0, "반 호가가 0 이 아니다"
        frames = []
        for name, c in SL.rules().items():
            df, _ = SL.build(name, c, 0, 1.0)
            df["variant"] = v
            frames.append(df)
        out[v] = pd.concat(frames, ignore_index=True)
        out[v].to_parquet(p, index=False)
    SL.world("live", LS.MAIN_CUTOFF, 0)
    E.set_bar_offset(0)
    return out


def main():
    t0 = time.time()
    CACHE.mkdir(exist_ok=True)
    shorts0 = build_shorts()
    print("숏 표", {k: len(v) for k, v in shorts0.items()}, round(time.time() - t0), "s", flush=True)

    # longshort 의 숏 표 읽기를 비용 0 표로 바꾼다
    LS._short_file = lambda variant: shorts0[variant]
    LS._short_cached.cache_clear()
    LS._W["name"] = None
    LS.set_world("main")
    assert float(np.abs(E.exec_arrays("SOXL")["hs"]).max()) == 0.0
    assert float(np.abs(E.exec_arrays("SOXS")["hs"]).max()) == 0.0

    C = LS.combos()
    names, st, mon = LS.run_grid("main")
    names_aux, st_aux, _ = LS.run_grid("aux")
    LS.set_world("main")
    widx = {w: i for i, w in enumerate(names)}
    print("격자", round(time.time() - t0), "s", flush=True)

    G1 = pd.read_parquet(RES / "grid_summary.parquet")      # 비용 포함(원래) 격자
    ids = [LS._cid(i) for i in range(len(C))]
    assert list(G1.id) == ids

    # 점검: 비용 0 숏 단독이 비용 포함보다 나쁘지 않은가(같은 사건·같은 청산이면 0 비용이 항상 ≥)
    chk = {}
    m1 = pd.read_parquet(RES / "short_events_main.parquet")
    a = m1.merge(shorts0["main"], on=["rule", "t_sig", "t_entry"], suffixes=("_c", "_0"))
    same_exit = a.t_exit_c == a.t_exit_0
    ok = a.ret_c.notna() & a.ret_0.notna() & same_exit
    chk["short_main_events"] = {"costed": int(len(m1)), "zero": int(len(shorts0["main"])), "matched": int(len(a)),
                                "same_exit": int(same_exit.sum()),
                                "zero_ge_costed_when_same_exit": bool((a.ret_0[ok] >= a.ret_c[ok] - 1e-12).all()),
                                "median_ret_gain_bp": float(10000 * (a.ret_0[ok] - a.ret_c[ok]).median())}
    for k, col in (("y2026", 1),):
        d = st[:, widx[k], 1] - G1[f"ret_{k}"].to_numpy()
        chk[f"grid_{k}_zero_minus_costed"] = {"median": float(np.nanmedian(d)), "share_zero_ge": float(np.nanmean(d >= -1e-6))}

    def win(i, w):
        return {"n": int(st[i, widx[w], 0]), "ret": float(st[i, widx[w], 1]), "slog": float(st[i, widx[w], 2])}

    # 숏만(S1 포함)
    def short_only(c, w):
        S_ = LS._short_arrays(c["short"])
        if c["filt"] == "S1":
            lg = c["long"]
            S_ = LS._subset(S_, LS._s1_mask(S_, lg["rs"], lg["sym"], lg["mode"]))
        lo, hi = LS.win_bounds(*[x for x in LS.MAIN_WINDOWS if x[0] == w][0][1:])
        N = len(S_["dir"])
        take, rr, tx, how = np.empty(N, np.int64), np.empty(N), np.empty(N, np.int64), np.empty(N, np.int64)
        n = LS._seq(S_["dir"], S_["sd"], S_["t_entry"], S_["t_exit"], S_["ret"], S_["epx"], S_["cm"], S_["fpx0"],
                    S_["fhs0"], S_["fpx1"], S_["fhs1"], 0, lo, hi, take, rr, tx, how)
        return float(np.prod(1 + rr[:n]) - 1)

    def find(c):
        lab = LS.spec_label(c)
        return next(i for i, cc in enumerate(C) if LS.spec_label(cc) == lab)

    # 선택(비용 0)
    sel = {}
    for split, (ws, wc) in LS.SPLITS.items():
        a_, b_ = [x for x in LS.MAIN_WINDOWS if x[0] == ws][0][1:]
        sc = st[:, widx[ws], 2].copy()
        sc[st[:, widx[ws], 0] < LS.MIN_TRADES] = -np.inf
        order = np.argsort(-sc, kind="stable")
        seen, picked = set(), []
        for i in order:
            if not np.isfinite(sc[i]) or len(picked) >= 20:
                break
            t = LS.simulate_combo(C[i], window=(a_, b_))
            k = tuple(zip(t.direction, t.t_entry, t.t_exit, np.round(t.ret, 10)))
            if k in seen:
                continue
            seen.add(k)
            picked.append(int(i))
        sel[split] = picked
    orig = json.loads((RES / "candidates.json").read_text(encoding="utf-8"))
    orig_ids = {c["id"]: c for c in orig["candidates"]}
    user = {"user_R1": find(dict(long=dict(LS.USER_BASE_LONG), short="R1", filt="S0", policy="X")),
            "user_U3": find(dict(long=dict(LS.USER_BASE_LONG), short="U3_C0_kst", filt="S0", policy="X"))}
    pool = {}
    for s, pk in sel.items():
        for r, i in enumerate(pk):
            pool.setdefault(i, []).append(f"cost0_{s}_top{r + 1}")
    for k, i in user.items():
        pool.setdefault(i, []).append(k)
    for cid in orig_ids:
        pool.setdefault(ids.index(cid), []).append("costed_candidate")

    # G6 (비용 0 off 표)
    def g6(c):
        if not c["short"]:
            return None
        vals = []
        for v in ("off10", "off20", "off30"):
            r = LS.combo_windows(c, short_table=shorts0[v], windows=[("y2026", "2026-01-02", "2026-12-07")])
            vals.append(r["y2026"]["compound"])
        return vals

    rows = []
    for i, why in sorted(pool.items()):
        c = C[i]
        w = {k: win(i, k) for k, _, _ in LS.MAIN_WINDOWS}
        aux = {"n": int(st_aux[i, 0, 0]), "ret": float(st_aux[i, 0, 1])}
        lo_w = None
        if c["long"]:
            j = find(dict(long=c["long"], short=None, filt="S0", policy="NA"))
            lo_w = {k: win(j, k)["ret"] for k in ("A_conf", "B_conf")}
        so_w = {k: short_only(c, k) for k in ("A_conf", "B_conf")} if c["short"] else None
        g6v = g6(c)
        gates = {}
        for split, (ws, wc) in LS.SPLITS.items():
            g = {"G1": w[ws]["ret"] > 0, "G2": w[wc]["ret"] > 0,
                 "G3": bool(c["long"] and c["short"] and w[wc]["ret"] > lo_w[wc] and w[wc]["ret"] > so_w[wc]),
                 "G4": None, "G5": w["recent_q"]["ret"] > 0,
                 "G6": (all(x > 0 for x in g6v) if g6v is not None else w["y2026"]["ret"] > 0),
                 "G7": None, "G8": (aux["ret"] >= -0.30) if aux["n"] > 0 else True}
            g["known_pass_all"] = all(v for v in g.values() if v is not None)
            gates[split] = g
        rows.append({"id": ids[i], "label": LS.spec_label(c), "why": why, "windows": w, "aux2025": aux,
                     "long_only_conf": lo_w, "short_only_conf": so_w, "G6_y2026_off10_20_30": g6v, "gates": gates,
                     "costed_windows": ({k: orig_ids[ids[i]]["windows"][k]["ret"] for k in ("y2026", "A_conf", "B_conf", "recent_q")}
                                        if ids[i] in orig_ids else None)})
    base = {}
    for r_ in LS.SHORT_RULES:
        i = find(dict(long=None, short=r_, filt="S0", policy="NA"))
        base[r_ + "_alone"] = {k: win(i, k)["ret"] for k, _, _ in LS.MAIN_WINDOWS} | {"aux2025": float(st_aux[i, 0, 1])}
    longs = [i for i, c in enumerate(C) if c["long"] and not c["short"]]
    for split, (ws, wc) in LS.SPLITS.items():
        cand_ = [i for i in longs if st[i, widx[ws], 0] >= LS.MIN_TRADES]
        i = max(cand_, key=lambda k: st[k, widx[ws], 2])
        base[f"best_long_alone_by_{ws}"] = {"id": ids[i], "label": LS.spec_label(C[i]),
                                            **{k: win(i, k)["ret"] for k, _, _ in LS.MAIN_WINDOWS}}
    summ = {}
    for split in ("A", "B"):
        rs_ = [r for r in rows if any(x.startswith(f"cost0_{split}_") or x.startswith("user") for x in r["why"])]
        summ[split] = {"pool": len(rs_), "known_gates_pass_all": [r["id"] for r in rs_ if r["gates"][split]["known_pass_all"]],
                       "fail_counts": {g: int(sum(r["gates"][split][g] is False for r in rs_)) for g in ("G1", "G2", "G3", "G5", "G6", "G8")},
                       "top1": LS._cid(sel[split][0]), "top1_label": LS.spec_label(C[sel[split][0]]),
                       "overlap_with_costed_top20": len(set(LS._cid(i) for i in sel[split]) &
                                                        set(orig["selection"][split]["picked"]))}
    out = {"rule": "AGENTS.md 연구 보고 규칙 '거래 조건' — 비용 본값 0%", "summary": summ, "baselines": base,
           "rows": rows, "checks": chk,
           "not_recomputed": {"G4": "무작위 500벌은 비용 포함으로만 돌렸다(실제·무작위 모두 같은 비용이라 대부분 상쇄)",
                              "G7": "10분 지연 + 반 호가 3배 = 그 자체가 비용 민감도 → 비용 포함 결과(verify_robust) 그대로 봄",
                              "search_width": "가짜 세계 200벌은 비용 포함으로만 돌렸다"},
           "runtime_seconds": round(time.time() - t0)}
    (RES / "cost0_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"summary": summ, "checks": chk}, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
