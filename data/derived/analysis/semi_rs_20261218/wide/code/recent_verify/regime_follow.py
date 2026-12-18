"""최근 장세 추종이 유니버스 선택에 쓸 수 있는지 검증(결정 시점에 아는 자료만).

읽기 전용 입력: ../../results/main/daily_<U>_K3.parquet (ret, ew; 진입일 인덱스)
출력: ../../results/recent/verify_regime_follow.json

1) 21진입일 이동 Δ(로그 합) 부호 구간(run) 길이 — N100·N500·U115(+NLIQ·NALL 참고)
2) 겹치지 않는 10·21진입일 블록 Δ 부호 지속률, 이웃 블록 Spearman — 전체·2026-07~12, 시작 위치 전부
3) 최근 추종 9변형(재선정 5·10·21 × 되돌아보기 10·21·42) 6유니버스·U51/N100 둘 중 하나, 시작 위치 평균·최악
4) U51 EW 대 N100 EW 21진입일 부호 지속(2026-07~12)
비용 0%.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
WIDE = os.path.abspath(os.path.join(HERE, "..", ".."))
MAIN = os.path.join(WIDE, "results", "main")
OUTD = os.path.join(WIDE, "results", "recent")
OUTF = os.path.join(OUTD, "verify_regime_follow.json")

U = ["U51", "U115", "N100", "N500", "NLIQ", "NALL"]
EXP = [u for u in U if u != "U51"]
FOCUS = ["N100", "N500", "U115"]
START, END = "2025-03-10", "2026-12-17"
RECENT = ("2026-07-01", "2026-12-17")
W = {"H2": ("2026-07-01", "2026-12-17"), "N2": ("2026-11-02", "2026-12-17"),
     "Q3": ("2026-07-01", "2026-09-30"), "Q4": ("2026-10-01", "2026-12-17")}
SEED = 20261219
NPERM = 10000
NNULL_RUNS = 2000
NRAND = 1000


def pp(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x) * 100, 2)


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def cum(s):
    return float(np.prod(1 + np.asarray(s, float)) - 1)


def sl(s, a, b):
    return s[(s.index >= a) & (s.index <= b)]


def load():
    d = {u: pd.read_parquet(os.path.join(MAIN, f"daily_{u}_K3.parquet")) for u in U}
    idx = d["U51"].index
    for u in U:
        assert d[u].index.equals(idx), u
    R = pd.DataFrame({u: d[u]["ret"] for u in U})
    E = pd.DataFrame({u: d[u]["ew"] for u in U})
    R, E = sl(R, START, END), sl(E, START, END)
    assert not R.isna().any().any() and not E.isna().any().any()
    return R, E


# ---------------------------------------------------------------- 1. 이동 Δ 부호 구간
def runs_of(s):
    sg = np.sign(s.to_numpy())
    out, st = [], 0
    for i in range(1, len(sg) + 1):
        if i == len(sg) or sg[i] != sg[st]:
            out.append({"start": s.index[st], "end": s.index[i - 1], "len": i - st, "sign": int(sg[st])})
            st = i
    return out


def run_stats(lens):
    lens = np.asarray(lens, float)
    return {"n": int(len(lens)), "median": float(np.median(lens)) if len(lens) else None,
            "mean": round(float(lens.mean()), 2) if len(lens) else None,
            "max": int(lens.max()) if len(lens) else None}


def part1(R):
    L = np.log1p(R)
    rng = np.random.default_rng(SEED)
    out = {}
    for u in EXP:
        D = L[u] - L["U51"]
        roll = D.rolling(21).sum().dropna()
        roll = roll[roll.index >= "2025-04-01"]
        rs = runs_of(roll)
        lens = [r["len"] for r in rs]
        closed = lens[:-1]   # 마지막 구간은 아직 진행 중(길이 검열)
        cur = rs[-1]
        # 귀무: 일별 Δ 순서를 섞으면(장세 없음) 21일 겹침만으로 생기는 구간 길이
        x = D.to_numpy()
        null_med, null_mean, null_max = [], [], []
        first = int(np.where(D.index == roll.index[0])[0][0])
        for _ in range(NNULL_RUNS):
            y = rng.permutation(x)
            c = np.convolve(y, np.ones(21), "valid")  # c[k] = sum y[k..k+20] -> 끝 인덱스 k+20
            c = c[first - 20:]
            sg = np.sign(c)
            brk = np.flatnonzero(np.diff(sg) != 0)
            edges = np.concatenate([[-1], brk, [len(sg) - 1]])
            ll = np.diff(edges)[:-1] if len(edges) > 2 else np.diff(edges)
            null_med.append(np.median(ll))
            null_mean.append(ll.mean())
            null_max.append(np.diff(edges).max())
        null_mean = np.asarray(null_mean)
        recent_runs = [{**r, "sign": r["sign"]} for r in rs if r["end"] >= RECENT[0]]
        h2 = roll[roll.index >= RECENT[0]]
        out[u] = {
            "first_roll_date": roll.index[0], "n_roll_values": int(len(roll)),
            "all_runs": run_stats(lens), "closed_runs": run_stats(closed),
            "closed_pos_runs": run_stats([r["len"] for r in rs[:-1] if r["sign"] > 0]),
            "closed_neg_runs": run_stats([r["len"] for r in rs[:-1] if r["sign"] < 0]),
            "current_run": {"sign": cur["sign"], "start": cur["start"], "len": cur["len"],
                            "last_roll_logpp": pp(roll.iloc[-1])},
            "null_shuffle_closed_runs": {"reps": NNULL_RUNS, "mean_of_median": round(float(np.mean(null_med)), 2),
                                         "mean_of_mean": round(float(null_mean.mean()), 2),
                                         "p_null_mean_ge_obs": round(float((null_mean >= np.mean(closed)).mean()), 3),
                                         "p_null_any_run_ge_current_len": round(float((np.asarray(null_max) >= cur["len"]).mean()), 3),
                                         "p_null_any_run_ge_obs_max": round(float((np.asarray(null_max) >= max(lens)).mean()), 3)},
            "runs_touching_2026H2": recent_runs,
            "H2_positive_pct": round(float((h2 > 0).mean()) * 100, 1), "H2_n": int(len(h2)),
            "sign_changes_in_H2": int((np.diff(np.sign(h2.to_numpy())) != 0).sum()),
        }
    return out


# ---------------------------------------------------------------- 2. 블록 지속
def block_sums(x, B, offset):
    x = x[offset:]
    nb = len(x) // B
    return x[:nb * B].reshape(nb, B).sum(1)


def persist_stats(bl, rng, nperm=NPERM):
    a, b = bl[:-1], bl[1:]
    n = len(a)
    if n < 2:
        return {"pairs": int(n)}
    same = float((np.sign(a) == np.sign(b)).mean())
    p_pos = float((bl > 0).mean())
    exp_same = p_pos ** 2 + (1 - p_pos) ** 2
    rho = float(stats.spearmanr(a, b).statistic) if n >= 3 else np.nan
    # 블록 순서를 섞는 귀무(한쪽 p: 관찰 이상)
    Y = np.array([rng.permutation(bl) for _ in range(nperm)])
    sg = np.sign(Y)
    perm_same = (sg[:, :-1] == sg[:, 1:]).mean(1)
    res = {"blocks": int(len(bl)), "pairs": int(n), "same_sign_pct": round(same * 100, 1),
           "pos_block_pct": round(p_pos * 100, 1), "expected_same_if_indep_pct": round(exp_same * 100, 1),
           "spearman": r4(rho), "perm_p_same_ge_obs": round(float((perm_same >= same - 1e-12).mean()), 3)}
    if n >= 3:
        A_ = Y[:, :-1].argsort(1).argsort(1).astype(float)
        B_ = Y[:, 1:].argsort(1).argsort(1).astype(float)
        A_ -= A_.mean(1, keepdims=True)
        B_ -= B_.mean(1, keepdims=True)
        perm_rho = (A_ * B_).sum(1) / np.sqrt((A_ ** 2).sum(1) * (B_ ** 2).sum(1))
        res["perm_p_rho_ge_obs"] = round(float((perm_rho >= rho - 1e-12).mean()), 3)
    return res


def persistence_all_offsets(x, B, rng, nperm):
    per = []
    for off in range(B):
        bl = block_sums(x, B, off)
        per.append(persist_stats(bl, rng, nperm))
    keys = ["same_sign_pct", "spearman", "expected_same_if_indep_pct"]
    agg = {}
    for k in keys:
        v = [p[k] for p in per if p.get(k) is not None]
        agg[k] = {"mean": round(float(np.mean(v)), 3), "min": round(float(np.min(v)), 3),
                  "max": round(float(np.max(v)), 3)} if v else None
    agg["pairs_range"] = [int(min(p["pairs"] for p in per)), int(max(p["pairs"] for p in per))]
    return per, agg


def lagsafe_pairs(x, B):
    """결정 시점에 아는 값: 블록 첫 진입일 i의 예측자 = x[i-1-B : i-1](i-1 미확정 제외), 목표 = x[i:i+B]."""
    a, b = [], []
    i = B + 1
    while i + B <= len(x):
        a.append(x[i - 1 - B:i - 1].sum())
        b.append(x[i:i + B].sum())
        i += B
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 3:
        return {"pairs": int(len(a))}
    return {"pairs": int(len(a)), "same_sign_pct": round(float((np.sign(a) == np.sign(b)).mean()) * 100, 1),
            "spearman": r4(stats.spearmanr(a, b).statistic)}


def part2(R):
    L = np.log1p(R)
    rng = np.random.default_rng(SEED + 2)
    out = {}
    for u in EXP:
        D = L[u] - L["U51"]
        out[u] = {}
        for lab, (a, b) in {"whole_2025-03-10_2026-12-17": (START, END), "recent_2026-07-01_2026-12-17": RECENT}.items():
            x = sl(D, a, b).to_numpy()
            out[u][lab] = {"n_entries": int(len(x))}
            for B in (10, 21):
                anchored = persist_stats(block_sums(x, B, 0), rng)
                per, agg = persistence_all_offsets(x, B, rng, 500)
                out[u][lab][f"B{B}"] = {"anchored_at_start": anchored, "all_offsets_agg": agg,
                                        "lagsafe_anchored": lagsafe_pairs(x, B)}
    return out


# ---------------------------------------------------------------- 3. 최근 추종
def follow_series(R, cands, look, every, phase):
    n = len(R)
    vals = {u: R[u].to_numpy() for u in cands}
    strat = np.full(n, np.nan)
    choice = np.array([None] * n, dtype=object)
    starts = [i for i in range(n) if (i - phase) % every == 0 and i >= look + 1]
    for j, i in enumerate(starts):
        lo, hi = i - 1 - look, i - 1          # 진입 i-1은 결정 시점에 아직 안 닫힘
        cv = {u: np.prod(1 + vals[u][lo:hi]) - 1 for u in cands}
        best = max(cands, key=lambda u: (cv[u], -cands.index(u)))
        e = starts[j + 1] if j + 1 < len(starts) else n
        strat[i:e] = vals[best][i:e]
        choice[i:e] = best
    return pd.Series(strat, index=R.index), pd.Series(choice, index=R.index)


def random_series(R, cands, every, phase, rng):
    n = len(R)
    starts = [i for i in range(n) if (i - phase) % every == 0]
    if starts[0] != 0:
        starts = [0] + starts
    strat = np.empty(n)
    M = R[cands].to_numpy()
    for j, i in enumerate(starts):
        e = starts[j + 1] if j + 1 < len(starts) else n
        strat[i:e] = M[i:e, rng.integers(len(cands))]
    return pd.Series(strat, index=R.index)


def part3(R, cands, tag):
    rng = np.random.default_rng(SEED + 3 + len(cands))
    base = {w: cum(sl(R["U51"], a, b)) for w, (a, b) in W.items()}
    static = {u: {w: pp(cum(sl(R[u], a, b)) - base[w]) for w, (a, b) in W.items()} for u in cands}
    variants = {}
    for every in (5, 10, 21):
        for look in (10, 21, 42):
            per_phase = {w: [] for w in W}
            share = {u: [] for u in cands}
            switches = []
            first_switch = []
            for ph in range(every):
                s, ch = follow_series(R, cands, look, every, ph)
                for w, (a, b) in W.items():
                    ss = sl(s, a, b)
                    assert not ss.isna().any()
                    per_phase[w].append(cum(ss) - base[w])
                chh = sl(ch, *W["H2"])
                for u in cands:
                    share[u].append(float((chh == u).mean()))
                switches.append(int((chh.to_numpy()[1:] != chh.to_numpy()[:-1]).sum()))
                q4 = sl(ch, *W["Q4"])
                hit = q4[q4 != "U51"]
                first_switch.append(hit.index[0] if len(hit) else None)
            v = {}
            for w in W:
                arr = np.asarray(per_phase[w])
                v[w] = {"phase_mean_pp": pp(arr.mean()), "phase_worst_pp": pp(arr.min()), "phase_best_pp": pp(arr.max()),
                        "n_phases": int(len(arr))}
            v["H2_share_pct_phase_mean"] = {u: round(float(np.mean(share[u])) * 100, 1) for u in cands}
            v["H2_switches_phase_mean"] = round(float(np.mean(switches)), 1)
            fs = sorted(x for x in first_switch if x)
            v["Q4_first_non_U51_entry"] = {"n_phases_with_switch": len(fs), "earliest": fs[0] if fs else None,
                                           "median": fs[len(fs) // 2] if fs else None, "latest": fs[-1] if fs else None}
            variants[f"every{every}_look{look}"] = v
    # 9변형 묶음
    agg = {}
    for w in W:
        means = [variants[k][w]["phase_mean_pp"] for k in variants]
        worsts = [variants[k][w]["phase_worst_pp"] for k in variants]
        agg[w] = {"mean_of_9_phase_means_pp": round(float(np.mean(means)), 2),
                  "worst_of_9_phase_means_pp": round(float(np.min(means)), 2),
                  "best_of_9_phase_means_pp": round(float(np.max(means)), 2),
                  "worst_single_phase_pp": round(float(np.min(worsts)), 2),
                  "n_variants_phase_mean_gt0": int(sum(m > 0 for m in means))}
    # 무작위 선택 귀무: 같은 재선정 주기, 후보 중 무작위
    rnd = {}
    for every in (5, 10, 21):
        sims = {w: [] for w in W}
        for _ in range(NRAND):
            ph = int(rng.integers(every))
            s = random_series(R, cands, every, ph, rng)
            for w, (a, b) in W.items():
                sims[w].append(cum(sl(s, a, b)) - base[w])
        rnd[f"every{every}"] = {w: {"mean_pp": pp(np.mean(sims[w])), "p5_pp": pp(np.percentile(sims[w], 5)),
                                    "p50_pp": pp(np.percentile(sims[w], 50)), "p95_pp": pp(np.percentile(sims[w], 95))}
                                for w in W}
        for look in (10, 21, 42):
            k = f"every{every}_look{look}"
            variants[k]["pct_of_random_below_phase_mean"] = {
                w: round(float((np.asarray(sims[w]) * 100 < variants[k][w]["phase_mean_pp"]).mean()) * 100, 1) for w in W}
    # 지금(2026-12-18 종가 결정, 다음 진입 2026-12-21) 고를 유니버스: 2026-12-17 진입까지 닫힘
    now = {}
    for look in (10, 21, 42):
        tail = R.iloc[-look:]
        cv = {u: cum(tail[u]) for u in cands}
        now[f"look{look}"] = {"pick": max(cands, key=lambda u: (cv[u], -cands.index(u))),
                              "cum_pp": {u: pp(cv[u]) for u in cands}, "window": [tail.index[0], tail.index[-1]]}
    return {"candidates": cands, "static_delta_pp": static, "variants": variants, "agg_9": agg,
            "random_choice_null": rnd, "pick_for_next_entry_2026-12-21": now}


# ---------------------------------------------------------------- 4. 섹터 EW 지속
def part4(R, E):
    rng = np.random.default_rng(SEED + 4)
    LE = np.log1p(E)
    series = {"spread_U51ew_minus_N100ew": LE["U51"] - LE["N100"], "U51_ew": LE["U51"], "N100_ew": LE["N100"]}
    out = {}
    for name, s in series.items():
        out[name] = {}
        for lab, (a, b) in {"recent_2026-07-01_2026-12-17": RECENT, "whole_reference_only": (START, END)}.items():
            x = sl(s, a, b).to_numpy()
            o = {"n_entries": int(len(x))}
            for B in (10, 21):
                per, agg = persistence_all_offsets(x, B, rng, 500)
                o[f"B{B}"] = {"anchored_at_start": persist_stats(block_sums(x, B, 0), rng), "all_offsets_agg": agg,
                              "lagsafe_anchored": lagsafe_pairs(x, B)}
            out[name][lab] = o
    # 겹치는 21일: 결정 시점 직전 21(진입 i-22..i-2) 대 다음 21(i..i+20), 목표 시작이 2026-07-01 이후
    s = series["spread_U51ew_minus_N100ew"]
    x = s.to_numpy()
    idx = s.index
    a, b, dts = [], [], []
    for i in range(22, len(x) - 20):
        if idx[i] < RECENT[0]:
            continue
        a.append(x[i - 22:i - 1].sum())
        b.append(x[i:i + 21].sum())
        dts.append(idx[i])
    a, b = np.asarray(a), np.asarray(b)
    out["overlapping_lagsafe_21_recent"] = {
        "pairs_daily_step": int(len(a)), "first_target_start": dts[0] if dts else None,
        "last_target_start": dts[-1] if dts else None, "effective_independent_pairs_approx": round(len(a) / 21, 1),
        "same_sign_pct": round(float((np.sign(a) == np.sign(b)).mean()) * 100, 1) if len(a) else None,
        "spearman": r4(stats.spearmanr(a, b).statistic) if len(a) > 2 else None}
    # 창별 EW 누적과 상위 3 Δ의 관계
    win = {}
    for w, (a0, b0) in W.items():
        win[w] = {"U51_ew_cum_pp": pp(cum(sl(E["U51"], a0, b0))), "N100_ew_cum_pp": pp(cum(sl(E["N100"], a0, b0))),
                  "ew_gap_N100_minus_U51_pp": pp(cum(sl(E["N100"], a0, b0)) - cum(sl(E["U51"], a0, b0))),
                  "top3_delta_N100_vs_U51_pp": pp(cum(sl(R["N100"], a0, b0)) - cum(sl(R["U51"], a0, b0)))}
    out["window_ew_vs_top3"] = win
    # H2 안에서 상위 3 Δ(N100)과 EW 격차가 같이 움직이는지
    LR = np.log1p(R)
    dtop = sl(LR["N100"] - LR["U51"], *RECENT)
    dew = sl(LE["N100"] - LE["U51"], *RECENT)
    bt = block_sums(dtop.to_numpy(), 21, 0)
    be = block_sums(dew.to_numpy(), 21, 0)
    out["H2_link_top3delta_vs_ewgap"] = {"daily_pearson": r4(np.corrcoef(dtop, dew)[0, 1]),
                                         "block21_pearson": r4(np.corrcoef(bt, be)[0, 1]), "block21_n": int(len(bt)),
                                         "block21_top3delta_logpp": [pp(v) for v in bt],
                                         "block21_ewgap_logpp": [pp(v) for v in be]}
    return out


def main():
    os.makedirs(OUTD, exist_ok=True)
    R, E = load()
    res = {"script": os.path.relpath(__file__, WIDE).replace("\\", "/"), "cost": "0%", "K": 3,
           "sample": [R.index[0], R.index[-1], int(len(R))], "windows": W, "seed": SEED,
           "search_note": "9 follow variants x every-phase (5/10/21 phases) x 2 candidate sets; block tests 2 sizes x all offsets. No variant selected.",
           "part1_rolling21_runs": part1(R), "part2_block_persistence": part2(R),
           "part3_follow_6way": part3(R, U, "6way"), "part3_follow_U51_N100": part3(R, ["U51", "N100"], "2way"),
           "part4_sector_ew": part4(R, E)}
    with open(OUTF, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print("wrote", OUTF)


if __name__ == "__main__":
    main()
