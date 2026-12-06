"""반박 검증(통계 관점, 2026-12-07). engine·scan·gates·combine·atoms 는 읽기만 한다.

(1) 무작위 필터 대조: 후보와 같은 base·k 사건 중 같은 개수를 한국 시각(시)별로 층화해 2,000번 뽑아 같은 청산으로 순차 성과.
    보조 대조: 월별 층화(장세 시점 보존), '아무 봉'(entry=all, 모든 k) 한국 시각 층화.
(2) 사용자 본안 표 무작위 필터 200벌: 각 변형의 필터를 같은 (pair,entry,k) 원 사건 중 같은 크기 무작위 부분집합으로 바꿈.
(3) P1 선택편향: combine_wide_top / reliability.
(4) 월 집중도: 최고 달 뺀 2026 복리, 월 부트스트랩 95% 구간.
(5) 2025-09~12 보조 구간.
결과: ../results/verify_stat.json, verify_stat_null.csv, verify_stat_usertable_null.csv
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats as sst

import combine as C
import engine as E
import gates as G
import scan as S

RNG = np.random.default_rng(20261207)
WINS = ("y2026", "h1", "h2", "q4", "aux2025")
M26 = [f"2026-{m:02d}" for m in range(1, 13)]
CANDS = {
    "P1": dict(pair="QQQ>SQQQ", size=20, mode="24h", red="co", entry="break", exec="kst", k=2,
               filt="mkt.vix_lt18 & htf.w_below_ema10", exit="SL8TP8|C2"),
    "U1": dict(pair="SOXL>SOXS", size=40, mode="24h", red="co", entry="close", exec="free", k=4,
               filt="ma.slope_flip_ema60_j6", exit="C0"),
    "U2": dict(pair="SOXL>SOXS", size=40, mode="24h", red="co", entry="break", exec="free", k=4,
               filt="ma.dead_20_60_j20", exit="C0"),
    "U3": dict(pair="SOXL>SOXS", size=40, mode="24h", red="co", entry="break", exec="free", k=4,
               filt="htf.d_last_green", exit="K_NEXT"),
    "U4": dict(pair="SOXL>SOXS", size=40, mode="24h", red="co", entry="close", exec="free", k=4,
               filt="ma.body_thru_ema60", exit="C0"),
    "U0": dict(pair="SOXL>SOXS", size=40, mode="24h", red="co", entry="close", exec="free", k=3,
               filt="ALL", exit="C0"),
}


class Fast:
    """한 사건 풀(ev, 한 청산 열)에 대해 부분집합 인덱스 → 순차 성과를 빠르게 잰다."""

    def __init__(self, ev, r, xt):
        self.t_in = ev["t_entry"].to_numpy().astype(np.int64)
        self.t_out = np.asarray(xt, np.int64)
        self.r = np.asarray(r, float)
        sd = ev["sd_entry"].to_numpy()
        self.wm = {w: E.window_mask(sd, w) for w in WINS}
        mo = E.month_of(sd)
        self.mcode = np.array([M26.index(m) if m in M26 else -1 for m in mo])

    def run(self, idx, monthly=False):
        idx = np.sort(np.asarray(idx))
        tin, tout, r = self.t_in[idx], self.t_out[idx], self.r[idx]
        take = E.sequential(tin, tout, r)
        out = {}
        for w in WINS:
            rr = r[take & self.wm[w][idx]]
            rr = rr[~np.isnan(rr)]
            out[w] = float(np.prod(1 + rr) - 1) if len(rr) else np.nan
            out[w + "_n"] = len(rr)
        if monthly:
            mm = np.zeros(12)
            sel = take & self.wm["y2026"][idx]
            for c, x in zip(self.mcode[idx][sel], r[sel]):
                if c >= 0 and not np.isnan(x):
                    mm[c] = (1 + mm[c]) * (1 + x) - 1
            out["monthly"] = mm
        return out


def all3(o):
    return bool(np.nan_to_num(o["h1"], nan=-1) > 0 and np.nan_to_num(o["h2"], nan=-1) > 0
                and np.nan_to_num(o["q4"], nan=-1) > 0)


def strat_draw(strata_pool, strata_need):
    """strata_pool: {s: 인덱스 배열}, strata_need: {s: 개수} → 층별 비복원 추출."""
    return np.concatenate([RNG.choice(strata_pool[s], n, replace=False) for s, n in strata_need.items() if n > 0])


def kst_hour(t):
    return ((np.asarray(t) // E.NS_HOUR) + 9) % 24


def null_test(name, c, ndraw=2000):
    base = G.base_of(c)
    ev, R, XT = S.load(base)
    s = E.EXIT_NAMES.index(c["exit"])
    kmask = ev["k"].to_numpy() == int(c["k"])
    sel = kmask & G.mask_of(c, ev)
    F = Fast(ev, R[:, s], XT[:, s])
    cand = F.run(np.flatnonzero(sel), monthly=True)
    cand["all3"] = all3(cand)
    pool_idx = np.flatnonzero(kmask)
    sel_idx = np.flatnonzero(sel)
    hr = kst_hour(ev["t_entry"].to_numpy())
    mo = E.month_of(ev["sd_entry"].to_numpy())
    res = {"n_events_sel": int(sel.sum()), "n_events_pool": int(kmask.sum()), "cand": {k: v for k, v in cand.items() if k != "monthly"},
           "cand_monthly": dict(zip(M26, cand["monthly"].round(5).tolist()))}
    nulls = {}
    specs = []
    if sel.sum() < kmask.sum():
        specs += [("hour", hr), ("month", mo)]
    for tag, key in specs:
        pool = {v: pool_idx[key[pool_idx] == v] for v in np.unique(key[pool_idx])}
        need = pd.Series(key[sel_idx]).value_counts().to_dict()
        rows = []
        for _ in range(ndraw):
            o = F.run(strat_draw(pool, need))
            rows.append({w: o[w] for w in WINS} | {"all3": all3(o)})
        nulls[tag] = pd.DataFrame(rows)
    # '아무 봉' 대조: entry=all base, 모든 k, 한국 시각 층화
    p, sz, m, r, e, x = base
    evA, RA, XTA = S.load((p, sz, m, r, "all", x))
    FA = Fast(evA, RA[:, s], XTA[:, s])
    okA = ~np.isnan(RA[:, s])
    hA = kst_hour(evA["t_entry"].to_numpy())
    poolA = {v: np.flatnonzero(okA & (hA == v)) for v in np.unique(hA)}
    needA = pd.Series(hr[sel_idx]).value_counts().to_dict()
    needA = {h: min(n, len(poolA.get(h, []))) for h, n in needA.items() if h in poolA}
    rows = []
    for _ in range(ndraw):
        o = FA.run(strat_draw(poolA, needA))
        rows.append({w: o[w] for w in WINS} | {"all3": all3(o)})
    nulls["anybar"] = pd.DataFrame(rows)
    out = {}
    for tag, df in nulls.items():
        d = {}
        for w in ("y2026", "h2", "q4", "aux2025"):
            v = df[w].to_numpy()
            cv = cand[w]
            d[w] = {"cand": cv, "null_median": float(np.nanmedian(v)), "null_p05": float(np.nanpercentile(v, 5)),
                    "null_p95": float(np.nanpercentile(v, 95)),
                    "pctile": float(np.nanmean(v < cv) * 100), "p_one_sided": float((1 + np.nansum(v >= cv)) / (1 + len(v)))}
        d["all3_null_prob"] = float(df["all3"].mean())
        d["all3_cand"] = cand["all3"]
        d["p_all3"] = float((1 + df["all3"].sum()) / (1 + len(df))) if cand["all3"] else 1.0
        out[tag] = d
        df.assign(cand=name, null=tag).to_csv(E.RESULTS / f"verify_stat_null_{name}_{tag}.csv.tmp", index=False)
    res["null"] = out
    # (4) 월 집중도
    mm = cand["monthly"][:12]
    best = int(np.argmax(mm))
    ex_best = float(np.prod(1 + np.delete(mm, best)) - 1)
    two = np.argsort(-mm)[:2]
    ex_best2 = float(np.prod(1 + np.delete(mm, two)) - 1)
    B = RNG.choice(mm, size=(10000, 12), replace=True)
    bc = np.prod(1 + B, axis=1) - 1
    res["month_conc"] = {"y2026_compound": float(np.prod(1 + mm) - 1), "best_month": M26[best], "best_month_ret": float(mm[best]),
                         "ex_best_compound": ex_best, "ex_best2_compound": ex_best2,
                         "boot_ci95": [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))],
                         "boot_median": float(np.median(bc)), "boot_p_le0": float((bc <= 0).mean()),
                         "months_traded": int((mm != 0).sum()), "months_pos": int((mm > 0).sum())}
    # (5) aux2025 월별
    take_idx = np.sort(np.flatnonzero(sel))
    tk = E.sequential(F.t_in[take_idx], F.t_out[take_idx], F.r[take_idx])
    ia = take_idx[tk & F.wm["aux2025"][take_idx]]
    mo_a = E.month_of(ev["sd_entry"].to_numpy()[ia])
    ra = F.r[ia]
    res["aux2025"] = {"n": int(len(ra)), "compound": float(np.prod(1 + ra) - 1) if len(ra) else None,
                      "mean": float(ra.mean()) if len(ra) else None,
                      "monthly": pd.Series(ra).groupby(mo_a).apply(lambda z: float(np.prod(1 + z) - 1)).round(4).to_dict()}
    return res


# ---------------------------------------------------------------- (2) 사용자 본안 표
# 가족 단위(최대값) p: 무작위 필터 표의 '가장 좋은 변형' 값이 후보 값 이상일 확률(실행 결과로 확인한 후보 값)
FW_CANDS = {"max_y2026": {"U1": 1.4566589, "U2": 1.9963298, "U3": 2.4272090},
            "max_y2026_all3": {"U1": 1.4566589, "U2": 1.9963298, "U3": 2.4272090},
            "max_h2": {"U1": 1.1012023, "U2": 1.8266633, "U3": 1.6669149},
            "max_q4": {"U1": 0.5533089, "U2": 1.1004696, "U3": 0.7143206}}


def user_table_null(nrep=200, strat="none"):
    """strat='month': 무작위 부분집합을 필터 사건의 세션 월 분포에 맞춰 뽑는다(장세 시점 보존)."""
    short, _ = C.shortlist(max_promising=200)
    filts = ["ALL"] + short
    mods = C.atom_modules()
    blocks = []   # (pair, entry, raw_k, Mraw[n_raw×F], [(exec, ridx, evk, Fast per exit)])
    for p in ("SOXL>SOXS", "SOXX>SOXS"):
        for e in ("close", "break"):
            raw = E.events(E.PAIRS[p][0], 40, "24h", "co", e)
            A = C.union_atoms(E.Ctx(p, 40, "24h", "co", e, raw), mods)
            M = np.column_stack([np.ones(len(raw), bool)] + [np.nan_to_num(np.asarray(A[f], float), nan=0).astype(bool)
                                                              for f in short])
            pos = pd.Series(np.arange(len(raw)), index=pd.MultiIndex.from_arrays([raw.t_sig.values, raw.k.values]))
            ex = []
            for x in ("free", "kst"):
                ev, R, XT = S.load((p, 40, "24h", "co", e, x))
                ridx = pos.reindex(pd.MultiIndex.from_arrays([ev.t_sig.values, ev.k.values])).to_numpy().astype(int)
                Fs = {xn: Fast(ev, R[:, E.EXIT_NAMES.index(xn)], XT[:, E.EXIT_NAMES.index(xn)]) for xn in ("C0", "C1", "K_NEXT")}
                ex.append((x, ridx, ev.k.to_numpy(), Fs))
            blocks.append((p, e, (raw.k.to_numpy(), E.month_of(raw.sd.to_numpy())), M, ex))

    def table(maskfn):
        rows = []
        for p, e, rk, M, ex in blocks:
            for fi, f in enumerate(filts):
                for k in (3, 4):
                    mraw = maskfn(rk, M, fi, k)
                    for x, ridx, evk, Fs in ex:
                        idx = np.flatnonzero(mraw[ridx] & (evk == k))
                        for xn, F in Fs.items():
                            o = F.run(idx) if len(idx) else {w: np.nan for w in WINS}
                            rows.append((p, e, x, k, f, xn, o["h1"], o["h2"], o["q4"], o["y2026"]))
        return pd.DataFrame(rows, columns=["pair", "entry", "exec", "k", "filt", "exit", "h1", "h2", "q4", "y2026"])

    def summ(df):
        pos = lambda c: np.nan_to_num(df[c].to_numpy(), nan=-1) > 0  # noqa: E731
        a3 = pos("h1") & pos("h2") & pos("q4")
        rho = sst.spearmanr(df["h1"], df["h2"], nan_policy="omit").statistic
        nf = df["filt"] != "ALL"
        f = df[nf]
        fa3 = a3[nf.to_numpy()]
        ua = df["filt"].isin(C.USER_ATOMS).to_numpy()   # 자료로 고르지 않은 사용자 지정 원자(유망 63개는 h2·q4 개선폭으로 골랐다)
        return {"all3": int(a3.sum()), "all3_filtered_only": int((a3 & nf.to_numpy()).sum()),
                "all3_user_atoms": int((a3 & ua).sum()), "all3_promising": int((a3 & nf.to_numpy() & ~ua).sum()),
                "rows_user_atoms": int(ua.sum()),
                "max_y2026": float(f["y2026"].max()), "max_h2": float(f["h2"].max()), "max_q4": float(f["q4"].max()),
                "max_y2026_all3": float(f["y2026"][fa3].max()) if fa3.any() else np.nan,
                "h1_pos": int(pos("h1").sum()), "h2_pos": int(pos("h2").sum()), "q4_pos": int(pos("q4").sum()),
                "spearman_h1_h2": float(rho)}

    t0 = time.time()
    real = table(lambda rk, M, fi, k: M[:, fi])
    real_s = summ(real)
    print("real", real_s, f"{time.time() - t0:.0f}s", flush=True)

    def rand_mask(rk, M, fi, k):
        if fi == 0:
            return M[:, 0]
        rk, rm = rk
        out = np.zeros(len(rk), bool)
        if strat == "month":
            sel = M[:, fi] & (rk == k)
            for mo, n in pd.Series(rm[sel]).value_counts().items():
                out[RNG.choice(np.flatnonzero((rk == k) & (rm == mo)), n, replace=False)] = True
            return out
        nf = int((M[:, fi] & (rk == k)).sum())
        pool = np.flatnonzero(rk == k)
        out[RNG.choice(pool, nf, replace=False)] = True
        return out

    reps = []
    for i in range(nrep):
        reps.append(summ(table(rand_mask)))
        if i % 20 == 0:
            print(i, reps[-1], f"{time.time() - t0:.0f}s", flush=True)
    rd = pd.DataFrame(reps)
    rd.to_csv(E.RESULTS / f"verify_stat_usertable_null{'' if strat == 'none' else '_' + strat}.csv", index=False)
    a = rd["all3"].to_numpy()
    return {"n_variants": len(real), "real": real_s,
            "null_all3": {"mean": float(a.mean()), "median": float(np.median(a)), "p05": float(np.percentile(a, 5)),
                          "p95": float(np.percentile(a, 95)), "max": int(a.max()), "min": int(a.min()),
                          "pctile_of_real": float((a < real_s["all3"]).mean() * 100),
                          "p_one_sided": float((1 + (a >= real_s["all3"]).sum()) / (1 + len(a)))},
            "familywise_max": {c: {"real": real_s[c], "null_median": float(rd[c].median()), "null_p95": float(rd[c].quantile(.95)),
                                   **{f"p_{n}": float((1 + (rd[c] >= v).sum()) / (1 + len(rd)))
                                      for n, v in FW_CANDS.get(c, {}).items()}}
                               for c in ("max_y2026", "max_h2", "max_q4", "max_y2026_all3")},
            "all3_split": {c: {"real": real_s[c], "null_mean": float(rd[c].mean()), "null_p95": float(rd[c].quantile(.95)),
                               "p_one_sided": float((1 + (rd[c] >= real_s[c]).sum()) / (1 + len(rd)))}
                           for c in ("all3_user_atoms", "all3_promising")},
            "null_spearman": {"mean": float(rd.spearman_h1_h2.mean()), "p05": float(rd.spearman_h1_h2.quantile(.05)),
                              "p95": float(rd.spearman_h1_h2.quantile(.95))},
            "note": "user_table.csv 다시 읽은 세 창 복리>0 개수는 195(과제 문구 172와 다름) — 여기서는 같은 정의(h1·h2·q4 순차 복리>0)로 재현 표와 무작위 표를 비교"}


# ---------------------------------------------------------------- (3) P1 선택편향
def selection_bias():
    top = pd.read_parquet(E.RESULTS / "combine_wide_top.parquet")
    rel = pd.read_csv(E.RESULTS / "combine_wide_reliability.csv")
    cnt = json.load(open(E.RESULTS / "combine_wide_counts.json", encoding="utf-8"))
    p1 = top.iloc[0]
    w_all = float((rel.h2_pos * rel.cells).sum() / rel.cells.sum())
    w_mean = float((rel.h2_mean * rel.cells).sum() / rel.cells.sum())
    rho = sst.spearmanr(top.h1_t, top.h2_mean, nan_policy="omit").statistic
    # 상위 3000 안에서 h1 점수 대비 h2 평균 회귀
    N = cnt["combos"]
    g = 0.5772156649
    zmax = (1 - g) * sst.norm.ppf(1 - 1 / N) + g * sst.norm.ppf(1 - 1 / (N * np.e))
    # 상위 3000 은 상위 분위만 있으므로, 같은 신호 사건의 h1 분포 표준편차는 reliability 구간에서 근사
    mids = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 5.0])
    wts = rel.cells.to_numpy() / rel.cells.sum()
    mu = float((mids * wts).sum())
    sdt = float(np.sqrt((wts * (mids - mu) ** 2).sum()))
    return {
        "n_trials": N, "p1": {k: (float(v) if isinstance(v, (int, float, np.number)) else str(v)) for k, v in p1.items()},
        "reliability_h2_pos_by_h1bin": dict(zip(rel.h1_score, rel.h2_pos.round(4))),
        "reliability_h2_mean_by_h1bin": dict(zip(rel.h1_score, rel.h2_mean.round(5))),
        "all_cells_h2_pos": w_all, "all_cells_h2_mean": w_mean,
        "bin_gt4_h2_pos": float(rel.h2_pos.iloc[-1]), "bin_gt4_h2_mean": float(rel.h2_mean.iloc[-1]),
        "top3000_h2_pos": float((top.h2_mean > 0).mean()), "top3000_h2_mean_mean": float(top.h2_mean.mean()),
        "top3000_h2_mean_median": float(top.h2_mean.median()), "top3000_q4_pos": float((top.q4_mean > 0).mean()),
        "top20_h2_pos": float((top.h2_mean.iloc[:20] > 0).mean()), "top20_h2_mean": float(top.h2_mean.iloc[:20].mean()),
        "spearman_h1t_h2mean_top3000": float(rho),
        "p1_h2mean_pctile_in_top3000": float((top.h2_mean < p1.h2_mean).mean() * 100),
        "expected_max_z_iid_N": float(zmax), "h1_t_sd_across_cells_approx": sdt,
        "expected_max_t_null_scaled": float(zmax * sdt),
        "p1_h1_floor_t": float(p1.h1_t), "p1_h1_raw_t": float(p1.h1_t_raw), "p1_h1_events": int(p1.h1_n),
        "top3000_min_h1_t": float(top.h1_t.min()),
        "same_filter_exit_family_in_top20": int((top.filt.iloc[:20] == p1.filt).sum()),
    }


def main(parts):
    out = {}
    path = E.RESULTS / "verify_stat.json"
    if path.exists():
        out = json.load(open(path, encoding="utf-8"))
    if "1" in parts:
        out["candidates"] = {}
        for n, c in CANDS.items():
            t0 = time.time()
            out["candidates"][n] = null_test(n, c)
            print(n, f"{time.time() - t0:.0f}s", json.dumps(out["candidates"][n]["null"], default=float)[:600], flush=True)
        frames = [pd.read_csv(f) for f in sorted(E.RESULTS.glob("verify_stat_null_*.csv.tmp"))]
        pd.concat(frames).to_csv(E.RESULTS / "verify_stat_null.csv", index=False)
        for f in E.RESULTS.glob("verify_stat_null_*.csv.tmp"):
            f.unlink()
    if "3" in parts:
        out["selection_bias_P1"] = selection_bias()
    if "2" in parts:
        out["user_table_null"] = user_table_null()
    if "m" in parts:
        out["user_table_null_month"] = user_table_null(strat="month")
    json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    if "s" in parts:   # 후보별 요약표
        rows = []
        for n, c in out.get("candidates", {}).items():
            r = {"cand": n, "n_sel_events": c["n_events_sel"], "n_pool": c["n_events_pool"]}
            r.update({f"cand_{k}": v for k, v in c["cand"].items()})
            for tag, t in c["null"].items():
                for w in ("y2026", "h2", "q4", "aux2025"):
                    r[f"{tag}_{w}_pctile"] = t[w]["pctile"]
                    r[f"{tag}_{w}_p"] = t[w]["p_one_sided"]
                r[f"{tag}_all3_null_prob"] = t["all3_null_prob"]
            r.update({f"mc_{k}": (v if not isinstance(v, list) else f"{v[0]:.4f}~{v[1]:.4f}") for k, v in c["month_conc"].items()})
            r["aux_n"], r["aux_compound"] = c["aux2025"]["n"], c["aux2025"]["compound"]
            rows.append(r)
        pd.DataFrame(rows).to_csv(E.RESULTS / "verify_stat.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "123")
