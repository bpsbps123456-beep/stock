"""반박 검증(R1 단독·청산 효과 분리, 2026-12-07).
(2) 같은 전제·같은 청산의 아무 40분봉(월 × 한국 시각(시) 층화) 5,000회 p값 — 거래 맞춤(순차 거래 수·층)과 사건 맞춤(순차 전 사건 수·층) 둘 다.
    2026 달력 월 블록 부트스트랩 95% 구간(거래 없는 달 = 0), 최고 달·최고 두 달 빼기, 2025-09~12 보조.
(3) 같은 무작위 표본에 SL5TP5|C1 과 C1 을 함께 걸어 '브래킷 개선폭'(브래킷 − C1) 분포를 R1 개선폭과 비교. 전제 안 모든 봉 순차 성과도.
결과: ../regime/verify2_single.json
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json

import numpy as np
import pandas as pd
from numba import njit

import engine as E
import verify2_familynull as V

OUT = E.ROOT / "regime"
CANDS = {
    "R1": dict(pair="SOXL>SOXS", entry="close", exec="kst", k=2, filt="reg.ema20.close", exit="SL5TP5|C1", alt="C1"),
    "R2": dict(pair="SOXX>SOXS", entry="break", exec="free", k=5, filt="reg.ema5.close", exit="SL0TP5|C2", alt="C2"),
    "R0": dict(pair="SOXL>SOXS", entry="close", exec="free", k=4, filt="reg.sma30.close", exit="C0", alt="C1"),
}
N_DRAW = 5000


@njit(cache=True)
def draws2(pool, offs, need, t_in, XT, R, n_draw, seed):
    """층별 비복원 추출 → 열마다 따로 순차 복리. R, XT: (n, C)."""
    np.random.seed(seed)
    C = R.shape[1]
    out = np.empty((n_draw, C))
    tot = 0
    for g in range(len(need)):
        tot += min(need[g], offs[g + 1] - offs[g])
    buf = np.empty(tot, np.int64)
    for d in range(n_draw):
        q = 0
        for g in range(len(need)):
            a, b = offs[g], offs[g + 1]
            sz = b - a
            c = min(need[g], sz)
            tmp = pool[a:b].copy()
            for i in range(c):
                j = i + np.random.randint(sz - i)
                tmp[i], tmp[j] = tmp[j], tmp[i]
                buf[q] = tmp[i]
                q += 1
        idx = np.sort(buf[:q])
        for cc in range(C):
            free = -1
            cm = 1.0
            for e in idx:
                r = R[e, cc]
                if np.isnan(r) or XT[e, cc] < 0:
                    continue
                if t_in[e] >= free:
                    free = XT[e, cc]
                    cm *= 1 + r
            out[d, cc] = cm - 1
    return out


def strata_key(month, kh):
    return np.where(month < 0, -10000 + kh, month * 100 + kh)


def run(name, c):
    exe = E.PAIRS[c["pair"]][1]
    d = V.load(c["pair"], c["entry"], c["exec"])
    a = V.load(c["pair"], "all", c["exec"])
    fi = V.NAMES.index(c["filt"])
    si, sa = V.EXITS.index(c["exit"]), V.EXITS.index(c["alt"])
    M, Ma = d.masks(0), a.masks(0)
    out = {"cand": c}
    sel = M[fi] & (d.k == c["k"])
    res = {}
    for lab, s in (("main", si), ("alt", sa)):
        take = V.seq_take(d.t_in, d.XT[:, s], d.R[:, s], sel)
        r = d.R[:, s]
        res[lab] = (take, r)
        out[f"{lab}_y2026"] = V.comp(r[take & d.w26])
        out[f"{lab}_n2026"] = int((take & d.w26).sum())
    take, r = res["main"]
    out["aux2025"] = V.comp(r[take & d.w25])
    out["h1"], out["h2"], out["q4"] = (V.comp(r[take & w]) for w in (d.wh1, d.wh2, d.wq4))
    # 이벤트 단위 평균
    ev26 = sel & d.w26
    out["event_mean_main"] = float(np.nanmean(d.R[ev26, si]))
    out["event_mean_alt"] = float(np.nanmean(d.R[ev26, sa]))
    okA = Ma[fi] & a.w26
    out["anybar_event_mean_main"] = float(np.nanmean(a.R[okA, si]))
    out["anybar_event_mean_alt"] = float(np.nanmean(a.R[okA, sa]))
    # 전제 안 모든 봉 순차
    for lab, s in (("main", si), ("alt", sa)):
        tk = V.seq_take(a.t_in, a.XT[:, s], a.R[:, s], Ma[fi])
        out[f"allbars_seq_{lab}_y2026"] = V.comp(a.R[:, s][tk & a.w26])
        out[f"allbars_seq_{lab}_n"] = int((tk & a.w26).sum())

    # ----- 무작위(층화)
    ka = strata_key(a.month, a.kh)
    valid = okA & ~np.isnan(a.R[:, si]) & ~np.isnan(a.R[:, sa])
    RR = np.ascontiguousarray(a.R[:, [si, sa]])
    XX = np.ascontiguousarray(a.XT[:, [si, sa]])
    for mode, src in (("trade", take & d.w26), ("event", ev26 & ~np.isnan(d.R[:, si]))):
        kd = strata_key(d.month[src], d.kh[src])
        cnt = pd.Series(kd).value_counts()
        pools, need, short = [], [], 0
        for sk, cc in cnt.items():
            idx = np.flatnonzero(valid & (ka == sk))
            if len(idx) == 0:
                short += cc
                continue
            short += max(0, cc - len(idx))
            pools.append(idx)
            need.append(cc)
        offs = np.r_[0, np.cumsum([len(x) for x in pools])].astype(np.int64)
        nd = draws2(np.concatenate(pools).astype(np.int64), offs, np.array(need, np.int64), a.t_in, XX, RR, N_DRAW,
                    20261207 + len(name) * 7 + (mode == "event"))
        obs_m, obs_a = out["main_y2026"], out["alt_y2026"]
        upl = nd[:, 0] - nd[:, 1]
        out[f"null_{mode}"] = {
            "n_strata": len(need), "matched": int(sum(need)), "unfilled": int(short),
            "main_median": float(np.median(nd[:, 0])), "main_p90": float(np.quantile(nd[:, 0], 0.9)),
            "main_p95": float(np.quantile(nd[:, 0], 0.95)),
            "p_main": float((nd[:, 0] >= obs_m).mean()),
            "alt_median": float(np.median(nd[:, 1])),
            "uplift_obs": float(obs_m - obs_a), "uplift_null_median": float(np.median(upl)),
            "uplift_null_p95": float(np.quantile(upl, 0.95)), "p_uplift": float((upl >= obs_m - obs_a).mean()),
            "P(null_main>0)": float((nd[:, 0] > 0).mean()),
        }
    # ----- 월 블록 부트스트랩(2026 달력 월, 거래 없는 달 0)
    m26 = take & d.w26
    mon = pd.Series(r[m26]).groupby(d.month[m26]).apply(lambda z: float(np.prod(1 + z) - 1))
    allm = np.array([mon.get(i, 0.0) for i in range(12)])
    out["monthly"] = {V.MONTHS26[i]: round(allm[i] * 100, 2) for i in range(12)}
    rng = np.random.default_rng(7)
    bs = np.prod(1 + allm[rng.integers(0, 12, size=(10000, 12))], axis=1) - 1
    out["boot_ci95"] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
    out["boot_P<=0"] = float((bs <= 0).mean())
    srt = np.argsort(allm)[::-1]
    out["drop_best_month"] = float(np.prod(1 + np.delete(allm, srt[:1])) - 1)
    out["drop_best2_months"] = float(np.prod(1 + np.delete(allm, srt[:2])) - 1)
    out["best_months"] = [V.MONTHS26[i] for i in srt[:2]]
    out["months_pos_frac_traded"] = float(np.mean(mon.to_numpy() > 0))
    return out


def main():
    res = {k: run(k, c) for k, c in CANDS.items()}
    json.dump(res, open(OUT / "verify2_single.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
