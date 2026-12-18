"""3세대(accel2) S2 W2 확인 판정 — accel2/BRIEF.md 그대로(비용 0%만).

입력: 2026 엔진 행렬(../../results/engine/config_returns_u51_open·_u51_10·_core40_open, n_held, picks, stock_ret_open),
      2025 엔진 행렬(accel2/results/main/config_returns_2025_u51_open 등, run_engine_2025.py가 만듦), close16_2025/2026.
출력: accel2/results/main/summary.json, monthly.csv
해석(결과 전에 정함):
- 구간은 진입일 기준, 엔진 행렬의 행을 그대로 자른다. 신호가 아직 없는 날(현금, 0%)도 행에 있으면 넣는다(엔진 규칙).
  S2 W2는 2026-05-08, 2025-03-10부터 산다. 그래서 2026-05-07(현금 1일)과 2025-03-05~07(현금 3일, 03-03·04는 행 없음)이
  구간에 들어간다. 이 날을 뺀 '살아 있는 날만' 값도 함께 적는다(판정은 문자 그대로의 구간).
- 초과수익 = 구간 누적수익 − 같은 구간 EW 누적수익(%p). 계열 묶음 = 12개 설정 일별 수익의 단순 평균.
- 이동 33거래일: 구간 안 연속 33행의 log(1+r) 합 − log(1+EW) 합이 양수인 창 비율.
- 최고의 하루 = 구간에서 (전략 − EW) 일별 값이 가장 큰 날(1세대 analysis.py와 같음).
- 무작위 3종목: 연도별로 default_rng(20261218)에서 (1000, 행 수, 종목 수) 균등 난수, 진입·청산가가 있는 종목 중 가장 작은
  3개 같은 비중(1세대 규칙의 K=3만). 백분위 = 무작위 누적 < 전략 누적인 비율.
- 베타: 결정일 t까지의 16:00 종가로 낸 일간 수익 20개(t−19…t)로, 유니버스 단순 평균 일간 수익 대비 OLS 베타.
  대표 설정 고른 종목의 평균과 그날 유니버스 전 종목 평균을 진입일마다 내고 구간 평균.
- 상승·하락일: 진입일 EW 보유 수익 부호로 나눈 일평균 초과(%).
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.dirname(os.path.dirname(HERE))
F = os.path.dirname(A)
ENG = os.path.join(F, "results", "engine")
OUT = os.path.join(A, "results", "main")
SEED = 20261218
NRAND = 1000
REP = "S2|60m|W2|K3|TOP"
FAM = [f"S2|{b}|W2|K{k}|TOP" for b in ("15m", "40m", "60m", "240m") for k in (1, 3, 5)]

W26 = {"26_MayJun": ("2026-05-07", "2026-06-30"), "26_JulOct": ("2026-07-01", "2026-10-30"),
       "26_back_1102_1217": ("2026-11-02", "2026-12-17"), "26_Q4": ("2026-10-01", "2026-12-17"),
       "26_Dec": ("2026-12-01", "2026-12-17"), "26_JulDec": ("2026-07-01", "2026-12-17"),
       "26_MayJun_live_only": ("2026-05-08", "2026-06-30")}
W25 = {"25_full": ("2025-03-03", "2025-12-31"), "25_H1_MarJun": ("2025-03-03", "2025-06-30"),
       "25_H2_JulDec": ("2025-07-01", "2025-12-31"), "25_full_live_only": ("2025-03-10", "2025-12-31"),
       "25_H1_live_only": ("2025-03-10", "2025-06-30")}


def pct(x, nd=2):
    return None if x is None or not np.isfinite(x) else round(float(x) * 100, nd)


def cum(x):
    return float(np.prod(1.0 + np.asarray(x, float)) - 1.0)


def mask(idx, a, b):
    return (idx >= pd.Timestamp(a)) & (idx <= pd.Timestamp(b))


def window_metrics(r, ew, sx, nh, a, b):
    m = mask(r.index, a, b)
    rr, ee = r[m].to_numpy(), ew[m].to_numpy()
    out = {"n_days": int(m.sum()), "first": str(r.index[m][0].date()), "last": str(r.index[m][-1].date()),
           "cum": pct(cum(rr)), "cum_EW": pct(cum(ee)), "excess": pct(cum(rr) - cum(ee)),
           "hit_vs_EW": pct(np.mean(rr > ee), 1)}
    if sx is not None:
        out["cum_SOXX"] = pct(cum(sx[m].to_numpy()))
    if nh is not None:
        out["cash_days"] = int((nh[m].to_numpy() == 0).sum())
    return out


def best_day_removed(r, ew, a, b):
    m = mask(r.index, a, b)
    d = (r - ew)[m]
    bd = d.idxmax()
    keep = m & (r.index != bd)
    return {"best_day": str(bd.date()), "best_day_excess": pct(d.max()),
            "excess": pct(cum(r[m]) - cum(ew[m])), "excess_wo_best": pct(cum(r[keep]) - cum(ew[keep]))}


def rolling_share(r, ew, a, b, L=33):
    m = mask(r.index, a, b)
    lx = (np.log1p(r[m].to_numpy()) - np.log1p(ew[m].to_numpy()))
    if lx.size < L:
        return {"windows": 0}
    cs = np.concatenate([[0.0], np.cumsum(lx)])
    s = cs[L:] - cs[:-L]
    return {"windows": int(s.size), "share_positive": round(float(np.mean(s > 0)), 3),
            "median_log_excess_pct": pct(np.median(s)), "min_log_excess_pct": pct(s.min())}


def random3(stock_ret, dates, seed):
    R = stock_ret.reindex(dates).to_numpy()
    valid = np.isfinite(R)
    Rz = np.where(valid, R, 0.0)
    n, N = R.shape
    assert (valid.sum(axis=1) >= 3).all()
    rng = np.random.default_rng(seed)
    u = rng.random((NRAND, n, N))
    u[:, ~valid] = np.inf
    idx = np.argpartition(u, 2, axis=2)[..., :3]
    return np.take_along_axis(np.broadcast_to(Rz, (NRAND, n, N)), idx, axis=2).mean(axis=2)   # (NRAND, n)


def rand_pct(paths, dates, strat, a, b):
    m = mask(dates, a, b)
    dist = np.prod(1.0 + paths[:, m], axis=1) - 1.0
    x = cum(strat[m])
    return {"cum": pct(x), "percentile": round(float(np.mean(dist < x) * 100), 1),
            "rand_p50": pct(np.percentile(dist, 50)), "rand_p90": pct(np.percentile(dist, 90))}


def betas(close16, picks, dates, a, b):
    """진입일마다: 고른 종목 평균 베타, 유니버스 평균 베타(결정일까지 20개 일간 수익)."""
    c = close16.to_numpy()
    rd = np.full_like(c, np.nan)
    rd[1:] = c[1:] / c[:-1] - 1.0
    with np.errstate(invalid="ignore"):
        Bd = np.nanmean(rd, axis=1)
    sidx = {d: i for i, d in enumerate(close16.index)}
    cols = list(close16.columns)
    rows = []
    for d in dates[mask(dates, a, b)]:
        t = sidx[d] - 1                       # 결정일
        if t - 19 < 1:
            continue
        X = rd[t - 19:t + 1]
        bb = Bd[t - 19:t + 1]
        ok = np.isfinite(X).all(axis=0)
        bc = bb - bb.mean()
        beta = np.where(ok, ((X - X.mean(axis=0)) * bc[:, None]).sum(axis=0) / (bc ** 2).sum(), np.nan)
        p = picks.loc[d]
        if not p:
            continue
        pj = [cols.index(s) for s in p.split(",")]
        rows.append((np.nanmean(beta[pj]), np.nanmean(beta)))
    if not rows:
        return {"n_days": 0}
    arr = np.array(rows)
    return {"n_days": len(rows), "picks_mean_beta": round(float(arr[:, 0].mean()), 3),
            "universe_mean_beta": round(float(arr[:, 1].mean()), 3),
            "share_days_picks_beta_above_universe": round(float(np.mean(arr[:, 0] > arr[:, 1])), 3)}


def updown(r, ew, a, b):
    m = mask(r.index, a, b)
    up, dn = m & (ew > 0).to_numpy(), m & (ew < 0).to_numpy()
    return {"up_days": int(up.sum()), "up_mean_excess_pct_per_day": pct((r[up] - ew[up]).mean(), 3),
            "up_cum_excess": pct(cum(r[up]) - cum(ew[up])),
            "down_days": int(dn.sum()), "down_mean_excess_pct_per_day": pct((r[dn] - ew[dn]).mean(), 3),
            "down_cum_excess": pct(cum(r[dn]) - cum(ew[dn]))}


def months(idx, start, end):
    return [str(p) for p in pd.period_range(start, end, freq="M")]


def month_metrics(r, ew, sx, nh, fam, ym):
    p = pd.Period(ym)
    m = (r.index >= p.start_time) & (r.index <= p.end_time)
    if not m.any():
        return None
    return {"month": ym, "n_days": int(m.sum()), "rep_cum": pct(cum(r[m])), "family_cum": pct(cum(fam[m])),
            "EW_cum": pct(cum(ew[m])), "SOXX_cum": pct(cum(sx[m])),
            "rep_excess": pct(cum(r[m]) - cum(ew[m])), "family_excess": pct(cum(fam[m]) - cum(ew[m])),
            "rep_cash_days": int((nh[m].to_numpy() == 0).sum())}


def neighbors(M, windows):
    out = {}
    for W in (1, 2, 3, 5):
        cols = [c for c in M.columns if c.startswith("S2|") and f"|W{W}|" in c and c.endswith("|TOP")]
        out[f"W{W}"] = {"n_configs": len(cols), "bars": sorted({c.split("|")[1] for c in cols})}
        for wn, (a, b) in windows.items():
            m = mask(M.index, a, b)
            ex = (np.prod(1 + M.loc[m, cols].to_numpy(), axis=0) - 1) - cum(M.loc[m, "EW"])
            out[f"W{W}"][wn] = {"median_excess": pct(np.median(ex)), "share_positive": round(float(np.mean(ex > 0)), 3)}
    return out


def main():
    M26 = pd.read_parquet(os.path.join(ENG, "config_returns_u51_open.parquet"))
    N26 = pd.read_parquet(os.path.join(ENG, "n_held_u51_open.parquet"))
    P26 = pd.read_parquet(os.path.join(ENG, "picks_u51_open.parquet"))
    SR26 = pd.read_parquet(os.path.join(ENG, "stock_ret_open.parquet"))
    M25 = pd.read_parquet(os.path.join(OUT, "config_returns_2025_u51_open.parquet"))
    N25 = pd.read_parquet(os.path.join(OUT, "n_held_2025_u51_open.parquet"))
    P25 = pd.read_parquet(os.path.join(OUT, "picks_2025_u51_open_S2W2.parquet"))
    SR25 = pd.read_parquet(os.path.join(OUT, "stock_ret_open_2025.parquet"))
    C26 = pd.read_parquet(os.path.join(OUT, "close16_2026.parquet"))
    C25 = pd.read_parquet(os.path.join(OUT, "close16_2025.parquet"))
    assert M25.shape[1] == 1496 and M26.shape[1] == 1496

    S = {"brief": "accel2/BRIEF.md", "cost": "0% (본값만)", "rep": REP, "family": FAM,
         "matrices": {"2026": "results/engine/config_returns_u51_open.parquet (2026-05-05~12-17, 158행)",
                      "2025": f"accel2/results/main/config_returns_2025_u51_open.parquet ({M25.index[0].date()}~{M25.index[-1].date()}, {len(M25)}행)"},
         "rep_first_held_entry": {"2026": str(N26.index[np.argmax(N26[REP].to_numpy() > 0)].date()),
                                  "2025": str(N25.index[np.argmax(N25[REP].to_numpy() > 0)].date())}}

    yr = {"2026": (M26, N26, W26), "2025": (M25, N25, W25)}
    S["windows"] = {}
    fams = {}
    for y, (M, N, WS) in yr.items():
        fam = M[FAM].mean(axis=1)
        fams[y] = fam
        nh_f = N[FAM].min(axis=1)       # 가장 늦게 사는 설정 기준 현금
        for wn, (a, b) in WS.items():
            S["windows"][wn] = {"rep": window_metrics(M[REP], M["EW"], M["SOXX"], N[REP], a, b),
                                "family": window_metrics(fam, M["EW"], None, nh_f, a, b)}

    # 다른 체결·유니버스(2026, 참고)
    S["windows_2026_variants"] = {}
    for var in ("u51_10", "core40_open"):
        Mv = pd.read_parquet(os.path.join(ENG, f"config_returns_{var}.parquet"))
        fv = Mv[FAM].mean(axis=1)
        S["windows_2026_variants"][var] = {wn: {"rep_excess": pct(cum(Mv[REP][mask(Mv.index, a, b)]) - cum(Mv["EW"][mask(Mv.index, a, b)])),
                                                "family_excess": pct(cum(fv[mask(Mv.index, a, b)]) - cum(Mv["EW"][mask(Mv.index, a, b)]))}
                                           for wn, (a, b) in W26.items()}

    # 1세대 묶음 숫자 재현(S2 W2 12개 중앙값, 시가 체결)
    rep_chk = {}
    for wn in ("26_JulOct", "26_back_1102_1217", "26_Q4", "26_Dec"):
        a, b = W26[wn]
        m = mask(M26.index, a, b)
        ex = (np.prod(1 + M26.loc[m, FAM].to_numpy(), axis=0) - 1) - cum(M26.loc[m, "EW"])
        rep_chk[wn] = pct(np.median(ex))
    S["gen1_median_reproduction_u51_open"] = {"brief_says": [7.7, 22.3, 11.8, 12.2], "recomputed": rep_chk}

    # 월별
    mrows = []
    for y, (M, N, _) in yr.items():
        rng = ("2026-05", "2026-12") if y == "2026" else ("2025-03", "2025-12")
        for ym in months(M.index, *rng):
            row = month_metrics(M[REP], M["EW"], M["SOXX"], N[REP], fams[y], ym)
            if row:
                mrows.append(row)
    mdf = pd.DataFrame(mrows)
    mdf.to_csv(os.path.join(OUT, "monthly.csv"), index=False, encoding="utf-8-sig")
    S["monthly"] = {r["month"]: {"rep_excess": r["rep_excess"], "family_excess": r["family_excess"], "n_days": r["n_days"]}
                    for r in mrows}

    # 견고성
    rob = {}
    rob["rolling33_share_positive"] = {
        "2026_JulDec": {"rep": rolling_share(M26[REP], M26["EW"], *W26["26_JulDec"]),
                        "family": rolling_share(fams["2026"], M26["EW"], *W26["26_JulDec"])},
        "2025_full": {"rep": rolling_share(M25[REP], M25["EW"], *W25["25_full"]),
                      "family": rolling_share(fams["2025"], M25["EW"], *W25["25_full"])}}
    rob["best_day_removed_1102_1217"] = {"rep": best_day_removed(M26[REP], M26["EW"], *W26["26_back_1102_1217"]),
                                        "family": best_day_removed(fams["2026"], M26["EW"], *W26["26_back_1102_1217"])}
    rob["best_day_removed_other"] = {
        "26_MayJun_rep": best_day_removed(M26[REP], M26["EW"], *W26["26_MayJun"]),
        "25_full_rep": best_day_removed(M25[REP], M25["EW"], *W25["25_full"])}
    p26 = random3(SR26, M26.index, SEED)
    p25 = random3(SR25, M25.index, SEED)
    rob["random3_percentile"] = {"rule": "연도별 default_rng(20261218), (1000×행×종목) 균등 난수, 진입·청산가 있는 종목 중 최소 3개 같은 비중"}
    for wn, (a, b), P, M, y in (("26_MayJun", W26["26_MayJun"], p26, M26, "2026"),
                                ("26_back_1102_1217", W26["26_back_1102_1217"], p26, M26, "2026"),
                                ("26_JulOct", W26["26_JulOct"], p26, M26, "2026"),
                                ("25_full", W25["25_full"], p25, M25, "2025")):
        rob["random3_percentile"][wn] = {"rep": rand_pct(P, M.index, M[REP].to_numpy(), a, b),
                                         "family": rand_pct(P, M.index, fams[y].to_numpy(), a, b)}
    rob["beta20_prior_closes"] = {
        "26_MayJun": betas(C26, P26[REP], M26.index, *W26["26_MayJun"]),
        "26_JulDec": betas(C26, P26[REP], M26.index, *W26["26_JulDec"]),
        "25_full": betas(C25, P25[REP], M25.index, *W25["25_full"])}
    rob["updown_split_EW_sign"] = {
        "26_MayJun": {"rep": updown(M26[REP], M26["EW"], *W26["26_MayJun"]), "family": updown(fams["2026"], M26["EW"], *W26["26_MayJun"])},
        "26_JulDec": {"rep": updown(M26[REP], M26["EW"], *W26["26_JulDec"]), "family": updown(fams["2026"], M26["EW"], *W26["26_JulDec"])},
        "25_full": {"rep": updown(M25[REP], M25["EW"], *W25["25_full"]), "family": updown(fams["2025"], M25["EW"], *W25["25_full"])}}
    S["robustness"] = rob

    # 이웃(참고)
    S["neighbors_S2_TOP_median_excess"] = {
        "2025": neighbors(M25, {"25_full": W25["25_full"], "25_H1_MarJun": W25["25_H1_MarJun"], "25_H2_JulDec": W25["25_H2_JulDec"]}),
        "2026": neighbors(M26, {"26_MayJun": W26["26_MayJun"], "26_JulOct": W26["26_JulOct"], "26_back_1102_1217": W26["26_back_1102_1217"]})}

    # 판정
    w = S["windows"]
    mo = [S["monthly"][f"2026-{m:02d}"]["rep_excess"] for m in range(7, 13)]
    crit = {
        "1_rep_beats_EW_2026_0507_0630": {"rep_excess": w["26_MayJun"]["rep"]["excess"],
                                          "live_only_excess": w["26_MayJun_live_only"]["rep"]["excess"]},
        "2_rep_beats_EW_2025_full": {"rep_excess": w["25_full"]["rep"]["excess"],
                                     "live_only_excess": w["25_full_live_only"]["rep"]["excess"]},
        "3_family_beats_EW_in_1_and_2": {"family_excess_26_MayJun": w["26_MayJun"]["family"]["excess"],
                                         "family_excess_25_full": w["25_full"]["family"]["excess"],
                                         "live_only": [w["26_MayJun_live_only"]["family"]["excess"], w["25_full_live_only"]["family"]["excess"]]},
        "4_rep_2026_JulDec_monthly_pos_ge4of6": {"monthly_excess_07_12": mo, "positive_months": int(sum(x > 0 for x in mo))},
        "5_rep_1102_1217_excess_wo_best_day_pos": {k: rob["best_day_removed_1102_1217"]["rep"][k]
                                                   for k in ("best_day", "best_day_excess", "excess", "excess_wo_best")},
    }
    crit["1_rep_beats_EW_2026_0507_0630"]["pass"] = bool(crit["1_rep_beats_EW_2026_0507_0630"]["rep_excess"] > 0)
    crit["2_rep_beats_EW_2025_full"]["pass"] = bool(crit["2_rep_beats_EW_2025_full"]["rep_excess"] > 0)
    c3 = crit["3_family_beats_EW_in_1_and_2"]
    c3["pass"] = bool(c3["family_excess_26_MayJun"] > 0 and c3["family_excess_25_full"] > 0)
    crit["4_rep_2026_JulDec_monthly_pos_ge4of6"]["pass"] = bool(crit["4_rep_2026_JulDec_monthly_pos_ge4of6"]["positive_months"] >= 4)
    crit["5_rep_1102_1217_excess_wo_best_day_pos"]["pass"] = bool(crit["5_rep_1102_1217_excess_wo_best_day_pos"]["excess_wo_best"] > 0)
    for c in crit.values():
        if "live_only_excess" in c:
            c["live_only_same_sign"] = bool((c["live_only_excess"] > 0) == c["pass"])
    allp = all(c["pass"] for c in crit.values())
    S["criteria"] = crit
    S["all_pass"] = allp
    S["verdict"] = "관찰 후보 — 종이 기록" if allp else "연구 기록"
    S["verdict_note"] = "사후 발견(3세대, 같은 11~12월 창 34번째 탐색)이라 통과해도 주문 규칙이 아니다(BRIEF)."
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(S, fh, ensure_ascii=False, indent=1)
    print(json.dumps({"criteria": crit, "verdict": S["verdict"]}, ensure_ascii=False, indent=1))
    print(json.dumps({k: {"rep": v["rep"]["excess"], "fam": v["family"]["excess"], "rep_cum": v["rep"]["cum"],
                          "EW": v["rep"]["cum_EW"]} for k, v in w.items()}, ensure_ascii=False))
    print(mdf.to_string(index=False))
    print(json.dumps(rob, ensure_ascii=False)[:6000])
    print(json.dumps(S["neighbors_S2_TOP_median_excess"], ensure_ascii=False))
    print(json.dumps(S["gen1_median_reproduction_u51_open"], ensure_ascii=False))
    print(json.dumps(S["windows_2026_variants"], ensure_ascii=False))


if __name__ == "__main__":
    main()
