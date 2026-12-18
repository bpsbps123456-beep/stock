"""accel2 검증: (1) indep·엔진·세 번째 구현 대조 (2) 판정 5개 새 코드로 재계산 (3) 반박 시도(사후 탐색, 설명용).

비용 0%만. 출력: accel2/results/verify/verify.json, series_*.parquet
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import A, F, hold_returns, load_year, run_strategy, s2_signals  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = os.path.join(A, "results/verify")
os.makedirs(OUT, exist_ok=True)
REP = "S2|60m|W2|K3|TOP"
FAM = [f"S2|{b}|W2|K{k}|TOP" for b in ["15m", "40m", "60m", "240m"] for k in (1, 3, 5)]


def cum(x):
    return float(np.prod(1 + np.asarray(x, float)) - 1) * 100


def win(df, lo, hi):
    return df.loc[pd.Timestamp(lo):pd.Timestamp(hi)]


def exc(r, ew):
    return cum(r) - cum(ew)


def stats(r, ew):
    d = np.asarray(r, float) - np.asarray(ew, float)
    n = len(d)
    return dict(n=n, cum=round(cum(r), 2), ew=round(cum(ew), 2), excess_pp=round(exc(r, ew), 2),
                mean_daily_excess_bp=round(float(d.mean()) * 1e4, 1),
                t=round(float(d.mean() / (d.std(ddof=1) / np.sqrt(n))), 2) if n > 2 else None,
                hit=round(float((d > 0).mean()) * 100, 1))


res = {"cost": "0%", "role": "verify (reconcile + adversarial); 엔진·indep 코드 미열람, BRIEF 부록으로 세 번째 구현"}

# ---------------------------------------------------------------- 자료
Y26 = load_year(os.path.join(F, "cache/sip5m"))
Y25 = load_year(os.path.join(F, "cache/sip5m_2025"))
res["data"] = {y: dict(sessions=len(Y["dates"]), first=str(Y["dates"][0].date()), last=str(Y["dates"][-1].date()),
                       early_close=[str(d.date()) for d in Y["early"]], absent=Y["absent"], n_tickers=len(Y["tick"]))
               for y, Y in (("2026", Y26), ("2025", Y25))}

# ---------------------------------------------------------------- 1. 대조
eng26 = pd.read_parquet(os.path.join(F, "results/engine/config_returns_u51_open.parquet"))
eng25 = pd.read_parquet(os.path.join(A, "results/main/config_returns_2025_u51_open.parquet"))
eng26_10 = pd.read_parquet(os.path.join(F, "results/engine/config_returns_u51_10.parquet"))
ind26 = pd.read_parquet(os.path.join(A, "results/indep/returns_2026.parquet"))
ind25 = pd.read_parquet(os.path.join(A, "results/indep/returns_2025.parquet"))
pk26 = pd.read_parquet(os.path.join(F, "results/engine/picks_u51_open.parquet"))[REP]
pk25 = pd.read_parquet(os.path.join(A, "results/main/picks_2025_u51_open_S2W2.parquet"))[REP]


def ind_picks(path):
    p = pd.read_csv(path, parse_dates=["entry_date"])
    p = p.sort_values(["entry_date", "rank"])
    return p.groupby("entry_date").ticker.apply(lambda s: ",".join(s))


def cmp_series(a, b, ca, cb):
    ca2, cb2 = "L:" + ca, "R:" + cb
    j = a[[ca]].rename(columns={ca: ca2}).join(b[[cb]].rename(columns={cb: cb2}), how="outer")
    ca, cb = ca2, cb2
    both = j.dropna()
    d = (both[ca] - both[cb]).abs()
    only_a = j[j[cb].isna()].index
    only_b = j[j[ca].isna()].index
    return dict(common=len(both), max_abs_diff=float(d.max()), mismatch_days_gt_1e12=int((d > 1e-12).sum()),
                only_left=[str(x.date()) for x in only_a], only_right=[str(x.date()) for x in only_b],
                right_values_on_only_right_days=({str(x.date()): round(float(j.loc[x, cb]), 6) for x in only_b}
                                                 if len(only_b) <= 6 else f"{len(only_b)} days"))


def cmp_picks(a, b):
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1)
    j = j[(j.a.fillna("") != "") | (j.b.fillna("") != "")]
    both = j.dropna()
    ordered = (both.a == both.b)
    sets = both.apply(lambda r: set(r.a.split(",")) == set(r.b.split(",")), axis=1)
    return dict(days=len(j), common=len(both), ordered_equal=int(ordered.sum()), set_equal=int(sets.sum()),
                first_diff=[str(x.date()) for x in both.index[~sets]][:5])


rec = {}
# indep vs 엔진
rec["indep_vs_engine_2026_rep"] = cmp_series(ind26, eng26, REP, REP)
rec["indep_vs_engine_2026_EW"] = cmp_series(ind26, eng26, "EW", "EW")
rec["indep_vs_main_2025_rep"] = cmp_series(ind25, eng25, REP, REP)
rec["indep_vs_main_2025_EW"] = cmp_series(ind25, eng25, "EW", "EW")
ip26, ip25 = ind_picks(os.path.join(A, "results/indep/picks_2026.csv")), ind_picks(os.path.join(A, "results/indep/picks_2025.csv"))
rec["picks_indep_vs_engine_2026"] = cmp_picks(ip26, pk26.replace("", np.nan))
rec["picks_indep_vs_main_2025"] = cmp_picks(ip25, pk25.replace("", np.nan))

# 세 번째 구현
H26o, H25o = hold_returns(Y26, "open"), hold_returns(Y25, "open")
H26t, H25t = hold_returns(Y26, "10"), hold_returns(Y25, "10")
SIG26 = {b: s2_signals(Y26, b) for b in ["15m", "40m", "60m", "240m"]}
SIG25 = {b: s2_signals(Y25, b) for b in ["15m", "40m", "60m", "240m"]}


def fam_runs(Y, SIG, H):
    out = {}
    for c in FAM:
        b, k = c.split("|")[1], int(c.split("|")[3][1])
        out[c] = run_strategy(Y, SIG[b]["S2"], SIG[b]["S0"], k, H)
    return out


my26, my25 = fam_runs(Y26, SIG26, H26o), fam_runs(Y25, SIG25, H25o)
my26t, my25t = fam_runs(Y26, SIG26, H26t), fam_runs(Y25, SIG25, H25t)


def mat(runs):
    m = pd.DataFrame({c: r["ret"] for c, r in runs.items()})
    m["EW"] = runs[REP]["ew"]
    return m


M26, M25, M26t, M25t = mat(my26), mat(my25), mat(my26t), mat(my25t)
for nm, m in (("open_2026", M26), ("open_2025", M25), ("t10_2026", M26t), ("t10_2025", M25t)):
    m.to_parquet(os.path.join(OUT, f"series_{nm}.parquet"))
third = {}
for c in FAM + ["EW"]:
    third[f"2026|{c}"] = {k: v for k, v in cmp_series(M26, eng26, c, c).items() if k in ("common", "max_abs_diff", "mismatch_days_gt_1e12", "only_right")}
    third[f"2025|{c}"] = {k: v for k, v in cmp_series(M25, eng25, c, c).items() if k in ("common", "max_abs_diff", "mismatch_days_gt_1e12", "only_right")}
for c in (REP, "EW"):
    third[f"2026_10:00|{c}"] = {k: v for k, v in cmp_series(M26t, eng26_10, c, c).items() if k in ("common", "max_abs_diff", "mismatch_days_gt_1e12", "only_right")}
third["vs_indep_2026_rep"] = cmp_series(ind26, M26, REP, REP)
third["vs_indep_2025_rep"] = cmp_series(ind25, M25, REP, REP)
third["picks_vs_engine_2026"] = cmp_picks(my26[REP]["picks"].replace("", np.nan), pk26.replace("", np.nan))
third["picks_vs_main_2025"] = cmp_picks(my25[REP]["picks"].replace("", np.nan), pk25.replace("", np.nan))
# 엔진의 종목 보유 수익 행렬과 대조
sr26 = pd.read_parquet(os.path.join(F, "results/engine/stock_ret_open.parquet"))
sr25 = pd.read_parquet(os.path.join(A, "results/main/stock_ret_open_2025.parquet"))
for y, Y, H, sr in (("2026", Y26, H26o, sr26), ("2025", Y25, H25o, sr25)):
    mine = pd.DataFrame(H, index=Y["dates"], columns=Y["tick"])
    cols = [c for c in sr.columns if c in mine.columns]
    d = (mine.loc[sr.index, cols] - sr[cols]).abs()
    nanmis = int((mine.loc[sr.index, cols].isna() != sr[cols].isna()).values.sum())
    third[f"stock_ret_open_{y}"] = dict(max_abs_diff=float(np.nanmax(d.values)), nan_pattern_mismatch=nanmis)
max_fam = max(v["max_abs_diff"] for k, v in third.items() if isinstance(v, dict) and "max_abs_diff" in v and "|" in k)
rec["third_impl"] = third
rec["third_impl_max_abs_diff_all_family_and_EW"] = max_fam
res["reconcile"] = rec

# ---------------------------------------------------------------- 2. 판정(엔진 행렬, 새 코드)
WIN = {"26_MayJun": ("2026-05-07", "2026-06-30"), "26_JulOct": ("2026-07-01", "2026-10-30"),
       "26_back": ("2026-11-02", "2026-12-17"), "26_Q4": ("2026-10-01", "2026-12-17"),
       "26_Dec": ("2026-12-01", "2026-12-17"), "26_JulDec": ("2026-07-01", "2026-12-17"),
       "25_full": ("2025-03-03", "2025-12-31"), "25_H1": ("2025-03-03", "2025-06-30"), "25_H2": ("2025-07-01", "2025-12-31")}


def judge(m26, m25, label):
    f26 = m26[FAM].mean(axis=1)
    f25 = m25[FAM].mean(axis=1)
    out = {"windows": {}}
    for w, (lo, hi) in WIN.items():
        m, f = (m26, f26) if w.startswith("26") else (m25, f25)
        mm, ff = win(m, lo, hi), win(f, lo, hi)
        out["windows"][w] = dict(n=len(mm), first=str(mm.index[0].date()), last=str(mm.index[-1].date()),
                                 rep_excess=round(exc(mm[REP], mm.EW), 2), fam_excess=round(exc(ff, mm.EW), 2),
                                 rep_cum=round(cum(mm[REP]), 2), ew_cum=round(cum(mm.EW), 2))
    mo = {}
    for p in pd.period_range("2026-07", "2026-12", freq="M"):
        mm = m26[m26.index.to_period("M") == p]
        mo[str(p)] = round(exc(mm[REP], mm.EW), 2)
    b = win(m26, *WIN["26_back"])
    dd = b[REP] - b.EW
    bd = dd.idxmax()
    rest = b.drop(bd)
    bd2 = b[REP].idxmax()
    rest2 = b.drop(bd2)
    W = out["windows"]
    c = {
        "1_rep_2026_MayJun": W["26_MayJun"]["rep_excess"] > 0,
        "2_rep_2025": W["25_full"]["rep_excess"] > 0,
        "3_family_both": W["26_MayJun"]["fam_excess"] > 0 and W["25_full"]["fam_excess"] > 0,
        "4_months_pos_ge4": sum(v > 0 for v in mo.values()) >= 4,
        "5_back_ex_best_day": exc(rest[REP], rest.EW) > 0,
    }
    out.update(monthly_2026=mo, months_positive=sum(v > 0 for v in mo.values()),
               best_day_by_excess=dict(day=str(bd.date()), day_excess_pp=round(float(dd[bd]) * 100, 2),
                                       excess_without=round(exc(rest[REP], rest.EW), 2)),
               best_day_by_rep_return=dict(day=str(bd2.date()), excess_without=round(exc(rest2[REP], rest2.EW), 2)),
               criteria={k: bool(v) for k, v in c.items()}, all_pass=bool(all(c.values())),
               verdict="관찰 후보 — 종이 기록" if all(c.values()) else "연구 기록", source=label)
    return out


J_eng = judge(eng26, eng25, "engine matrices")
J_mine = judge(M26, M25, "third implementation")
# 2025를 03-03 진입부터(엔진 행렬은 03-05부터; 03-03·03-04는 모든 설정이 현금, EW만 있음)
ew0 = {Y25["dates"][0]: float(np.nanmean(H25o[0]))}
ew_pre = pd.Series(ew0)
m25x = pd.concat([pd.DataFrame({REP: 0.0, "EW": ew_pre}), M25[[REP, "EW"]]])
J_eng["2025_from_0303_note"] = dict(
    engine_matrix_first_entry=str(eng25.index[0].date()),
    my_series_first_entry=str(M25.index[0].date()),
    excess_with_0303_0304_EW=round(exc(m25x[REP], m25x.EW), 2),
    ew_0303=round(ew0[Y25["dates"][0]] * 100, 2),
    ew_0304=round(float(M25.EW.iloc[0]) * 100, 2) if M25.index[0] == Y25["dates"][1] else None)
res["judgment_engine"] = J_eng
res["judgment_third_impl"] = J_mine

# ---------------------------------------------------------------- 3. 반박 시도(사후, 설명용)
probe = {"label": "POST-HOC PROBES (설명용, 판정 아님). 비용 0%."}


def logret(Y, lag_hi, lag_lo):
    """decision t: log(C_{t-lag_hi}/C_{t-lag_lo}) (lag_hi < lag_lo)."""
    C = Y["close16"]
    S, N = C.shape
    out = np.full((S, N), np.nan)
    for t in range(lag_lo, S):
        out[t] = np.log(C[t - lag_hi] / C[t - lag_lo])
    return out


def spearman_rows(a, b):
    vals = []
    for t in range(a.shape[0]):
        ok = ~np.isnan(a[t]) & ~np.isnan(b[t])
        if ok.sum() > 5:
            vals.append(pd.Series(a[t][ok]).corr(pd.Series(b[t][ok]), method="spearman"))
    return round(float(np.mean(vals)), 3) if vals else None


def resid(sig, X1, X2):
    out = np.full_like(sig, np.nan)
    for t in range(sig.shape[0]):
        ok = ~np.isnan(sig[t]) & ~np.isnan(X1[t]) & ~np.isnan(X2[t])
        if ok.sum() < 10:
            continue
        z = lambda v: (v - v.mean()) / v.std()
        Xm = np.column_stack([np.ones(ok.sum()), z(X1[t][ok]), z(X2[t][ok])])
        y = z(sig[t][ok])
        beta = np.linalg.lstsq(Xm, y, rcond=None)[0]
        out[t][ok] = y - Xm @ beta
    return out


EVAL = {"2026": ("2026-05-08", "2026-12-17"), "2025": ("2025-03-10", "2025-12-31")}
for y, Y, SIG, H in (("2026", Y26, SIG26, H26o), ("2025", Y25, SIG25, H25o)):
    s = SIG["60m"]
    mom2 = logret(Y, 0, 2)
    negprior = -logret(Y, 2, 4)
    diff = mom2 + negprior
    sigs = {
        "S2_60m_W2 (rep)": s["S2"],
        "S0_W2 = 2d momentum log(C_t/C_t-2)": mom2,
        "-S0 prior = -log(C_t-2/C_t-4) (reversal)": negprior,
        "difference (2d ret accel, no slope)": diff,
        "S1_60m recent W2 alone": s["S1r"],
        "-S1_60m prior W2 alone": -s["S1p"],
        "S2 residual after mom2 & negprior": resid(s["S2"], mom2, negprior),
    }
    lo, hi = EVAL[y]
    base = run_strategy(Y, s["S2"], s["S0"], 3, H, lo, hi)
    tab = {}
    for nm, sg in sigs.items():
        r = run_strategy(Y, sg, s["S0"], 3, H, lo, hi)
        st = stats(r.ret, r.ew)
        ov = np.mean([len(set(a.split(",")) & set(b.split(","))) for a, b in zip(r.picks, base.picks) if a and b])
        st["avg_overlap_with_rep_picks_of3"] = round(float(ov), 2)
        tab[nm] = st
    probe[f"decomposition_{y}"] = dict(window=f"{lo}..{hi}", K=3, results=tab,
                                       mean_daily_spearman_S2_vs={"mom2": spearman_rows(s["S2"], mom2),
                                                                  "negprior": spearman_rows(s["S2"], negprior),
                                                                  "diff": spearman_rows(s["S2"], diff)})

    # 분산(같은 보유일 단면 표준편차 = 사후, 결정일 단면 표준편차 = 사전)
    dates = Y["dates"]
    sd_post = pd.Series(np.nanstd(H, axis=1, ddof=1), index=dates)
    lr = np.log(Y["close16"][1:] / Y["close16"][:-1])
    sd_pre_dec = pd.Series(np.r_[np.nan, np.nanstd(lr, axis=1, ddof=1)], index=dates)  # 결정일 t의 값
    sd_pre = pd.Series(sd_pre_dec.shift(1).values, index=dates)                       # 진입일 e=t+1로 옮김
    dsp = {}
    for nm, sd in (("ex_post_same_holding_day", sd_post), ("ex_ante_decision_day", sd_pre)):
        sdw = sd.reindex(base.index)
        med = sdw.median()
        hiR, loR = base[sdw > med], base[sdw <= med]
        dsp[nm] = dict(median_sd_pct=round(float(med) * 100, 2), high=stats(hiR.ret, hiR.ew), low=stats(loR.ret, loR.ew))
    probe[f"dispersion_{y}"] = dsp

    # 한 종목 빼기(종목을 유니버스·EW에서 통째로 빼고 다시 순위)
    loo_w = {"2026": [("2026-11-02", "2026-12-17")], "2025": [("2025-03-10", "2025-12-31"), ("2025-03-03", "2025-12-31")]}[y]
    allr = {}
    for n, tk in enumerate(Y["tick"]):
        allowed = np.ones(len(Y["tick"]), bool)
        allowed[n] = False
        allr[tk] = run_strategy(Y, s["S2"], s["S0"], 3, H, allowed=allowed)
    full = run_strategy(Y, s["S2"], s["S0"], 3, H)
    loo = {}
    for lo2, hi2 in loo_w:
        b0 = win(full, lo2, hi2)
        ex = {tk: exc(win(r, lo2, hi2).ret, win(r, lo2, hi2).ew) for tk, r in allr.items()}
        srt = sorted(ex.items(), key=lambda kv: kv[1])
        loo[f"{lo2}..{hi2}"] = dict(baseline=round(exc(b0.ret, b0.ew), 2), worst=[(k, round(v, 2)) for k, v in srt[:3]],
                                    best=[(k, round(v, 2)) for k, v in srt[-2:]], n_negative=sum(v <= 0 for v in ex.values()))
    probe[f"leave_one_ticker_out_{y}"] = loo

# 2025 월별
mo25 = {}
for p in pd.period_range("2025-03", "2025-12", freq="M"):
    mm = M25[M25.index.to_period("M") == p]
    mo25[str(p)] = round(exc(mm[REP], mm.EW), 2)
probe["monthly_2025_rep_excess"] = dict(values=mo25, positive=sum(v > 0 for v in mo25.values()), of=len(mo25),
                                        note="3월은 03-05~03-07 현금일(0%) 포함, 03-03·03-04 진입 없음")
mo25f = {}
F25 = M25[FAM].mean(axis=1)
for p in pd.period_range("2025-03", "2025-12", freq="M"):
    sel = M25.index.to_period("M") == p
    mo25f[str(p)] = round(exc(F25[sel], M25.EW[sel]), 2)
probe["monthly_2025_family_excess"] = dict(values=mo25f, positive=sum(v > 0 for v in mo25f.values()))

# 10:00 체결
t10 = {}
for w, (lo, hi) in WIN.items():
    m = M26t if w.startswith("26") else M25t
    mm = win(m, lo, hi)
    f = mm[FAM].mean(axis=1)
    t10[w] = dict(rep_excess=round(exc(mm[REP], mm.EW), 2), fam_excess=round(exc(f, mm.EW), 2), n=len(mm))
probe["execution_10am"] = dict(rule="진입·청산 = 09:30~09:55 마지막 5분봉 종가, 마지막 진입일은 16:00 종가", windows=t10)

res["probes"] = probe


def conv(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(type(o))


with open(os.path.join(OUT, "verify.json"), "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=1, default=conv)
print("written", os.path.join(OUT, "verify.json"))
