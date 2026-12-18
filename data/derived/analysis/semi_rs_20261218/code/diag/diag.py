"""베타·반등 탄력 진단과 사례(BRIEF §6). 선택에 쓰지 않는 진단이다. DD_W·2×2·best-IC 선택 등은 사후(post-hoc) 표시.

사용: py code/diag/diag.py  (작업 폴더 무관)
입력: results/engine/*(신호·보유 수익·설정 수익), cache/sip5m(엔진 Calendar·Panel로 정규장 16:00 종가·60분봉 재구성).
정렬: 결정일 t(세션 s) 신호 ↔ stock_ret_open 행 s+1(진입 t+1 시가 → t+2 시가, 마지막 진입 12-17은 그날 16:00 종가).
구간은 보유일(진입일 = s+1) 기준: front 07-01~10-30, back 11-02~12-17, q4 10-01~12-17, dec 12-01~12-17.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(F, "code", "engine"))
import engine as E  # noqa: E402

RES = os.path.join(F, "results", "engine")
OUT = os.path.join(F, "results", "diag")
PERIODS = {"front": ("2026-07-01", "2026-10-30"), "back": ("2026-11-02", "2026-12-17"),
           "q4": ("2026-10-01", "2026-12-17"), "dec": ("2026-12-01", "2026-12-17")}
MIN_XS = 10            # 단면 최소 종목 수
BETA_WIN = 20
CASE = ["ALAB", "CRDO", "GLW", "NVDA"]


# ----------------------------------------------------------------------------- helpers
def spear(a, b):
    if a.size < MIN_XS:
        return np.nan
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def resid_rank(sig, beta):
    """단면: 신호 순위를 베타 순위에 OLS 회귀한 잔차."""
    ra, rb = rankdata(sig), rankdata(beta)
    X = np.column_stack([np.ones_like(rb), rb])
    coef, *_ = np.linalg.lstsq(X, ra, rcond=None)
    return ra - X @ coef


def summ(x, nw_lag=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 3:
        return {"mean": None, "t": None, "n": int(n)}
    m = x.mean()
    sd = x.std(ddof=1)
    out = {"mean": round(float(m), 5), "t": round(float(m / (sd / np.sqrt(n))), 2) if sd > 0 else None, "n": int(n)}
    if nw_lag > 0:
        e = x - m
        S = (e @ e) / n
        for l in range(1, nw_lag + 1):
            S += 2 * (1 - l / (nw_lag + 1)) * (e[l:] @ e[:-l]) / n
        out["t_nw"] = round(float(m / np.sqrt(S / n)), 2) if S > 0 else None
    return out


def r5(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 5)


# ----------------------------------------------------------------------------- data
def load():
    cal = E.Calendar(E.load_sessions())
    U = sorted(E.universe())
    panel = E.Panel(cal, U)
    dates = cal.dates
    sig = pd.read_parquet(os.path.join(RES, "signals_u51.parquet"))
    R = {h: pd.read_parquet(os.path.join(RES, f)).reindex(index=dates, columns=U).to_numpy()
         for h, f in [(1, "stock_ret_open.parquet"), (3, "stock_ret_open_h3.parquet"), (5, "stock_ret_open_h5.parquet")]}
    cfg = pd.read_parquet(os.path.join(RES, "config_returns_u51_open.parquet"))
    picks = pd.read_parquet(os.path.join(RES, "picks_u51_open.parquet"))
    nheld = pd.read_parquet(os.path.join(RES, "n_held_u51_open.parquet"))
    return cal, U, panel, dates, sig, R, cfg, picks, nheld


def sig_mat(sig, sid, dates, U):
    return sig[sid].unstack("ticker").reindex(index=dates, columns=U).to_numpy()


def fwd(R, n):
    """결정 세션 s → 보유 수익 행 s+1."""
    out = np.full_like(R, np.nan)
    out[:n - 1] = R[1:n]
    return out


def hold_mask(dates, period):
    """결정 세션 s의 보유일(s+1)이 구간 안인지."""
    a, b = (pd.Timestamp(x) for x in PERIODS[period])
    hd = np.full(len(dates), np.datetime64("NaT"), dtype="datetime64[ns]")
    hd[:-1] = dates[1:].to_numpy()
    hd = pd.DatetimeIndex(hd)
    return np.asarray((hd >= a) & (hd <= b))


def trailing_beta(rd, Bd, W=BETA_WIN):
    n, N = rd.shape
    beta = np.full((n, N), np.nan)
    for t in range(W, n):
        b = Bd[t - W + 1:t + 1]
        if not np.isfinite(b).all():
            continue
        r = rd[t - W + 1:t + 1]
        ok = np.isfinite(r).all(axis=0)
        bc = b - b.mean()
        vb = (bc @ bc)
        beta[t, ok] = (bc @ (r[:, ok] - r[:, ok].mean(axis=0))) / vb
    return beta


def daily_ic(S, Y, extra=None):
    """일별 스피어먼 IC. extra(베타)가 있으면 베타 순위 잔차의 IC."""
    n = S.shape[0]
    out = np.full(n, np.nan)
    for s in range(n):
        ok = np.isfinite(S[s]) & np.isfinite(Y[s])
        if extra is not None:
            ok &= np.isfinite(extra[s])
        if ok.sum() < MIN_XS:
            continue
        x = S[s, ok]
        if extra is not None:
            x = resid_rank(x, extra[s, ok])
        out[s] = spear(x, Y[s, ok])
    return out


def daily_corr(A, Bm):
    n = A.shape[0]
    out = np.full(n, np.nan)
    for s in range(n):
        ok = np.isfinite(A[s]) & np.isfinite(Bm[s])
        if ok.sum() >= MIN_XS:
            out[s] = spear(A[s, ok], Bm[s, ok])
    return out


def per_period(x, dates, periods=("front", "back", "q4"), nw_lag=0):
    return {p: summ(x[hold_mask(dates, p)], nw_lag) for p in periods}


# ----------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    cal, U, panel, dates, sig, R, cfg, picks, nheld = load()
    n, N = cal.n, len(U)
    tix = {t: j for j, t in enumerate(U)}
    F1 = fwd(R[1], n)
    F3 = fwd(R[3], n)
    F5 = fwd(R[5], n)
    EWs = cfg["EW"]
    # 보유일 EW를 결정 세션 축으로
    ew_dec = np.full(n, np.nan)
    for s in range(n - 1):
        d = dates[s + 1]
        if d in EWs.index:
            ew_dec[s] = EWs.loc[d]
    # 엔진 EW와 stock_ret_open 단면 평균 일치 점검
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ew_chk = np.nanmean(F1, axis=1)
    ok = np.isfinite(ew_dec)
    ew_check_maxdiff = float(np.nanmax(np.abs(ew_chk[ok] - ew_dec[ok])))

    # 일봉 16:00 종가·B (엔진 bar_series '1d'와 동일)
    C1, r1, B1, _, _ = E.bar_series(cal, panel.close_ff, "1d")
    assert C1.shape == (n, N)
    beta = trailing_beta(r1, B1)

    sids = list(sig.columns)
    t1 = time.time()
    # ---- 전 신호 IC(원·베타 중립)와 베타 상관 표
    rows = []
    ic_raw, ic_bn, cb = {}, {}, {}
    for sid in sids:
        S = sig_mat(sig, sid, dates, U)
        ic_raw[sid] = daily_ic(S, F1)
        ic_bn[sid] = daily_ic(S, F1, extra=beta)
        cb[sid] = daily_corr(S, beta)
        row = {"signal": sid}
        for p in ("front", "back", "q4", "dec"):
            m = hold_mask(dates, p)
            a, b, c = summ(ic_raw[sid][m]), summ(ic_bn[sid][m]), summ(cb[sid][m])
            row.update({f"ic_{p}": a["mean"], f"ic_t_{p}": a["t"], f"icBN_{p}": b["mean"], f"icBN_t_{p}": b["t"],
                        f"corr_beta_{p}": c["mean"], f"n_{p}": a["n"]})
        rows.append(row)
    ictab = pd.DataFrame(rows)
    ictab.to_csv(os.path.join(OUT, "ic_by_signal.csv"), index=False, encoding="utf-8-sig")
    t_ic = time.time() - t1

    def family(fam):
        return [s for s in sids if s.split("|")[0] == fam]

    best_front = {}
    for fam in ["S0", "S3", "S4", "S5", "S6", "S7"]:
        sub = ictab[ictab.signal.isin(family(fam))].dropna(subset=["ic_front"])
        best_front[fam] = sub.sort_values(["ic_front", "signal"], ascending=[False, True]).iloc[0]["signal"]

    # ---- Q1
    q1_list = []
    for fam in ["S0", "S3", "S4", "S5", "S6", "S7"]:
        if fam == "S0":
            cands = ["S0|na|W5", "S0|na|W3"]
        else:
            cands = [f"{fam}|60m|W5", f"{fam}|15m|W3"]
        if best_front[fam] not in cands:
            cands.append(best_front[fam])
        q1_list += cands
    for extra in ["S6|15m|W2", "S7|40m|W3"]:
        if extra not in q1_list:
            q1_list.append(extra)
    Q1 = {"_def": ("beta = 직전 20세션(결정일 포함) 일별 16:00 종가→종가 수익률의 B(51종목 동일가중 평균) 대비 OLS 기울기(결측 없는 20개 필요). "
                   "corr_beta = 결정일 단면 스피어먼(신호, beta)의 일평균. IC = 스피어먼(신호, 다음 진입 시가→시가 수익). "
                   "IC_beta_neutral = 신호 순위를 beta 순위에 단면 OLS 회귀한 잔차의 IC. 구간은 보유일 기준. "
                   "best_front = 계열 안 앞 구간 평균 IC 1위(사후 선택, 뒤 구간은 표본 밖)."),
          "best_front_by_family": best_front, "signals": {}}
    bmask = np.where(np.isfinite(beta), 1.0, np.nan)
    for sid in q1_list:
        S = sig_mat(sig, sid, dates, U)
        Q1["signals"][sid] = {
            "corr_beta": per_period(cb[sid], dates, ("front", "back", "q4")),
            "IC": per_period(ic_raw[sid], dates, ("front", "back", "q4")),
            "IC_same_sample_as_neutral": per_period(daily_ic(S * bmask, F1), dates, ("front", "back", "q4")),
            "IC_beta_neutral": per_period(ic_bn[sid], dates, ("front", "back", "q4")),
        }
    fam = ictab.signal.str.split("|").str[0]
    sub = ictab[fam.isin(["S0", "S3", "S4", "S5", "S6", "S7"])]
    Q1["neutral_IC_scan"] = {
        "n_all": int(len(ictab)), "n_S0_S3to7": int(len(sub)),
        "all_both_t_ge2_beta_neutral": int(((ictab.icBN_t_front >= 2) & (ictab.icBN_t_back >= 2)).sum()),
        "all_both_t_ge2_raw": int(((ictab.ic_t_front >= 2) & (ictab.ic_t_back >= 2)).sum()),
        "S0_S3to7_both_mean_pos_beta_neutral": int(((sub.icBN_front > 0) & (sub.icBN_back > 0)).sum()),
        "S0_S3to7_max_t_front_beta_neutral": float(sub.icBN_t_front.max()),
        "S0_S3to7_max_t_back_beta_neutral": [str(sub.loc[sub.icBN_t_back.idxmax(), "signal"]), float(sub.icBN_t_back.max())],
    }
    Q1["_note_ties"] = ("스피어먼은 동점에 평균 순위를 준다. S7은 1.5 상한 동점이 많아(아래 signal_overlap) 원 IC는 동점을 같은 값으로, "
                        "베타 잔차 IC는 동점을 베타 역순으로 갈라 두 값의 차이가 커질 수 있다. 엔진 매매는 동점을 S0으로 가른다.")
    ic_beta = daily_ic(beta, F1)
    Q1["IC_of_beta"] = per_period(ic_beta, dates, ("front", "back", "q4", "dec"))
    # 상위 3 보유 종목의 평균 베타(단면 평균 베타 ≈ 1)
    pick_beta = {}
    for sid in ["S0|na|W3", "S3|15m|W3", "S6|60m|W5", "S7|40m|W3", "S6|15m|W2", "S3|60m|W5"]:
        col = f"{sid}|K3|TOP"
        vals = {p: [] for p in ("front", "back")}
        for d, s_ in picks[col].items():
            si = cal.sidx[d.date()] - 1
            tk = [x for x in s_.split(",") if x]
            if not tk:
                continue
            bt = [beta[si, tix[x]] for x in tk]
            xs = beta[si][np.isfinite(beta[si])]
            pr = [float((xs < beta[si, tix[x]]).mean()) for x in tk if np.isfinite(beta[si, tix[x]])]
            for p in vals:
                a, b = (pd.Timestamp(x) for x in PERIODS[p])
                if a <= d <= b:
                    vals[p].append((np.nanmean(bt), np.mean(pr) if pr else np.nan, np.nanmean(xs)))
        pick_beta[sid] = {p: {"mean_beta_top3": r5(np.nanmean([v[0] for v in vals[p]])),
                              "mean_beta_pctile_top3": r5(np.nanmean([v[1] for v in vals[p]])),
                              "xs_mean_beta": r5(np.nanmean([v[2] for v in vals[p]])), "n_days": len(vals[p])}
                          for p in vals}
    Q1["top3_pick_beta"] = pick_beta

    # ---- Q2 조건부 성과
    q2_sids = ["S0|na|W3", "S3|15m|W3", "S6|60m|W5", "S7|40m|W3"]
    port = {f"{sid}|K3|TOP": cfg[f"{sid}|K3|TOP"].to_numpy() for sid in q2_sids}
    nh = {f"{sid}|K3|TOP": nheld[f"{sid}|K3|TOP"].to_numpy() for sid in q2_sids}
    # 베타 상위 3·하위 3(엔진 규칙: 시가 없는 종목 제외, 다음 순위로 채우지 않음)
    for side in ("TOP", "BOT"):
        arr = np.zeros(len(cfg))
        cnt = np.zeros(len(cfg), int)
        for i, d in enumerate(cfg.index):
            si = cal.sidx[d.date()] - 1
            b = beta[si]
            idx = np.where(np.isfinite(b))[0]
            if idx.size == 0:
                continue
            o = idx[np.lexsort((np.array(U)[idx], -b[idx]))] if side == "TOP" else idx[np.lexsort((np.array(U)[idx], b[idx]))]
            sel = o[:3]
            rr = F1[si, sel]
            rr = rr[np.isfinite(rr)]
            if rr.size:
                arr[i] = rr.mean()
                cnt[i] = rr.size
        port[f"beta|K3|{side}"] = arr
        nh[f"beta|K3|{side}"] = cnt
    ew = cfg["EW"].to_numpy()
    Q2 = {"_def": "상위 3 동일가중 다음 날 시가→시가 수익 − EW. up = EW>0, down = EW<0(보유일 기준). capture = 그 날들 평균 포트 수익 ÷ 평균 EW.", "ports": {}}
    for name, v in port.items():
        ex = v - ew
        res = {}
        for p in ("front", "back", "q4"):
            a, b = (pd.Timestamp(x) for x in PERIODS[p])
            m = np.asarray((cfg.index >= a) & (cfg.index <= b))
            up, dn = m & (ew > 0), m & (ew < 0)
            res[p] = {"all": summ(ex[m]), "up": summ(ex[up]), "down": summ(ex[dn]),
                      "n_up": int(up.sum()), "n_down": int(dn.sum()),
                      "capture_up": r5(v[up].mean() / ew[up].mean()), "capture_down": r5(v[dn].mean() / ew[dn].mean()),
                      "cash_days": int((nh[name][m] == 0).sum())}
        Q2["ports"][name] = res

    # ---- Q3 DD_W (사후) vs S6/S7, 60분봉
    C60, _, _, _, _ = E.bar_series(cal, panel.close_ff, "60m")
    bs, be = cal.bar_start["60m"], cal.bar_end["60m"]
    Q3 = {"_def": ("[사후 진단] DD_W = log(P_now / 창 안 최고 종가(창 시작 직전 종가 포함)), 60분봉, 결정일 t 16:00까지. 0에 가까울수록 얕은 낙폭(강함). "
                   "2×2: 결정일 단면 하위 1/3 DD(깊은 낙폭) × 상위 1/3 S6 같은 봉·W(강한 반등). 초과 = 다음 시가→시가 − EW. "
                   "pooled = 종목·일 묶음 평균, daily = 칸별 일평균의 평균과 t."),
          "by_W": {}}
    for W in (3, 5, 10):
        DD = np.full((n, N), np.nan)
        for t in range(W, n):
            a, e = bs[t - W + 1], be[t]
            P = C60[a - 1:e]
            okc = np.isfinite(P).all(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                DD[t, okc] = np.log(P[-1, okc] / P[:, okc].max(axis=0))
        S6 = sig_mat(sig, f"S6|60m|W{W}", dates, U)
        S7 = sig_mat(sig, f"S7|60m|W{W}", dates, U)
        ic_dd = daily_ic(DD, F1)
        ent = {"IC_DD": per_period(ic_dd, dates, ("front", "back", "q4")),
               "IC_DD_beta_neutral": per_period(daily_ic(DD, F1, extra=beta), dates, ("front", "back", "q4")),
               "IC_S6": per_period(ic_raw[f"S6|60m|W{W}"], dates, ("front", "back", "q4")),
               "IC_S7": per_period(ic_raw[f"S7|60m|W{W}"], dates, ("front", "back", "q4")),
               "corr_DD_S6": per_period(daily_corr(DD, S6), dates, ("front", "back")),
               "corr_DD_S7": per_period(daily_corr(DD, S7), dates, ("front", "back")),
               "corr_DD_beta": per_period(daily_corr(DD, beta), dates, ("front", "back"))}
        # 2x2
        cells = {k: {p: {"pooled": [], "daily": []} for p in ("front", "back", "q4")}
                 for k in ("deepDD_strongReb", "deepDD_weakReb", "shallowDD_strongReb", "shallowDD_weakReb", "others_vs_deep_strong")}
        for s in range(n - 1):
            okx = np.isfinite(DD[s]) & np.isfinite(S6[s]) & np.isfinite(F1[s])
            if okx.sum() < MIN_XS or not np.isfinite(ew_dec[s]):
                continue
            k = okx.sum()
            pdd = rankdata(DD[s, okx]) / k
            ps6 = rankdata(S6[s, okx]) / k
            deep, strong = pdd <= 1 / 3, ps6 > 2 / 3
            ex = F1[s, okx] - ew_dec[s]
            groups = {"deepDD_strongReb": deep & strong, "deepDD_weakReb": deep & ~strong,
                      "shallowDD_strongReb": ~deep & strong, "shallowDD_weakReb": ~deep & ~strong,
                      "others_vs_deep_strong": ~(deep & strong)}
            for p in ("front", "back", "q4"):
                if not hold_mask(dates, p)[s]:
                    continue
                for g, mk in groups.items():
                    if mk.any():
                        cells[g][p]["pooled"].extend(ex[mk].tolist())
                        cells[g][p]["daily"].append(float(ex[mk].mean()))
        tab = {}
        for g in cells:
            tab[g] = {}
            for p in cells[g]:
                pl = np.array(cells[g][p]["pooled"])
                tab[g][p] = {"pooled_mean_excess": r5(pl.mean()) if pl.size else None,
                             "stock_days": int(pl.size), "daily": summ(cells[g][p]["daily"])}
        ent["2x2"] = tab
        Q3["by_W"][f"W{W}"] = ent

    # ---- Q4 프로필
    order_sids = ["S0|na|W1", "S0|na|W2", "S0|na|W3", "S0|na|W5", "S2|60m|W5", "S3|15m|W3", "S4|15m|W3",
                  "S6|15m|W2", "S6|60m|W5", "S7|40m|W3", "S9|60m|W5"]
    mats = {sid: sig_mat(sig, sid, dates, U) for sid in order_sids}
    orders = E.rank_orders(mats, U)
    rankm = {}
    for sid, per in orders.items():
        rk = np.full((n, N), np.nan)
        for s, o in enumerate(per):
            rk[s, o] = np.arange(1, o.size + 1)
        rankm[sid] = rk
    # 엔진 picks와 순위 일치 점검(K3 TOP, 진입일 d ↔ 결정 d-1)
    mism = 0
    for sid in ["S0|na|W3", "S3|15m|W3", "S6|60m|W5", "S7|40m|W3"]:
        for d, s_ in picks[f"{sid}|K3|TOP"].items():
            si = cal.sidx[d.date()] - 1
            mine = [U[j] for j in orders[sid][si][:3] if np.isfinite(R[1][si + 1, j]) or si + 1 == n - 1]
            if ",".join(mine) != s_:
                mism += 1
    # 신호 겹침: 상위 3이 S0 W3 상위 3과 얼마나 같은가(엔진 순위, 결정일 기준 → 보유일 구간)
    ov = {}
    s7 = mats["S7|40m|W3"]
    for sid in ["S3|15m|W3", "S4|15m|W3", "S6|15m|W2", "S6|60m|W5", "S7|40m|W3", "S2|60m|W5", "S9|60m|W5"]:
        if sid not in orders:
            continue
        shared = np.full(n, np.nan)
        for s in range(n):
            a3, b3 = set(orders[sid][s][:3].tolist()), set(orders["S0|na|W3"][s][:3].tolist())
            if len(a3) == 3 and len(b3) == 3:
                shared[s] = len(a3 & b3)
        ov[sid] = {p: {"mean_shared_of3": r5(np.nanmean(shared[hold_mask(dates, p)])),
                       "share_days_identical": r5(np.nanmean(shared[hold_mask(dates, p)] == 3))}
                   for p in ("front", "back")}
    ncap = (s7 == 1.5).sum(axis=1).astype(float)
    ov["S7|40m|W3_cap1.5"] = {p: {"mean_n_at_cap": r5(ncap[hold_mask(dates, p)].mean()),
                                  "share_days_ge3_at_cap": r5((ncap[hold_mask(dates, p)] >= 3).mean())}
                              for p in ("front", "back")}
    Q1["signal_overlap_top3_vs_S0W3"] = ov

    sd = pd.DatetimeIndex(dates)
    prof_periods = {"Jul-Oct": ("2026-07-01", "2026-10-30"), "Nov-Dec": ("2026-11-02", "2026-12-17")}
    Q4 = {"_def": ("일별 16:00 종가→종가 수익률(세션이 구간 안). beta = 구간 OLS 기울기 vs B. up/down capture = B>0(B<0) 날 Σr ÷ ΣB. "
                   "max_dd = 구간 직전 종가 포함 종가 열의 최대 고점 대비 하락. dd_end = 구간 끝 종가의 구간 고점 대비. "
                   "avg_rank = 결정일이 구간 안인 날 평균 순위(1=가장 강함, 51종목 중)."), "tickers": {}}
    for tk in CASE:
        j = tix[tk]
        Q4["tickers"][tk] = {}
        for pn, (a, b) in prof_periods.items():
            m = np.asarray((sd >= pd.Timestamp(a)) & (sd <= pd.Timestamp(b)))
            r, Bv = r1[m, j], B1[m]
            okp = np.isfinite(r) & np.isfinite(Bv)
            r, Bv = r[okp], Bv[okp]
            bc = Bv - Bv.mean()
            bet = float(bc @ (r - r.mean()) / (bc @ bc))
            up, dn = Bv > 0, Bv < 0
            i0 = np.where(m)[0][0]
            P = C1[i0 - 1:np.where(m)[0][-1] + 1, j]
            dd = P / np.maximum.accumulate(P) - 1
            ent = {"n_days": int(okp.sum()), "beta": r5(bet), "corr_B": r5(float(np.corrcoef(r, Bv)[0, 1])),
                   "up_capture": r5(r[up].sum() / Bv[up].sum()), "down_capture": r5(r[dn].sum() / Bv[dn].sum()),
                   "n_up": int(up.sum()), "n_down": int(dn.sum()),
                   "cum_ret": r5(float(np.prod(1 + r) - 1)), "B_cum": r5(float(np.prod(1 + Bv) - 1)),
                   "max_dd": r5(float(dd.min())), "dd_end": r5(float(dd[-1])),
                   "avg_trailing20_beta": r5(float(np.nanmean(beta[m, j]))),
                   "avg_rank": {}}
            for sid in ["S0|na|W3", "S3|15m|W3", "S6|60m|W5"]:
                ent["avg_rank"][sid] = r5(float(np.nanmean(rankm[sid][m, j])))
            Q4["tickers"][tk][pn] = ent

    # ---- Q5 사례
    case_sids = ["S0|na|W1", "S0|na|W3", "S2|60m|W5", "S3|15m|W3", "S4|15m|W3", "S6|15m|W2", "S7|40m|W3", "S9|60m|W5"]
    Q5 = {}
    for dec, lab in [("2026-12-16", "dec1216_entry1217_open_to_close"), ("2026-12-15", "dec1215_entry1216_open_to_open")]:
        si = cal.sidx[pd.Timestamp(dec).date()]
        ret = R[1][si + 1]
        okr = np.isfinite(ret)
        rr_rank = np.full(N, np.nan)
        rr_rank[okr] = (len(ret[okr]) + 1) - rankdata(ret[okr], method="max")   # 1 = 가장 높은 수익
        e = {"decision_date": dec, "entry_date": str(dates[si + 1].date()),
             "EW": r5(float(ew_dec[si])),
             "returns": {tk: r5(float(ret[tix[tk]])) for tk in CASE},
             "ref_close_to_close_entry_day": {**{tk: r5(float(r1[si + 1, tix[tk]])) for tk in CASE}, "B": r5(float(B1[si + 1]))},
             "realized_return_rank": {tk: int(rr_rank[tix[tk]]) for tk in CASE},
             "realized_top5": [[U[j], r5(float(ret[j]))] for j in np.argsort(-np.where(okr, ret, -np.inf))[:5]],
             "signals": {}}
        for sid in case_sids:
            o = orders[sid][si]
            top5 = [U[j] for j in o[:5]]
            e["signals"][sid] = {
                "N": int(o.size),
                "ranks": {tk: (int(rankm[sid][si, tix[tk]]) if np.isfinite(rankm[sid][si, tix[tk]]) else None) for tk in CASE},
                "values": {tk: r5(float(mats[sid][si, tix[tk]])) for tk in CASE},
                "top5": [[tk, r5(float(ret[tix[tk]]))] for tk in top5],
                "top5_mean": r5(float(np.nanmean([ret[tix[tk]] for tk in top5]))),
                "top3_mean": r5(float(np.nanmean([ret[tix[tk]] for tk in top5[:3]]))),
                "engine_K3_TOP": r5(float(cfg.loc[dates[si + 1], f"{sid}|K3|TOP"])),
            }
        Q5[lab] = e

    # ---- Q6 보유 기간
    Q6 = {"_def": "IC(결정 t 신호, t+1 시가→t+1+h 시가). h=3·5는 겹치는 표본이라 t_nw = Newey-West(지연 h-1). 구간은 진입일 기준(앞 구간 끝 진입분의 h3·h5는 11월로 넘어감).", "signals": {}}
    for sid in ["S0|na|W3", "S3|15m|W3", "S6|60m|W5", "S7|40m|W3"]:
        S = sig_mat(sig, sid, dates, U)
        Q6["signals"][sid] = {f"h{h}": per_period(daily_ic(S, Fh), dates, ("front", "back", "q4"), nw_lag=h - 1)
                              for h, Fh in [(1, F1), (3, F3), (5, F5)]}

    res = {"meta": {"script": "code/diag/diag.py", "label": "진단(선택에 쓰지 않음). best_front·DD_W·2×2·사례는 사후 진단.",
                    "universe": "u51", "exec": "open (stock_ret_open, 마지막 진입 12-17은 시가→16:00 종가)",
                    "cost": "0%", "beta_window_sessions": BETA_WIN, "min_cross_section": MIN_XS,
                    "periods_holding_date": PERIODS,
                    "checks": {"EW_engine_vs_mean_stock_ret_maxdiff": ew_check_maxdiff,
                               "picks_rank_mismatch_K3": mism,
                               "xs_mean_beta_front": r5(float(np.nanmean(np.nanmean(beta[hold_mask(dates, 'front')], axis=1))))},
                    "n_signals_ic_table": len(sids), "runtime_ic_sec": round(t_ic, 1)},
           "Q1_beta": Q1, "Q2_conditional": Q2, "Q3_drawdown_vs_rebound_posthoc": Q3,
           "Q4_profiles": Q4, "Q5_case": Q5, "Q6_horizon": Q6}
    res["findings"] = findings(res)
    res["meta"]["runtime_sec"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "diag.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(res["findings"], ensure_ascii=False, indent=1))
    print("checks", res["meta"]["checks"], "runtime", res["meta"]["runtime_sec"])


def findings(res):
    try:
        from findings import make_findings  # noqa: WPS433
    except ImportError:
        return []
    return make_findings(res)


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    main()
