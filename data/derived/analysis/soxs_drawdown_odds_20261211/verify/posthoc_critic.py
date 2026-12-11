"""반박 검증: 사후 단서 (A) 장 초반(진입 10:30 ET 전) 고점 대비 6~8% 낙폭 뒤 종가까지 약세, (B) 시가 깨짐(OPEN) 계열 약세.

study.py 함수로 사건을 다시 만들고(작성자 숫자를 그대로 믿지 않는다) 아래를 잰다.
 1) 다중 비교: 사후로 볼 수 있었던 칸 전체(좁은 묶음 60칸 = HIGH 시각대 4 × D 10 + OPEN D 10 + 장 초반 OPEN D 10,
    넓은 묶음 = 좁은 묶음 + ref×U×T 서술 칸 250)에서 주 단위 부호 뒤집기·같은 달 날 순열(가짜 사건일) 최대 |t| 귀무 분포.
    선택+복제(2026 최고 칸이 상·하반기·2025에서도 같은 부호) 귀무도 잰다.
 2) 집중: D6·7·8 장 초반 칸의 한 주 빼기, 상위 5일 기여.
 3) 혼입: 낙폭이 아니라 그날 수익(시가→신호, 전일 종가→진입) 모멘텀인지. 전체 날·분 회귀, 사건 회귀, 시가 수익 구간별 효과.
 4) 장 초반 HIGH 칸이 OPEN 계열과 같은 날인지(겹침).

py data/derived/analysis/soxs_drawdown_odds_20261211/verify/posthoc_critic.py  → verify/posthoc_critic.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))
import study as S  # noqa: E402

NB = S.NB
import os
REPS = int(os.environ.get("CRIT_REPS", "20000"))
TOD = (("0930", 0, 60), ("1030", 60, 150), ("1200", 150, 270), ("1400", 270, NB))
PERS = ("2026", "H1", "H2", "Q4", "2025")
MIN_N, MIN_G = 10, 5          # 최대 통계에 넣는 칸: 2026 사건 10건·주 5개 이상


# ───────────────────────── 기본 표 ─────────────────────────

def eff_matrix(D, key):
    """E[d, m] = 날 d·자리 m 결과 − 같은 대조 묶음(자기 제외) 같은 분 평균. outcomes()의 효과와 같은 정의."""
    v = D["T"][key]
    E = np.full(v.shape, np.nan)
    for g in np.unique(D["month"]):
        s, c = D["S"][key][int(g)]
        for d in np.flatnonzero(D["month"] == g):
            own = v[d]
            ok = ~np.isnan(own)
            ss = s - np.where(ok, own, 0.0)
            cc = c - ok
            with np.errstate(invalid="ignore", divide="ignore"):
                E[d] = np.where(cc > 0, own - ss / np.where(cc > 0, cc, 1), np.nan)
    return E


def prev_close(D):
    """전일 정규장 종가(반일장 포함 실제 직전 거래일 종가 경매가)."""
    import exchange_calendars as xc
    d = pd.read_parquet(S.CACHE)
    d = d[d["feed"] == "sip"].sort_values("start").reset_index(drop=True)
    ns = d["start"].dt.as_unit("ns").astype("int64").to_numpy()
    o, c = d["open"].to_numpy(float), d["close"].to_numpy(float)
    s = xc.get_calendar("XNYS").schedule.loc["2025-01-01":str(S.END.date())]
    opens = s["open"].dt.as_unit("ns").astype("int64").to_numpy()
    closes = s["close"].dt.as_unit("ns").astype("int64").to_numpy()
    px = {}
    for k, day in enumerate(pd.to_datetime(np.array(s.index.date))):
        a, b = np.searchsorted(ns, [opens[k], closes[k]])
        if b <= a:
            continue
        j = b
        px[day] = o[j] if j < len(ns) and ns[j] == closes[k] else c[b - 1]
    days = sorted(px)
    prev = {days[i]: px[days[i - 1]] for i in range(1, len(days))}
    return np.array([prev.get(pd.Timestamp(x), np.nan) for x in D["dates"]])


def period_mask(dates, per):
    return np.asarray(S.in_period(pd.DatetimeIndex(dates), per))


def cluster_t(cid, wk, e, nc, nw):
    """칸별 평균과 주 묶음 t(작은 묶음 보정 G/(G−1))."""
    ok = ~np.isnan(e)
    cid, wk, e = cid[ok], wk[ok], e[ok]
    n = np.bincount(cid, minlength=nc).astype(float)
    s = np.bincount(cid, e, minlength=nc)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / n
        key = cid * nw + wk
        Sw = np.bincount(key, e, minlength=nc * nw).reshape(nc, nw)
        Nw = np.bincount(key, minlength=nc * nw).reshape(nc, nw)
        G = (Nw > 0).sum(1)
        R = Sw - Nw * np.nan_to_num(mean)[:, None]
        var = (R ** 2).sum(1) * G / np.maximum(G - 1, 1) / n ** 2
        t = mean / np.sqrt(var)
    t = np.where(G >= 2, t, np.nan)
    return t, mean, n, G


# ───────────────────────── 칸 ─────────────────────────

def build_cells(D):
    cells, narrow = {}, []
    for d in S.D_GRID:
        dk = f"{d*100:g}"
        ev = S.primary_events(D, d)
        for lab, a, b in TOD:
            m = (ev["j"] >= a) & (ev["j"] < b)
            cells[f"HIGH_{dk}|tod{lab}"] = dict(day=ev["day"][m], j=ev["j"][m], sig=ev["sig"][m])
        eo = S.detect(D, ref="OPEN", d=d)
        cells[f"OPEN_{dk}|any"] = dict(day=eo["day"], j=eo["j"], sig=eo["sig"])
        m = eo["j"] < 60
        cells[f"OPEN_{dk}|tod0930"] = dict(day=eo["day"][m], j=eo["j"][m], sig=eo["sig"][m])
    narrow = list(cells)
    for r in S.ref_list():
        for u in S.U_GRID:
            for t in S.T_GRID:
                if r[0] == "OPEN" and r[2] is None and u == 0 and t == "any":
                    continue                                         # OPEN_d|any와 같은 칸
                ev = S.detect(D, ref=r[0], d=r[1] or 0, u=u, t=t, k=r[2])
                cells[f"{S.ref_name(r)}|U{u*100:g}|{t}"] = dict(day=ev["day"], j=ev["j"], sig=ev["sig"])
    return cells, narrow


def stack(cells, names, D, pers=PERS):
    """(기간 × 칸) 묶음 id로 쌓은 사건 배열."""
    rows = []
    nc = len(names)
    for pi, per in enumerate(pers):
        for ci, nm in enumerate(names):
            c = cells[nm]
            m = period_mask(D["dates"][c["day"]], per)
            rows.append(pd.DataFrame(dict(id=pi * nc + ci, day=c["day"][m], j=c["j"][m])))
    X = pd.concat(rows, ignore_index=True)
    return X["id"].to_numpy(), X["day"].to_numpy(), X["j"].to_numpy()


# ───────────────────────── 1) 다중 비교 ─────────────────────────

def familywise(D, E, cells, narrow, wide, rng):
    wk_u, wk_idx = np.unique(D["week"], return_inverse=True)
    nw = len(wk_u)
    out = {}
    names = wide                                                      # narrow ⊂ wide
    nc = len(names)
    idx_n = np.array([names.index(x) for x in narrow])
    cid, day, j = stack(cells, names, D)
    P = len(PERS)

    def stats(e, wk):
        t, mean, n, G = cluster_t(cid, wk, e, nc * P, nw)
        return t.reshape(P, nc), mean.reshape(P, nc), n.reshape(P, nc), G.reshape(P, nc)

    e0 = E[day, j]
    t0, m0, n0, G0 = stats(e0, wk_idx[day])
    elig = (n0[0] >= MIN_N) & (G0[0] >= MIN_G)
    elig25 = elig & (n0[4] >= 5) & (G0[4] >= 3)
    k7 = names.index("HIGH_7|tod0930")

    def combo(t, m):
        """선택+복제 점수: 2026·상반기·하반기·2025 효과 부호가 모두 같으면 min(|t2026|, |t2025|), 아니면 0."""
        t, m = np.nan_to_num(t), np.nan_to_num(m)
        sg = np.sign(m[[0, 1, 2, 4]])
        same = (np.abs(sg.sum(0)) == 4)
        return np.where(same & elig25, np.minimum(np.abs(t[0]), np.abs(t[4])), 0.0)

    obs = dict(
        t_D7early=float(t0[0, k7]), mean_D7early=float(m0[0, k7]), n_D7early=int(n0[0, k7]), weeks_D7early=int(G0[0, k7]),
        t25_D7early=float(t0[4, k7]), n25_D7early=int(n0[4, k7]),
        eligible_narrow=int(elig[idx_n].sum()), eligible_wide=int(elig.sum()),
        max_abs_t_narrow=float(np.nanmax(np.abs(t0[0, idx_n][elig[idx_n]]))),
        argmax_narrow=narrow[int(np.nanargmax(np.where(elig[idx_n], np.abs(t0[0, idx_n]), -1)))],
        max_abs_t_wide=float(np.nanmax(np.abs(t0[0][elig]))),
        argmax_wide=names[int(np.nanargmax(np.where(elig, np.abs(t0[0]), -1)))],
        combo_D7early=float(combo(t0, m0)[k7]),
        combo_max_narrow=float(combo(t0, m0)[idx_n].max()),
        combo_argmax_narrow=narrow[int(np.argmax(combo(t0, m0)[idx_n]))],
        combo_max_wide=float(combo(t0, m0).max()),
        combo_argmax_wide=names[int(np.argmax(combo(t0, m0)))])
    top = np.argsort(-np.where(elig, np.abs(np.nan_to_num(t0[0])), -1))[:15]
    obs["top15_wide_2026"] = [dict(cell=names[i], t=float(t0[0, i]), eff=float(m0[0, i]), n=int(n0[0, i]),
                                   t25=float(t0[4, i]), eff25=float(m0[4, i]), n25=int(n0[4, i])) for i in top]
    obs["narrow_table_2026"] = {names[i]: dict(t=None if np.isnan(t0[0, i]) else float(t0[0, i]),
                                              eff=None if np.isnan(m0[0, i]) else float(m0[0, i]), n=int(n0[0, i]),
                                              eligible=bool(elig[i])) for i in idx_n}
    obs["n_abs_t_ge2_narrow"] = int((np.abs(np.nan_to_num(t0[0, idx_n][elig[idx_n]])) >= 2).sum())
    obs["n_abs_t_ge2_wide"] = int((np.abs(np.nan_to_num(t0[0][elig])) >= 2).sum())
    out["observed"] = obs

    # 귀무 1: 주 단위 부호 뒤집기(모든 칸·기간에 같은 뒤집기 → 칸 사이 상관 유지)
    # 귀무 2: 같은 달 안 날 순열(가짜 사건일, 진입 분·달·칸 사이 날 공유 구조 유지)
    month = D["month"]
    groups = [np.flatnonzero(month == g) for g in np.unique(month)]
    nulls = {}
    for kind in ("signflip", "placebo"):
        mx_n, mx_w, cb_n, cb_w, cnt_n, cnt_w, TN = [], [], [], [], [], [], []
        for r in range(REPS):
            if kind == "signflip":
                f = rng.choice([-1.0, 1.0], nw)
                e = e0 * f[wk_idx[day]]
                wk = wk_idx[day]
            else:
                perm = np.arange(D["n"])
                for g in groups:
                    perm[g] = rng.permutation(g)
                pd_ = perm[day]
                e = E[pd_, j]
                wk = wk_idx[pd_]
            t, m, n, G = stats(e, wk)
            a = np.abs(np.nan_to_num(t[0]))
            TN.append(a)
            mx_n.append(a[idx_n][elig[idx_n]].max())
            mx_w.append(a[elig].max())
            cnt_n.append(int((a[idx_n][elig[idx_n]] >= 2).sum()))
            cnt_w.append(int((a[elig] >= 2).sum()))
            c = combo(np.nan_to_num(t), np.nan_to_num(m))
            cb_n.append(c[idx_n].max())
            cb_w.append(c.max())
        mx_n, mx_w, cb_n, cb_w = map(np.array, (mx_n, mx_w, cb_n, cb_w))
        cnt_n, cnt_w = np.array(cnt_n), np.array(cnt_w)
        tD7 = abs(obs["t_D7early"])
        nulls[kind] = dict(
            reps=REPS,
            max_abs_t_narrow=dict(q50=float(np.median(mx_n)), q90=float(np.quantile(mx_n, .9)),
                                  q95=float(np.quantile(mx_n, .95)), q99=float(np.quantile(mx_n, .99)),
                                  p_fwer_D7early=float((mx_n >= tD7).mean()),
                                  p_fwer_observed_max=float((mx_n >= obs["max_abs_t_narrow"]).mean())),
            max_abs_t_wide=dict(q50=float(np.median(mx_w)), q95=float(np.quantile(mx_w, .95)),
                                p_fwer_D7early=float((mx_w >= tD7).mean()),
                                p_fwer_observed_max=float((mx_w >= obs["max_abs_t_wide"]).mean())),
            count_abs_t_ge2=dict(narrow_mean=float(cnt_n.mean()), narrow_q95=float(np.quantile(cnt_n, .95)),
                                 narrow_p=float((cnt_n >= obs["n_abs_t_ge2_narrow"]).mean()),
                                 wide_mean=float(cnt_w.mean()), wide_q95=float(np.quantile(cnt_w, .95)),
                                 wide_p=float((cnt_w >= obs["n_abs_t_ge2_wide"]).mean())),
            select_replicate=dict(narrow_q95=float(np.quantile(cb_n, .95)),
                                  p_narrow_D7early=float((cb_n >= obs["combo_D7early"]).mean()),
                                  p_narrow_obsmax=float((cb_n >= obs["combo_max_narrow"]).mean()),
                                  wide_q95=float(np.quantile(cb_w, .95)),
                                  p_wide_D7early=float((cb_w >= obs["combo_D7early"]).mean()),
                                  p_wide_obsmax=float((cb_w >= obs["combo_max_wide"]).mean())))
        # 최소 p: 칸마다 자기 귀무 분포로 p를 매긴 뒤 최소 p의 귀무 분포(칸마다 꼬리 두께가 달라도 공정)
        TN = np.array(TN)                                                    # REPS × 칸
        a0 = np.abs(np.nan_to_num(t0[0]))
        p_obs = (1 + (TN >= a0[None, :]).sum(0)) / (REPS + 1)          # 관측 포함 관례(0 방지)
        rk = np.argsort(np.argsort(-TN, axis=0, kind="stable"), axis=0, kind="stable")
        p_null = (rk + 1) / REPS                                             # 같은 귀무 안 각 반복의 칸별 p
        strict = elig & (n0[0] >= 20) & (G0[0] >= 10)
        mp = {}
        for lab, sel in (("narrow", np.isin(np.arange(nc), idx_n) & elig), ("wide", elig),
                         ("narrow_strict", np.isin(np.arange(nc), idx_n) & strict), ("wide_strict", strict)):
            mn = p_null[:, sel].min(1)
            mx_s = TN[:, sel].max(1)
            mp[lab] = dict(cells=int(sel.sum()), p_own_D7early=float(p_obs[k7]), min_p_obs=float(p_obs[sel].min()),
                           argmin=names[int(np.flatnonzero(sel)[np.argmin(p_obs[sel])])],
                           p_fwer_minp_D7early=float((mn <= p_obs[k7]).mean()),
                           p_fwer_maxt_D7early=float((mx_s >= abs(obs["t_D7early"])).mean()),
                           maxt_q95=float(np.quantile(mx_s, .95)))
        nulls[kind]["min_p"] = mp
        print("null", kind, json.dumps(nulls[kind]["max_abs_t_narrow"]), json.dumps(mp), flush=True)
    out["nulls"] = nulls
    return out


# ───────────────────────── 2) 집중 ─────────────────────────

def concentration(D, E, cells):
    out = {}
    for dk in ("6", "7", "8"):
        c = cells[f"HIGH_{dk}|tod0930"]
        m = period_mask(D["dates"][c["day"]], "2026")
        day, j = c["day"][m], c["j"][m]
        e = E[day, j]
        wk = D["week"][day]
        full = S.boot(e, wk, S.seed_of("crit", dk))
        lowo = []
        for w in np.unique(wk):
            k = wk != w
            b = S.boot(e[k], wk[k], S.seed_of("crit", dk, w), B=2000)
            lowo.append(dict(week=int(w), n_drop=int((~k).sum()), mean=b["mean"], hi=b["hi"], p=b["p"]))
        L = pd.DataFrame(lowo)
        o = np.argsort(e)
        top5 = o[:5]
        rest = np.setdiff1d(np.arange(len(e)), top5)
        absmax = np.argsort(-np.abs(e))[:5]
        rest2 = np.setdiff1d(np.arange(len(e)), absmax)
        b_rest = S.boot(e[rest], wk[rest], S.seed_of("crit", dk, "rest"))
        b_rest2 = S.boot(e[rest2], wk[rest2], S.seed_of("crit", dk, "rest2"))
        from scipy.stats import binomtest, wilcoxon
        neg = int((e < 0).sum())
        out[dk] = dict(
            n=int(len(e)), weeks=int(len(np.unique(wk))), mean=full["mean"], lo=full["lo"], hi=full["hi"], p=full["p"],
            median=float(np.median(e)), trimmed10=float(pd.Series(e).sort_values().iloc[int(.1 * len(e)):len(e) - int(.1 * len(e))].mean()),
            frac_neg=neg / len(e), sign_test_p=float(binomtest(neg, len(e), .5).pvalue),
            wilcoxon_p=float(wilcoxon(e).pvalue),
            lowo_mean_range=[float(L["mean"].min()), float(L["mean"].max())],
            lowo_hi_max=float(L["hi"].max()), lowo_p_max=float(L["p"].max()),
            lowo_weeks_where_ci_crosses0=L.loc[L["hi"] >= 0, "week"].tolist(),
            top5_neg_days=[dict(date=str(D["dates"][day[i]].date()), j=int(j[i]), eff=float(e[i])) for i in top5],
            top5_share_of_sum=float(e[top5].sum() / e.sum()),
            mean_without_top5_neg=b_rest["mean"], ci_without_top5_neg=[b_rest["lo"], b_rest["hi"]], p_without_top5_neg=b_rest["p"],
            mean_without_top5_abs=b_rest2["mean"], ci_without_top5_abs=[b_rest2["lo"], b_rest2["hi"]])
    # 겹친 날 구조: D6 ⊃ D7 ⊃ D8 장 초반 날
    sets = {dk: set(D["dates"][cells[f"HIGH_{dk}|tod0930"]["day"]][period_mask(D["dates"][cells[f"HIGH_{dk}|tod0930"]["day"]], "2026")].astype(str))
            for dk in ("5", "6", "7", "8", "10")}
    out["day_overlap_2026"] = {f"{a}&{b}": len(sets[a] & sets[b]) for a, b in (("6", "7"), ("7", "8"), ("6", "8"), ("5", "7"))}
    out["day_overlap_2026"].update({f"n{k}": len(v) for k, v in sets.items()})
    # 겹치지 않는 몫: D6 초반 날 중 D7 초반이 아닌 날, D7 초반 날 중 D8 초반이 아닌 날
    dec = {}
    for a, b in (("6", "7"), ("7", "8"), ("5", "6")):
        c = cells[f"HIGH_{a}|tod0930"]
        m = period_mask(D["dates"][c["day"]], "2026")
        day, j = c["day"][m], c["j"][m]
        cb = cells[f"HIGH_{b}|tod0930"]
        inb = np.isin(day, cb["day"])
        e = E[day, j]
        wk = D["week"][day]
        for lab, k in ((f"D{a}early_and_D{b}early", inb), (f"D{a}early_not_D{b}early", ~inb)):
            bb = S.boot(e[k], wk[k], S.seed_of("dec", lab))
            dec[lab] = dict(n=int(k.sum()), mean=bb["mean"], lo=bb["lo"], hi=bb["hi"], p=bb["p"])
    out["nested_decomposition_2026"] = dec
    return out


# ───────────────────────── 3) 혼입 ─────────────────────────

def ols_cluster(y, X, cl):
    ok = ~np.isnan(y) & ~np.isnan(X).any(1)
    y, X, cl = y[ok], X[ok], cl[ok]
    X = np.column_stack([np.ones(len(y)), X])
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    u = y - X @ b
    _, inv = np.unique(cl, return_inverse=True)
    G = inv.max() + 1
    Sg = np.zeros((G, X.shape[1]))
    np.add.at(Sg, inv, X * u[:, None])
    V = XtX @ (Sg.T @ Sg) @ XtX * G / (G - 1) * (len(y) - 1) / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(V))
    return dict(n=int(len(y)), clusters=int(G), coef=b.tolist(), se=se.tolist(), t=(b / se).tolist(),
                r2=float(1 - (u ** 2).sum() / ((y - y.mean()) ** 2).sum()))


def confound(D, E, cells, pc):
    O, C, HM = D["O"], D["C"], D["HM"]
    out = {}
    y26 = period_mask(D["dates"], "2026")
    # (a) 전체 날·분(2026, 진입 분 m = 5…59, 신호 봉 m−1): E[d,m] ~ 시가→신호 수익 + 오른 폭 + 전일종가→시가 갭 (+ 낙폭 7% 표시)
    rows = []
    for m in range(5, 60):
        d = np.flatnonzero(y26 & ~np.isnan(O[:, m]) & ~np.isnan(C[:, m - 1]))
        r_open = C[d, m - 1] / O[d, 0] - 1
        rise = HM[d, m - 1] / O[d, 0] - 1
        dd = C[d, m - 1] / HM[d, m - 1] - 1
        gap = O[d, 0] / pc[d] - 1
        rows.append(pd.DataFrame(dict(d=d, m=m, E=E[d, m], r_open=r_open, rise=rise, dd=dd, gap=gap,
                                      ind7=(dd <= -0.07).astype(float), ind6=(dd <= -0.06).astype(float),
                                      wk=D["week"][d])))
    G = pd.concat(rows, ignore_index=True)
    cl = G["wk"].to_numpy()
    out["generic_early_daymin_2026"] = dict(
        note="all 2026 day x minute pairs, entry minute 5..59, y = rest-of-day effect vs same-minute null; week-clustered",
        r_open=ols_cluster(G["E"].to_numpy(), G[["r_open"]].to_numpy(), cl),
        r_open_gap=ols_cluster(G["E"].to_numpy(), G[["r_open", "gap"]].to_numpy(), cl),
        r_open_rise_gap=ols_cluster(G["E"].to_numpy(), G[["r_open", "rise", "gap"]].to_numpy(), cl),
        r_open_gap_ind7=ols_cluster(G["E"].to_numpy(), G[["r_open", "gap", "ind7"]].to_numpy(), cl),
        dd_only=ols_cluster(G["E"].to_numpy(), G[["dd"]].to_numpy(), cl),
        dd_r_open=ols_cluster(G["E"].to_numpy(), G[["dd", "r_open"]].to_numpy(), cl))
    # 하루 하나(분 30, 59)만 써서 같은 날 반복을 없앤 판
    for m in (30, 59):
        g = G[G.m == m]
        out[f"generic_minute{m}_2026"] = dict(
            r_open=ols_cluster(g["E"].to_numpy(), g[["r_open"]].to_numpy(), g["wk"].to_numpy()),
            r_open_gap=ols_cluster(g["E"].to_numpy(), g[["r_open", "gap"]].to_numpy(), g["wk"].to_numpy()),
            dd_r_open=ols_cluster(g["E"].to_numpy(), g[["dd", "r_open"]].to_numpy(), g["wk"].to_numpy()),
            bins_r_open={lab: dict(n=int(k.sum()), mean_E=float(g.loc[k, "E"].mean()) if k.any() else None)
                         for lab, k in (("<=-7%", g.r_open <= -0.07), ("-7..-4%", (g.r_open > -0.07) & (g.r_open <= -0.04)),
                                        ("-4..-1%", (g.r_open > -0.04) & (g.r_open <= -0.01)), ("-1..+1%", (g.r_open > -0.01) & (g.r_open <= 0.01)),
                                        ("+1..+4%", (g.r_open > 0.01) & (g.r_open <= 0.04)), (">+4%", g.r_open > 0.04))})
    # (b) 사건 단위: 장 초반 D5~D8 사건의 효과 ~ 시가→신호 수익, 전일종가→진입 수익, 오른 폭
    ev_rows = []
    for dk in ("5", "6", "7", "8"):
        c = cells[f"HIGH_{dk}|tod0930"]
        for day, j, sig in zip(c["day"], c["j"], c["sig"]):
            ev_rows.append(dict(D=int(dk), day=day, j=j, date=D["dates"][day], wk=D["week"][day], E=E[day, j],
                                r_open=C[day, sig] / O[day, 0] - 1, r_pc=O[day, j] / pc[day] - 1,
                                gap=O[day, 0] / pc[day] - 1, rise=HM[day, sig] / O[day, 0] - 1,
                                dd=C[day, sig] / HM[day, sig] - 1))
    EV = pd.DataFrame(ev_rows)
    EV26 = EV[period_mask(EV["date"], "2026")]
    ev_out = {}
    for dk in (5, 6, 7, 8):
        x = EV26[EV26.D == dk]
        ev_out[f"D{dk}"] = dict(
            n=int(len(x)), corr_dd_r_open=float(np.corrcoef(x.dd, x.r_open)[0, 1]),
            mean_r_open=float(x.r_open.mean()), mean_rise=float(x.rise.mean()), mean_r_pc=float(x.r_pc.mean()),
            frac_rise_lt1pct=float((x.rise < 0.01).mean()),
            reg_r_open=ols_cluster(x.E.to_numpy(), x[["r_open"]].to_numpy(), x.wk.to_numpy()),
            reg_r_pc=ols_cluster(x.E.to_numpy(), x[["r_pc"]].to_numpy(), x.wk.to_numpy()),
            reg_r_open_rise=ols_cluster(x.E.to_numpy(), x[["r_open", "rise"]].to_numpy(), x.wk.to_numpy()))
        bins = {}
        for lab, k in (("r_open<=-7%", x.r_open <= -0.07), ("-7%<r_open<=-4%", (x.r_open > -0.07) & (x.r_open <= -0.04)),
                       ("r_open>-4% (rose first)", x.r_open > -0.04)):
            xx = x[k]
            b = S.boot(xx.E.to_numpy(), xx.wk.to_numpy(), S.seed_of("bin", dk, lab)) if len(xx) else dict(n=0, mean=None, lo=None, hi=None, p=None)
            bins[lab] = dict(n=int(len(xx)), mean=b["mean"], lo=b["lo"], hi=b["hi"])
        ev_out[f"D{dk}"]["bins_r_open"] = bins
        bins = {}
        for lab, k in (("r_pc<=-8%", x.r_pc <= -0.08), ("-8%<r_pc<=-3%", (x.r_pc > -0.08) & (x.r_pc <= -0.03)), ("r_pc>-3%", x.r_pc > -0.03)):
            xx = x[k]
            b = S.boot(xx.E.to_numpy(), xx.wk.to_numpy(), S.seed_of("binpc", dk, lab)) if len(xx) else dict(n=0, mean=None, lo=None, hi=None)
            bins[lab] = dict(n=int(len(xx)), mean=b["mean"], lo=b["lo"], hi=b["hi"])
        ev_out[f"D{dk}"]["bins_r_pc"] = bins
    out["event_level_early_2026"] = ev_out
    # (c) 전체 날·분 모형으로 예측한 D7 장 초반 효과 대 실제(사건 날 제외하고 맞춘 r_open·갭 선형 모형)
    ev7 = EV26[EV26.D == 7]
    ex = ~G["d"].isin(ev7["day"])
    fit = ols_cluster(G.loc[ex, "E"].to_numpy(), G.loc[ex, ["r_open", "gap"]].to_numpy(), G.loc[ex, "wk"].to_numpy())
    pred = fit["coef"][0] + fit["coef"][1] * ev7.r_open + fit["coef"][2] * ev7.gap
    fit_all = ols_cluster(G["E"].to_numpy(), G[["r_open", "gap"]].to_numpy(), G["wk"].to_numpy())
    pred_all = fit_all["coef"][0] + fit_all["coef"][1] * ev7.r_open + fit_all["coef"][2] * ev7.gap
    out["D7early_momentum_prediction"] = dict(
        observed=float(ev7.E.mean()),
        predicted_from_nonevent_days=float(pred.mean()), fit_nonevent=fit,
        predicted_from_all_days=float(pred_all.mean()),
        residual_vs_all_days_fit=float((ev7.E - pred_all).mean()),
        residual_boot=S.boot((ev7.E - pred_all).to_numpy(), ev7.wk.to_numpy(), S.seed_of("resid7")),
        max_abs_r_open_nonevent_minute_obs=float(G.loc[ex, "r_open"].abs().max()),
        share_nonevent_obs_r_open_le_m5=float((G.loc[ex, "r_open"] <= -0.05).mean()))
    # (d) 같은 시가 수익 구간에서 낙폭이 더 깊은가(오른 폭 큰 날) — 전체 날·분 짝 맞춤
    #    사건(D7 초반)마다 같은 분, 사건 아닌 2026 날 중 시가→신호 수익이 가장 가까운 5일의 효과 평균을 대조로
    mm = []
    for _, r in ev7.iterrows():
        g = G[(G.m == r.j) & ~G.d.isin(ev7["day"])]
        if len(g) < 5:
            continue
        pick = g.iloc[np.argsort(np.abs(g.r_open.to_numpy() - r.r_open))[:5]]
        mm.append(dict(E=r.E, match=float(pick.E.mean()), dist=float(np.abs(pick.r_open - r.r_open).mean()), wk=r.wk))
    mm = pd.DataFrame(mm)
    b = S.boot((mm.E - mm.match).to_numpy(), mm.wk.to_numpy(), S.seed_of("mm7"))
    out["D7early_vs_r_open_matched_nonevent_days"] = dict(n=int(len(mm)), event=float(mm.E.mean()), matched=float(mm.match.mean()),
                                                          diff=b["mean"], lo=b["lo"], hi=b["hi"], p=b["p"],
                                                          mean_abs_r_open_distance=float(mm.dist.mean()))
    # (e) 마지막 30분(레버리지 ETF 재조정 시간) 몫: 진입→15:30, 15:30→종가
    c = cells["HIGH_7|tod0930"]
    m = period_mask(D["dates"][c["day"]], "2026")
    day, j = c["day"][m], c["j"][m]
    r1 = O[:, 360:361] / O[:, :NB] - 1
    r2 = D["close"] / O[:, 360] - 1
    parts = {}
    for lab, arr in (("entry_to_1530", r1), ("1530_to_close", np.repeat(r2[:, None], NB, 1))):
        ev_v, nl = [], []
        for a, jj in zip(day, j):
            mem = D["pools"][int(D["month"][a])]
            mem = mem[mem != a]
            v = arr[mem, jj]
            ev_v.append(arr[a, jj]); nl.append(np.nanmean(v))
        e = np.array(ev_v) - np.array(nl)
        bb = S.boot(e, D["week"][day], S.seed_of("part", lab))
        parts[lab] = dict(event=float(np.nanmean(ev_v)), null=float(np.nanmean(nl)), eff=bb["mean"], lo=bb["lo"], hi=bb["hi"], p=bb["p"])
    out["D7early_time_split"] = parts
    return out


# ───────────────────────── 4) OPEN 겹침 ─────────────────────────

def overlap(D, E, cells):
    out = {}
    c7 = cells["HIGH_7|tod0930"]
    m = period_mask(D["dates"][c7["day"]], "2026")
    d7, j7 = c7["day"][m], c7["j"][m]
    e7 = E[d7, j7]
    wk7 = D["week"][d7]
    for dk in ("2", "3", "4", "5", "6", "7"):
        co = cells[f"OPEN_{dk}|any"]
        mo = period_mask(D["dates"][co["day"]], "2026")
        do, jo = co["day"][mo], co["j"][mo]
        eo = E[do, jo]
        wko = D["week"][do]
        # OPEN 사건이 HIGH 진입 때나 그 전에 이미 났는가
        jo_map = dict(zip(do, jo))
        before = np.array([a in jo_map and jo_map[a] <= jj for a, jj in zip(d7, j7)])
        anyday = np.isin(d7, do)
        res = dict(n_open_2026=int(len(do)), n_high7early_2026=int(len(d7)),
                   high7early_days_with_open_event_any_time=int(anyday.sum()),
                   high7early_days_with_open_event_at_or_before_entry=int(before.sum()),
                   open_days_in_high7early=int(np.isin(do, d7).sum()))
        for lab, k in (("high7early_with_open_before", before), ("high7early_without_open_before", ~before)):
            b = S.boot(e7[k], wk7[k], S.seed_of("ov", dk, lab)) if k.sum() >= 1 else dict(n=0, mean=None, lo=None, hi=None, p=None)
            res[lab] = dict(n=int(k.sum()), mean=b["mean"], lo=b["lo"], hi=b["hi"], p=b["p"])
        k = ~np.isin(do, d7)
        b = S.boot(eo[k], wko[k], S.seed_of("ov2", dk))
        res["open_events_not_high7early_days"] = dict(n=int(k.sum()), mean=b["mean"], lo=b["lo"], hi=b["hi"], p=b["p"])
        k2 = ~np.isin(do, cells["HIGH_5|tod0930"]["day"]) & ~np.isin(do, cells["HIGH_6|tod0930"]["day"]) & ~np.isin(do, d7)
        b = S.boot(eo[k2], wko[k2], S.seed_of("ov3", dk))
        res["open_events_not_any_high5to7early_days"] = dict(n=int(k2.sum()), mean=b["mean"], lo=b["lo"], hi=b["hi"], p=b["p"])
        out[f"OPEN_{dk}"] = res
    return out


# ───────────────────────── 견고(사후 칸 J6형) ─────────────────────────

def robustness(D, E):
    out = {}
    for d in (0.06, 0.07, 0.08):
        dk = f"{d*100:g}"
        res = {}
        for lab, kw in (("delay2", dict(delay=2)), ("delay5", dict(delay=5))):
            ev = S.primary_events(D, d, **kw)
            m = (ev["j"] < 60) & period_mask(D["dates"][ev["day"]], "2026")
            e = E[ev["day"][m], ev["j"][m]]
            b = S.boot(e, D["week"][ev["day"][m]], S.seed_of("rob", dk, lab))
            res[lab] = dict(n=b["n"], mean=b["mean"], lo=b["lo"], hi=b["hi"], p=b["p"])
        ev = S.primary_events(D, d, trig="touch")
        df = S.outcomes(D, ev, trig="touch")
        x = df[(df.j < 60) & S.in_period(df["date"], "2026")]
        b = S.boot(x.RC - x.N_RC, x.week, S.seed_of("rob", dk, "touch"))
        res["touch"] = dict(n=b["n"], mean=b["mean"], lo=b["lo"], hi=b["hi"], p=b["p"])
        df = S.outcomes(D, S.primary_events(D, d), vm=True)
        x = df[(df.j < 60) & S.in_period(df["date"], "2026")]
        b = S.boot(x.RC - x.V_RC, x.week, S.seed_of("rob", dk, "vm"))
        res["vol_matched_null"] = dict(n=b["n"], mean=b["mean"], lo=b["lo"], hi=b["hi"], p=b["p"])
        # 진입 경계 바꾸기: 10:00·11:00 전
        ev = S.primary_events(D, d)
        for cut in (30, 45, 90):
            m = (ev["j"] < cut) & period_mask(D["dates"][ev["day"]], "2026")
            e = E[ev["day"][m], ev["j"][m]]
            b = S.boot(e, D["week"][ev["day"][m]], S.seed_of("rob", dk, cut))
            res[f"entry_before_min{cut}"] = dict(n=b["n"], mean=b["mean"], lo=b["lo"], hi=b["hi"], p=b["p"])
        out[dk] = res
    return out


# ───────────────────────── 추가: 미래 정보 없는 짝 맞춤·2025 한 칸·시각대 이질성 ─────────────────────────

def first_sig(D, d):
    """날마다 처음 D 낙폭(종가 확인) 신호 봉, 없으면 NB(= 끝까지 없음). 시각 조건 없음."""
    with np.errstate(invalid="ignore"):
        cond = (D["C"][:, :NB] <= D["HM"] * (1 - d)) & ~np.isnan(D["O"][:, :NB])
    return np.where(cond.any(1), cond.argmax(1), NB)


def extras(D, E, cells, pc, rng):
    out = {}
    O, C, HM = D["O"], D["C"], D["HM"]
    y26 = period_mask(D["dates"], "2026")
    s7 = first_sig(D, 0.07)
    c = cells["HIGH_7|tod0930"]
    m = period_mask(D["dates"][c["day"]], "2026")
    day, j, sig = c["day"][m], c["j"][m], c["sig"][m]
    e7 = E[day, j]
    wk7 = D["week"][day]
    # (3d′) 짝 맞춤 대조: 진입 분 j에 아직 7% 신호가 없던(s7 ≥ j) 2026 다른 날 — 뒤에 사건이 되는 날도 넣는다(미래 정보 없음)
    feats = {}
    for name, fn in (("r_open", lambda dd, mm: C[dd, mm - 1] / O[dd, 0] - 1),
                     ("r_pc", lambda dd, mm: O[dd, mm] / pc[dd] - 1),
                     ("gap", lambda dd, mm: O[dd, 0] / pc[dd] - 1)):
        feats[name] = fn
    match = {}
    for lab, keys in (("r_open", ("r_open",)), ("r_pc", ("r_pc",)), ("r_open+gap", ("r_open", "gap"))):
        rows = []
        for a, jj in zip(day, j):
            pool = np.flatnonzero(y26 & (s7 >= jj) & ~np.isnan(E[:, jj]) & ~np.isnan(pc))
            pool = pool[pool != a]
            X = np.column_stack([feats[k](pool, jj) for k in keys])
            x0 = np.array([feats[k](np.array([a]), jj)[0] for k in keys])
            sd = X.std(0)
            dist = np.sqrt((((X - x0) / sd) ** 2).sum(1))
            pick = pool[np.argsort(dist)[:5]]
            rows.append(dict(E=E[a, jj], match=float(E[pick, jj].mean()),
                             gap_r_open=float(np.abs(feats["r_open"](pick, jj) - feats["r_open"](np.array([a]), jj)[0]).mean()),
                             match_dd=float((C[pick, jj - 1] / HM[pick, jj - 1] - 1).mean()),
                             match_later_d7=float((s7[pick] < NB).mean())))
        R = pd.DataFrame(rows)
        b = S.boot((R.E - R.match).to_numpy(), wk7, S.seed_of("mm2", lab))
        match[lab] = dict(n=int(len(R)), event=float(R.E.mean()), matched=float(R.match.mean()), diff=b["mean"], lo=b["lo"],
                          hi=b["hi"], p=b["p"], mean_abs_r_open_dist=float(R.gap_r_open.mean()),
                          matched_mean_dd=float(R.match_dd.mean()), event_mean_dd=float((C[day, sig] / HM[day, sig] - 1).mean()),
                          matched_share_later_D7_any_time=float(R.match_later_d7.mean()))
    out["D7early_matched_no_lookahead"] = match
    # (3c′) 미래 정보 없는 모형: 아직 7% 상태가 아닌 날·분(s7 ≥ m)으로 r_open·갭 선형 → 사건 예측
    rows = []
    for mm in range(5, 60):
        dd = np.flatnonzero(y26 & ~np.isnan(O[:, mm]) & ~np.isnan(C[:, mm - 1]) & ~np.isnan(pc) & (s7 >= mm))
        rows.append(pd.DataFrame(dict(E=E[dd, mm], r_open=C[dd, mm - 1] / O[dd, 0] - 1, gap=O[dd, 0] / pc[dd] - 1, wk=D["week"][dd])))
    G = pd.concat(rows, ignore_index=True)
    fit = ols_cluster(G.E.to_numpy(), G[["r_open", "gap"]].to_numpy(), G.wk.to_numpy())
    r_open7 = C[day, sig] / O[day, 0] - 1
    gap7 = O[day, 0] / pc[day] - 1
    pred = fit["coef"][0] + fit["coef"][1] * r_open7 + fit["coef"][2] * gap7
    b = S.boot(e7 - pred, wk7, S.seed_of("resid7b"))
    out["D7early_momentum_prediction_no_lookahead"] = dict(fit=fit, predicted=float(np.nanmean(pred)), observed=float(e7.mean()),
                                                           residual=b["mean"], lo=b["lo"], hi=b["hi"], p=b["p"],
                                                           share_fit_obs_r_open_le_m4=float((G.r_open <= -0.04).mean()))
    # 2025 한 칸(D7 장 초반) — 같은 달 날 순열과 주 부호 뒤집기(전수/표본)
    c = cells["HIGH_7|tod0930"]
    m25 = period_mask(D["dates"][c["day"]], "2025")
    d25, j25 = c["day"][m25], c["j"][m25]
    e25 = E[d25, j25]
    w25 = D["week"][d25]
    groups = [np.flatnonzero(D["month"] == g) for g in np.unique(D["month"])]
    pl = []
    for r in range(10000):
        perm = np.arange(D["n"])
        for g in groups:
            perm[g] = rng.permutation(g)
        pl.append(np.nanmean(E[perm[d25], j25]))
    pl = np.array(pl)
    uw, inv = np.unique(w25, return_inverse=True)
    sw = np.bincount(inv, e25)
    G25 = len(uw)
    import itertools
    flips = np.array(list(itertools.product([-1, 1], repeat=G25))) if G25 <= 16 else rng.choice([-1, 1], (20000, G25))
    fm = (flips * sw).sum(1) / len(e25)
    lo1 = [float(np.delete(e25, i).mean()) for i in range(len(e25))]
    out["D7early_2025"] = dict(n=int(len(e25)), weeks=int(G25), mean=float(e25.mean()), median=float(np.median(e25)),
                               frac_neg=float((e25 < 0).mean()),
                               days=[dict(date=str(D["dates"][a].date()), j=int(b_), eff=float(x)) for a, b_, x in zip(d25, j25, e25)],
                               p_placebo_one_sided=float((pl <= e25.mean()).mean()),
                               p_signflip_exact_one_sided=float((fm <= e25.mean() + 1e-15).mean()),
                               leave_one_out_range=[min(lo1), max(lo1)],
                               mean_without_worst2=float(np.sort(e25)[2:].mean()))
    for lab, drop in (("ex_2025-04-09", ["2025-04-09"]), ("ex_2025-04-07to09", ["2025-04-07", "2025-04-08", "2025-04-09"])):
        k = ~np.isin(D["dates"][d25].astype(str), drop)
        t_, mu, n_, G_ = cluster_t(np.zeros(k.sum(), int), np.unique(w25[k], return_inverse=True)[1], e25[k], 1,
                                   len(np.unique(w25[k])))
        out["D7early_2025"][lab] = dict(n=int(n_[0]), mean=float(mu[0]), t=float(t_[0]), median=float(np.median(e25[k])),
                                        frac_neg=float((e25[k] < 0).mean()))
    # 앞으로 종이 기록: 2026 사건별 효과 표준편차로 본 필요 건수(양측 5%, 검정력 80%)
    sd7 = float(np.std(e7, ddof=1))
    out["forward_record_power"] = dict(sd_event_effect_2026=sd7, events_per_month_2026=float(len(e7) / 11.3),
                                       n_needed_if_true_eff_2_77=float(((1.96 + 0.84) * sd7 / 0.0277) ** 2),
                                       n_needed_if_true_eff_1_0=float(((1.96 + 0.84) * sd7 / 0.010) ** 2))
    # 시각대 이질성: D마다 시각대 칸 대 나머지 차이 t, 같은 D 안 진입 시각 표지 순열(칸 사이 상관은 끊김 → 귀무 최대가 커져 보수적)
    het_obs, labs = {}, []
    per_d = []
    for d in S.D_GRID:
        ev = S.primary_events(D, d)
        mm_ = period_mask(D["dates"][ev["day"]], "2026")
        e = E[ev["day"][mm_], ev["j"][mm_]]
        b = np.digitize(ev["j"][mm_], [60, 150, 270])
        per_d.append((f"{d*100:g}", e, b))

    def het_t(e, b):
        ts = []
        for k in range(4):
            a, r_ = e[b == k], e[b != k]
            if len(a) < 10 or len(r_) < 10:
                ts.append(np.nan)
                continue
            ts.append((a.mean() - r_.mean()) / np.sqrt(a.var(ddof=1) / len(a) + r_.var(ddof=1) / len(r_)))
        return np.array(ts)
    obs_t = np.concatenate([het_t(e, b) for _, e, b in per_d])
    names = [f"HIGH_{dk}|tod{TOD[k][0]}_vs_rest" for dk, _, _ in per_d for k in range(4)]
    mx = []
    for r in range(REPS):
        mx.append(np.nanmax(np.abs(np.concatenate([het_t(e, rng.permutation(b)) for _, e, b in per_d]))))
    mx = np.array(mx)
    i7 = names.index("HIGH_7|tod0930_vs_rest")
    out["tod_heterogeneity_2026"] = dict(
        cells_tested=int(np.isfinite(obs_t).sum()), observed_max=float(np.nanmax(np.abs(obs_t))),
        argmax=names[int(np.nanargmax(np.abs(obs_t)))], t_D7early_vs_rest=float(obs_t[i7]),
        null_q95=float(np.quantile(mx, .95)), p_fwer_D7early=float((mx >= abs(obs_t[i7])).mean()),
        top5=[dict(cell=names[i], t=float(obs_t[i])) for i in np.argsort(-np.nan_to_num(np.abs(obs_t)))[:5]])
    # 본 묶음 D7 전체와 나머지(진입 10:30 이후) — 하위 집단이 전체 null을 둘로 나눈 것인지
    ev = S.primary_events(D, 0.07)
    mm_ = period_mask(D["dates"][ev["day"]], "2026")
    e = E[ev["day"][mm_], ev["j"][mm_]]
    w = D["week"][ev["day"][mm_]]
    late = ev["j"][mm_] >= 60
    out["D7_primary_split_2026"] = dict(all=S.boot(e, w, S.seed_of("sp", "all")), early=S.boot(e[~late], w[~late], S.seed_of("sp", "e")),
                                        rest=S.boot(e[late], w[late], S.seed_of("sp", "r")),
                                        diff_early_minus_rest=float(e[~late].mean() - e[late].mean()))
    return out


def main():
    t0 = time.time()
    man = S.check_manifest()
    D = S.load()
    E = eff_matrix(D, "RC")
    pc = prev_close(D)
    cells, narrow = build_cells(D)
    wide = list(cells)
    # 작성자 숫자와 맞춰 보기(events_primary.csv·posthoc.json)
    P = pd.read_csv(S.RESULTS / "events_primary.csv", parse_dates=["date"])
    x = P[(P.D == 0.07) & (P.j < 60) & (P.date >= "2026-01-01")]
    c = cells["HIGH_7|tod0930"]
    m = period_mask(D["dates"][c["day"]], "2026")
    mine = E[c["day"][m], c["j"][m]]
    check = dict(author_D7early_n=int(len(x)), author_D7early_eff=float((x.RC - x.N_RC).mean()),
                 mine_n=int(len(mine)), mine_eff=float(np.nanmean(mine)),
                 max_abs_diff_vs_csv=float(np.max(np.abs(np.sort((x.RC - x.N_RC).to_numpy()) - np.sort(mine)))))
    co = cells["OPEN_5|any"]
    mo = period_mask(D["dates"][co["day"]], "2026")
    check["mine_OPEN5_eff"] = float(np.nanmean(E[co["day"][mo], co["j"][mo]]))
    check["mine_OPEN5_n"] = int(mo.sum())
    print("check", check, flush=True)
    rng = np.random.default_rng(20261211)
    res = dict(manifest=man, reps=REPS, family=dict(narrow_cells=len(narrow), wide_cells=len(wide), min_n=MIN_N, min_weeks=MIN_G),
               check=check)
    res["familywise"] = familywise(D, E, cells, narrow, wide, rng)
    res["concentration"] = concentration(D, E, cells)
    res["confound"] = confound(D, E, cells, pc)
    res["open_overlap"] = overlap(D, E, cells)
    res["robustness"] = robustness(D, E)
    res["extras"] = extras(D, E, cells, pc, rng)
    res["seconds"] = time.time() - t0
    (HERE / "posthoc_critic.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                                              encoding="utf-8")
    print("done", res["seconds"])


if __name__ == "__main__":
    main()
