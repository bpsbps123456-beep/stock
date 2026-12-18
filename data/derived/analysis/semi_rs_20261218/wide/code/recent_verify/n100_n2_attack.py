"""Attack the claim: N100 top-3 beats U51 top-3 in N2 (2026-11-02..12-17) by +29.91pp.

Read-only on existing results. Output: ../../results/recent/verify_n100_n2_attack.json
Run: py n100_n2_attack.py [--no-panel]
Part A uses result files only. Part B rebuilds the Yahoo 60m panel with engine.py (read-only) for a
random-pick placebo and S2 quintile / IC checks inside the N100 and U51 memberships.
Cost 0% everywhere.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
WROOT = os.path.dirname(CODE)
MAIN = os.path.join(WROOT, "results", "main")
ROUT = os.path.join(WROOT, "results", "recent")
CACHE = os.path.join(os.path.dirname(WROOT), "cache")
sys.path.insert(0, CODE)

W = {"H2": ("2026-07-01", "2026-12-17"), "N2": ("2026-11-02", "2026-12-17"),
     "Q3": ("2026-07-01", "2026-09-30"), "Q4": ("2026-10-01", "2026-12-17")}
END = "2026-12-17"
UNIS = ["U51", "U115", "N100", "N500", "NLIQ", "NALL"]
EXP = [u for u in UNIS if u != "U51"]
K = 3


def cum(s):
    return float(np.prod(1 + np.asarray(s, float)) - 1)


def sl(s, a, b):
    return s[(s.index >= a) & (s.index <= b)]


def pp(x):
    return round(float(x) * 100, 2)


def load_daily(k=3):
    return {u: pd.read_parquet(os.path.join(MAIN, f"daily_{u}_K{k}.parquet")) for u in UNIS}


def load_picks(u):
    p = pd.read_csv(os.path.join(MAIN, f"picks_{u}.csv"))
    return p[(p.entry_date >= "2025-03-10") & (p.entry_date <= END)].copy()


def daily_from_picks(h, idx):
    return h.groupby("entry_date")["ret"].mean().reindex(idx).fillna(0.0)


# ───────────────────────── 1. concentration ─────────────────────────
def contrib(h, a, b):
    h = h[(h.entry_date >= a) & (h.entry_date <= b)]
    return (np.log1p(h.ret) / K).groupby(h.ticker).sum().sort_values(ascending=False)


def concentration(d, picks):
    a, b = W["N2"]
    idx = d["U51"].index
    base = sl(d["U51"]["ret"], a, b)
    r100 = sl(d["N100"]["ret"], a, b)
    hN = picks["N100"][(picks["N100"]["rank"] <= K) & picks["N100"].held]
    hU = picks["U51"][(picks["U51"]["rank"] <= K) & picks["U51"].held]
    c = contrib(hN, a, b)
    cU = contrib(hU, a, b)
    out = {"N100_top_contributors_logpp": {t: round(v * 100, 2) for t, v in c.head(8).items()},
           "N100_bottom_contributors_logpp": {t: round(v * 100, 2) for t, v in c.tail(5).items()},
           "U51_top_contributors_logpp": {t: round(v * 100, 2) for t, v in cU.head(5).items()},
           "U51_bottom_contributors_logpp": {t: round(v * 100, 2) for t, v in cU.tail(5).items()},
           "delta_full_pp": pp(cum(r100) - cum(base))}
    # (a) claim method: remove top-n N100 contributors from N100 only, U51 untouched
    rem = []
    for n in (1, 2, 3):
        names = list(c.index[:n])
        r = sl(daily_from_picks(hN[~hN.ticker.isin(names)], idx), a, b)
        sym_r_u = sl(daily_from_picks(hU[~hU.ticker.isin(names)], idx), a, b)
        rem.append({"removed": names, "N100_cum_pp": pp(cum(r)), "delta_pp": pp(cum(r) - cum(base)),
                    "delta_if_same_names_also_removed_from_U51_pp": pp(cum(r) - cum(sym_r_u)),
                    "U51_cum_after_same_removal_pp": pp(cum(sym_r_u))})
    out["remove_top_n_names"] = rem
    # contribution to the Delta itself: N100 contribution minus U51 contribution per ticker
    dc = c.sub(cU, fill_value=0).sort_values(ascending=False)
    out["delta_contrib_top5_logpp"] = {t: round(v * 100, 2) for t, v in dc.head(5).items()}
    rem2 = []
    for n in (1, 2, 3):
        names = list(dc.index[:n])
        rN = sl(daily_from_picks(hN[~hN.ticker.isin(names)], idx), a, b)
        rU = sl(daily_from_picks(hU[~hU.ticker.isin(names)], idx), a, b)
        rem2.append({"removed": names, "delta_pp": pp(cum(rN) - cum(rU))})
    out["remove_top_n_delta_contributors_both_sides"] = rem2
    # leave-one-ticker-out over every N100 N2 ticker (N100 side only)
    loo = {}
    for t in c.index:
        r = sl(daily_from_picks(hN[hN.ticker != t], idx), a, b)
        loo[t] = pp(cum(r) - cum(base))
    loo = pd.Series(loo).sort_values()
    out["leave_one_ticker_out"] = {"n_tickers": int(len(loo)), "min_delta_pp": float(loo.iloc[0]),
                                   "min_ticker": loo.index[0], "max_delta_pp": float(loo.iloc[-1]),
                                   "lowest5": {k_: float(v) for k_, v in loo.head(5).items()}}
    # remove best days by gap (claim method) and by N100 own return
    gap = (r100 - base).sort_values(ascending=False)
    days_gap = []
    for n in (1, 2, 3, 4, 5):
        dr = list(gap.index[:n])
        days_gap.append({"n": n, "removed_days": dr, "gaps_pp": [pp(gap[x]) for x in dr],
                         "delta_pp": pp(cum(r100.drop(dr)) - cum(base.drop(dr))),
                         "N100_cum_pp": pp(cum(r100.drop(dr))), "U51_cum_pp": pp(cum(base.drop(dr)))})
    out["remove_best_gap_days"] = days_gap
    own = r100.sort_values(ascending=False)
    days_own = []
    for n in (1, 2, 3):
        dr = list(own.index[:n])
        days_own.append({"n": n, "removed_days": dr, "N100_ret_pp": [pp(own[x]) for x in dr],
                         "delta_pp": pp(cum(r100.drop(dr)) - cum(base.drop(dr)))})
    out["remove_best_N100_return_days"] = days_own
    # how many top gap days to drive Delta <= 0
    n0 = None
    for n in range(1, len(gap) + 1):
        dr = list(gap.index[:n])
        if cum(r100.drop(dr)) - cum(base.drop(dr)) <= 0:
            n0 = n
            break
    out["n_best_gap_days_to_erase_delta"] = n0
    lg = np.log1p(r100) - np.log1p(base)
    lgs = lg.sort_values(ascending=False)
    out["log_gap_sum_pp"] = pp(lg.sum())
    out["log_gap_top3_days_share_pct"] = round(float(lgs.head(3).sum() / lg.sum() * 100), 1)
    out["log_gap_top5_days_share_pct"] = round(float(lgs.head(5).sum() / lg.sum() * 100), 1)
    return out


# ───────────────────────── 2. market / beta ─────────────────────────
def ols(y, X, hac_lag=3):
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float)])
    n, k = X.shape
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    s2 = e @ e / (n - k)
    XtXi = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(XtXi) * s2)
    # Newey-West
    S = np.zeros((k, k))
    for L in range(hac_lag + 1):
        w = 1.0 if L == 0 else 1 - L / (hac_lag + 1)
        G = (X[L:] * e[L:, None]).T @ (X[:n - L] * e[:n - L, None])
        S += w * (G if L == 0 else G + G.T)
    se_hac = np.sqrt(np.diag(XtXi @ S @ XtXi))
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return b, se, se_hac, r2, e


def beta(d, bench):
    out = {}
    for w in ("N2", "H2", "Q4"):
        a, b_ = W[w]
        y = sl(d["N100"]["ret"], a, b_) - sl(d["U51"]["ret"], a, b_)
        bm = bench.reindex(y.index)
        assert bm[["QQQ", "SOXX"]].notna().all().all(), w
        res = {}
        for name, cols in (("QQQ+SOXX", ["QQQ", "SOXX"]), ("SOXX", ["SOXX"]), ("QQQ", ["QQQ"])):
            bb, se, seh, r2, e = ols(y.to_numpy(), bm[cols].to_numpy())
            res[name] = {"alpha_daily_pct": round(bb[0] * 100, 3), "alpha_t": round(bb[0] / se[0], 2),
                         "alpha_t_NW3": round(bb[0] / seh[0], 2),
                         **{f"beta_{c_}": round(bb[i + 1], 3) for i, c_ in enumerate(cols)},
                         **{f"beta_{c_}_t": round(bb[i + 1] / se[i + 1], 2) for i, c_ in enumerate(cols)},
                         "R2": round(r2, 3), "n": int(len(y)),
                         "alpha_times_n_pp": round(bb[0] * len(y) * 100, 2)}
        res["mean_daily_diff_pct"] = round(float(y.mean()) * 100, 3)
        res["t_mean_daily_diff"] = round(float(y.mean() / y.std() * np.sqrt(len(y))), 2)
        # each leg's own betas
        legs = {}
        for u in ("N100", "U51"):
            yy = sl(d[u]["ret"], a, b_)
            bb, se, seh, r2, e = ols(yy.to_numpy(), bm[["QQQ", "SOXX"]].to_numpy())
            legs[u] = {"alpha_daily_pct": round(bb[0] * 100, 3), "alpha_t": round(bb[0] / se[0], 2),
                       "beta_QQQ": round(bb[1], 3), "beta_SOXX": round(bb[2], 3), "R2": round(r2, 3)}
            bb1, se1, _, r21, _ = ols(yy.to_numpy(), bm[["SOXX"]].to_numpy())
            legs[u]["beta_SOXX_only"] = round(bb1[1], 3)
            bb2, se2, _, r22, _ = ols(yy.to_numpy(), bm[["QQQ"]].to_numpy())
            legs[u]["beta_QQQ_only"] = round(bb2[1], 3)
        res["legs"] = legs
        # EW comparison
        ewN, ewU = sl(d["N100"]["ew"], a, b_), sl(d["U51"]["ew"], a, b_)
        res["EW"] = {"N100_EW_cum_pp": pp(cum(ewN)), "U51_EW_cum_pp": pp(cum(ewU)),
                     "EW_delta_pp": pp(cum(ewN) - cum(ewU)),
                     "N100_top3_minus_own_EW_pp": pp(cum(sl(d["N100"]["ret"], a, b_)) - cum(ewN)),
                     "U51_top3_minus_own_EW_pp": pp(cum(sl(d["U51"]["ret"], a, b_)) - cum(ewU)),
                     "QQQ_cum_pp": pp(cum(bm["QQQ"])), "SOXX_cum_pp": pp(cum(bm["SOXX"]))}
        # SOXX down days vs up days split of the daily diff
        down = bm["SOXX"] < 0
        res["diff_by_SOXX_sign"] = {"SOXX_down_days": int(down.sum()),
                                    "mean_diff_on_SOXX_down_pct": round(float(y[down].mean()) * 100, 3),
                                    "mean_diff_on_SOXX_up_pct": round(float(y[~down].mean()) * 100, 3),
                                    "logsum_diff_SOXX_down_pp": pp((np.log1p(sl(d['N100']['ret'], a, b_)) - np.log1p(sl(d['U51']['ret'], a, b_)))[down].sum()),
                                    "logsum_diff_SOXX_up_pp": pp((np.log1p(sl(d['N100']['ret'], a, b_)) - np.log1p(sl(d['U51']['ret'], a, b_)))[~down].sum())}
        out[w] = res
    return out


# ───────────────────────── 3. data quality (Alpaca opens) ─────────────────────────
def data_quality(d, picks, tol=0.02):
    al = pd.read_parquet(os.path.join(CACHE, "alp1d_wide.parquet"), columns=["symbol", "date", "Open"])
    sess = sorted(al.loc[al.symbol == "SPY", "date"].unique())
    nxt = {s: sess[i + 1] for i, s in enumerate(sess[:-1])}
    op = al.set_index(["symbol", "date"])["Open"]
    out = {}
    listed = []
    for w in ("N2", "H2"):
        a, b = W[w]
        res = {}
        for u in ("N100", "U51"):
            h = picks[u][(picks[u]["rank"] <= K) & picks[u].held & (picks[u].entry_date >= a) & (picks[u].entry_date <= b)].copy()
            h["exit_date"] = h.entry_date.map(nxt)
            h["alp_entry_open"] = [op.get((t, e), np.nan) for t, e in zip(h.ticker, h.entry_date)]
            h["alp_exit_open"] = [op.get((t, x), np.nan) for t, x in zip(h.ticker, h.exit_date)]
            h["entry_diff"] = h.entry_px / h.alp_entry_open - 1
            h["exit_diff"] = h.exit_px / h.alp_exit_open - 1
            h["alp_ret"] = h.alp_exit_open / h.alp_entry_open - 1
            miss = h.alp_ret.isna()
            h["ret_alp_filled"] = h.alp_ret.where(~miss, h.ret)
            idx = d[u].index
            r_alp = sl(daily_from_picks(h.assign(ret=h.ret_alp_filled), idx), a, b)
            r_yh = sl(d[u]["ret"], a, b)
            bad = h[(h.entry_diff.abs() > tol) | (h.exit_diff.abs() > tol) | miss]
            res[u] = {"n_trades": int(len(h)), "n_missing_alpaca": int(miss.sum()),
                      "n_entry_diff_gt2pct": int((h.entry_diff.abs() > tol).sum()),
                      "n_exit_diff_gt2pct": int((h.exit_diff.abs() > tol).sum()),
                      "median_abs_entry_diff_pct": round(float(h.entry_diff.abs().median()) * 100, 3),
                      "median_abs_exit_diff_pct": round(float(h.exit_diff.abs().median()) * 100, 3),
                      "max_abs_ret_diff_pp": pp((h.alp_ret - h.ret).abs().max()),
                      "cum_yahoo_pp": pp(cum(r_yh)), "cum_alpaca_open_pp": pp(cum(r_alp))}
            res[u]["_r_alp"] = r_alp
            if w == "N2":
                for _, x in bad.iterrows():
                    listed.append({"universe": u, "entry_date": x.entry_date, "ticker": x.ticker, "rank": int(x["rank"]),
                                   "yahoo_entry": round(x.entry_px, 4), "alp_entry": None if pd.isna(x.alp_entry_open) else round(x.alp_entry_open, 4),
                                   "yahoo_exit": round(x.exit_px, 4), "alp_exit": None if pd.isna(x.alp_exit_open) else round(x.alp_exit_open, 4),
                                   "entry_diff_pct": None if pd.isna(x.entry_diff) else round(x.entry_diff * 100, 2),
                                   "exit_diff_pct": None if pd.isna(x.exit_diff) else round(x.exit_diff * 100, 2),
                                   "ret_yahoo_pct": round(x.ret * 100, 2),
                                   "ret_alpaca_pct": None if pd.isna(x.alp_ret) else round(x.alp_ret * 100, 2)})
        res["delta_yahoo_pp"] = pp(cum(sl(d["N100"]["ret"], a, b)) - cum(sl(d["U51"]["ret"], a, b)))
        res["delta_alpaca_open_pp"] = pp(cum(res["N100"]["_r_alp"]) - cum(res["U51"]["_r_alp"]))
        for u in ("N100", "U51"):
            del res[u]["_r_alp"]
        out[w] = res
    out["N2_trades_absdiff_gt2pct"] = listed
    return out


# ───────────────────────── 4. signal vs universe ─────────────────────────
def rank_buckets(d, picks):
    out = {}
    buckets = {"r1-3": (1, 3), "r4-6": (4, 6), "r8-10": (8, 10), "r1-10": (1, 10)}
    for w in ("N2", "H2", "Q4"):
        a, b = W[w]
        out[w] = {}
        for u in ("N100", "U51"):
            p = picks[u][picks[u].held]
            idx = d[u].index
            row = {}
            for name, (lo, hi) in buckets.items():
                r = sl(daily_from_picks(p[(p["rank"] >= lo) & (p["rank"] <= hi)], idx), a, b)
                row[name] = pp(cum(r))
            row["per_rank_cum_pp"] = {int(k_): pp(cum(sl(daily_from_picks(p[p["rank"] == k_], idx), a, b))) for k_ in range(1, 11)}
            ew = sl(d[u]["ew"], a, b)
            row["EW"] = pp(cum(ew))
            top = sl(d[u]["ret"], a, b)
            x = top - ew
            row["top3_minus_EW_pp"] = pp(cum(top) - cum(ew))
            row["t_daily_top3_minus_EW"] = round(float(x.mean() / x.std() * np.sqrt(len(x))), 2)
            r46 = sl(daily_from_picks(p[(p["rank"] >= 4) & (p["rank"] <= 6)], idx), a, b)
            row["top3_minus_r4-6_pp"] = pp(cum(top) - cum(r46))
            out[w][u] = row
    return out


# ───────────────────────── 5. overlap ─────────────────────────
def overlap(d, picks):
    a, b = W["N2"]
    st = pd.read_csv(os.path.join(WROOT, "inputs", "symbols.csv"))
    s51 = set(st.loc[st.semi51, "symbol"])
    s115 = set(st.loc[st.ai115, "symbol"])
    hN = picks["N100"][(picks["N100"]["rank"] <= K) & picks["N100"].held & (picks["N100"].entry_date >= a) & (picks["N100"].entry_date <= b)]
    hU = picks["U51"][(picks["U51"]["rank"] <= K) & picks["U51"].held & (picks["U51"].entry_date >= a) & (picks["U51"].entry_date <= b)]
    sN = hN.groupby("entry_date")["ticker"].apply(set)
    sU = hU.groupby("entry_date")["ticker"].apply(set)
    days = sorted(set(sN.index) | set(sU.index))
    inter = {x: len(sN.get(x, set()) & sU.get(x, set())) for x in days}
    shared_days = [x for x in days if inter[x] > 0]
    semi = hN.ticker.isin(s51)
    lc = np.log1p(hN.ret) / K
    idx = d["N100"].index
    r_semi_only = sl(daily_from_picks(hN[semi], idx), a, b)
    r_other_only = sl(daily_from_picks(hN[~semi], idx), a, b)
    # days where N100 had zero semis-51 picks: Delta on those days vs days with >=1
    nsemi = hN.assign(s=semi).groupby("entry_date")["s"].sum().reindex(sl(d["N100"]["ret"], a, b).index).fillna(0)
    rN, rU = sl(d["N100"]["ret"], a, b), sl(d["U51"]["ret"], a, b)
    lg = np.log1p(rN) - np.log1p(rU)
    out = {"n_days": len(days), "days_sharing_at_least_one_pick": len(shared_days),
           "shared_pick_count_total": int(sum(inter.values())),
           "days_by_n_shared": {int(k_): int(v) for k_, v in pd.Series(inter).value_counts().sort_index().items()},
           "N100_picks_total": int(len(hN)), "N100_picks_in_semis51": int(semi.sum()),
           "N100_picks_in_ai115": int(hN.ticker.isin(s115).sum()),
           "N100_logpp_semis51": pp(lc[semi].sum()), "N100_logpp_other": pp(lc[~semi].sum()),
           "N100_logpp_total": pp(lc.sum()),
           "N100_cum_if_only_semis51_picks_kept_pp": pp(cum(r_semi_only)),
           "N100_cum_if_only_non_semis51_picks_kept_pp": pp(cum(r_other_only)),
           "note_only_kept": "daily mean of the kept picks; a day with none kept counts as 0 (cash)",
           "delta_logpp_on_days_N100_has_0_semis51": pp(lg[nsemi == 0].sum()),
           "n_days_N100_has_0_semis51": int((nsemi == 0).sum()),
           "delta_logpp_on_days_N100_has_ge1_semis51": pp(lg[nsemi > 0].sum()),
           "n_days_N100_has_ge1_semis51": int((nsemi > 0).sum()),
           "N100_non_semis51_tickers_logpp": {t: round(v * 100, 2) for t, v in lc[~semi].groupby(hN.ticker[~semi]).sum().sort_values(ascending=False).head(8).items()}}
    # shared picks' contribution cancels in Delta; N100-only and U51-only contributions
    keyN = set(zip(hN.entry_date, hN.ticker))
    keyU = set(zip(hU.entry_date, hU.ticker))
    shN = [(e, t) in keyU for e, t in zip(hN.entry_date, hN.ticker)]
    shU = [(e, t) in keyN for e, t in zip(hU.entry_date, hU.ticker)]
    lcU = np.log1p(hU.ret) / K
    out["N100_logpp_shared_picks"] = pp(lc[np.array(shN)].sum())
    out["N100_logpp_unique_picks"] = pp(lc[~np.array(shN)].sum())
    out["U51_logpp_shared_picks"] = pp(lcU[np.array(shU)].sum())
    out["U51_logpp_unique_picks"] = pp(lcU[~np.array(shU)].sum())
    return out


# ───────────────────────── 6. extra attacks ─────────────────────────
def block_boot(x, block, reps, seed):
    rng = np.random.default_rng(seed)
    n = len(x)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(reps, nb))
    ii = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    return x[ii].sum(axis=1)


def extras(d, bench):
    out = {}
    a, b = W["N2"]
    x = (np.log1p(sl(d["N100"]["ret"], a, b)) - np.log1p(sl(d["U51"]["ret"], a, b))).to_numpy()
    # reproduce p and vary block/seed
    bt = {}
    for blk in (1, 3, 5, 10):
        ps = [round(float((block_boot(x, blk, 5000, s) > 0).mean()), 3) for s in (20261219, 1, 2, 3)]
        bt[f"block{blk}"] = ps
    out["bootstrap_p_gt0_seeds_20261219_1_2_3"] = bt
    # data-snooping: max over 5 expanded universes, joint block bootstrap of centered log-diffs (White RC style)
    X = np.column_stack([(np.log1p(sl(d[u]["ret"], a, b)) - np.log1p(sl(d["U51"]["ret"], a, b))).to_numpy() for u in EXP])
    obs = X.sum(axis=0)
    Xc = X - X.mean(axis=0)
    rng = np.random.default_rng(20261219)
    n = len(X)
    reps, blk = 10000, 5
    nb = int(np.ceil(n / blk))
    starts = rng.integers(0, n - blk + 1, size=(reps, nb))
    ii = (starts[:, :, None] + np.arange(blk)).reshape(reps, -1)[:, :n]
    mx = Xc[ii].sum(axis=1).max(axis=1)
    single = Xc[ii][:, :, EXP.index("N100")].sum(axis=1)
    out["reality_check_N2"] = {"obs_logsum_by_universe": {u: round(float(v), 4) for u, v in zip(EXP, obs)},
                               "p_single_N100_centered": round(float((single >= obs[EXP.index('N100')]).mean()), 4),
                               "p_max_over_5_universes_raw_sum": round(float((mx >= obs.max()).mean()), 4),
                               "reps": reps, "block": blk, "seed": 20261219}
    # studentized (each universe's diff scaled by its own sd) — fair max across very different vol levels
    sd = X.std(axis=0, ddof=1)
    tobs = obs / (sd * np.sqrt(n))
    bs = Xc[ii].sum(axis=1) / (sd * np.sqrt(n))
    for name, cols in (("all5", list(range(len(EXP)))), ("U115_N100_N500", [EXP.index(u) for u in ("U115", "N100", "N500")])):
        tmx = bs[:, cols].max(axis=1)
        out["reality_check_N2"][f"studentized_p_max_{name}"] = round(float((tmx >= tobs[cols].max()).mean()), 4)
    out["reality_check_N2"]["t_obs"] = {u: round(float(v), 2) for u, v in zip(EXP, tobs)}
    # circular block bootstrap (no end-point under-sampling), uncentered p(sum>0)
    circ = {}
    for blk_ in (1, 3, 5, 10):
        rng2 = np.random.default_rng(20261219)
        nb_ = int(np.ceil(n / blk_))
        st_ = rng2.integers(0, n, size=(10000, nb_))
        jj = ((st_[:, :, None] + np.arange(blk_)) % n).reshape(10000, -1)[:, :n]
        circ[f"block{blk_}"] = round(float((x[jj].sum(axis=1) > 0).mean()), 3)
    out["circular_bootstrap_p_gt0"] = circ
    # binomial hit
    from math import comb
    wins = int((x > 0).sum())
    out["hit"] = {"wins": wins, "n": len(x),
                  "binom_one_sided_p": round(sum(comb(len(x), k_) for k_ in range(wins, len(x) + 1)) / 2 ** len(x), 4)}
    # rolling 33-entry-day Delta windows inside H2 (and whole 2026 H2 only)
    a2, b2 = W["H2"]
    rN, rU = sl(d["N100"]["ret"], a2, b2), sl(d["U51"]["ret"], a2, b2)
    vals = []
    for i in range(0, len(rN) - 33 + 1):
        vals.append((rN.index[i], cum(rN.iloc[i:i + 33]) - cum(rU.iloc[i:i + 33])))
    v = pd.Series(dict(vals))
    last = v.iloc[-1]
    out["rolling33_H2"] = {"n_windows": int(len(v)), "positive_pct": round(float((v > 0).mean()) * 100, 1),
                           "median_pp": pp(v.median()), "min_pp": pp(v.min()), "max_pp": pp(v.max()),
                           "N2_window_pp": pp(last), "N2_rank_pct_from_top": round(float((v >= last).mean()) * 100, 1),
                           "share_of_windows_ge_20pp": round(float((v >= 0.20).mean()) * 100, 1),
                           "share_of_windows_le_minus20pp": round(float((v <= -0.20).mean()) * 100, 1)}
    # start-date sensitivity: every entry date from 2026-09-01 to 2026-12-01 → 12-17
    sd = {}
    allN = sl(d["N100"]["ret"], "2026-09-01", END)
    for s in allN.index:
        if s > "2026-12-01":
            break
        sd[s] = pp(cum(sl(d["N100"]["ret"], s, END)) - cum(sl(d["U51"]["ret"], s, END)))
    sds = pd.Series(sd)
    out["start_date_sensitivity_to_1217"] = {"n_starts": int(len(sds)), "positive_pct": round(float((sds > 0).mean()) * 100, 1),
                                             "min": [sds.idxmin(), float(sds.min())], "max": [sds.idxmax(), float(sds.max())],
                                             "by_start_weekly": {k_: v_ for i, (k_, v_) in enumerate(sds.items()) if i % 5 == 0}}
    # end-date sensitivity (from 11-02): Delta to each end date
    ed = {}
    rN2, rU2 = sl(d["N100"]["ret"], a, b), sl(d["U51"]["ret"], a, b)
    for i in range(5, len(rN2) + 1):
        ed[rN2.index[i - 1]] = pp(cum(rN2.iloc[:i]) - cum(rU2.iloc[:i]))
    eds = pd.Series(ed)
    out["end_date_path_from_1102"] = {"min": [eds.idxmin(), float(eds.min())], "max": [eds.idxmax(), float(eds.max())],
                                      "every5": {k_: v_ for i, (k_, v_) in enumerate(eds.items()) if i % 5 == 0 or k_ == eds.index[-1]}}
    # K sensitivity N2
    ks = {}
    for k_ in (1, 3, 5, 10):
        dk = load_daily(k_)
        ks[f"K{k_}"] = {w: pp(cum(sl(dk["N100"]["ret"], *W[w])) - cum(sl(dk["U51"]["ret"], *W[w]))) for w in ("N2", "H2")}
    out["K_sensitivity_delta_N100_minus_U51"] = ks
    # by month in N2
    out["N2_by_month"] = {}
    for m, (ma, mb) in {"2026-11": ("2026-11-02", "2026-11-30"), "2026-12": ("2026-12-01", END)}.items():
        out["N2_by_month"][m] = {"N100": pp(cum(sl(d["N100"]["ret"], ma, mb))), "U51": pp(cum(sl(d["U51"]["ret"], ma, mb))),
                                 "delta": pp(cum(sl(d["N100"]["ret"], ma, mb)) - cum(sl(d["U51"]["ret"], ma, mb)))}
    # symmetric trimming of the daily gap (drop best n AND worst n gap days), and median daily gap
    rN2_, rU2_ = sl(d["N100"]["ret"], a, b), sl(d["U51"]["ret"], a, b)
    g_ = (rN2_ - rU2_).sort_values()
    trim = {}
    for n_ in (1, 2, 3):
        keep = g_.index[n_:len(g_) - n_]
        trim[f"drop_best{n_}_and_worst{n_}"] = pp(cum(rN2_[keep]) - cum(rU2_[keep]))
    trim["median_daily_gap_pct"] = round(float(g_.median()) * 100, 3)
    trim["mean_daily_gap_pct"] = round(float(g_.mean()) * 100, 3)
    trim["sd_daily_gap_pct"] = round(float(g_.std()) * 100, 3)
    out["N2_symmetric_trim"] = trim
    # all expanded U: delta without best 1..3 gap days (N2)
    wb = {}
    for u in ("U115", "N100", "N500"):
        r_, b0 = sl(d[u]["ret"], a, b), sl(d["U51"]["ret"], a, b)
        gg = (r_ - b0).sort_values(ascending=False)
        wb[u] = {"delta": pp(cum(r_) - cum(b0))}
        for n_ in (1, 2, 3):
            dr = list(gg.index[:n_])
            wb[u][f"without_best{n_}"] = pp(cum(r_.drop(dr)) - cum(b0.drop(dr)))
    out["N2_without_best_days_all"] = wb
    # monthly Delta N100 vs U51 in H2
    md = {}
    for m in ("2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"):
        ma, mb = m + "-01", min(m + "-31", END)
        md[m] = pp(cum(sl(d["N100"]["ret"], ma, mb)) - cum(sl(d["U51"]["ret"], ma, mb)))
    out["H2_monthly_delta_N100"] = md
    # openfix
    of = {u: pd.read_parquet(os.path.join(MAIN, f"daily_{u}_K3_openfix.parquet")) for u in ("N100", "U51")}
    out["openfix_N2"] = {"N100": pp(cum(sl(of["N100"]["ret"], a, b))), "U51": pp(cum(sl(of["U51"]["ret"], a, b))),
                         "delta": pp(cum(sl(of["N100"]["ret"], a, b)) - cum(sl(of["U51"]["ret"], a, b)))}
    return out


# ───────────────────────── Part B: panel placebo / quintiles ─────────────────────────
def panel_checks(d, picks):
    import engine as E
    t0 = time.time()
    st = E.symbols_table()
    panel = E.from_yahoo(st["symbol"].tolist())
    fns, DV = E.member_fns(panel)
    R, LR = E.bar_returns(panel)
    t_build = round(time.time() - t0, 1)
    days = [str(x) for x in panel.days]
    nd = len(days)
    out = {"panel_build_sec": t_build}
    per = {}
    for u in ("N100", "U51"):
        per[u] = {}
        for i in range(4, nd - 2):
            e = i + 1
            if days[e] < W["H2"][0] or days[e] > END:
                continue
            M = fns[u](i)
            s2, s0 = E.score(panel, R, LR, M, i)
            ent = panel.O9[M, e]
            x1, x2 = panel.O9[M, e + 1], panel.FO[M, e + 1]
            ex = np.where(np.isfinite(x1), x1, np.where(np.isfinite(x2), x2, panel.LC[M, e]))
            r = ex / ent - 1
            ok = np.isfinite(s2) & np.isfinite(r)
            T = np.array([panel.T[a_] for a_ in M])
            per[u][days[e]] = pd.DataFrame({"t": T[ok], "s2": s2[ok], "s0": s0[ok], "r": r[ok]})
    # sanity: reproduce top-3 daily returns
    chk = {}
    for u in ("N100", "U51"):
        diffs = []
        for e, df in per[u].items():
            o = df.sort_values(["s2", "s0", "t"], ascending=[False, False, True]).head(3)
            diffs.append(abs(o.r.mean() - d[u]["ret"].get(e, np.nan)))
        chk[u] = {"days": len(diffs), "max_abs_diff_vs_daily_parquet": float(np.nanmax(diffs))}
    out["reproduction_check"] = chk
    # random 3-pick placebo (same candidate set: finite S2 and finite return), per window
    rng = np.random.default_rng(20261219)
    reps = 20000
    plc = {}
    for w in ("N2", "H2", "Q4"):
        a, b = W[w]
        plc[w] = {}
        sims = {}
        for u in ("N100", "U51"):
            ds = [e for e in per[u] if a <= e <= b]
            logs = np.zeros(reps)
            for e in ds:
                rr = per[u][e].r.to_numpy()
                n = len(rr)
                # sample 3 without replacement per rep
                idx = np.argsort(rng.random((reps, n)), axis=1)[:, :3]
                logs += np.log1p(rr[idx].mean(axis=1))
            sims[u] = np.expm1(logs)
            actual = cum(sl(d[u]["ret"], a, b))
            plc[w][u] = {"actual_top3_cum_pp": pp(actual), "random3_median_cum_pp": pp(np.median(sims[u])),
                         "random3_p5_pp": pp(np.percentile(sims[u], 5)), "random3_p95_pp": pp(np.percentile(sims[u], 95)),
                         "share_random_ge_actual": round(float((sims[u] >= actual).mean()), 4), "days": len(ds)}
        actual_delta = cum(sl(d["N100"]["ret"], a, b)) - cum(sl(d["U51"]["ret"], a, b))
        rd = sims["N100"] - sims["U51"]
        plc[w]["random_delta"] = {"actual_delta_pp": pp(actual_delta), "random_delta_median_pp": pp(np.median(rd)),
                                  "random_delta_p5_pp": pp(np.percentile(rd, 5)), "random_delta_p95_pp": pp(np.percentile(rd, 95)),
                                  "share_random_delta_ge_actual": round(float((rd >= actual_delta).mean()), 4)}
    out["random_pick_placebo"] = plc
    # S2 quintiles and rank IC inside each universe
    qn = {}
    for w in ("N2", "H2", "Q4"):
        a, b = W[w]
        qn[w] = {}
        for u in ("N100", "U51"):
            qr = {q: [] for q in range(5)}
            ics, dates = [], []
            for e, df in per[u].items():
                if not (a <= e <= b):
                    continue
                o = df.sort_values(["s2", "s0", "t"], ascending=[False, False, True]).reset_index(drop=True)
                q = np.floor(np.arange(len(o)) * 5 / len(o)).astype(int)   # 0 = top S2
                for k_ in range(5):
                    qr[k_].append(o.r[q == k_].mean())
                ics.append(o.s2.rank().corr(o.r.rank()))
                dates.append(e)
            ics = np.array(ics)
            qn[w][u] = {"quintile_cum_pp_Q1top_to_Q5bottom": [pp(cum(qr[k_])) for k_ in range(5)],
                        "Q1_minus_Q5_cum_pp": pp(cum(qr[0]) - cum(qr[4])),
                        "mean_rank_IC": round(float(ics.mean()), 4),
                        "IC_t": round(float(ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics))), 2),
                        "IC_pos_pct": round(float((ics > 0).mean()) * 100, 1), "days": len(ics)}
    out["S2_quintiles_and_IC"] = qn
    return out


def main():
    os.makedirs(ROUT, exist_ok=True)
    d = load_daily(3)
    idx = d["U51"].index
    for u in UNIS:
        assert d[u].index.equals(idx)
    bench = pd.read_parquet(os.path.join(MAIN, "bench.parquet"))
    picks = {u: load_picks(u) for u in ("N100", "U51")}
    # baseline reproduce
    a, b = W["N2"]
    base = {u: pp(cum(sl(d[u]["ret"], a, b))) for u in UNIS}
    res = {"claim": "N2 N100 +41.82 vs U51 +11.90 (+29.91pp), w/o best day +19.84, p=0.954, hit 60.6%",
           "cost": "0%", "windows": W,
           "reproduce_N2_cum_pp": base,
           "reproduce_N2_delta_pp": {u: pp(cum(sl(d[u]["ret"], a, b)) - cum(sl(d["U51"]["ret"], a, b))) for u in EXP},
           "n_entry_days_N2": int(len(sl(d["U51"]["ret"], a, b)))}
    res["1_concentration"] = concentration(d, picks)
    res["2_beta"] = beta(d, bench)
    res["3_data_quality"] = data_quality(d, picks)
    res["4_signal_vs_universe"] = rank_buckets(d, picks)
    res["5_overlap"] = overlap(d, picks)
    res["6_extras"] = extras(d, bench)
    if "--no-panel" not in sys.argv:
        res["7_panel_checks"] = panel_checks(d, picks)
    p = os.path.join(ROUT, "verify_n100_n2_attack.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print("wrote", p)


if __name__ == "__main__":
    main()
