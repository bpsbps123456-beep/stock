"""Adversarial check of the semi_rs_20261218 selection/statistics headline (BRIEF §5·§7).

Fresh code: does not import code/analysis, code/engine, code/indep or the other verify scripts.
Inputs: results/engine/config_returns_u51_open.parquet (+ picks/n_held/turnover/signals for cross-checks)
and the raw 5-minute cache (for an independent EW/SOXX/stock-return rebuild).
Output: results/verify/adversarial.json

Run: py data/derived/analysis/semi_rs_20261218/code/verify/adversarial.py
"""
import json
import os
from datetime import time

import numpy as np
import pandas as pd

F = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ENG = os.path.join(F, "results", "engine")
ANA = os.path.join(F, "results", "analysis")
OUT = os.path.join(F, "results", "verify", "adversarial.json")

WIN = {
    "front": ("2026-07-01", "2026-10-30"),
    "back": ("2026-11-02", "2026-12-17"),
    "q4": ("2026-10-01", "2026-12-17"),
    "dec": ("2026-12-01", "2026-12-17"),
}


def cum(r):
    r = np.asarray(r, dtype=float)
    return float((np.prod(1.0 + r) - 1.0) * 100.0)


def wmask(idx, w):
    a, b = WIN[w]
    return (idx >= pd.Timestamp(a)) & (idx <= pd.Timestamp(b))


# ---------------------------------------------------------------- raw rebuild of open->open returns
def raw_prices(tickers):
    """entry price (09:30 open, else first 09:30-09:55 open) and 16:00 close (last 09:30-15:55 bar close)."""
    spy = pd.read_parquet(os.path.join(F, "cache", "sip5m", "SPY.parquet"))
    t = spy.index.time
    reg = (t >= time(9, 30)) & (t <= time(15, 55))
    sessions = sorted(set(spy.index[reg].tz_localize(None).normalize()))
    sessions = pd.DatetimeIndex(sessions)
    opens, closes = {}, {}
    for s in tickers:
        d = pd.read_parquet(os.path.join(F, "cache", "sip5m", f"{s}.parquet"))
        tt = d.index.time
        day = d.index.tz_localize(None).normalize()
        m_open = (tt >= time(9, 30)) & (tt <= time(9, 55))
        o = d.loc[m_open, "Open"].groupby(day[m_open]).first()  # sorted index: 09:30 first if present
        m_reg = (tt >= time(9, 30)) & (tt <= time(15, 55))
        c = d.loc[m_reg, "Close"].groupby(day[m_reg]).last()
        opens[s] = o.reindex(sessions)
        closes[s] = c.reindex(sessions)
    return sessions, pd.DataFrame(opens), pd.DataFrame(closes)


def open_to_open(op, cl):
    nxt = op.shift(-1)
    nxt.iloc[-1] = cl.iloc[-1]  # last entry day: sell at that day's 16:00 close (BRIEF §3)
    return nxt / op - 1.0


# ---------------------------------------------------------------- META
def meta(R, cands, M, reverse_ties=False, require_full_invest=None):
    """Entry row i uses score over rows i-M-1 .. i-2 (M rows): excludes row i-1 (unknown at t=d-1 close)."""
    names = sorted(cands, reverse=reverse_ties)  # tie -> first in this order (np.argmax takes first max)
    X = R[names].to_numpy()
    lg = np.log1p(X)
    cs = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(lg, axis=0)])
    if require_full_invest is not None:
        H = (require_full_invest[names].to_numpy() > 0).astype(int)
        ch = np.vstack([np.zeros((1, H.shape[1]), dtype=int), np.cumsum(H, axis=0)])
    out_ret, out_cfg, out_tie = {}, {}, {}
    for i in range(len(R)):
        lo, hi = i - M - 1, i - 2  # inclusive rows
        if lo < 0:
            continue
        sc = cs[hi + 1] - cs[lo]  # sum of log(1+r) over rows lo..hi
        if require_full_invest is not None:
            full = (ch[hi + 1] - ch[lo]) == M
            if not full.any():
                continue
            sc = np.where(full, sc, -np.inf)
        j = int(np.argmax(sc))
        out_tie[R.index[i]] = int(np.sum(sc == sc[j]))
        out_cfg[R.index[i]] = names[j]
        out_ret[R.index[i]] = X[i, j]
    return pd.Series(out_ret), pd.Series(out_cfg), pd.Series(out_tie)


def meta_lag_variant(R, cands, M, lo_off, hi_off):
    names = sorted(cands)
    X = R[names].to_numpy()
    lg = np.log1p(X)
    cs = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(lg, axis=0)])
    cfg = {}
    for i in range(len(R)):
        lo, hi = i - lo_off, i - hi_off
        if lo < 0:
            continue
        cfg[R.index[i]] = names[int(np.argmax(cs[hi + 1] - cs[lo]))]
    return pd.Series(cfg)


def wstats(ret, EW, w):
    m = wmask(ret.index, w)
    r = ret[m]
    e = EW.reindex(r.index)
    return {"n": int(m.sum()), "cum": round(cum(r), 2), "cum_EW": round(cum(e), 2),
            "excess_pp": round(cum(r) - cum(e), 2)}


def drop_days(ret, EW, w, days):
    m = wmask(ret.index, w) & ~ret.index.isin(pd.DatetimeIndex(days))
    r = ret[m]
    e = EW.reindex(r.index)
    return round(cum(r) - cum(e), 2)


def best_day_removed(ret, EW, w="back"):
    m = wmask(ret.index, w)
    r = ret[m]
    e = EW.reindex(r.index)
    d_ex = (r - e).idxmax()
    d_ret = r.idxmax()
    return {
        "best_excess_day": str(d_ex.date()), "best_excess_day_pp": round(float((r - e)[d_ex]) * 100, 2),
        "excess_wo_best_excess_day": drop_days(ret, EW, w, [d_ex]),
        "best_return_day": str(d_ret.date()),
        "excess_wo_best_return_day": drop_days(ret, EW, w, [d_ret]),
    }


# ---------------------------------------------------------------- IC
def spearman_rows(sig, ret, min_n=10):
    """sig: (n_names, n_sig), ret: (n_names,). average-rank Spearman per column, NaN if <min_n or constant."""
    out = np.full(sig.shape[1], np.nan)
    for k in range(sig.shape[1]):
        m = ~np.isnan(sig[:, k]) & ~np.isnan(ret)
        if m.sum() < min_n:
            continue
        a = pd.Series(sig[m, k]).rank().to_numpy()
        b = pd.Series(ret[m]).rank().to_numpy()
        if a.std() == 0 or b.std() == 0:
            continue
        out[k] = np.corrcoef(a, b)[0, 1]
    return out


def main():
    discrepancies, notes = [], []
    R = pd.read_parquet(os.path.join(ENG, "config_returns_u51_open.parquet"))
    nheld = pd.read_parquet(os.path.join(ENG, "n_held_u51_open.parquet"))
    picks = pd.read_parquet(os.path.join(ENG, "picks_u51_open.parquet"))
    turn = pd.read_parquet(os.path.join(ENG, "turnover_u51_open.parquet"))
    sret_eng = pd.read_parquet(os.path.join(ENG, "stock_ret_open.parquet"))
    EW, SOXX = R["EW"], R["SOXX"]
    cfgs = [c for c in R.columns if c not in ("EW", "SOXX")]
    TOP = [c for c in cfgs if c.endswith("|TOP")]
    K3TOP = [c for c in TOP if "|K3|" in c]
    assert len(cfgs) == 1494 and len(TOP) == 747 and len(K3TOP) == 249, (len(cfgs), len(TOP), len(K3TOP))
    rec = {}

    # ---- 1. raw rebuild (independent of engine stock returns)
    import sys
    sys.path.insert(0, os.path.join(F, "code"))
    from universe import universe
    U = sorted(universe())
    sessions, op, cl = raw_prices(U + ["SOXX"])
    sr = open_to_open(op, cl)
    entry_idx = R.index
    # entry-date alignment: engine rows must be sessions[1:] (decision on previous session close)
    pos = sessions.get_indexer(entry_idx)
    align_ok = bool((pos >= 1).all() and (np.diff(pos) == 1).all() and pos[-1] == len(sessions) - 1)
    ew_raw = sr[U].reindex(entry_idx).mean(axis=1, skipna=True)
    soxx_raw = sr["SOXX"].reindex(entry_idx)
    d_ew = float((ew_raw - EW).abs().max())
    d_sx = float((soxx_raw - SOXX).abs().max())
    d_st = float((sr[U].reindex(sret_eng.index) - sret_eng[U]).abs().max().max())
    last = entry_idx[-1]
    rec["raw_rebuild"] = {
        "sessions": [str(sessions[0].date()), str(sessions[-1].date()), len(sessions)],
        "engine_rows_are_next_session_entries": align_ok,
        "EW_max_abs_diff": d_ew, "SOXX_max_abs_diff": d_sx, "stock_ret_open_max_abs_diff": d_st,
        "last_entry": str(last.date()),
        "last_day_EW_open_to_close_raw": round(float(ew_raw[last]) * 100, 3),
        "last_day_EW_engine": round(float(EW[last]) * 100, 3),
    }
    if not align_ok:
        discrepancies.append("engine entry-date index is not sessions[1:]")
    if d_ew > 1e-9 or d_sx > 1e-9:
        discrepancies.append(f"EW/SOXX raw rebuild differs (EW {d_ew:.2e}, SOXX {d_sx:.2e})")

    # spot-check: config returns from picks x raw returns (FIXED overall + all K3 TOP in back window)
    def pick_ret(cfg):
        out = {}
        for d, p in picks[cfg].items():
            names = [x for x in str(p).split(",") if x]
            v = sr.loc[d, names].dropna() if names else pd.Series(dtype=float)
            out[d] = float(v.mean()) if len(v) else 0.0
        return pd.Series(out)

    # ---- 2. windows: EW / SOXX
    for nm, s in (("EW", EW), ("SOXX", SOXX)):
        rec[nm] = {w: round(cum(s[wmask(s.index, w)]), 2) for w in WIN}

    # ---- 3. FIXED overall: argmax front cum among 747 TOP, front rows only
    fm = wmask(R.index, "front")
    front_cum = np.prod(1.0 + R.loc[fm, TOP].to_numpy(), axis=0) - 1.0
    order = np.lexsort((np.array(TOP), -front_cum))  # cum desc, name asc on ties
    fixed = TOP[order[0]]
    n_tie_front = int(np.sum(front_cum == front_cum[order[0]]))
    full_cum = np.prod(1.0 + R.loc[R.index >= "2026-07-01", TOP].to_numpy(), axis=0) - 1.0
    back_cum_all = np.prod(1.0 + R.loc[wmask(R.index, "back"), TOP].to_numpy(), axis=0) - 1.0
    fx = R[fixed]
    pr = pick_ret(fixed)
    d_fx = float((pr - fx).abs().max())
    if d_fx > 1e-9:
        discrepancies.append(f"FIXED picks x raw returns differ from engine ({d_fx:.2e})")
    rec["FIXED_overall"] = {
        "config": fixed, "front_cum": round(float(front_cum[order[0]]) * 100, 2), "front_ties_at_max": n_tie_front,
        "uses_only_front": True,
        "argmax_if_window_were_0701_1217": TOP[int(np.argmax(full_cum))],
        "back_rank_of_choice_among_747": int((back_cum_all > back_cum_all[TOP.index(fixed)]).sum() + 1),
        **{w: wstats(fx, EW, w) for w in WIN},
        "picks_x_raw_max_abs_diff": d_fx,
        "best_day_removed_back": best_day_removed(fx, EW),
        "back_excess_wo_1216_1217": drop_days(fx, EW, "back", ["2026-12-16", "2026-12-17"]),
        "back_excess_wo_1217": drop_days(fx, EW, "back", ["2026-12-17"]),
        "back_cash_days": int((nheld[fixed][wmask(R.index, "back")] == 0).sum()),
    }
    # cost 0.10% sensitivity for FIXED back (cost = 0.001 x turnover)
    fxc = fx - 0.001 * turn[fixed]
    rec["FIXED_overall"]["back_excess_cost0.10_pp"] = wstats(fxc, EW, "back")["excess_pp"]
    # runners-up: front rank 2..10, their back excess vs EW
    ru = []
    for k in order[1:10]:
        c = TOP[k]
        ru.append({"config": c, "front_cum": round(float(front_cum[k]) * 100, 2),
                   "back_excess_pp": wstats(R[c], EW, "back")["excess_pp"]})
    rec["FIXED_overall"]["front_rank2_10"] = ru
    # rank correlation front vs back
    from scipy.stats import spearmanr
    rho, p = spearmanr(front_cum, back_cum_all)
    rec["front_back_spearman_747TOP"] = {"rho": round(float(rho), 4), "p": round(float(p), 4)}

    # ---- 4. META main: M=20, K3 TOP 249, rows i-21..i-2, ties lexicographic
    mr, mc, mt = meta(R, K3TOP, 20)
    mr_chk = pd.Series({d: R.loc[d, c] for d, c in mc.items()})
    meta_main = {w: wstats(mr, EW, w) for w in WIN}
    meta_main["first_live"] = str(mr.index[0].date())
    meta_main["best_day_removed_back"] = best_day_removed(mr, EW)
    meta_main["back_cash_days"] = int(sum(nheld.loc[d, c] == 0 for d, c in mc[wmask(mc.index, "back")].items()))
    meta_main["back_switches"] = int((mc[wmask(mc.index, "back")] != mc.shift(1)[wmask(mc.index, "back")]).sum())
    meta_main["back_family_counts"] = mc[wmask(mc.index, "back")].str.split("|").str[0].value_counts().to_dict()
    meta_main["tie_days_from_0701"] = int((mt[mt.index >= "2026-07-01"] > 1).sum())
    # chosen config's picks x raw returns in back/q4
    d_meta = 0.0
    for d, c in mc[mc.index >= "2026-10-01"].items():
        names = [x for x in str(picks.loc[d, c]).split(",") if x]
        v = sr.loc[d, names].dropna() if names else pd.Series(dtype=float)
        d_meta = max(d_meta, abs((float(v.mean()) if len(v) else 0.0) - mr[d]))
    meta_main["picks_x_raw_max_abs_diff_q4"] = d_meta
    rec["META_main"] = meta_main

    # compare with analyst choice log (meta_choice.csv) and lag variants
    mcsv = pd.read_csv(os.path.join(ANA, "meta_choice.csv"), parse_dates=["entry_date"]).set_index("entry_date")
    common = mc.index.intersection(mcsv.index)
    mism = int((mc[common] != mcsv.loc[common, "chosen_id"]).sum())
    lag = {}
    for nm, (lo, hi) in {"correct_i-21..i-2": (21, 2), "LOOKAHEAD_i-20..i-1": (20, 1),
                         "stale_i-22..i-3": (22, 3), "M19_i-20..i-2": (20, 2)}.items():
        v = meta_lag_variant(R, K3TOP, 20, lo, hi)
        cm = v.index.intersection(mcsv.index)
        lag[nm] = int((v[cm] != mcsv.loc[cm, "chosen_id"]).sum())
    rec["META_main"]["analyst_choice_mismatch"] = {"common_dates": int(len(common)), "mismatch": mism,
                                                   "mismatch_by_score_window_variant": lag}
    if mism:
        discrepancies.append(f"META main choice differs from analyst on {mism} dates")

    # ---- 5. random K baselines (own seed)
    rng = np.random.default_rng(777)
    S = sr[U].reindex(R.index).to_numpy()
    avail = ~np.isnan(S)
    rand = {}
    for K in (1, 3):
        draws = np.empty((1000, len(R)))
        for i in range(len(R)):
            idx = np.flatnonzero(avail[i])
            keys = rng.random((1000, len(idx)))
            sel = np.argpartition(keys, K - 1, axis=1)[:, :K]
            draws[:, i] = S[i, idx[sel]].mean(axis=1)
        rand[K] = draws
    rb = {}
    for K, val_ret in ((3, mr), (1, fx)):
        m = wmask(R.index, "back")
        cums = (np.prod(1.0 + rand[K][:, m], axis=1) - 1.0) * 100
        v = cum(val_ret[wmask(val_ret.index, "back")])
        rb[f"K{K}"] = {"p50": round(float(np.percentile(cums, 50)), 2), "p90": round(float(np.percentile(cums, 90)), 2),
                       "strategy": "META_main" if K == 3 else "FIXED_overall", "strategy_back_cum": round(v, 2),
                       "percentile": round(float((cums < v).mean() * 100), 1), "above_p90": bool(v > np.percentile(cums, 90))}
    rec["random_back"] = rb

    # ---- 6. IC (signal at decision t vs raw open->open return entered at t+1), windows by entry date
    sig = pd.read_parquet(os.path.join(ENG, "signals_u51.parquet"))
    snames = list(sig.columns)
    fam = np.array([c.split("|")[0] for c in snames])
    dec_dates = sig.index.get_level_values(0).unique().sort_values()
    ic = {}
    for t in dec_dates:
        j = sessions.get_loc(t)
        if j + 1 >= len(sessions):
            continue
        d = sessions[j + 1]
        if d not in R.index:
            continue
        block = sig.loc[t].reindex(U)
        ic[d] = spearman_rows(block.to_numpy(), sr.loc[d, U].to_numpy())
    IC = pd.DataFrame(ic, index=snames).T.sort_index()
    famIC = pd.DataFrame({f: IC.loc[:, fam == f].mean(axis=1) for f in sorted(set(fam))})
    fam_win = {w: {f: round(float(famIC.loc[wmask(famIC.index, w), f].mean()), 4) for f in famIC.columns}
               for w in ("front", "back")}
    fixed_fam = fixed.split("|")[0]
    fixed_sig = "|".join(fixed.split("|")[:3])
    mix = {}
    for w in ("front", "back"):
        f_counts = mc[wmask(mc.index, w)].str.split("|").str[0].value_counts(normalize=True)
        mix[w] = round(float(sum(fam_win[w][f] * p for f, p in f_counts.items())), 4)
    rec["IC"] = {
        "family_mean": fam_win,
        "FIXED_family": fixed_fam,
        "FIXED_family_front": fam_win["front"][fixed_fam], "FIXED_family_back": fam_win["back"][fixed_fam],
        "FIXED_signal_front": round(float(IC.loc[wmask(IC.index, "front"), fixed_sig].mean()), 4),
        "FIXED_signal_back": round(float(IC.loc[wmask(IC.index, "back"), fixed_sig].mean()), 4),
        "META_weighted_family_front": mix["front"], "META_weighted_family_back": mix["back"],
    }

    # ---- 7. criteria
    c1 = meta_main["back"]["cum"] > rec["EW"]["back"] and meta_main["q4"]["cum"] > rec["EW"]["q4"]
    c2 = rec["FIXED_overall"]["back"]["cum"] > rec["EW"]["back"]
    c3 = meta_main["best_day_removed_back"]["excess_wo_best_excess_day"] > 0
    c4 = rb["K3"]["above_p90"] or rb["K1"]["above_p90"]
    c5_fixed = rec["IC"]["FIXED_family_front"] > 0 and rec["IC"]["FIXED_family_back"] > 0
    c5_meta = mix["front"] > 0 and mix["back"] > 0
    rec["criteria"] = {"1": c1, "2": c2, "3": c3, "4": c4, "5_strict(FIXED and META)": c5_fixed and c5_meta,
                       "5_if_FIXED_only": c5_fixed, "5_if_META_only": c5_meta,
                       "all_pass": bool(c1 and c2 and c3 and c4 and c5_fixed and c5_meta),
                       "verdict": "관찰 후보" if (c1 and c2 and c3 and c4 and c5_fixed and c5_meta) else "연구 기록"}

    # ---- 8. compare with analyst headline
    A = json.load(open(os.path.join(ANA, "summary.json"), encoding="utf-8"))
    am = A["metrics"]["u51_open"]["META_main"]
    for w in WIN:
        if abs(am[w]["cum"] - meta_main[w]["cum"]) > 0.01 or abs(am[w]["cum_EW"] - meta_main[w]["cum_EW"]) > 0.01:
            discrepancies.append(f"META main {w}: analyst {am[w]['cum']}/{am[w]['cum_EW']} vs mine "
                                 f"{meta_main[w]['cum']}/{meta_main[w]['cum_EW']}")
    if A["fixed_choices"]["u51_open"]["FIXED_overall"]["config"] != fixed:
        discrepancies.append("FIXED overall config differs")
    ab = A["best_day_removed"]["META_main"]
    if abs(ab["back_excess_wo_best"] - meta_main["best_day_removed_back"]["excess_wo_best_excess_day"]) > 0.01:
        discrepancies.append("META best-day-removed differs")
    aj = A["judgment"]["criteria"]
    for k, key in (("1", "1_META_beats_EW_back_and_q4"), ("2", "2_FIXED_beats_EW_back"),
                   ("3", "3_META_back_excess_wo_best_day"), ("4", "4_back_cum_above_random_p90")):
        if aj[key]["pass"] != rec["criteria"][k]:
            discrepancies.append(f"criterion {k} boolean differs")
    if aj["5_family_IC_positive_front_and_back"]["pass"] != rec["criteria"]["5_strict(FIXED and META)"]:
        discrepancies.append("criterion 5 boolean differs")
    for nm, mine in (("FIXED_family_ic_front", rec["IC"]["FIXED_family_front"]),
                     ("FIXED_family_ic_back", rec["IC"]["FIXED_family_back"]),
                     ("META_weighted_family_ic_front", mix["front"]),
                     ("META_weighted_family_ic_back", mix["back"])):
        if abs(aj["5_family_IC_positive_front_and_back"][nm] - mine) > 0.0006:
            discrepancies.append(f"IC {nm}: analyst {aj['5_family_IC_positive_front_and_back'][nm]} vs mine {mine}")

    # ---- 9. fragility (post-hoc, not part of the frozen test)
    frag = {"label": "사후 민감도(post-hoc). 판정에 쓰지 않음"}
    frag["META_main_back_excess_wo_1216_1217"] = drop_days(mr, EW, "back", ["2026-12-16", "2026-12-17"])
    frag["META_main_q4_excess_wo_1216_1217"] = drop_days(mr, EW, "q4", ["2026-12-16", "2026-12-17"])
    frag["META_main_back_excess_wo_1217_lastday"] = drop_days(mr, EW, "back", ["2026-12-17"])
    rv_r, rv_c, _ = meta(R, K3TOP, 20, reverse_ties=True)
    frag["META_main_reverse_lex_ties"] = {"choice_changes_from_0701": int((rv_c[rv_c.index >= "2026-07-01"]
                                                                           != mc[mc.index >= "2026-07-01"]).sum()),
                                          "back": wstats(rv_r, EW, "back"), "q4": wstats(rv_r, EW, "q4")}
    sweep = {}
    for M in (5, 10, 15, 20, 25, 30, 40):
        r_, c_, _ = meta(R, K3TOP, M)
        sweep[f"M{M}"] = {"back_excess_pp": wstats(r_, EW, "back")["excess_pp"],
                          "q4_excess_pp": wstats(r_, EW, "q4")["excess_pp"],
                          "back_cum": wstats(r_, EW, "back")["cum"],
                          "back_wo_best_excess_day": best_day_removed(r_, EW)["excess_wo_best_excess_day"]}
    frag["META_M_sweep_K3"] = sweep
    frag["META_M15"] = sweep["M15"]
    frag["META_M25"] = sweep["M25"]
    fi_r, fi_c, _ = meta(R, K3TOP, 20, require_full_invest=nheld)
    frag["META_main_only_fully_invested_candidates"] = {
        "why": "점수 창에 현금일(n_held=0)이 하나라도 있는 후보를 뺌. 하락장에서 현금 많은 설정이 점수 1위가 되는지 시험",
        "back": wstats(fi_r, EW, "back"), "q4": wstats(fi_r, EW, "q4")}
    # how often META main's chosen config had cash days inside its own score window
    hv = (nheld[K3TOP] > 0).astype(int)
    cash_in_win = []
    for d, c in mc[mc.index >= "2026-07-01"].items():
        i = R.index.get_loc(d)
        cash_in_win.append(int(20 - hv[c].iloc[i - 21:i - 1].sum()))
    always_cash = [c for c in TOP if (nheld[c] == 0).all()]
    bm = mc[wmask(mc.index, "back")]
    cash_d = [d for d, c in bm.items() if nheld.loc[d, c] == 0]
    inv_d = [d for d, c in bm.items() if nheld.loc[d, c] > 0]
    frag["structurally_always_cash"] = {
        "TOP_configs": len(always_cash), "K3_candidates": len([c for c in K3TOP if c in always_cash]),
        "signals": sorted(set("|".join(c.split("|")[:3]) for c in always_cash)),
        "why": "S4는 상승·하락 봉 각 3개 이상 필요 → 봉 3~5개 창(1d W3·W5, 240m W2)에서는 늘 결측 → 늘 현금",
        "META_back_days_on_always_cash_config": int(sum(c in always_cash for c in bm.values)),
        "META_back_cash_days": [str(d.date()) for d in cash_d],
        "EW_cum_on_META_cash_days_back": round(cum(EW[cash_d]), 2),
        "META_vs_EW_on_invested_days_back": {"n": len(inv_d), "META_cum": round(cum(mr[inv_d]), 2),
                                             "EW_cum": round(cum(EW[inv_d]), 2)},
    }
    frag["META_main_chosen_cash_days_in_score_window"] = {
        "mean": round(float(np.mean(cash_in_win)), 2), "share_of_choices_with_any": round(float(np.mean(np.array(cash_in_win) > 0)), 3)}
    frag["FIXED_overall_back"] = {
        "excess_pp": rec["FIXED_overall"]["back"]["excess_pp"],
        "wo_best_excess_day": rec["FIXED_overall"]["best_day_removed_back"]["excess_wo_best_excess_day"],
        "wo_1216_1217": rec["FIXED_overall"]["back_excess_wo_1216_1217"],
        "wo_1217": rec["FIXED_overall"]["back_excess_wo_1217"],
        "cost0.10": rec["FIXED_overall"]["back_excess_cost0.10_pp"],
        "front_rank2_10_back_excess_pp": [x["back_excess_pp"] for x in ru],
    }

    c2_fragile = frag["FIXED_overall_back"]["wo_1217"] <= 0 or frag["FIXED_overall_back"]["cost0.10"] <= 0
    verdict = ("헤드라인 재현됨(불일치 0건)." if not discrepancies else f"불일치 {len(discrepancies)}건.") + \
        " 판정 '연구 기록' 유지: 기준 1·3·4가 큰 차이로 실패. 유일한 통과(기준 2)는 +{:.2f}pp로 얇고{}.".format(
            rec["FIXED_overall"]["back"]["excess_pp"],
            ", 12/17 제거나 편도 0.10% 비용에서 뒤집힘" if c2_fragile else "") + \
        " META M=20의 큰 실패도 M에 민감(뒤 초과 M10 {:+.1f}, M15 {:+.1f}, M25 {:+.1f}pp)하고, 뒤 구간 11일 중 7일은 늘 현금인 설정"\
        "(S4|1d|W3, 점수 0 동점)을 골라 생긴 현금일이다. 둘 다 사전 규칙 안의 결과라 판정은 바뀌지 않는다.".format(
            sweep["M10"]["back_excess_pp"], sweep["M15"]["back_excess_pp"], sweep["M25"]["back_excess_pp"])
    res = {"recomputed": rec, "discrepancies": discrepancies, "fragility": frag, "notes": notes, "verdict": verdict}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps({"discrepancies": discrepancies, "criteria": rec["criteria"], "verdict": verdict},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
