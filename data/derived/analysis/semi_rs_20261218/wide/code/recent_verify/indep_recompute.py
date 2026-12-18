"""Independent recomputation of the recent-regime (H2/N2/Q3/Q4) readout.

Reads only results/main/daily_<U>_K3.parquet and results/main/picks_<U>.csv.
Writes results/recent/verify_indep_recompute.json. Cost 0%.
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WIDE = os.path.abspath(os.path.join(HERE, "..", ".."))
MAIN = os.path.join(WIDE, "results", "main")
OUT_DIR = os.path.join(WIDE, "results", "recent")
OUT = os.path.join(OUT_DIR, "verify_indep_recompute.json")

UNIS = ["U51", "U115", "N100", "N500", "NLIQ", "NALL"]
K = 3
WINDOWS = {
    "H2": ("2026-07-01", "2026-12-17"),
    "N2": ("2026-11-02", "2026-12-17"),
    "Q3": ("2026-07-01", "2026-09-30"),
    "Q4": ("2026-10-01", "2026-12-17"),
}
STARTS = ["2026-06-01", "2026-07-01", "2026-08-03", "2026-09-01",
          "2026-10-01", "2026-11-02", "2026-12-01"]
END = "2026-12-17"
LOOKS = [21, 42, 63]


def cum(r):
    r = np.asarray(r, dtype=float)
    return float(np.prod(1.0 + r) - 1.0)


def win(s, a, b):
    return s[(s.index >= a) & (s.index <= b)]


def tstat(x):
    x = np.asarray(x, dtype=float)
    n = len(x)
    sd = x.std(ddof=1)
    if n < 2 or sd == 0:
        return None
    return float(x.mean() / (sd / math.sqrt(n)))


def main():
    daily = {}
    picks = {}
    for u in UNIS:
        d = pd.read_parquet(os.path.join(MAIN, f"daily_{u}_K{K}.parquet"))
        d.index = d.index.astype(str)
        d = d.sort_index()
        daily[u] = d
        picks[u] = pd.read_csv(os.path.join(MAIN, f"picks_{u}.csv"),
                               dtype={"decision_date": str, "entry_date": str})
    idx = daily["U51"].index
    for u in UNIS:
        assert list(daily[u].index) == list(idx), f"index mismatch {u}"
    ret = pd.DataFrame({u: daily[u]["ret"] for u in UNIS})
    ew = pd.DataFrame({u: daily[u]["ew"] for u in UNIS})
    assert not ret.isna().any().any()

    out = {"source": "results/main daily_<U>_K3.parquet + picks_<U>.csv",
           "cost": 0.0, "K": K, "windows": WINDOWS}

    # --- boundary checks
    bnd = {}
    for w, (a, b) in WINDOWS.items():
        s = win(ret["U51"], a, b)
        bnd[w] = {"n": int(len(s)), "first": s.index[0], "last": s.index[-1],
                  "start_in_index": a in idx, "end_in_index": b in idx}
    out["window_bounds"] = bnd

    # --- main table
    table = {}
    for w, (a, b) in WINDOWS.items():
        base = win(ret["U51"], a, b)
        cb = cum(base)
        for u in UNIS:
            r = win(ret[u], a, b)
            e = win(ew[u], a, b)
            diff = r - base
            row = {
                "cum_pct": cum(r) * 100,
                "ew_cum_pct": cum(e) * 100,
                "delta_pp": (cum(r) - cb) * 100,
                "t_daily_diff": tstat(diff) if u != "U51" else None,
                "share_days_U_gt_U51": float((r > base).mean()) if u != "U51" else None,
                "n": int(len(r)),
            }
            table.setdefault(u, {})[w] = row
    out["table"] = table

    # --- (a) drop best diff day (H2, N2)
    drop_day = {}
    for w in ["H2", "N2"]:
        a, b = WINDOWS[w]
        base = win(ret["U51"], a, b)
        for u in UNIS:
            if u == "U51":
                continue
            r = win(ret[u], a, b)
            diff = r - base
            dmax = diff.idxmax()
            keep = diff.index != dmax
            drop_day.setdefault(u, {})[w] = {
                "day": dmax, "diff_pp": float(diff.loc[dmax] * 100),
                "delta_pp": (cum(r[keep]) - cum(base[keep])) * 100,
            }
    out["a_drop_best_day"] = drop_day

    # --- (b) drop top contributing ticker in H2
    a, b = WINDOWS["H2"]
    base_h2 = win(ret["U51"], a, b)
    drop_tk = {}
    for u in UNIS:
        p = picks[u]
        p = p[(p["rank"] <= K) & (p["held"] == True)]
        p = p[(p["entry_date"] >= a) & (p["entry_date"] <= b)]
        assert not p["ret"].isna().any(), u
        contrib = (np.log1p(p["ret"]) / K).groupby(p["ticker"]).sum().sort_values(ascending=False)
        top = contrib.index[0]
        rest = p[p["ticker"] != top].groupby("entry_date")["ret"].mean()
        h2idx = base_h2.index
        r_new = rest.reindex(h2idx).fillna(0.0)
        # consistency: recomputed full series equals daily ret
        full = p.groupby("entry_date")["ret"].mean().reindex(h2idx).fillna(0.0)
        chk = float((full - win(ret[u], a, b)).abs().max())
        n_days_with = int(p[p["ticker"] == top]["entry_date"].nunique())
        n_empty = int((~h2idx.isin(rest.index)).sum())
        drop_tk[u] = {
            "top_ticker": top,
            "contrib_logsum": float(contrib.iloc[0]),
            "second_ticker": contrib.index[1], "second_contrib": float(contrib.iloc[1]),
            "n_days_held_top": n_days_with,
            "n_days_no_pick_after_drop": n_empty,
            "cum_without_pct": cum(r_new) * 100,
            "delta_vs_U51_orig_pp": (cum(r_new) - cum(base_h2)) * 100,
            "recon_maxabs_err": chk,
        }
    out["b_drop_top_ticker_H2"] = drop_tk
    # alt reading: U51 also stripped of its own top ticker (not the frozen criterion)
    u51_wo = drop_tk["U51"]["cum_without_pct"]
    out["b_alt_both_stripped_delta_pp"] = {
        u: drop_tk[u]["cum_without_pct"] - u51_wo for u in UNIS if u != "U51"}
    # exact-tie days (ret_U == ret_U51) per window, for the share definition
    out["tie_days"] = {u: {w: int((win(ret[u], *WINDOWS[w]) == win(ret["U51"], *WINDOWS[w])).sum())
                           for w in WINDOWS} for u in UNIS if u != "U51"}

    # --- (c) moving selection
    months = pd.Series(idx, index=idx).groupby(idx.str[:7]).first()
    pos = {d: i for i, d in enumerate(idx)}
    mov = {}
    for look in LOOKS:
        choice = {}
        sel = pd.Series(np.nan, index=idx)
        for m, F in months.items():
            pf = pos[F]
            lo, hi = pf - look - 1, pf - 1
            if lo < 0:
                continue
            look_dates = idx[lo:hi]
            assert len(look_dates) == look
            assert look_dates[-1] < idx[pf - 1] < F
            best_u, best_c = None, -np.inf
            for u in UNIS:
                c = cum(ret[u].loc[look_dates])
                if c > best_c:  # strict -> ties go to earlier universe
                    best_u, best_c = u, c
            choice[m] = {"F": F, "chosen": best_u, "look_first": look_dates[0],
                         "look_last": look_dates[-1], "look_cum_pct": best_c * 100}
            mdates = idx[idx.str[:7] == m]
            sel.loc[mdates] = ret[best_u].loc[mdates].values
        res = {}
        for w, (a, b) in WINDOWS.items():
            s = win(sel, a, b)
            assert not s.isna().any()
            res[w] = {"cum_pct": cum(s) * 100,
                      "delta_pp": (cum(s) - cum(win(ret["U51"], a, b))) * 100}
        st = {}
        for s0 in STARTS:
            s = win(sel, s0, END)
            st[s0] = (cum(s) - cum(win(ret["U51"], s0, END))) * 100 if not s.isna().any() else None
        mov[str(look)] = {"choices": {k: v for k, v in choice.items() if k >= "2026-05"},
                          "windows": res, "start_sens_delta_pp": st}
    out["c_moving_selection"] = mov

    # --- (d) start sensitivity
    sens = {}
    for s0 in STARTS:
        base = win(ret["U51"], s0, END)
        sens[s0] = {"first_entry": base.index[0], "n": int(len(base)),
                    "U51_cum_pct": cum(base) * 100}
        for u in UNIS:
            if u == "U51":
                continue
            sens[s0][u] = (cum(win(ret[u], s0, END)) - cum(base)) * 100
    out["d_start_sens_delta_pp"] = sens

    # --- sanity: look-ahead variants of the moving selection
    out["sanity"] = sanity(idx, ret, picks, months, pos)

    # --- compare against summary.json (opened only after everything above)
    out["compare"] = compare(out, ret, picks)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ["sanity", "compare"]}, ensure_ascii=False, indent=1))


def choose(ret, look_dates):
    best_u, best_c = None, -np.inf
    for u in UNIS:
        c = cum(ret[u].loc[look_dates])
        if c > best_c:
            best_u, best_c = u, c
    return best_u


def sanity(idx, ret, picks, months, pos):
    s = {}
    # 1) moving-selection variants: correct (ends pos-2), look-ahead (ends pos-1, includes the unclosed entry)
    var = {}
    for look in LOOKS:
        rows = {}
        for m, F in months.items():
            if m < "2026-06":
                continue
            pf = pos[F]
            ok = choose(ret, idx[pf - look - 1:pf - 1])
            la = choose(ret, idx[pf - look:pf])
            rows[m] = {"correct": ok, "lookahead_incl_pos_minus_1": la}
        var[str(look)] = rows
    s["moving_variants"] = var
    # 2) calendar gaps between 2026-06-01 and 2026-12-17 (weekdays missing from index)
    wk = pd.bdate_range("2026-06-01", "2026-12-17").strftime("%Y-%m-%d")
    s["weekdays_missing_from_index_2026-06-01..12-17"] = [d for d in wk if d not in set(idx)]
    s["index_dates_not_weekdays"] = [d for d in idx if pd.Timestamp(d).weekday() >= 5]
    # 3) decision_date is previous index date; entry/exit px = Yahoo 09:30 bar open on entry / next session
    nxt = {idx[i]: idx[i + 1] for i in range(len(idx) - 1)}
    prv = {idx[i]: idx[i - 1] for i in range(1, len(idx))}
    px = {}
    for u in UNIS:
        p = picks[u]
        p = p[(p["rank"] <= K) & (p["held"] == True) & (p["entry_date"] >= "2026-07-01")
              & (p["entry_date"] <= END)]
        bad_dec = int((p["decision_date"] != p["entry_date"].map(prv)).sum())
        n_chk = n_ent = n_ex = n_missing = 0
        for tk, g in p.groupby("ticker"):
            fp = os.path.join(WIDE, "..", "cache", "yf60m_wide", f"{tk}.parquet")
            if not os.path.exists(fp):
                n_missing += len(g)
                continue
            y = pd.read_parquet(fp)
            y.index = pd.to_datetime(y.index)
            y = y[y["Volume"] > 0]
            o930 = {}
            for ts, o in zip(y.index, y["Open"]):
                if ts.hour == 9 and ts.minute == 30:
                    o930[ts.strftime("%Y-%m-%d")] = o
            for _, r in g.iterrows():
                n_chk += 1
                e = o930.get(r["entry_date"])
                x = o930.get(nxt.get(r["entry_date"]))
                if e is None or abs(e / r["entry_px"] - 1) > 1e-6:
                    n_ent += 1
                if x is None or abs(x / r["exit_px"] - 1) > 1e-6:
                    n_ex += 1
        px[u] = {"n_picks_checked": n_chk, "decision_not_prev_session": bad_dec,
                 "entry_px_ne_yf_0930_open_on_entry": n_ent,
                 "exit_px_ne_yf_0930_open_next_session": n_ex,
                 "n_no_cache_file": n_missing,
                 "exit_fallback_flags_in_H2": int(p["exit_fallback"].sum())}
    s["entry_exit_px_H2_top3"] = px
    return s


def compare(out, ret, picks):
    with open(os.path.join(OUT_DIR, "summary.json"), encoding="utf-8") as f:
        sm = json.load(f)
    TOL = 0.02
    mm = []
    rows = []

    def chk(label, mine, theirs, tol=TOL):
        if mine is None and theirs is None:
            return
        if mine is None or theirs is None:
            mm.append(f"{label}: mine={mine} summary={theirs}")
            return
        d = abs(mine - theirs)
        rows.append((label, mine, theirs, d))
        if d > tol:
            mm.append(f"{label}: mine={mine:.4f} summary={theirs} diff={d:.4f}")

    for w in WINDOWS:
        for u in UNIS:
            me = out["table"][u][w]
            th = sm["table"][w][u]
            chk(f"table.{w}.{u}.cum", me["cum_pct"], th["cum"])
            chk(f"table.{w}.{u}.ew", me["ew_cum_pct"], th["ew"])
            chk(f"table.{w}.{u}.delta", me["delta_pp"], th["delta_vs_U51_pp"])
            if me["n"] != th["n"]:
                mm.append(f"table.{w}.{u}.n mine={me['n']} summary={th['n']}")
            chk(f"table.{w}.{u}.t", me["t_daily_diff"], th["t_daily_delta"], 0.006)
            chk(f"table.{w}.{u}.hit_pct",
                None if me["share_days_U_gt_U51"] is None else me["share_days_U_gt_U51"] * 100,
                th["hit_vs_U51_pct"], 0.051)
            kk = sm["k_sensitivity"]["K3"][w][u]
            chk(f"k_sens.K3.{w}.{u}.cum", me["cum_pct"], kk["cum"])
            chk(f"k_sens.K3.{w}.{u}.delta", me["delta_pp"], kk["delta_vs_U51_pp"])
    for u in UNIS:
        if u == "U51":
            continue
        c = sm["criteria"][u]
        for key, w in [("4_H2_without_best_day", "H2"), ("6_N2_without_best_day", "N2")]:
            me = out["a_drop_best_day"][u][w]
            if me["day"] != c[key]["best_day"]:
                mm.append(f"criteria.{u}.{key}.best_day mine={me['day']} summary={c[key]['best_day']}")
            chk(f"criteria.{u}.{key}.gap", me["diff_pp"], c[key]["best_day_gap_pp"])
            chk(f"criteria.{u}.{key}.delta_without", me["delta_pp"], c[key]["delta_without_pp"])
        me = out["b_drop_top_ticker_H2"][u]
        k5 = c["5_H2_without_top_name"]
        if me["top_ticker"] != k5["name"]:
            mm.append(f"criteria.{u}.5.name mine={me['top_ticker']} summary={k5['name']}")
        chk(f"criteria.{u}.5.name_logpp", me["contrib_logsum"] * 100, k5["name_logpp"])
        chk(f"criteria.{u}.5.delta_without", me["delta_vs_U51_orig_pp"], k5["delta_without_pp"])
        for w, crit in [("H2", "1_H2"), ("N2", "2_N2"), ("Q3", "3_Q3"), ("Q4", "3_Q4")]:
            chk(f"criteria.{u}.{crit}", out["table"][u][w]["delta_pp"], c[crit])
    # top_names H2 top1 for U51 too
    me = out["b_drop_top_ticker_H2"]["U51"]
    t5 = sm["top_names"]["U51"]["H2"]["top5"]
    if list(t5)[0] != me["top_ticker"]:
        mm.append(f"top_names.U51.H2 top1 mine={me['top_ticker']} summary={list(t5)[0]}")
    chk("top_names.U51.H2.top1_logpp", me["contrib_logsum"] * 100, list(t5.values())[0])
    for u in UNIS:
        t5 = sm["top_names"][u]["H2"]["top5"]
        if u != "U51":
            if list(t5)[0] != out["b_drop_top_ticker_H2"][u]["top_ticker"]:
                mm.append(f"top_names.{u}.H2 top1 mismatch")
    # moving selection
    means = {w: [] for w in WINDOWS}
    for look in LOOKS:
        me = out["c_moving_selection"][str(look)]
        th = sm["moving_select"][f"look{look}"]
        for m, uu in th["chosen_2026H2"].items():
            if me["choices"][m]["chosen"] != uu:
                mm.append(f"moving.look{look}.{m} chosen mine={me['choices'][m]['chosen']} summary={uu}")
        for w in WINDOWS:
            chk(f"moving.look{look}.{w}.cum", me["windows"][w]["cum_pct"], th[w]["cum"])
            chk(f"moving.look{look}.{w}.delta", me["windows"][w]["delta_pp"], th[w]["delta_vs_U51_pp"])
            means[w].append(me["windows"][w]["delta_pp"])
    for w in WINDOWS:
        chk(f"moving.mean_of_3.{w}", float(np.mean(means[w])), sm["moving_select"]["mean_of_3"][w])
    # start sensitivity
    for row in sm["start_sensitivity"]:
        s0 = row["start"]
        me = out["d_start_sens_delta_pp"][s0]
        chk(f"start.{s0}.U51_cum", me["U51_cum_pct"], row["U51_cum"])
        for u in UNIS[1:]:
            chk(f"start.{s0}.{u}", me[u], row[u])
    sc = pd.read_csv(os.path.join(OUT_DIR, "start_sens.csv"))
    for _, row in sc.iterrows():
        s0 = row["start"]
        for u in UNIS[1:]:
            chk(f"start_sens.csv.{s0}.{u}", out["d_start_sens_delta_pp"][s0][u], float(row[u]))
    maxd = max(rows, key=lambda r: r[3])
    return {"n_numeric_compared": len(rows), "tolerance_pp": TOL,
            "max_abs_diff": {"label": maxd[0], "mine": maxd[1], "summary": maxd[2], "diff": maxd[3]},
            "mismatches": mm}


if __name__ == "__main__":
    sys.exit(main())
