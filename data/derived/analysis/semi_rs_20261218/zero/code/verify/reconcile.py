"""Reconcile & audit (zero/BRIEF.md): independent vs engine, engine look-ahead audit, raw-parquet hand-checks.

Does not edit engine or indep code. Imports engine.py only for section 2 (rerunning its signal code on erased/poisoned data).
Run from repo root:  py data/derived/analysis/semi_rs_20261218/zero/code/verify/reconcile.py
Output: zero/results/verify/reconcile.json
"""
import json
import math
import os
import random
import sys
import time
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
Z = os.path.abspath(os.path.join(HERE, "..", ".."))
F = os.path.dirname(Z)
CACHE = os.path.join(F, "cache", "sip5m")
ENG = os.path.join(Z, "results", "engine")
IND = os.path.join(Z, "results", "indep")
OUT = os.path.join(Z, "results", "verify")
TOL = 1e-9

sys.path.insert(0, os.path.join(F, "code"))
from universe import universe  # noqa: E402

U = sorted(universe())
HALF = date(2026, 11, 27)
LAST = date(2026, 12, 17)


def relclose(a, b, tol=TOL):
    if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
        na = a is None or (isinstance(a, float) and math.isnan(a))
        nb = b is None or (isinstance(b, float) and math.isnan(b))
        return na and nb
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def cum(s):
    return float((1 + s.fillna(0)).prod() - 1)


# =============================================================== section 1: indep vs engine
def section1():
    ind = pd.read_parquet(os.path.join(IND, "returns.parquet"))
    eng = pd.read_parquet(os.path.join(ENG, "config_returns_main.parquet"))
    common = ind.index.intersection(eng.index)
    res = {"common_dates": [str(common[0].date()), str(common[-1].date()), int(len(common))], "returns": {}}
    for c in ind.columns:
        a, b = ind.loc[common, c], eng.loc[common, c]
        diff = (a - b).abs()
        nan_mis = int((a.isna() != b.isna()).sum())
        bad = diff[diff > TOL]
        res["returns"][c] = {
            "max_abs_diff": float(diff.max()), "days_gt_1e-9": int(len(bad)), "nan_mismatch": nan_mis,
            "first_mismatches": [[str(i.date()), float(a[i]), float(b[i])] for i in bad.index[:5]],
            "cum_1102_1217": [round(cum(a.loc["2026-11-02":"2026-12-17"]), 6), round(cum(b.loc["2026-11-02":"2026-12-17"]), 6)],
            "cum_0701_1030": [round(cum(a.loc["2026-07-01":"2026-10-30"]), 6), round(cum(b.loc["2026-07-01":"2026-10-30"]), 6)],
        }
    # signals
    si = pd.read_parquet(os.path.join(IND, "signals.parquet"))
    se = pd.read_parquet(os.path.join(ENG, "signals_main.parquet"))
    idx = si.index.intersection(se.index)
    sres = {"common_rows": int(len(idx))}
    for col in si.columns:
        ecol = col.replace("_", "|")
        a, b = si.loc[idx, col].to_numpy(float), se.loc[idx, ecol].to_numpy(float)
        both = np.isfinite(a) & np.isfinite(b)
        nanmis = int((np.isfinite(a) != np.isfinite(b)).sum())
        rel = np.abs(a[both] - b[both]) / np.maximum(1.0, np.maximum(np.abs(a[both]), np.abs(b[both])))
        badpos = np.where(both)[0][rel > TOL]
        sres[col] = {"finite_both": int(both.sum()), "nan_mismatch": nanmis, "max_rel_diff": float(rel.max()) if len(rel) else 0.0,
                     "rows_gt_1e-9": int(len(badpos)),
                     "nan_mismatch_rows": [[str(idx[i][0].date()), idx[i][1], None if not np.isfinite(a[i]) else float(a[i]),
                                            None if not np.isfinite(b[i]) else float(b[i])]
                                           for i in np.where(np.isfinite(a) != np.isfinite(b))[0][:5]]}
    res["signals"] = sres
    # picks
    pi = pd.read_csv(os.path.join(IND, "picks.csv"), keep_default_na=False)
    pe = pd.read_parquet(os.path.join(ENG, "picks_main.parquet"))
    pres = {}
    for cfg, g in pi.groupby("config"):
        n = same = same_set = 0
        firsts = []
        for _, r in g.iterrows():
            ts = pd.Timestamp(r["date"])
            if ts not in pe.index:
                continue
            ev = pe.at[ts, cfg]
            el = [x for x in (ev or "").split(",") if x]
            il = [x for x in str(r["held"]).split(" ") if x]
            n += 1
            same += el == il
            same_set += set(el) == set(il)
            if el != il and len(firsts) < 5:
                firsts.append([r["date"], il, el])
        pres[cfg] = {"days": n, "held_identical_order": same, "held_identical_set": same_set, "first_mismatches": firsts}
    res["picks"] = pres
    res["all_returns_match"] = all(v["days_gt_1e-9"] == 0 and v["nan_mismatch"] == 0 for v in res["returns"].values())
    res["all_signals_match"] = all(v["rows_gt_1e-9"] == 0 and v["nan_mismatch"] == 0 for k, v in sres.items() if isinstance(v, dict))
    res["all_picks_match"] = all(v["days"] == v["held_identical_order"] for v in pres.values())
    return res


# =============================================================== section 2: engine look-ahead audit
def section2():
    sys.path.insert(0, os.path.join(Z, "code", "engine"))
    import engine as E  # noqa: E402

    out = {}
    tickers = U + E.EXTRA
    sj = tickers.index("SOXX")
    uidx = [tickers.index(t) for t in U]
    sessions = E.load_sessions()
    orig_read = pd.read_parquet
    frames = {s: orig_read(os.path.join(CACHE, f"{s}.parquet")) for s in tickers + ["SPY"]}

    t0 = time.time()
    dfull = E.Data(sessions, tickers)
    sig_f, wret_f, sret_f = E.compute_signals(dfull, uidx, sj)
    picks_f = E.make_picks(sig_f, sret_f, U)
    out["full_build_seconds"] = round(time.time() - t0, 1)

    cut = {"O15": (9, 45), "G15": (9, 45), "O30": (10, 0), "G30": (10, 0), "O40": (10, 10), "G40": (10, 10),
           "O60": (10, 30), "G60": (10, 30), "P": (9, 30)}
    groups = {}
    for w, c in cut.items():
        groups.setdefault(c, []).append(w)
    dates = [date(2026, 7, 15), date(2026, 9, 10), date(2026, 11, 24), date(2026, 11, 27), date(2026, 11, 30), date(2026, 12, 17)]
    rng = np.random.default_rng(20261218)
    la = []
    for D in dates:
        t = sessions.index(D)
        for (hh, mm), ws in groups.items():
            ts_cut = pd.Timestamp(D.year, D.month, D.day, hh, mm, tz="America/New_York")
            for mode in ("erase", "poison"):
                def patched(path, *a, **k):
                    sym = os.path.basename(path)[:-8]
                    df = frames[sym]
                    after = df.index >= ts_cut
                    if mode == "erase":
                        return df.loc[~after].copy()
                    df = df.copy()
                    f = rng.uniform(0.5, 1.5, size=after.sum())
                    for col in ("Open", "High", "Low", "Close", "VWAP"):
                        df.loc[after, col] = df.loc[after, col].to_numpy() * f
                    vol = df.loc[after, "Volume"].to_numpy() * rng.uniform(0.0, 3.0, size=after.sum())
                    df.loc[after, "Volume"] = np.round(vol).astype(df["Volume"].dtype)
                    return df
                pd.read_parquet = patched
                try:
                    d2 = E.Data(sessions, tickers)
                finally:
                    pd.read_parquet = orig_read
                sig2, wret2, sret2 = E.compute_signals(d2, uidx, sj)
                picks2 = E.make_picks(sig2, sret2, U)
                for w in ws:
                    ms = ["M1"] if w == "P" else E.MEASURES
                    diffs = 0
                    for m in ms:
                        a, b = sig_f[f"{w}|{m}"][t], sig2[f"{w}|{m}"][t]
                        diffs += int(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b)))))
                    a, b = wret_f[w][t], wret2[w][t]
                    diffs += int(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b)))))
                    sa, sb = sret_f[w][t], sret2[w][t]
                    diffs += int(not (sa == sb or (np.isnan(sa) and np.isnan(sb))))
                    pdiff = 0
                    for m in ms:
                        for k in E.KS:
                            for fl in E.FILTERS:
                                pdiff += int(list(picks_f[(f"{w}|{m}", k, fl)][t]) != list(picks2[(f"{w}|{m}", k, fl)][t]))
                    la.append({"date": str(D), "window": w, "cutoff_ET": "%02d:%02d" % (hh, mm), "mode": mode,
                               "signal_value_diffs": diffs, "pick_list_diffs": pdiff,
                               "n_finite_M1": int(np.isfinite(sig2[f"{w}|M1"][t]).sum())})
    out["lookahead_runs"] = la
    out["lookahead_all_identical"] = all(r["signal_value_diffs"] == 0 and r["pick_list_diffs"] == 0 for r in la)
    out["lookahead_note"] = ("Bars with start time >= cutoff on the test date AND every later bar were removed (erase) or "
                             "randomly rescaled (poison); session calendar kept. Signals, window returns, SOXX window return "
                             "and top-K lists (all K x F) at the test date compared bit-for-bit with the full run.")

    # ---- mechanics checks against raw bars
    raw = {}
    for s in tickers:
        df = frames[s]
        dd = {}
        for ts, o, c, v, q in zip(df.index, df["Open"].tolist(), df["Close"].tolist(), df["VWAP"].tolist(), df["Volume"].tolist()):
            dd.setdefault(ts.date(), {})[ts.hour * 60 + ts.minute] = (o, c, v, q)
        raw[s] = dd
    mech = {}
    # entry bar = bar right after the window (exact slot when present)
    ent = {}
    for w, slot_min in (("O15", 585), ("O30", 600), ("O40", 610), ("O60", 630), ("G15", 585), ("G40", 610), ("P", 570)):
        px, off = dfull.entry(w, "vwap")
        exact = mism = fb = 0
        for t, D in enumerate(sessions):
            for j, s in enumerate(tickers):
                b = raw[s].get(D, {})
                if slot_min in b:
                    exact += 1
                    mism += int(px[t, j] != b[slot_min][2])
                elif np.isfinite(px[t, j]):
                    fb += 1
                    m_used = slot_min + 5 * off[t, j]
                    mism += int(not (m_used in b and px[t, j] == b[m_used][2] and all(slot_min + 5 * q not in b for q in range(off[t, j]))))
        ent[w] = {"entry_bar_start_ET": "%02d:%02d" % divmod(slot_min, 60), "exact_bar_used": exact, "fallback_used": fb, "mismatch": mism}
    mech["entry_bar"] = ent
    # X2 exit = next session open; X1 = same-day last regular close
    x2 = dfull.exit["X2"]
    mis_x2 = int(np.sum(~((x2[:-1] == dfull.O[1:]) | (np.isnan(x2[:-1]) & np.isnan(dfull.O[1:])))))
    mis_last = int(np.sum(~((x2[-1] == dfull.close[-1]) | (np.isnan(x2[-1]) & np.isnan(dfull.close[-1])))))
    o_raw_mis = 0
    for t, D in enumerate(sessions):
        for j, s in enumerate(tickers):
            b = raw[s].get(D, {})
            o = next((b[m][0] for m in range(570, 600, 5) if m in b), np.nan)
            o_raw_mis += int(not (o == dfull.O[t, j] or (np.isnan(o) and np.isnan(dfull.O[t, j]))))
    mech["exit_X2"] = {"X2_equals_next_session_O_mismatch": mis_x2, "last_entry_X2_equals_own_close_mismatch": mis_last,
                       "O_vs_raw_0930_or_first_bar_to_0955_mismatch": o_raw_mis}
    # premarket VWAP 08:00-09:25 and 300-share rule
    pm_mis = below = 0
    early_bars_excluded = 0
    for t, D in enumerate(sessions):
        for j, s in enumerate(tickers):
            b = raw[s].get(D, {})
            num = sum(b[m][2] * b[m][3] for m in range(480, 570, 5) if m in b)
            vol = sum(b[m][3] for m in range(480, 570, 5) if m in b)
            early_bars_excluded += sum(1 for m in b if 240 <= m < 480)
            exp = num / vol if vol >= 300 else np.nan
            if 0 < vol < 300:
                below += 1
            got = dfull.PM[t, j]
            pm_mis += int(not ((np.isnan(exp) and np.isnan(got)) or (np.isfinite(exp) and np.isfinite(got) and abs(exp - got) <= 1e-12 * exp)))
    mech["premarket"] = {"PM_vs_raw_mismatch": pm_mis, "ticker_days_0<vol<300_set_missing": below,
                         "bars_04:00-07:55_present_and_ignored": early_bars_excluded}
    # half day
    th = sessions.index(HALF)
    hd = {"nslots_11_27": int(dfull.nslots[th]), "close_mismatch": 0, "post_1300_regular_bars_ignored_universe": 0}
    for j, s in enumerate(tickers):
        b = raw[s].get(HALF, {})
        c = next((b[m][1] for m in range(775, 569, -5) if m in b), np.nan)
        hd["close_mismatch"] += int(not (c == dfull.close[th, j] or (np.isnan(c) and np.isnan(dfull.close[th, j]))))
        hd["close_mismatch"] += int(not (dfull.C_prev[th + 1, j] == dfull.close[th, j] or np.isnan(dfull.close[th, j])))
        if s in U:
            hd["post_1300_regular_bars_ignored_universe"] += sum(1 for m in b if 780 <= m < 960)
    spy_low = []
    for D in sessions:
        b = raw["SPY"].get(D, {})
        aft = sum(b[m][3] for m in range(785, 960, 5) if m in b)      # 13:05-15:55 starts (13:00 bar holds a half-day auction)
        mor = sum(b[m][3] for m in range(570, 780, 5) if m in b)      # 09:30-12:55 starts
        if mor > 0 and aft / mor < 0.3:
            spy_low.append([str(D), round(aft / mor, 4)])
    hd["sessions_SPY_vol_ratio_1305_1555_over_0930_1255_lt_0.3 (next lowest 0.54 on 06-18)"] = spy_low
    hd["note"] = ("11/27 13:00 bar carries the closing-auction print (SPY 2.3M, NVDA 11.4M, SOXX 2.6M shares) and is excluded, "
                  "same as the 16:00 auction bar on full days: C-1/X1 = last continuous 5-minute bar close (BRIEF).")
    mech["half_day"] = hd
    out["mechanics"] = mech
    return out


# =============================================================== section 2b: picks/returns rebuilt from engine signals
def section2b():
    se = pd.read_parquet(os.path.join(ENG, "signals_main.parquet"))
    sp = pd.read_parquet(os.path.join(ENG, "stock_paths.parquet"))
    er = pd.read_parquet(os.path.join(ENG, "config_returns_main.parquet"))
    ep = pd.read_parquet(os.path.join(ENG, "picks_main.parquet"))
    dates = er.index
    cfgs = [c for c in er.columns if c.count("|") == 4]
    ew = {"O15": "15", "O30": "30", "O40": "40", "O60": "60", "G15": "15", "G30": "30", "G40": "40", "G60": "60", "P": "P"}
    ret_mis, pick_mis, firsts = 0, 0, []
    m2_tie_decisive = 0
    m3_cash_days = {}
    f1_cash = 0
    for ts in dates:
        sday = se.loc[ts]
        pday = sp.loc[ts]
        cache = {}
        for cfg in cfgs:
            s1, s2, kk, fl, x = cfg.split("|")
            w, sig = s1, f"{s1}|{s2}"
            k = int(kk[1:])
            if (w[0] in "GP") and ts == dates[0]:
                ok = np.isnan(er.at[ts, cfg])
                ret_mis += int(not ok)
                continue
            if sig not in cache:
                v, m1 = sday[sig], sday[f"{w}|M1"]
                cand = [t for t in U if np.isfinite(v[t]) and np.isfinite(m1[t])]
                cand.sort(key=lambda t: (-v[t], -m1[t], t))
                cache[sig] = (cand, m1)
                if s2 == "M2":
                    for kq in (1, 3, 5):
                        if len(cand) > kq and v[cand[kq - 1]] == v[cand[kq]]:
                            m2_tie_decisive += 1
            cand, m1 = cache[sig]
            soxx = sday[f"soxx_{w}"].iloc[0]
            if fl == "F1" and not (np.isfinite(soxx) and soxx > 0):
                top = []
                f1_cash += 1
            elif fl == "F2":
                top = [t for t in cand if m1[t] > 0][:k]
            else:
                top = cand[:k]
            if s2 == "M3" and not cand:
                m3_cash_days.setdefault(w, set()).add(str(ts.date()))
            ent = pday[f"entry_vwap_{ew[w]}"]
            exi = pday["close"] if x == "X1" else pday["exit_x2"]
            held = [t for t in top if np.isfinite(ent[t]) and np.isfinite(exi[t])]
            r = float(np.mean([exi[t] / ent[t] - 1 for t in held])) if held else 0.0
            e = er.at[ts, cfg]
            if not relclose(r, float(e), 1e-12):
                ret_mis += 1
                if len(firsts) < 5:
                    firsts.append([str(ts.date()), cfg, r, float(e)])
            el = [q for q in (ep.at[ts, cfg] or "").split(",") if q]
            if el != held:
                pick_mis += 1
                if len(firsts) < 5:
                    firsts.append([str(ts.date()), cfg, held, el])
    return {"configs": len(cfgs), "dates": int(len(dates)), "return_mismatches": ret_mis, "pick_mismatches": pick_mis,
            "first_mismatches": firsts, "M2_day_K_boundary_ties_resolved_by_M1": m2_tie_decisive,
            "M3_cash_days_by_window": {w: len(v) for w, v in m3_cash_days.items()}, "F1_cash_config_days": f1_cash,
            "note": "All 594 configs x 160 days rebuilt with a plain sort (signal desc, M1 desc, ticker asc), K, F0/F1/F2, M3 cash, "
                    "drop-not-replace, from engine signals_main + stock_paths entry/exit prices."}


# =============================================================== section 3: raw hand-checks (minimal)
class Raw:
    def __init__(self, syms):
        self.b = {}
        for s in syms:
            df = pd.read_parquet(os.path.join(CACHE, f"{s}.parquet"))
            d = {}
            for ts, o, c, v, q in zip(df.index, df["Open"].tolist(), df["Close"].tolist(), df["VWAP"].tolist(), df["Volume"].tolist()):
                d.setdefault(ts.date(), {})[ts.hour * 60 + ts.minute] = (o, c, v, q)
            self.b[s] = d
        self.sessions = [d for d in sorted(self.b["SPY"]) if any(570 <= m <= 955 for m in self.b["SPY"][d])]

    def bars(self, s, D):
        return self.b[s].get(D, {})

    def lastmin(self, D):
        return 775 if D == HALF else 955

    def close_at(self, s, D, m_end):
        b = self.bars(s, D)
        for m in range(m_end, 569, -5):
            if m in b:
                return b[m][1]
        return None

    def O(self, s, D):
        b = self.bars(s, D)
        return next((b[m][0] for m in range(570, 600, 5) if m in b), None)

    def cprev(self, s, D):
        i = self.sessions.index(D)
        P = self.sessions[i - 1]
        return self.close_at(s, P, self.lastmin(P))

    def window(self, s, D, w):
        if w == "P":
            b = self.bars(s, D)
            vol = sum(b[m][3] for m in range(480, 570, 5) if m in b)
            if vol < 300:
                return None
            pm = sum(b[m][2] * b[m][3] for m in range(480, 570, 5) if m in b) / vol
            c = self.cprev(s, D)
            return None if c is None else (pm / c - 1, None)
        n = int(w[1:]) // 5
        base = self.O(s, D) if w[0] == "O" else self.cprev(s, D)
        if base is None or self.close_at(s, D, 570 + 5 * (n - 1)) is None:
            return None
        cs = [self.close_at(s, D, 570 + 5 * k) or base for k in range(n)]
        rs = [cs[0] / base - 1] + [cs[k] / cs[k - 1] - 1 for k in range(1, n)]
        return cs[-1] / base - 1, rs

    def signals(self, D, w):
        sx = self.window("SOXX", D, w)
        out = {}
        for s in U:
            st = self.window(s, D, w)
            if st is None or sx is None:
                continue
            m = {"M1": st[0] - sx[0]}
            if w != "P":
                r, q = st[1], sx[1]
                m["M2"] = sum(a > b for a, b in zip(r, q)) / len(r)
                up = [i for i in range(len(q)) if q[i] > 0]
                m["M3"] = sum(r[i] for i in up) / sum(q[i] for i in up) if up else None
                L, acc = [], 0.0
                for a, b in zip(r, q):
                    acc += math.log(1 + a) - math.log(1 + b)
                    L.append(acc)
                ks = range(1, len(L) + 1)
                kb, lb = sum(ks) / len(L), sum(L) / len(L)
                m["M4"] = sum((k - kb) * (l - lb) for k, l in zip(ks, L)) / sum((k - kb) ** 2 for k in ks)
            out[s] = m
        return out, sx

    def config_return(self, D, cfg):
        w, mname, kk, fl, x = cfg.split("|")
        k = int(kk[1:])
        sig, sx = self.signals(D, w)
        if sx is None or (fl == "F1" and not sx[0] > 0):
            return 0.0, []
        cand = [(s, m) for s, m in sig.items() if m.get(mname) is not None]
        if fl == "F2":
            cand = [(s, m) for s, m in cand if m["M1"] > 0]
        cand.sort(key=lambda t: (-t[1][mname], -t[1]["M1"], t[0]))
        top = [s for s, _ in cand[:k]]
        em = 570 if w == "P" else 570 + int(w[1:])
        rr, held = [], []
        for s in top:
            b = self.bars(s, D)
            pin = next((b[m][2] for m in (em, em + 5, em + 10) if m in b), None)
            if x == "X1" or D == LAST:
                pout = self.close_at(s, D, self.lastmin(D))
            else:
                pout = self.O(s, self.sessions[self.sessions.index(D) + 1])
            if pin is None or pout is None:
                continue
            held.append(s)
            rr.append(pout / pin - 1)
        return (sum(rr) / len(rr) if rr else 0.0), held


def section3():
    R = Raw(U + ["SOXX", "SPY"])
    er = pd.read_parquet(os.path.join(ENG, "config_returns_main.parquet"))
    ep = pd.read_parquet(os.path.join(ENG, "picks_main.parquet"))
    ind = pd.read_parquet(os.path.join(IND, "returns.parquet"))
    cfgs = [c for c in er.columns if c.count("|") == 4]
    eval_dates = [d for d in R.sessions if date(2026, 7, 1) <= d <= LAST]
    rng = random.Random(20261218)
    picks = []
    while len(picks) < 6:
        p = (rng.choice(eval_dates), rng.choice(cfgs))
        if p not in picks:
            picks.append(p)
    inv = pd.read_parquet(os.path.join(ENG, "invested_main.parquet"))
    while len(picks) < 12:                       # 6 more random draws among invested (non-cash) cells
        p = (rng.choice(eval_dates), rng.choice(cfgs))
        if p not in picks and inv.at[pd.Timestamp(p[0]), p[1]] == 1.0:
            picks.append(p)
    hc = []
    for D, cfg in picks:
        r, held = R.config_return(D, cfg)
        ts = pd.Timestamp(D)
        e = float(er.at[ts, cfg])
        el = [q for q in (ep.at[ts, cfg] or "").split(",") if q]
        iv = float(ind.at[ts, cfg]) if cfg in ind.columns else None
        hc.append({"entry_date": str(D), "config": cfg, "raw_return": r, "engine_return": e, "indep_return": iv,
                   "raw_held": held, "engine_held": el, "match": relclose(r, e, 1e-12) and held == el})
    # all 33 signals, all 51 tickers, on the hand-check dates + half day / next / last
    se = pd.read_parquet(os.path.join(ENG, "signals_main.parquet"))
    sig_dates = sorted({d for d, _ in picks} | {HALF, date(2026, 11, 30), LAST})
    wins = ["O15", "O30", "O40", "O60", "G15", "G30", "G40", "G60", "P"]
    n_cmp = n_bad = 0
    worst = 0.0
    bad_rows = []
    for D in sig_dates:
        ts = pd.Timestamp(D)
        for w in wins:
            sig, _ = R.signals(D, w)
            for m in (["M1"] if w == "P" else ["M1", "M2", "M3", "M4"]):
                for s in U:
                    a = sig.get(s, {}).get(m)
                    b = float(se.at[(ts, s), f"{w}|{m}"])
                    a = float("nan") if a is None else a
                    n_cmp += 1
                    if not relclose(a, b):
                        n_bad += 1
                        if len(bad_rows) < 5:
                            bad_rows.append([str(D), w, m, s, a, b])
                    elif math.isfinite(a):
                        worst = max(worst, abs(a - b) / max(1.0, abs(a)))
    return {"hand_checks": hc, "hand_checks_all_match": all(h["match"] for h in hc),
            "all33_signal_check": {"dates": [str(d) for d in sig_dates], "values_compared": n_cmp, "mismatches": n_bad,
                                   "max_rel_diff": worst, "first_mismatches": bad_rows}}


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    res = {"script": "zero/code/verify/reconcile.py", "tolerance": TOL}
    res["section1_indep_vs_engine"] = section1()
    print("s1 done", round(time.time() - t0, 1), res["section1_indep_vs_engine"]["all_returns_match"])
    res["section2b_rebuild_picks_returns"] = section2b()
    print("s2b done", round(time.time() - t0, 1))
    res["section3_raw_handchecks"] = section3()
    print("s3 done", round(time.time() - t0, 1))
    res["section2_lookahead_mechanics"] = section2()
    print("s2 done", round(time.time() - t0, 1))
    res["runtime_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "reconcile.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
