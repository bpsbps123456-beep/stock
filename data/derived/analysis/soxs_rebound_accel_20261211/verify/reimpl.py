"""Independent reimplementation of the main family in BRIEF.md (soxs_rebound_accel_20261211).

Written from BRIEF.md + the parquet schema only (no study code read before numbers were final).
Main family: D in {5,7,10}% x R in {2,3,4,5,6,8}%, close-confirmation rebound, entry = next bar open,
one event per day per setting, 2026-07-01..2026-12-09, XNYS full sessions only (half days excluded).

Choices made from the BRIEF text (documented so mismatches can be attributed):
  * session bars = 09:30..15:59 ET (390 one-minute bars), SIP feed only.
  * close = closing auction price; from the minute file this is taken as the OPEN of the 16:00 ET bar
    (first print at/after 16:00:00, which equals Yahoo's official close on 80/113 days exactly;
    15:59 close matches on 9/113). Alternatives are reported as sensitivity.
  * HM_k = max high over bars 0..k (includes bar k). k0 = first k with low_k <= HM_k*(1-D).
  * L_i = min low over k0..i; rebound bar i = first i >= k0 with close_i >= L_i*(1+R) (bar k0 itself allowed;
    variant i > k0 reported too).
  * entry j = i+1 must be a regular bar (j <= 389); P0 = open_j.
  * RC = close/P0-1. RACE3 over bars j..389: first bar with high>=P0*1.03 -> 1, low<=P0*0.97 -> 0,
    both in the same bar -> 0.5, none -> excluded.
  * F_m = open_{j+m}/P0-1 if j+m <= 389 else close/P0-1.
  * null = mean over other full sessions of the same month of the same outcome measured from that day's
    open at minute j; if fewer than 10 other days, add the previous month's sessions.
  * effect = mean(event - null) per cell; ISO-week block bootstrap 5,000 (own RNG, so CI/p only roughly comparable).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import exchange_calendars as xc

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[3]
PARQ = REPO / "data/derived/analysis/soxs_minute_run_20261211/cache/m1_SOXS.parquet"
START, END = "2026-07-01", "2026-12-09"
DS = [0.05, 0.07, 0.10]
RS = [0.02, 0.03, 0.04, 0.05, 0.06, 0.08]
NB = 390
OUTS = ["RC", "RACE3", "F15", "F30", "F60"]


def load(close_mode="b16open"):
    df = pd.read_parquet(PARQ)
    df = df[df.feed == "sip"].copy()
    et = df.start.dt.tz_convert("America/New_York")
    df["d"] = et.dt.tz_localize(None).dt.normalize()
    df["hm"] = et.dt.hour * 60 + et.dt.minute
    cal = xc.get_calendar("XNYS")
    sch = cal.schedule.loc["2026-06-01":END]
    full = sch[(sch.close - sch.open) == pd.Timedelta(hours=6, minutes=30)].index
    half = sch[(sch.close - sch.open) != pd.Timedelta(hours=6, minutes=30)].index
    days, O, H, L, C, CL = [], [], [], [], [], []
    for d in full:
        g = df[df.d == d]
        r = g[(g.hm >= 570) & (g.hm < 960)].set_index("hm").reindex(range(570, 960))
        if r.open.isna().any():
            raise SystemExit(f"missing bars {d.date()} {int(r.open.isna().sum())}")
        b16 = g[g.hm == 960]
        if close_mode == "b16open":
            cl = float(b16.open.iloc[0])
        elif close_mode == "c1559":
            cl = float(r.close.iloc[-1])
        else:
            raise ValueError(close_mode)
        days.append(d)
        O.append(r.open.values); H.append(r.high.values); L.append(r.low.values); C.append(r.close.values)
        CL.append(cl)
    return (pd.DatetimeIndex(days), np.array(O), np.array(H), np.array(L), np.array(C), np.array(CL),
            [str(x.date()) for x in half])


def outcome_mats(O, H, L, CL, race_close=False):
    """For every day and every minute j: outcomes measured from open_j.
    race_close=True appends the closing-auction price as a final observation of the +/-3% race
    (added AFTER the main numbers were final, to diagnose the N_RACE3 mismatch)."""
    nd = O.shape[0]
    RC = CL[:, None] / O - 1
    F = {}
    for m in (15, 30, 60):
        M = np.empty_like(O)
        for j in range(NB):
            M[:, j] = (O[:, j + m] if j + m <= NB - 1 else CL) / O[:, j] - 1
        F[m] = M
    R3 = np.full_like(O, np.nan)
    for d in range(nd):
        for j in range(NB):
            p0 = O[d, j]
            hh, ll = H[d, j:], L[d, j:]
            if race_close:
                hh = np.append(hh, CL[d]); ll = np.append(ll, CL[d])
            up = hh >= p0 * 1.03
            dn = ll <= p0 * 0.97
            iu = int(np.argmax(up)) if up.any() else 10**6
            idn = int(np.argmax(dn)) if dn.any() else 10**6
            if iu == idn == 10**6:
                continue
            R3[d, j] = 1.0 if iu < idn else (0.0 if idn < iu else 0.5)
    return {"RC": RC, "RACE3": R3, "F15": F[15], "F30": F[30], "F60": F[60]}


def find_event(o, h, l, c, D, R, allow_k0=True):
    hm = np.maximum.accumulate(h)
    hit = np.flatnonzero(l <= hm * (1 - D))
    if hit.size == 0:
        return None
    k0 = int(hit[0])
    lrun = np.minimum.accumulate(l[k0:])
    ok = c[k0:] >= lrun * (1 + R)
    if not allow_k0:
        ok[0] = False
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return None
    i = k0 + int(idx[0])
    j = i + 1
    if j > NB - 1:
        return None
    return k0, i, j


def null_pools(days):
    pools = {}
    ym = days.year * 100 + days.month
    for k, d in enumerate(days):
        same = np.flatnonzero((ym == ym[k]) & (np.arange(len(days)) != k))
        pool = list(same)
        added = False
        if len(pool) < 10:
            y, m = d.year, d.month - 1
            if m == 0:
                y, m = y - 1, 12
            prev = np.flatnonzero(ym == y * 100 + m)
            pool += list(prev)
            added = True
        pools[k] = (np.array(sorted(pool)), added)
    return pools


def build_events(days, O, H, L, C, CL, mats, pools, allow_k0=True, lo=START):
    rows = []
    for k, d in enumerate(days):
        if d < pd.Timestamp(lo):
            continue
        for D in DS:
            for R in RS:
                ev = find_event(O[k], H[k], L[k], C[k], D, R, allow_k0)
                if ev is None:
                    continue
                k0, i, j = ev
                pool, added = pools[k]
                row = dict(D=D, R=R, date=str(d.date()), k0=k0, sig=i, j=j, p0=O[k, j],
                           pool_n=len(pool), prev_month_added=added,
                           week=int(d.isocalendar()[0] * 100 + d.isocalendar()[1]))
                for nm in OUTS:
                    row[nm] = mats[nm][k, j]
                    row["N_" + nm] = float(np.nanmean(mats[nm][pool, j]))
                rows.append(row)
    return pd.DataFrame(rows)


def period_mask(dates, per):
    d = pd.to_datetime(dates)
    if per == "H2":
        return np.ones(len(d), bool)
    if per == "A":
        return np.asarray(d < pd.Timestamp("2026-10-01"))
    return np.asarray(d >= pd.Timestamp("2026-10-01"))


def summarize(ev, rng_seed=7, B=5000):
    rng = np.random.default_rng(rng_seed)
    out = []
    for (D, R), g in ev.groupby(["D", "R"]):
        for per in ("H2", "A", "Q4"):
            gg = g[period_mask(g.date, per)]
            for nm in OUTS:
                x = gg[[nm, "N_" + nm, "week"]].dropna()
                n = len(x)
                if n == 0:
                    continue
                diff = (x[nm] - x["N_" + nm]).values
                wk = x.week.values
                uw = np.unique(wk)
                sums = np.array([diff[wk == w].sum() for w in uw])
                cnts = np.array([(wk == w).sum() for w in uw])
                idx = rng.integers(0, len(uw), size=(B, len(uw)))
                bs = sums[idx].sum(1) / cnts[idx].sum(1)
                lo_, hi_ = np.percentile(bs, [2.5, 97.5])
                p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
                out.append(dict(tag=f"P|D{int(round(D*100))}_R{int(round(R*100))}", period=per, outcome=nm, n=n,
                                event=float(x[nm].mean()), null=float(x["N_" + nm].mean()),
                                effect=float(diff.mean()), lo=float(lo_), hi=float(hi_), p=p))
    return pd.DataFrame(out)


def compare_events(mine, theirs):
    t = theirs.copy()
    t["D"] = t.D.round(4); t["R"] = t.R.round(4)
    m = mine.copy()
    m["D"] = m.D.round(4); m["R"] = m.R.round(4)
    key = ["D", "R", "date"]
    mg = m.merge(t, on=key, how="outer", suffixes=("_m", "_t"), indicator=True)
    res = {"mine_n": int(len(m)), "theirs_n": int(len(t)),
           "only_mine": mg[mg._merge == "left_only"][key + ["sig_m", "j_m"]].to_dict("records"),
           "only_theirs": mg[mg._merge == "right_only"][key + ["sig_t", "j_t"]].to_dict("records")}
    both = mg[mg._merge == "both"].copy()
    res["matched_keys"] = int(len(both))
    res["sig_mismatch"] = int((both.sig_m != both.sig_t).sum())
    res["j_mismatch"] = int((both.j_m != both.j_t).sum())
    cols = ["p0", "RC", "RACE3", "F15", "F30", "F60", "N_RC", "N_RACE3", "N_F15", "N_F30", "N_F60"]
    colres = {}
    bad_examples = {}
    for c in cols:
        a = both[c + "_m"].astype(float).values
        b = both[c + "_t"].astype(float).values
        nan_mis = int((np.isnan(a) != np.isnan(b)).sum())
        ok = ~np.isnan(a) & ~np.isnan(b)
        # CSV is rounded to 6 significant digits: tolerance 6e-6 relative to magnitude (+ tiny abs floor)
        tol = np.maximum(np.abs(b[ok]) * 6e-6, 1e-9) + 1e-12
        dif = np.abs(a[ok] - b[ok])
        bad = dif > tol
        colres[c] = dict(compared=int(ok.sum()), nan_mismatch=nan_mis, value_mismatch=int(bad.sum()),
                         max_abs_diff=float(dif.max()) if dif.size else 0.0)
        if bad.any() or nan_mis:
            sel = both[ok].loc[bad] if bad.any() else both[np.isnan(a) != np.isnan(b)]
            bad_examples[c] = sel[key + ["sig_m", "j_m", c + "_m", c + "_t"]].head(5).to_dict("records")
    res["columns"] = colres
    res["bad_examples"] = bad_examples
    return res


def compare_summary(mine, theirs):
    t = theirs[theirs.tag.isin(mine.tag.unique()) & theirs.outcome.isin(OUTS)].copy()
    mg = mine.merge(t, on=["tag", "period", "outcome"], how="outer", suffixes=("_m", "_t"), indicator=True)
    both = mg[mg._merge == "both"]
    r = {"rows_mine": int(len(mine)), "rows_theirs": int(len(t)), "matched": int(len(both)),
         "unmatched": mg[mg._merge != "both"][["tag", "period", "outcome", "_merge"]].astype(str).to_dict("records")}
    for c in ["n", "event", "null", "effect"]:
        a = both[c + "_m"].astype(float).values; b = both[c + "_t"].astype(float).values
        tol = np.maximum(np.abs(b) * 6e-6, 1e-9) + 1e-12
        bad = np.abs(a - b) > tol
        r[c] = dict(mismatch=int(bad.sum()), max_abs_diff=float(np.abs(a - b).max()))
        if bad.any():
            r[c + "_examples"] = both[bad][["tag", "period", "outcome", c + "_m", c + "_t"]].head(8).to_dict("records")
    for c in ["lo", "hi", "p"]:
        a = both[c + "_m"].astype(float).values; b = both[c + "_t"].astype(float).values
        r[c] = dict(max_abs_diff=float(np.abs(a - b).max()), median_abs_diff=float(np.median(np.abs(a - b))))
    rc = both[both.outcome == "RC"]
    r["rc_ci_lower_sign_agree"] = int(((rc.lo_m > 0) == (rc.lo_t > 0)).sum())
    r["rc_ci_rows"] = int(len(rc))
    r["rc_H2_table"] = rc[rc.period == "H2"][["tag", "n_m", "effect_m", "effect_t", "lo_m", "lo_t", "p_m", "p_t"]].to_dict("records")
    return r


def main():
    days, O, H, L, C, CL, half = load("b16open")
    mats = outcome_mats(O, H, L, CL)
    pools = null_pools(days)
    ev = build_events(days, O, H, L, C, CL, mats, pools, allow_k0=True)
    summ = summarize(ev)
    theirs_ev = pd.read_csv(ROOT / "results/events_main.csv")
    theirs_sm = pd.read_csv(ROOT / "results/summary.csv")
    res = {"input": str(PARQ.relative_to(REPO)).replace("\\", "/"),
           "window": [START, END],
           "full_sessions_in_window": int((days >= pd.Timestamp(START)).sum()),
           "half_days_excluded": half,
           "pools_with_prev_month_added": sorted({str(days[k].date())[:7] for k, (p, a) in pools.items()
                                                  if a and days[k] >= pd.Timestamp(START)}),
           "events_per_cell": {f"D{int(D*100)}_R{int(R*100)}": int(((ev.D == D) & (ev.R == R)).sum())
                               for D in DS for R in RS},
           "main_compare_events": compare_events(ev, theirs_ev),
           "main_compare_summary": compare_summary(summ, theirs_sm)}

    # --- variants (sensitivity of choices the BRIEF leaves open) ---
    ev_strict = build_events(days, O, H, L, C, CL, mats, pools, allow_k0=False)
    c2 = compare_events(ev_strict, theirs_ev)
    res["variant_rebound_strictly_after_k0"] = {k: c2[k] for k in ("mine_n", "theirs_n", "matched_keys", "sig_mismatch", "j_mismatch")}
    res["variant_rebound_strictly_after_k0"]["n_only_mine"] = len(c2["only_mine"])
    res["variant_rebound_strictly_after_k0"]["n_only_theirs"] = len(c2["only_theirs"])
    days2, O2, H2_, L2, C2, CL2, _ = load("c1559")
    mats2 = outcome_mats(O2, H2_, L2, CL2)
    ev2 = build_events(days2, O2, H2_, L2, C2, CL2, mats2, pools, allow_k0=True)
    c3 = compare_events(ev2, theirs_ev)
    res["variant_close_is_1559_close"] = {"RC_value_mismatch": c3["columns"]["RC"]["value_mismatch"],
                                          "N_RC_value_mismatch": c3["columns"]["N_RC"]["value_mismatch"],
                                          "compared": c3["columns"]["RC"]["compared"]}
    # diagnosis variant (added after main numbers were final): closing auction counted in the +/-3% race
    mats_rc = outcome_mats(O, H, L, CL, race_close=True)
    ev_rc = build_events(days, O, H, L, C, CL, mats_rc, pools, allow_k0=True)
    c4 = compare_events(ev_rc, theirs_ev)
    s4 = compare_summary(summarize(ev_rc), theirs_sm)
    res["variant_race_includes_close_auction"] = {
        "events_columns": {k: c4["columns"][k] for k in ("RACE3", "N_RACE3")},
        "summary": {c: s4[c] for c in ("n", "event", "null", "effect")}}
    # G3-relevant sign check under both race conventions (RACE3 effect sign per cell/period)
    sm_rc = summarize(ev_rc)
    a = summ[summ.outcome == "RACE3"].set_index(["tag", "period"])
    b = sm_rc[sm_rc.outcome == "RACE3"].set_index(["tag", "period"])
    res["race_convention_effect_sign_flips"] = int(((a.effect > 0) != (b.effect > 0)).sum())
    res["race_convention_rows_changed"] = int((np.abs(a.effect - b.effect) > 1e-9).sum())
    # G1-G3 from my own numbers (both race conventions) vs results/judgement.json
    def holm(pv):
        pv = np.asarray(pv, float); o = np.argsort(pv); m = len(pv); adj = np.empty(m); run = 0.0
        for r_, ix in enumerate(o):
            run = max(run, min(1.0, (m - r_) * pv[ix])); adj[ix] = run
        return adj
    jt = json.loads((ROOT / "results/judgement.json").read_text(encoding="utf-8"))["cells"]
    gates = {}
    for lab, sm in (("race_excl_close", summ), ("race_incl_close", sm_rc)):
        rc = sm[(sm.outcome == "RC") & (sm.period == "H2")].set_index("tag")
        hp = dict(zip(rc.index, holm(rc.p.values)))
        g = {}
        for tag in rc.index:
            def eff(per, oc):
                return float(sm[(sm.tag == tag) & (sm.period == per) & (sm.outcome == oc)].effect.iloc[0])
            r3 = sm[(sm.tag == tag) & (sm.period == "H2") & (sm.outcome == "RACE3")].iloc[0]
            g[tag.split("|")[1]] = dict(G1=bool(rc.loc[tag, "effect"] > 0 and rc.loc[tag, "lo"] > 0 and hp[tag] < 0.05),
                                        G2=bool(eff("A", "RC") > 0 and eff("Q4", "RC") > 0),
                                        G3=bool(r3.event > 0.5 and r3.event > r3.null))
        gates[lab] = {"disagreements_vs_judgement_json": [
            f"{c}:{k}" for c, v in g.items() for k in ("G1", "G2", "G3") if v[k] != jt[c]["gates"][k]],
            "G1_pass": sum(v["G1"] for v in g.values()), "G2_pass": sum(v["G2"] for v in g.values()),
            "G3_pass": sum(v["G3"] for v in g.values()), "min_holm_p": float(min(hp.values()))}
    res["gates_G1_G3_mine_vs_theirs"] = gates
    # headline effect table (mine) for RC by period
    piv = summ[summ.outcome == "RC"].pivot(index="tag", columns="period", values="effect")
    res["mine_RC_effect_by_period"] = piv.round(6).to_dict("index")

    ev.to_json(ROOT / "verify/reimpl_events.json", orient="records", indent=0)
    (ROOT / "verify/reimpl.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    ce = res["main_compare_events"]
    print("events mine/theirs/matched:", ce["mine_n"], ce["theirs_n"], ce["matched_keys"],
          "only_mine", len(ce["only_mine"]), "only_theirs", len(ce["only_theirs"]),
          "sig_mis", ce["sig_mismatch"], "j_mis", ce["j_mismatch"])
    for c, v in ce["columns"].items():
        print(c, v)
    cs = res["main_compare_summary"]
    print("summary matched", cs["matched"], "of", cs["rows_theirs"], {c: cs[c] for c in ["n", "event", "null", "effect", "lo", "hi", "p"]})
    print("strict variant", res["variant_rebound_strictly_after_k0"])
    print("1559 variant", res["variant_close_is_1559_close"])
    print("race-incl-close variant", res["variant_race_includes_close_auction"])
    print("gates", res["gates_G1_G3_mine_vs_theirs"])
    print("race convention sign flips", res["race_convention_effect_sign_flips"], "rows changed", res["race_convention_rows_changed"])


if __name__ == "__main__":
    main()
