"""Independent reimplementation of the SOXS drawdown-odds primary family (BRIEF.md only).

Primary family: REF=HIGH, U=0, T=any, close-confirmation trigger, entry = open of the next
existing regular bar (1-minute delay), one event per day per D.  D in {3,5,7,10}% (+ others for
reference).  Null: same calendar month, same ET minute (BRIEF section 5).

Written without reading code/study.py or code/posthoc.py.  Output: verify/reimpl.json
Run: py data/derived/analysis/soxs_drawdown_odds_20261211/verify/reimpl.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[3]
PARQUET = ROOT / "data/derived/analysis/soxs_minute_run_20261211/cache/m1_SOXS.parquet"
EVENTS_CSV = STUDY / "results/events_primary.csv"
OUT = HERE / "reimpl.json"

D_MAIN = [0.03, 0.05, 0.07, 0.10]
D_ALL = [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15]
NMIN = 390  # full regular day 09:30-16:00


# ---------------------------------------------------------------- data
def load_grid():
    cal = xc.get_calendar("XNYS")
    sess = cal.sessions_in_range("2025-01-02", "2026-12-09")
    df = pd.read_parquet(PARQUET)
    df = df[df["feed"] == "sip"].copy()
    assert not df["start"].duplicated().any(), "duplicate sip bar starts"
    df = df.set_index("start").sort_index()

    days, O, H, L, C, AUC = [], [], [], [], [], []
    n_half = 0
    n_auction_bar = 0
    for s in sess:
        op = cal.session_open(s)
        cl = cal.session_close(s)
        if (cl - op) != pd.Timedelta(minutes=NMIN):  # half day (early close) -> excluded
            n_half += 1
            continue
        sub = df.loc[(df.index >= op) & (df.index < cl)]
        if len(sub) == 0:
            continue
        idx = ((sub.index - op) / pd.Timedelta(minutes=1)).astype(int)
        o = np.full(NMIN, np.nan); h = o.copy(); l = o.copy(); c = o.copy()
        o[idx] = sub["open"].values; h[idx] = sub["high"].values
        l[idx] = sub["low"].values; c[idx] = sub["close"].values
        # closing auction = open of the bar starting exactly at the close time, else last regular close
        if cl in df.index:
            auc = float(df.loc[cl, "open"]); n_auction_bar += 1
        else:
            auc = float(sub["close"].values[-1])
        days.append(pd.Timestamp(s).date()); O.append(o); H.append(h); L.append(l); C.append(c); AUC.append(auc)
    return (days, np.array(O), np.array(H), np.array(L), np.array(C), np.array(AUC),
            dict(n_sessions=len(sess), n_half=n_half, n_full_days=len(days), n_auction_bar=n_auction_bar))


# ---------------------------------------------------------------- outcome engine
def path_outcomes(h, l, auc, p0, dists_up, x_list=(0.02, 0.03, 0.05), race_x=(0.02, 0.03),
                  include_auction=True, cont_tie=0.0, refv=None):
    """Outcomes from the entry bar (its open = p0) to the regular close.
    h, l: highs/lows from the entry bar to the last regular bar (NaN = missing bar).
    include_auction: closing auction price appended as a final pseudo-bar (high = low = auc).
    cont_tie: value of CONT when C == P0 (BRIEF: 1[C < P0] -> 0.0).
    refv: if given (event rows only), also record whether max high sits exactly on the HALF/FULL level."""
    m = ~np.isnan(h)
    hh = h[m]; ll = l[m]
    if include_auction:
        hh = np.append(hh, auc); ll = np.append(ll, auc)
    mx = hh.max(); mn = ll.min()
    out = {"RC": auc / p0 - 1.0, "CONT": 1.0 if auc < p0 else (cont_tie if auc == p0 else 0.0),
           "TIE_C": 1.0 if auc == p0 else 0.0}
    if refv is not None:
        out["TIE_HALF"] = 1.0 if math.isclose(mx, p0 + 0.5 * (refv - p0), rel_tol=1e-12) else 0.0
        out["TIE_FULL"] = 1.0 if math.isclose(mx, refv, rel_tol=1e-12) else 0.0
        out["HALF_exact"] = 1.0 if mx >= p0 + 0.5 * (refv - p0) - 1e-9 * refv else 0.0
        out["FULL_exact"] = 1.0 if mx >= refv * (1 - 1e-12) else 0.0
    for x in x_list:
        k = int(round(x * 100))
        out[f"UP{k}"] = 1.0 if mx >= p0 * (1 + x) else 0.0
        out[f"DN{k}"] = 1.0 if mn <= p0 * (1 - x) else 0.0
    for x in race_x:
        k = int(round(x * 100))
        up = np.flatnonzero(hh >= p0 * (1 + x)); dn = np.flatnonzero(ll <= p0 * (1 - x))
        iu = up[0] if len(up) else None; idn = dn[0] if len(dn) else None
        if iu is None and idn is None:
            r = np.nan
        elif idn is None or (iu is not None and iu < idn):
            r = 1.0
        elif iu is None or idn < iu:
            r = 0.0
        else:
            r = 0.5
        out[f"RACE{k}"] = r
    for name, d in dists_up.items():
        out[name] = 1.0 if mx >= p0 * (1 + d) else 0.0
    return out


# ---------------------------------------------------------------- events + null
def build(days, O, H, L, C, AUC, D_list, null_bar="exact", include_auction=True, min_other=10,
          cont_tie=0.0):
    nd = len(days)
    months = np.array([(d.year, d.month) for d in days])
    ym_index = {}
    for i, (y, mo) in enumerate(months):
        ym_index.setdefault((int(y), int(mo)), []).append(i)

    def candidates(di):
        y, mo = days[di].year, days[di].month
        cand = [k for k in ym_index.get((y, mo), []) if k != di]
        if len(cand) < min_other:
            py_, pm = (y, mo - 1) if mo > 1 else (y - 1, 12)
            cand = ym_index.get((py_, pm), []) + cand
        return cand

    exists = ~np.isnan(O)
    rows = []
    for D in D_list:
        for di in range(nd):
            h = H[di]; c = C[di]
            Hrun = np.fmax.accumulate(h)
            with np.errstate(invalid="ignore"):
                cond = c <= Hrun * (1 - D)
            hit = np.flatnonzero(cond)
            if len(hit) == 0:
                continue
            i = int(hit[0])
            nxt = np.flatnonzero(exists[di, i + 1:])
            if len(nxt) == 0:
                continue  # entry bar not inside the regular session -> no event
            j = i + 1 + int(nxt[0])
            p0 = O[di, j]; refv = Hrun[i]
            half_d = 0.5 * (refv - p0) / p0
            full_d = (refv - p0) / p0
            ev = path_outcomes(H[di, j:], L[di, j:], AUC[di], p0, {"HALF": half_d, "FULL": full_d},
                               include_auction=include_auction, cont_tie=cont_tie, refv=refv)
            # null
            acc = {}
            n_used = 0
            for k in candidates(di):
                if null_bar == "exact":
                    if not exists[k, j]:
                        continue
                    jj = j
                else:  # next existing bar at or after minute j
                    nx = np.flatnonzero(exists[k, j:])
                    if len(nx) == 0:
                        continue
                    jj = j + int(nx[0])
                pn = O[k, jj]
                r = path_outcomes(H[k, jj:], L[k, jj:], AUC[k], pn, {"HALF": half_d, "FULL": full_d},
                                  include_auction=include_auction, cont_tie=cont_tie)
                n_used += 1
                for kk, v in r.items():
                    acc.setdefault(kk, []).append(v)
            row = {"date": str(days[di]), "D": D, "i": i, "j": j, "p0": p0, "refv": refv, **ev,
                   "N_used": n_used}
            for kk, vals in acc.items():
                vals = np.array(vals, dtype=float)
                row["N_" + kk] = float(np.nanmean(vals)) if np.any(~np.isnan(vals)) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- comparison
CMP_COLS = ["j", "p0", "refv", "RC", "CONT", "UP2", "UP3", "UP5", "DN2", "DN3", "DN5", "RACE2", "RACE3",
            "HALF", "FULL", "N_RC", "N_CONT", "N_UP2", "N_UP3", "N_UP5", "N_DN2", "N_DN3", "N_DN5",
            "N_RACE2", "N_RACE3", "N_HALF", "N_FULL"]


def g6(x):
    return "nan" if (x is None or (isinstance(x, float) and math.isnan(x))) else format(float(x), ".6g")


def compare(mine, ref, D_list):
    ref = ref.copy()
    ref["Dk"] = (ref["D"] * 100).round().astype(int)
    mine = mine.copy()
    mine["Dk"] = (mine["D"] * 100).round().astype(int)
    out = {}
    for D in D_list:
        k = int(round(D * 100))
        a = mine[mine.Dk == k].set_index("date"); b = ref[ref.Dk == k].set_index("date")
        only_mine = sorted(set(a.index) - set(b.index)); only_ref = sorted(set(b.index) - set(a.index))
        common = sorted(set(a.index) & set(b.index))
        res = {"n_mine_all": int(len(a)), "n_ref_all": int(len(b)),
               "n_mine_2026": int(sum(d.startswith("2026") for d in a.index)),
               "n_ref_2026": int(sum(d.startswith("2026") for d in b.index)),
               "dates_only_mine": only_mine[:20], "dates_only_ref": only_ref[:20],
               "n_common": len(common), "mismatch_rel1e9": {}, "mismatch_after_6sig_rounding": {},
               "examples": {}}
        for col in CMP_COLS:
            x = a.loc[common, col].astype(float).values; y = b.loc[common, col].astype(float).values
            both_nan = np.isnan(x) & np.isnan(y)
            close = np.isclose(x, y, rtol=1e-9, atol=0.0) | both_nan
            # csv stores %.6g -> also compare my value rounded to 6 significant digits
            gx = np.array([g6(v) for v in x]); gy = np.array([g6(v) for v in y])
            # float parse of the 6-sig strings, tolerant of last-digit tie rounding
            px = np.array([float(s) for s in gx]); py_ = np.array([float(s) for s in gy])
            ok6 = (gx == gy) | np.isclose(px, py_, rtol=2e-6, atol=0.0) | (np.isnan(px) & np.isnan(py_))
            res["mismatch_rel1e9"][col] = int((~close).sum())
            res["mismatch_after_6sig_rounding"][col] = int((~ok6).sum())
            bad = np.flatnonzero(~ok6)
            if len(bad):
                res["examples"][col] = [{"date": common[t], "mine": None if np.isnan(x[t]) else float(x[t]),
                                         "ref": None if np.isnan(y[t]) else float(y[t])} for t in bad[:5]]
        out[f"D{k}"] = res
    return out


def means_2026(df, D_list, cols=("RC", "N_RC", "CONT", "N_CONT", "RACE3", "N_RACE3")):
    out = {}
    df = df.copy(); df["Dk"] = (df["D"] * 100).round().astype(int)
    for D in D_list:
        k = int(round(D * 100))
        s = df[(df.Dk == k) & df["date"].astype(str).str.startswith("2026")]
        out[f"D{k}"] = {c: (float(s[c].mean()) if s[c].notna().any() else None) for c in cols}
        out[f"D{k}"]["n"] = int(len(s))
        out[f"D{k}"]["n_RACE3_nonnan"] = int(s["RACE3"].notna().sum())
    return out


def effects_2026(df, D_list):
    df = df.copy(); df["Dk"] = (df["D"] * 100).round().astype(int)
    out = {}
    for D in D_list:
        k = int(round(D * 100))
        s = df[(df.Dk == k) & df["date"].astype(str).str.startswith("2026")]
        out[f"D{k}"] = {f"eff_{c}": float((s[c] - s["N_" + c]).mean())
                        for c in ("RC", "CONT", "RACE3", "UP3", "DN3", "HALF", "FULL")}
    return out


def tie_audit(mine, ref, D_list):
    """Events whose max high sits exactly on the HALF/FULL level, and C == P0 ties."""
    ref = ref.copy(); ref["Dk"] = (ref["D"] * 100).round().astype(int)
    mine = mine.copy(); mine["Dk"] = (mine["D"] * 100).round().astype(int)
    out = {}
    for D in D_list:
        k = int(round(D * 100))
        a = mine[mine.Dk == k].set_index("date"); b = ref[ref.Dk == k].set_index("date")
        res = {}
        for col in ("HALF", "FULL"):
            t = a[a["TIE_" + col] == 1]
            res[col] = {"n_exact_ties": int(len(t)),
                        "brief_value(>=)": [int(v) for v in t[col + "_exact"].values],
                        "mine_float": [int(v) for v in t[col].values],
                        "ref": [None if pd.isna(v) else float(v) for v in b.loc[t.index, col].values],
                        "dates": list(t.index)}
        for col in ("HALF", "FULL"):
            t = a[a["TIE_" + col] == 1]
            res[col]["n_ref_wrong_vs_brief"] = int((b.loc[t.index, col].values != t[col + "_exact"].values).sum())
            res[col]["n_mine_float_wrong_vs_brief"] = int((t[col].values != t[col + "_exact"].values).sum())
            a26 = a[a.index.str.startswith("2026")]; b26 = b.loc[a26.index]
            res[col]["mean_2026_brief_exact"] = float(a26[col + "_exact"].mean())
            res[col]["mean_2026_ref"] = float(b26[col].mean())
            res[col]["effect_2026_brief_exact"] = float((a26[col + "_exact"] - a26["N_" + col]).mean())
            res[col]["effect_2026_ref"] = float((b26[col] - b26["N_" + col]).mean())
        tc = a[a["TIE_C"] == 1]
        res["C_eq_P0"] = {"n": int(len(tc)), "n_2026": int(sum(d.startswith("2026") for d in tc.index)),
                          "dates": list(tc.index),
                          "ref_CONT": [float(v) for v in b.loc[tc.index, "CONT"].values]}
        out[f"D{k}"] = res
    return out


def summary_check(mine, D_list, keys=("RC", "CONT", "RACE3", "HALF", "FULL")):
    """Compare my 2026 event/null/effect means (null averaged over events with a non-NaN event
    value) against results/summary.csv rows 'P|HIGH_<k>' period 2026 (stored %.6g)."""
    s = pd.read_csv(STUDY / "results/summary.csv")
    mine = mine.copy(); mine["Dk"] = (mine["D"] * 100).round().astype(int)
    out = {}
    for D in D_list:
        k = int(round(D * 100))
        e = mine[(mine.Dk == k) & mine.date.str.startswith("2026")]
        res = {}
        for c in keys:
            ok = e[c].notna() & e["N_" + c].notna()
            ev, nu = float(e.loc[ok, c].mean()), float(e.loc[ok, "N_" + c].mean())
            row = s[(s.tag == f"P|HIGH_{k}") & (s.period == "2026") & (s.outcome == c)]
            r = row.iloc[0] if len(row) else None
            res[c] = {"n_mine": int(ok.sum()), "event_mine": ev, "null_mine": nu, "effect_mine": ev - nu,
                      "n_ref": None if r is None else int(r.n),
                      "event_ref": None if r is None else float(r.event),
                      "null_ref": None if r is None else float(r.null),
                      "effect_ref": None if r is None else float(r.effect),
                      "match_6sig": None if r is None else bool(
                          g6(ev) == g6(r.event) and g6(nu) == g6(r.null) and g6(ev - nu) == g6(r.effect)
                          or (np.isclose(ev, r.event, rtol=2e-6, atol=1e-12)
                              and np.isclose(nu, r.null, rtol=2e-6, atol=1e-12)
                              and np.isclose(ev - nu, r.effect, rtol=2e-6, atol=1e-12)))}
        out[f"D{k}"] = res
    return out


def main():
    days, O, H, L, C, AUC, info = load_grid()
    info["n_missing_regular_bars"] = int(np.isnan(O).sum())
    info["n_grid_cells"] = int(O.size)
    variants = {
        "primary(exact_bar,auction_in_path)": dict(null_bar="exact", include_auction=True),
        "null_next_bar": dict(null_bar="next", include_auction=True),
        "auction_not_in_path": dict(null_bar="exact", include_auction=False),
        "cont_tie_half": dict(null_bar="exact", include_auction=True, cont_tie=0.5),
    }
    ref = pd.read_csv(EVENTS_CSV)
    ref["date"] = ref["date"].astype(str)
    report = {"data": info, "D_main": D_MAIN, "variants": {}}
    for name, kw in variants.items():
        D_list = D_ALL if (name.startswith("primary") or name == "cont_tie_half") else D_MAIN
        mine = build(days, O, H, L, C, AUC, D_list, **kw)
        if name.startswith("primary"):
            mine.to_csv(Path(__import__("tempfile").gettempdir()) / "soxs_reimpl_events.csv", index=False)
            report["tie_audit"] = tie_audit(mine, ref, D_ALL)
            # share of null-day (d', m) cells with closing auction exactly equal to the m-bar open
            report["null_C_eq_P0_share_2026_events"] = {
                f"D{int(round(D*100))}": float(mine[(mine.D == D) & mine.date.str.startswith("2026")]["N_TIE_C"].mean())
                for D in D_MAIN}
            # BRIEF-exact HALF/FULL (>= with exact ties counted as hits), 2026 event means
            m2 = mine.copy(); m2["Dk"] = (m2["D"] * 100).round().astype(int)
            report["half_full_2026_brief_exact_vs_float"] = {
                f"D{int(round(D*100))}": {
                    c: [float(m2[(m2.Dk == int(round(D*100))) & m2.date.str.startswith("2026")][c].mean())
                        for c in (col, col + "_exact")] for col in ("HALF", "FULL") for c in [col]}
                for D in D_MAIN}
        cmp = compare(mine, ref, D_list)
        tot_bad6 = {f"D{int(round(D*100))}": int(sum(cmp[f"D{int(round(D*100))}"]["mismatch_after_6sig_rounding"].values()))
                    for D in D_list}
        report["variants"][name] = {
            "kwargs": kw,
            "compare": cmp,
            "total_mismatch_cells_after_6sig": tot_bad6,
            "means_2026_mine": means_2026(mine, D_list),
            "means_2026_ref": means_2026(ref, D_list),
            "effects_2026_mine": effects_2026(mine, D_list),
            "effects_2026_ref": effects_2026(ref, D_list),
            "null_days_used_min_median": [int(mine["N_used"].min()), float(mine["N_used"].median())],
            "summary_csv_check_2026": summary_check(mine, D_list),
        }
        print(name, tot_bad6, flush=True)
    # full-precision check against results/main.json judge (2026), relative tolerance 1e-9
    mj = json.loads((STUDY / "results/main.json").read_text(encoding="utf-8"))["judge"]
    fp = {}
    for vn in ("primary(exact_bar,auction_in_path)", "cont_tie_half"):
        v = report["variants"][vn]
        res = {}
        for D in D_ALL:
            k = f"D{int(round(D*100))}"; jk = str(int(round(D * 100)))
            mm = v["means_2026_mine"][k]; sc = v["summary_csv_check_2026"][k]
            mine_vals = {"n": mm["n"], "rc_event": mm["RC"], "rc_null": mm["N_RC"], "rc_eff": sc["RC"]["effect_mine"],
                         "cont": mm["CONT"], "cont_null": mm["N_CONT"], "race3": mm["RACE3"],
                         "race3_null": mm["N_RACE3"]}
            res[k] = {f: {"mine": mine_vals[f], "main_json": mj[jk][f],
                          "match_rel1e9": bool(math.isclose(mine_vals[f], mj[jk][f], rel_tol=1e-9, abs_tol=1e-15))}
                      for f in mine_vals}
        fp[vn] = res
    report["main_json_full_precision_2026"] = fp
    report["main_json_full_precision_mismatch_fields"] = {
        vn: {k: [f for f, x in r.items() if not x["match_rel1e9"]] for k, r in res.items()} for vn, res in fp.items()}
    # RACE3 null as printed in summary.csv vs paired null (effect is paired)
    pv = report["variants"]["primary(exact_bar,auction_in_path)"]
    rr = {}
    for D in D_ALL:
        k = f"D{int(round(D*100))}"
        sc = pv["summary_csv_check_2026"][k]["RACE3"]
        rr[k] = {"summary_event": sc["event_ref"], "summary_null": sc["null_ref"], "summary_effect": sc["effect_ref"],
                 "summary_event_minus_null": sc["event_ref"] - sc["null_ref"],
                 "mine_null_all_events(unpaired)": pv["means_2026_mine"][k]["N_RACE3"],
                 "mine_null_paired": sc["null_mine"], "mine_effect_paired": sc["effect_mine"],
                 "sign_conflict_in_summary": bool(np.sign(sc["event_ref"] - sc["null_ref"]) != np.sign(sc["effect_ref"]))}
    report["race3_null_reporting_2026"] = rr
    report["notes"] = [
        "events_primary.csv and summary.csv are written with float_format %.6g, so a 1e-9 relative "
        "comparison against them fails on rounding alone; mismatch_after_6sig_rounding is the meaningful count.",
        "primary = BRIEF reading: CONT = 1[C < P0] (tie -> 0), HALF/FULL with >=, closing auction appended "
        "as last pseudo-bar in the path, null days need a bar at the same ET minute.",
    ]
    OUT.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
