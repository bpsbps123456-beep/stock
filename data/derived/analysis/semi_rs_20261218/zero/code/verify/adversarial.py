"""Adversarial check of the 2nd-generation (zero-base) semi RS headline and verdict.

Fresh code: does NOT import engine / indep / diag / reconcile modules.
Inputs (read-only):
  Z/results/engine/config_returns_main.parquet, stock_paths.parquet, signals_main.parquet,
  picks_main.parquet, n_held_main.parquet
  ../cache/sip5m/<TICKER>.parquet (raw 5-minute SIP bars, ET, index = bar start)
Output: Z/results/verify/adversarial.json {recomputed, discrepancies, fragility, verdict}

Run from repo root:  py data/derived/analysis/semi_rs_20261218/zero/code/verify/adversarial.py
Cost 0% everywhere. All 'fragility' items are post-hoc (not pre-registered in BRIEF §4).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

Z = Path(__file__).resolve().parents[2]
G1 = Z.parent
ENG = Z / "results" / "engine"
OUT = Z / "results" / "verify" / "adversarial.json"

sys.path.insert(0, str(G1 / "code"))
from universe import universe  # noqa: E402

MAIN = "O15|M1|K3|F0|X2"
SEED = 7_181_226  # own seed (engine uses a different one)
NDRAW = 1000
NBOOT = 10000
SMALL_CAPS = ["AEHR", "AXTI", "AOSL", "NVTS", "AAOI"]
PERIODS = {
    "front": ("2026-07-01", "2026-10-30"),
    "back": ("2026-11-02", "2026-12-17"),
    "q4": ("2026-10-01", "2026-12-17"),
    "dec": ("2026-12-01", "2026-12-17"),
}


def cum(r) -> float:
    r = np.asarray(r, float)
    r = r[~np.isnan(r)]
    return float(np.prod(1.0 + r) - 1.0) if len(r) else 0.0


def span(s: pd.Series, per: str) -> pd.Series:
    a, b = PERIODS[per]
    return s.loc[pd.Timestamp(a):pd.Timestamp(b)]


def excess(r: pd.Series, ew: pd.Series, per: str, drop=()) -> float:
    rr, ee = span(r, per), span(ew, per)
    ok = rr.notna() & ee.notna()
    rr, ee = rr[ok], ee[ok]
    if drop:
        rr, ee = rr.drop(list(drop), errors="ignore"), ee.drop(list(drop), errors="ignore")
    return cum(rr) - cum(ee)


def topn_excess_days(r: pd.Series, ew: pd.Series, per: str, n: int):
    d = (span(r, per) - span(ew, per)).dropna().sort_values(ascending=False)
    return list(d.index[:n])


# ----------------------------------------------------------------------------- load
t0 = time.time()
cr = pd.read_parquet(ENG / "config_returns_main.parquet")
sp = pd.read_parquet(ENG / "stock_paths.parquet")
sig = pd.read_parquet(ENG / "signals_main.parquet")
pk = pd.read_parquet(ENG / "picks_main.parquet")
nh = pd.read_parquet(ENG / "n_held_main.parquet")
for d in (cr, pk, nh):
    d.index = pd.DatetimeIndex(d.index).astype("datetime64[ns]")
sp.index = sp.index.set_levels(pd.DatetimeIndex(sp.index.levels[0]).astype("datetime64[ns]"), level=0)
sig.index = sig.index.set_levels(pd.DatetimeIndex(sig.index.levels[0]).astype("datetime64[ns]"), level=0)

U51 = universe()
U51 = [t if isinstance(t, str) else t[0] for t in U51] if not isinstance(U51, dict) else list(U51)
U51 = sorted(U51)
sessions = sorted(sp.index.get_level_values(0).unique())
sp_u = sp[sp.index.get_level_values(1).isin(U51)]

discrepancies: list[dict] = []


def note(item, detail, severity="info"):
    discrepancies.append({"item": item, "severity": severity, "detail": detail})


# ----------------------------------------------------------------------------- raw timing checks
def load_raw(tk):
    d = pd.read_parquet(G1 / "cache" / "sip5m" / f"{tk}.parquet")
    return d


def sess_bars(d, day):
    return d.loc[str(day.date())]


def slot_close(bars, last_hhmm):
    reg = bars.between_time("09:30", last_hhmm)
    return float(reg["Close"].iloc[-1]) if len(reg) else np.nan


def raw_open(bars):
    b = bars.between_time("09:30", "09:55")
    if len(b) == 0:
        return np.nan
    if b.index[0].strftime("%H:%M") == "09:30":
        return float(b["Open"].iloc[0])
    return float(b["Open"].iloc[0])


def raw_vwap_fallback(bars, starts):
    for hm in starts:
        b = bars[bars.index.strftime("%H:%M") == hm]
        if len(b):
            return float(b["VWAP"].iloc[0])
    return np.nan


def last_slot(day):
    return "12:55" if str(day.date()) == "2026-11-27" else "15:55"


CHECK_DATES = [pd.Timestamp(x) for x in ("2026-07-15", "2026-11-24", "2026-11-27", "2026-12-16")]
raw_check = {"dates": [str(d.date()) for d in CHECK_DATES], "fields": {}, "bar_label": {}}
fields = ["O", "C_prev", "P_15", "entry_vwap_15", "entry_vwap_30", "close", "exit_x2", "PM"]
maxdiff = {f: 0.0 for f in fields}
nan_mismatch = {f: 0 for f in fields}
sig_maxdiff = 0.0
raw_cache = {}
for tk in U51 + ["SOXX"]:
    raw_cache[tk] = load_raw(tk)
# bar-label evidence (start labels): earliest/latest time of day in SOXX
tod = raw_cache["SOXX"].index.strftime("%H:%M")
raw_check["bar_label"] = {"first_tod": min(tod), "last_tod": max(tod),
                          "reading": "04:00 first / 19:55 last -> index is bar START; 09:40 bar ends 09:45 = decision time"}
soxx_o15 = {}
for day in CHECK_DATES:
    i = sessions.index(day)
    prev_d, next_d = sessions[i - 1], sessions[i + 1]
    per_tk = {}
    for tk in U51 + ["SOXX"]:
        d = raw_cache[tk]
        try:
            b = sess_bars(d, day)
        except KeyError:
            b = d.iloc[0:0]
        try:
            bp = sess_bars(d, prev_d)
        except KeyError:
            bp = d.iloc[0:0]
        try:
            bn = sess_bars(d, next_d)
        except KeyError:
            bn = d.iloc[0:0]
        O = raw_open(b)
        w = b.between_time("09:30", "09:40")
        P15 = float(w["Close"].iloc[-1]) if len(w) else np.nan
        pm = b.between_time("08:00", "09:25")
        vol = float(pm["Volume"].sum())
        PM = float((pm["VWAP"] * pm["Volume"]).sum() / vol) if vol >= 300 else np.nan
        nxt_o = raw_open(bn)
        close = slot_close(b, last_slot(day))
        ex2 = nxt_o
        rawv = {
            "O": O,
            "C_prev": slot_close(bp, last_slot(prev_d)),
            "P_15": P15,
            "entry_vwap_15": raw_vwap_fallback(b, ["09:45", "09:50", "09:55"]),
            "entry_vwap_30": raw_vwap_fallback(b, ["10:00", "10:05", "10:10"]),
            "close": close,
            "exit_x2": ex2,
            "PM": PM,
        }
        per_tk[tk] = rawv
        row = sp.loc[(day, tk)]
        for f in fields:
            a, e = rawv[f], float(row[f])
            if np.isnan(a) != np.isnan(e):
                nan_mismatch[f] += 1
            elif not np.isnan(a):
                maxdiff[f] = max(maxdiff[f], abs(a - e) / max(abs(e), 1e-12))
    so = per_tk["SOXX"]
    s_ret = so["P_15"] / so["O"] - 1
    soxx_o15[str(day.date())] = s_ret
    for tk in U51:
        v = per_tk[tk]
        m1 = (v["P_15"] / v["O"] - 1) - s_ret
        e = float(sig.loc[(day, tk), "O15|M1"]) if (day, tk) in sig.index else np.nan
        if np.isnan(m1) != np.isnan(e):
            nan_mismatch.setdefault("O15|M1", 0)
            nan_mismatch["O15|M1"] = nan_mismatch.get("O15|M1", 0) + 1
        elif not np.isnan(m1):
            sig_maxdiff = max(sig_maxdiff, abs(m1 - e))
raw_check["max_rel_diff_vs_stock_paths"] = maxdiff
raw_check["nan_mismatch"] = nan_mismatch
raw_check["O15_M1_signal_max_abs_diff"] = sig_maxdiff
raw_check["definition_used"] = {
    "O": "09:30 bar Open (else first 09:30-09:55 bar Open)",
    "P_15": "last close among bars starting 09:30..09:40 (09:40 bar ends 09:45)",
    "entry_vwap_15": "09:45 bar VWAP (else 09:50, 09:55)",
    "entry_vwap_30": "10:00 bar VWAP (else 10:05, 10:10) - used for 10:00 entry probe",
    "C_prev": "previous session last regular slot close (15:55; 12:55 on 11/27)",
    "exit_x2": "next session 09:30 Open",
    "PM": "sum(VWAP*Vol)/sum(Vol) over 08:00..09:25 bars, NaN if vol<300",
}
timing_ok = all(v < 1e-9 for v in maxdiff.values()) and all(v == 0 for v in nan_mismatch.values()) and sig_maxdiff < 1e-12
if not timing_ok:
    note("raw_timing", {"maxdiff": maxdiff, "nan_mismatch": nan_mismatch, "sig": sig_maxdiff}, "warn")

# last-entry convention (12/17 exit = 12/17 close)
last = sessions[-1]
le = sp.xs(last, level=0).loc[U51]
last_ok = bool(np.allclose(le["exit_x2"].values, le["close"].values, equal_nan=True))
raw_check["last_entry_exit_equals_close"] = {"date": str(last.date()), "ok": last_ok}
if not last_ok:
    note("last_entry", "12/17 exit_x2 != close", "warn")

# ----------------------------------------------------------------------------- rebuild strategies
def per_stock_ret(entry_col: str, exit_col: str = "exit_x2") -> pd.DataFrame:
    r = (sp_u[exit_col] / sp_u[entry_col] - 1.0).unstack("ticker")
    return r.reindex(index=sessions, columns=U51)


R_main = per_stock_ret("entry_vwap_15")             # 09:45 VWAP -> next open
R_x1 = per_stock_ret("entry_vwap_15", "close")      # 09:45 VWAP -> same-day close
R_1000 = per_stock_ret("entry_vwap_30")             # 10:00 VWAP -> next open
S = sig["O15|M1"].unstack("ticker").reindex(index=sessions, columns=U51)


def build(S: pd.DataFrame, R: pd.DataFrame, K: int, pool=None, ascending=False, key=None):
    """Top-K by signal (desc), tie -> ticker asc; drop unbuyable picks without refill."""
    cols = U51 if pool is None else [t for t in U51 if t in pool]
    rets, picks = {}, {}
    for d in sessions:
        s = S.loc[d, cols].dropna()
        if key is not None:
            s = key(s)
        if s.empty:
            rets[d], picks[d] = 0.0, []
            continue
        df = pd.DataFrame({"s": s.values, "t": s.index})
        df = df.sort_values(["s", "t"], ascending=[ascending, True])
        top = list(df["t"].iloc[:K])
        rr = R.loc[d, top].dropna()
        picks[d] = list(rr.index)
        rets[d] = float(rr.mean()) if len(rr) else 0.0
    return pd.Series(rets), picks


def ew(R: pd.DataFrame, pool=None) -> pd.Series:
    cols = U51 if pool is None else [t for t in U51 if t in pool]
    return R[cols].mean(axis=1, skipna=True)


r_main, picks_mine = build(S, R_main, 3)
r_x1, _ = build(S, R_x1, 3)
ew_main = ew(R_main)
ew_x1 = ew(R_x1)

# compare with engine
cmp = {}
for col, mine in ((MAIN, r_main), ("O15|M1|K3|F0|X1", r_x1), ("EW|O15|X2", ew_main), ("EW|O15|X1", ew_x1)):
    e = cr[col].reindex(sessions)
    diff = (mine - e).abs()
    cmp[col] = {"max_abs_diff": float(diff.max()), "days_gt_1e-9": int((diff > 1e-9).sum())}
    if cmp[col]["days_gt_1e-9"]:
        note(f"return_mismatch:{col}", cmp[col], "warn")
for K in (1, 5):
    rk, _ = build(S, R_main, K)
    e = cr[f"O15|M1|K{K}|F0|X2"].reindex(sessions)
    diff = (rk - e).abs()
    cmp[f"O15|M1|K{K}|F0|X2"] = {"max_abs_diff": float(diff.max()), "days_gt_1e-9": int((diff > 1e-9).sum())}
    if cmp[f"O15|M1|K{K}|F0|X2"]["days_gt_1e-9"]:
        note(f"return_mismatch:K{K}", cmp[f"O15|M1|K{K}|F0|X2"], "warn")
pick_mismatch = [str(d.date()) for d in sessions
                 if ",".join(picks_mine[d]) != (pk.loc[d, MAIN] or "")]
cmp["picks_main_mismatch_days"] = pick_mismatch
if pick_mismatch:
    note("picks_mismatch", pick_mismatch, "warn")
cmp["n_held_main_unique"] = sorted(set(nh[MAIN].dropna().astype(int).tolist()))

# ----------------------------------------------------------------------------- recomputed headline
rec = {"main": MAIN, "periods": PERIODS, "vs_engine": cmp}
for per in PERIODS:
    rec[per] = {"cum": cum(span(r_main, per)), "ew_cum": cum(span(ew_main, per)),
                "excess": excess(r_main, ew_main, per), "n_days": int(span(r_main, per).notna().sum())}
best = topn_excess_days(r_main, ew_main, "back", 1)
rec["back_best_excess_day"] = str(best[0].date())
rec["back_excess_ex_best_day"] = excess(r_main, ew_main, "back", drop=best)
rec["x1_back_excess"] = excess(r_x1, ew_x1, "back")
for per in ("front", "q4", "dec"):
    rec[f"x1_{per}_excess"] = excess(r_x1, ew_x1, per)

# random-3 baseline (own seed), two pools: buyable (entry & exit) [engine rule] and signal-eligible & buyable
rng = np.random.default_rng(SEED)


def random_dist(R: pd.DataFrame, per: str, n_per_day: pd.Series, require_signal=False, seed_rng=None):
    days = list(span(R.iloc[:, 0], per).index)
    acc = np.ones(NDRAW)
    g = seed_rng or rng
    for d in days:
        row = R.loc[d]
        ok = row.notna()
        if require_signal:
            ok &= S.loc[d].notna()
        vals = row[ok].values
        n = int(n_per_day.get(d, 3))
        if n == 0 or len(vals) == 0:
            continue
        n = min(n, len(vals))
        keys = g.random((NDRAW, len(vals)))
        idx = np.argsort(keys, axis=1)[:, :n]
        acc *= 1.0 + vals[idx].mean(axis=1)
    return acc - 1.0


def pct_rank(x, dist):
    return float(100.0 * ((dist < x).mean() + 0.5 * (dist == x).mean()))


nper = pd.Series({d: len(picks_mine[d]) for d in sessions})
rec["random3"] = {"draws": NDRAW, "seed": SEED, "pool_rule_A": "buyable (09:45 VWAP & next open present)",
                  "pool_rule_B": "A and O15 signal present"}
for per in ("back", "q4", "front", "dec"):
    dA = random_dist(R_main, per, nper, seed_rng=np.random.default_rng(SEED + 1))
    dB = random_dist(R_main, per, nper, require_signal=True, seed_rng=np.random.default_rng(SEED + 2))
    rec["random3"][per] = {"pct_A": pct_rank(rec[per]["cum"], dA), "p90_A": float(np.percentile(dA, 90)),
                           "median_A": float(np.median(dA)),
                           "pct_B": pct_rank(rec[per]["cum"], dB), "p90_B": float(np.percentile(dB, 90))}

judg = {
    "1_back_and_q4_beat_ew": bool(rec["back"]["excess"] > 0 and rec["q4"]["excess"] > 0),
    "2_front_beats_ew": bool(rec["front"]["excess"] > 0),
    "3_back_ex_best_day_positive": bool(rec["back_excess_ex_best_day"] > 0),
    "4_back_cum_above_random_p90": bool(rec["back"]["cum"] > rec["random3"]["back"]["p90_A"]),
    "5_x1_back_excess_positive": bool(rec["x1_back_excess"] > 0),
}
judg["all_pass"] = all(judg.values())
judg["verdict"] = "관찰 후보" if judg["all_pass"] else "연구 기록"
rec["judgment"] = judg

# engine headline comparison
hl = pd.read_csv(ENG / "headline.csv", encoding="utf-8-sig")
hrow = hl[(hl["config"] == MAIN) & (hl["variant"] == "main")].iloc[0]
eng_vals = {"back_cum": hrow["back_cum"], "back_excess": hrow["back_excess"], "q4_excess": hrow["q4_excess"],
            "front_excess": hrow["front_excess"], "dec_excess": hrow["dec_excess"],
            "back_excess_ex_best_day": hrow["back_excess_ex_best_day"], "x1_back_excess": hrow["x1_back_excess"],
            "rand_pct_back": hrow["rand_pct_back"], "rand_p90_back": hrow["rand_p90_back"]}
mine_vals = {"back_cum": rec["back"]["cum"], "back_excess": rec["back"]["excess"], "q4_excess": rec["q4"]["excess"],
             "front_excess": rec["front"]["excess"], "dec_excess": rec["dec"]["excess"],
             "back_excess_ex_best_day": rec["back_excess_ex_best_day"], "x1_back_excess": rec["x1_back_excess"],
             "rand_pct_back": rec["random3"]["back"]["pct_A"], "rand_p90_back": rec["random3"]["back"]["p90_A"]}
hcmp = {}
for k in eng_vals:
    hcmp[k] = {"engine": float(eng_vals[k]), "mine": float(mine_vals[k]), "diff": float(mine_vals[k] - eng_vals[k])}
    tol = 1.5 if k == "rand_pct_back" else (0.01 if k == "rand_p90_back" else 1e-9)
    if abs(hcmp[k]["diff"]) > tol:
        note(f"headline:{k}", hcmp[k], "warn")
rec["headline_vs_engine"] = hcmp
if str(hrow["back_best_excess_day"]) != rec["back_best_excess_day"]:
    note("best_day", {"engine": str(hrow["back_best_excess_day"]), "mine": rec["back_best_excess_day"]}, "warn")

# ----------------------------------------------------------------------------- fragility (post-hoc)
frag = {"label": "post-hoc, not pre-registered; cost 0%; excess = cum(strategy) - cum(EW same timing)"}
top2 = topn_excess_days(r_main, ew_main, "back", 2)
frag["back_excess_ex_top2_days"] = {"days": [str(d.date()) for d in top2],
                                    "value": excess(r_main, ew_main, "back", drop=top2)}
top3 = topn_excess_days(r_main, ew_main, "back", 3)
frag["back_excess_ex_top3_days"] = {"days": [str(d.date()) for d in top3],
                                    "value": excess(r_main, ew_main, "back", drop=top3)}


def block(r, e):
    out = {per: excess(r, e, per) for per in PERIODS}
    out["back_cum"] = cum(span(r, "back"))
    return out


frag["K"] = {}
for K in (1, 2, 3, 4, 5):
    rk, _ = build(S, R_main, K)
    frag["K"][f"K{K}"] = block(rk, ew_main)
r1000, _ = build(S, R_1000, 3)
ew1000 = ew(R_1000)
frag["entry_1000_vwap"] = {**block(r1000, ew1000), "note": "O15 signal, buy 10:00 bar VWAP (KST 24:00 boundary), EW at same 10:00 VWAP"}
frag["entry_1000_vwap"]["back_ex_best_day"] = excess(r1000, ew1000, "back",
                                                     drop=topn_excess_days(r1000, ew1000, "back", 1))
excl = [pd.Timestamp("2026-12-16"), pd.Timestamp("2026-12-17")]
frag["back_excl_1216_1217"] = {"value": excess(r_main, ew_main, "back", drop=excl),
                               "cum": cum(span(r_main, "back").drop(excl)),
                               "ew_cum": cum(span(ew_main, "back").drop(excl)),
                               "contrib_1216_1217_excess_days": {str(d.date()): float(r_main[d] - ew_main[d]) for d in excl}}
pool46 = [t for t in U51 if t not in SMALL_CAPS]
r46, p46 = build(S, R_main, 3, pool=pool46)
ew46 = ew(R_main, pool=pool46)
frag["ex_small_caps"] = {**block(r46, ew46), "excluded": SMALL_CAPS,
                         "note": "re-ranked inside 46 names, EW over same 46"}
frag["ex_small_caps"]["back_ex_best_day"] = excess(r46, ew46, "back", drop=topn_excess_days(r46, ew46, "back", 1))
# small caps: how often picked in back and their share of excess
back_days = list(span(r_main, "back").index)
sc_hits = sum(1 for d in back_days for t in picks_mine[d] if t in SMALL_CAPS)
frag["ex_small_caps"]["small_cap_pick_slots_in_back_main"] = f"{sc_hits}/{3 * len(back_days)}"
# combined: ex small caps and ex 12/16-17
frag["ex_small_caps_and_1216_1217"] = excess(r46, ew46, "back", drop=excl)

# placebos / mechanism probes
rbot, _ = build(S, R_main, 3, ascending=True)
frag["placebo_bottom3_O15M1"] = block(rbot, ew_main)
rabs, _ = build(S, R_main, 3, key=lambda s: s.abs())
frag["abs_M1_top3"] = block(rabs, ew_main)

# rank profile: single rank-r stock each day (back / front excess vs EW), and ranks 2-3 only
def rank_slice(lo, hi, ascending=False):
    rets = {}
    for d in sessions:
        s = S.loc[d, U51].dropna()
        df = pd.DataFrame({"s": s.values, "t": s.index}).sort_values(["s", "t"], ascending=[ascending, True])
        top = list(df["t"].iloc[lo:hi])
        rr = R_main.loc[d, top].dropna()
        rets[d] = float(rr.mean()) if len(rr) else 0.0
    return pd.Series(rets)


frag["rank_profile_single_rank"] = {}
for rk_ in range(1, 11):
    rs_ = rank_slice(rk_ - 1, rk_)
    frag["rank_profile_single_rank"][f"rank{rk_}"] = {"back": excess(rs_, ew_main, "back"),
                                                      "front": excess(rs_, ew_main, "front")}
for rk_ in range(1, 4):
    rs_ = rank_slice(rk_ - 1, rk_, ascending=True)
    frag["rank_profile_single_rank"][f"bottom{rk_}"] = {"back": excess(rs_, ew_main, "back"),
                                                        "front": excess(rs_, ew_main, "front")}
r23 = rank_slice(1, 3)
frag["ranks_2_3_only"] = block(r23, ew_main)
frag["ranks_4_6"] = block(rank_slice(3, 6), ew_main)
# filter neighbours (engine columns, not recomputed)
frag["filter_neighbours_engine_cols"] = {c: {per: excess(cr[c].reindex(sessions), ew_main, per) for per in PERIODS}
                                         for c in ("O15|M1|K3|F1|X2", "O15|M1|K3|F2|X2")}

# per-ticker leave-one-out (re-rank without that ticker)
loo = {}
for tk in U51:
    pool = [t for t in U51 if t != tk]
    rr, _ = build(S, R_main, 3, pool=pool)
    loo[tk] = excess(rr, ew(R_main, pool=pool), "back")
loo_s = pd.Series(loo).sort_values()
frag["leave_one_ticker_out_back_excess"] = {"min": float(loo_s.iloc[0]), "min_ticker": loo_s.index[0],
                                            "lowest5": {k: float(v) for k, v in loo_s.iloc[:5].items()},
                                            "max": float(loo_s.iloc[-1])}
# ticker contribution in back (sum over days of weight * (stock ret - EW))
contrib = {}
for d in back_days:
    p = picks_mine[d]
    for t in p:
        contrib[t] = contrib.get(t, 0.0) + (R_main.loc[d, t] - ew_main[d]) / len(p)
cs = pd.Series(contrib).sort_values(ascending=False)
frag["back_ticker_contrib_sum_daily_excess"] = {"top5": {k: float(v) for k, v in cs.iloc[:5].items()},
                                                "bottom3": {k: float(v) for k, v in cs.iloc[-3:].items()},
                                                "total": float(cs.sum())}

# daily excess statistics and bootstrap (iid paired days)
dx = (span(r_main, "back") - span(ew_main, "back")).dropna()
frag["back_daily_excess_stats"] = {"n": int(len(dx)), "mean": float(dx.mean()), "median": float(dx.median()),
                                   "sd": float(dx.std(ddof=1)),
                                   "t": float(dx.mean() / (dx.std(ddof=1) / np.sqrt(len(dx)))),
                                   "hit_rate": float((dx > 0).mean())}
br = np.random.default_rng(SEED + 3)
rb_ = span(r_main, "back").values
eb_ = span(ew_main, "back").values
idx = br.integers(0, len(rb_), size=(NBOOT, len(rb_)))
boot = np.prod(1 + rb_[idx], axis=1) - np.prod(1 + eb_[idx], axis=1)
frag["back_excess_bootstrap_iid"] = {"n_boot": NBOOT, "p_le_0": float((boot <= 0).mean()),
                                     "ci90": [float(np.percentile(boot, 5)), float(np.percentile(boot, 95))]}

# front failure robustness across the same probes
frag["front_excess_across_probes"] = {
    "main": rec["front"]["excess"],
    **{f"K{K}": frag["K"][f"K{K}"]["front"] for K in (1, 2, 3, 4, 5)},
    "entry_1000": frag["entry_1000_vwap"]["front"],
    "ex_small_caps": frag["ex_small_caps"]["front"],
    "placebo_bottom3": frag["placebo_bottom3_O15M1"]["front"],
}
frag["front_any_probe_positive"] = bool(any(v > 0 for v in frag["front_excess_across_probes"].values()))

# rolling 33-day windows across the whole sample (how unusual is the back window?)
dd = (r_main - ew_main).dropna()
rr_ = r_main.loc[dd.index]
ee_ = ew_main.loc[dd.index]
roll = []
for i in range(0, len(dd) - 33 + 1):
    roll.append(cum(rr_.iloc[i:i + 33]) - cum(ee_.iloc[i:i + 33]))
roll = np.array(roll)
frag["rolling_33day_excess_all_sample"] = {"n_windows": int(len(roll)), "share_positive": float((roll > 0).mean()),
                                           "median": float(np.median(roll)), "max": float(roll.max()),
                                           "min": float(roll.min()), "back_window_value": rec["back"]["excess"],
                                           "back_window_pct": pct_rank(rec["back"]["excess"], roll)}

# ----------------------------------------------------------------------------- verdict
warn = [x for x in discrepancies if x["severity"] == "warn"]
survive = {
    "ex_top2_days": frag["back_excess_ex_top2_days"]["value"] > 0,
    "K2": frag["K"]["K2"]["back"] > 0,
    "K4": frag["K"]["K4"]["back"] > 0,
    "entry_1000": frag["entry_1000_vwap"]["back"] > 0,
    "excl_1216_1217": frag["back_excl_1216_1217"]["value"] > 0,
    "ex_small_caps": frag["ex_small_caps"]["back"] > 0,
    "K1": frag["K"]["K1"]["back"] > 0,
    "K5": frag["K"]["K5"]["back"] > 0,
}
verdict = {
    "recompute_matches_engine": len(warn) == 0,
    "engine_verdict_reproduced": judg["verdict"] == "연구 기록",
    "judgment_booleans": judg,
    "back_headline_survives": survive,
    "front_failure_robust": not frag["front_any_probe_positive"],
    "summary": None,
}
verdict["summary"] = (
    f"재계산 일치={verdict['recompute_matches_engine']}, 판정 '{judg['verdict']}' 재현. "
    f"뒤 구간 초과 {rec['back']['excess']:+.4f}: 상위 2일 제외 {frag['back_excess_ex_top2_days']['value']:+.4f}, "
    f"K2 {frag['K']['K2']['back']:+.4f}, K4 {frag['K']['K4']['back']:+.4f}, 10:00 진입 {frag['entry_1000_vwap']['back']:+.4f}, "
    f"12/16-17 제외 {frag['back_excl_1216_1217']['value']:+.4f}, 소형주 제외 {frag['ex_small_caps']['back']:+.4f}; "
    f"K1 {frag['K']['K1']['back']:+.4f}, K5 {frag['K']['K5']['back']:+.4f}(이웃 K에서 부호 뒤집힘); "
    f"하위 3 위약 {frag['placebo_bottom3_O15M1']['back']:+.4f}; 앞 구간은 모든 변형에서 음수={verdict['front_failure_robust']}."
)
verdict["reading"] = (
    "엔진 숫자와 판정(연구 기록)은 재현된다. 뒤 구간 양수는 지정한 제거·대체 변형에서 유지되지만 "
    "K1·K5에서 음수, 하위 3 위약도 양수라 '상대강도' 효과로 보기 어렵고 뒤 구간 특유의 고변동 종목 효과에 가깝다(사후 해석)."
)

out = {"recomputed": rec, "raw_timing_check": raw_check, "discrepancies": discrepancies,
       "fragility": frag, "verdict": verdict, "runtime_seconds": round(time.time() - t0, 1),
       "script": "data/derived/analysis/semi_rs_20261218/zero/code/verify/adversarial.py"}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps({"discrepancies": discrepancies, "verdict": verdict}, ensure_ascii=False, indent=1, default=str))
