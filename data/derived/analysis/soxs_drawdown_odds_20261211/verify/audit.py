"""Code audit + lookahead checks for code/study.py against BRIEF.md (read-only on code/ and results/).

py data/derived/analysis/soxs_drawdown_odds_20261211/verify/audit.py   -> verify/audit.json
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
OUT: dict = {}
T0 = time.time()


def js(x):
    if isinstance(x, dict):
        return {str(k): js(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [js(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, pd.Timestamp):
        return str(x.date())
    return x


def evmap(ev):
    return {int(d): (int(s), int(j), float(p), float(r))
            for d, s, j, p, r in zip(ev["day"], ev["sig"], ev["j"], ev["p0"], ev["refv"])}


def copy_dict(D, days=None):
    sl = slice(None) if days is None else slice(0, days)
    return dict(dates=D["dates"][sl], O=D["O"][sl].copy(), H=D["H"][sl].copy(), L=D["L"][sl].copy(),
                C=D["C"][sl].copy(), atr=D["atr"][sl], m_mid=D["m_mid"][sl])


D = S.load()
n = D["n"]
d26 = S.in_period(D["dates"], "2026")
OUT["data"] = dict(days=n, days2026=int(d26.sum()), dropped=D["dropped"],
                   m_mid_counts={str(k): int(v) for k, v in zip(*np.unique(D["m_mid"], return_counts=True))},
                   missing_bar_frac=float(np.isnan(D["O"][:, :NB]).mean()))

# ═════════════════════════ 1. LOOKAHEAD ═════════════════════════
SETTINGS = []
for ref in ("HIGH", "OPEN"):
    for d in (0.03, 0.05, 0.08):
        for u in (0.0, 0.03):
            for t in ("any", "first60"):
                for trig in ("close", "touch"):
                    SETTINGS.append(dict(ref=ref, d=d, u=u, t=t, trig=trig, delay=1, k=None))
for u in (0.0, 0.03):
    for t in ("any", "first60"):
        for trig in ("close", "touch"):
            SETTINGS.append(dict(ref="HIGH", d=0, u=u, t=t, trig=trig, delay=1, k=1.0))
for d in (0.03, 0.05, 0.08):
    for delay in (2, 5):
        SETTINGS.append(dict(ref="HIGH", d=d, u=0.0, t="any", trig="close", delay=delay, k=None))
ORIG = [evmap(S.detect(D, **s)) for s in SETTINGS]


def trunc_test(day, cut):
    G = copy_dict(D)
    for X in "OHLC":
        G[X][day, cut:] = np.nan            # includes auction pseudo-bar 390
    S.finish(G)
    r = dict(kept_identical=0, entry_after_cut_dropped=0, no_event_ok=0, violations=0, other_days_diff=0)
    # features before the cut on the truncated day
    feat = dict(
        HM=bool(np.array_equal(D["HM"][day, :cut], G["HM"][day, :cut])),
        LM=bool(np.array_equal(D["LM"][day, :cut], G["LM"][day, :cut])),
        HT=bool(np.array_equal(D["HT"][day, :cut], G["HT"][day, :cut])),
        RNG=bool(np.array_equal(D["RNG"][day, :cut + 1], G["RNG"][day, :cut + 1])),
        nxt=bool(all(G["nxt"][day, m] == D["nxt"][day, m] for m in range(cut) if D["nxt"][day, m] < cut)),
    )
    for s, mo in zip(SETTINGS, ORIG):
        mt = evmap(S.detect(G, **s))
        for dd in (set(mo) | set(mt)) - {day}:
            if mo.get(dd) != mt.get(dd):
                r["other_days_diff"] += 1
        o, t = mo.get(day), mt.get(day)
        if o is not None and o[1] < cut:
            ok = (t == o); r["kept_identical" if ok else "violations"] += 1
        elif o is not None and o[0] < cut <= o[1]:
            ok = t is None; r["entry_after_cut_dropped" if ok else "violations"] += 1
        else:
            ok = t is None; r["no_event_ok" if ok else "violations"] += 1
    r["features_identical"] = feat
    return r


rng = np.random.default_rng(20261211)
pairs = [(int(rng.integers(n)), int(rng.integers(1, NB))) for _ in range(30)]
# targeted boundary cuts from primary D=5% close events and D=5% touch events
evc = S.detect(D, d=0.05)
evt = S.detect(D, d=0.05, trig="touch")
pick = rng.choice(len(evc["day"]), 8, replace=False)
tgt = [(int(evc["day"][i]), int(evc["sig"][i]) + 1) for i in pick] + \
      [(int(evc["day"][i]), int(evc["j"][i]) + 1) for i in pick]
pick = rng.choice(len(evt["day"]), 7, replace=False)
tgt += [(int(evt["day"][i]), int(evt["sig"][i]) + 1) for i in pick] + \
       [(int(evt["day"][i]), int(evt["j"][i]) + 1) for i in pick]
agg = {}
feat_bad = 0
for lab, pl in (("random30", pairs), ("boundary30", tgt)):
    tot = dict(kept_identical=0, entry_after_cut_dropped=0, no_event_ok=0, violations=0, other_days_diff=0)
    for day, cut in pl:
        r = trunc_test(day, cut)
        for k in tot:
            tot[k] += r[k]
        feat_bad += sum(not v for v in r["features_identical"].values())
    agg[lab] = tot
OUT["1a_truncation"] = dict(settings=len(SETTINGS), pairs_random=pairs, pairs_boundary=tgt, result=agg,
                            feature_mismatches=feat_bad,
                            note="per setting x pair: day's event with entry j<cut must be identical "
                                 "(sig,j,p0,refv); sig<cut<=j must vanish; sig>=cut must vanish; other days unchanged")

# 1b global cut: remove all data after a timestamp; events identical? same-month nulls change (design)
gl = []
cands = np.flatnonzero(d26)
for _ in range(6):
    kc = int(rng.choice(cands)); cut = int(rng.integers(30, 360))
    G = copy_dict(D, kc + 1)
    for X in "OHLC":
        G[X][kc, cut:] = np.nan
    S.finish(G)
    row = dict(cut_date=str(D["dates"][kc].date()), cut_min=cut, ev_cmp=0, ev_diff=0,
               null_same_month_n=0, null_same_month_changed=0, null_same_month_mean_abs=0.0,
               null_earlier_month_n=0, null_earlier_month_changed=0)
    absd = []
    for d in S.D_GRID:
        eo, et = S.primary_events(D, d), S.primary_events(G, d)
        mo, mt = evmap(eo), evmap(et)
        keep = [dd for dd, v in mo.items() if dd < kc or (dd == kc and v[1] < cut)]
        for dd in keep:
            row["ev_cmp"] += 1
            row["ev_diff"] += int(mo[dd] != mt.get(dd))
        fo = S.outcomes(D, eo).set_index("day")["N_RC"]
        ft = S.outcomes(G, et).set_index("day")["N_RC"]
        for dd in keep:
            if dd == kc:
                continue
            same = D["month"][dd] == D["month"][kc]
            ch = not np.isclose(fo[dd], ft[dd], rtol=0, atol=1e-12)
            if same:
                row["null_same_month_n"] += 1; row["null_same_month_changed"] += int(ch)
                absd.append(abs(fo[dd] - ft[dd]))
            else:
                row["null_earlier_month_n"] += 1; row["null_earlier_month_changed"] += int(ch)
    row["null_same_month_mean_abs"] = float(np.mean(absd)) if absd else None
    gl.append(row)
OUT["1b_global_cut"] = gl

# 1c ATR20: independent recompute from raw parquet; prior days only
import exchange_calendars as xc  # noqa: E402
raw = pd.read_parquet(S.CACHE)
raw = raw[raw["feed"] == "sip"].sort_values("start")
ns = raw["start"].dt.as_unit("ns").astype("int64").to_numpy()
hi_, lo_, op_ = (raw[k].to_numpy(float) for k in ("high", "low", "open"))
sch = xc.get_calendar("XNYS").schedule.loc["2025-01-01":"2026-12-09"]
o_ns = sch["open"].dt.as_unit("ns").astype("int64").to_numpy()
c_ns = sch["close"].dt.as_unit("ns").astype("int64").to_numpy()
rng_d, first_not_open, half = [], 0, []
for a_, b_ in zip(o_ns, c_ns):
    a, b = np.searchsorted(ns, [a_, b_])
    rng_d.append((hi_[a:b].max() - lo_[a:b].min()) / op_[a] if b > a else np.nan)
    first_not_open += int(b > a and ns[a] != a_)
    half.append((b_ - a_) != NB * S.NS_MIN)
rng_d = np.array(rng_d)
atr_ind = np.array([np.median(rng_d[k - 20:k]) if k >= 20 and not np.isnan(rng_d[k - 20:k]).any() else np.nan
                    for k in range(len(rng_d))])
sdates = pd.to_datetime(np.array(sch.index.date))
pos = {d: i for i, d in enumerate(sdates)}
idx = np.array([pos[d] for d in D["dates"]])
diff = np.abs(atr_ind[idx] - D["atr"])
k0 = int(idx[np.flatnonzero(d26)[50]])
pert = rng_d.copy(); pert[k0] = 100.0
atr_p = pd.Series(pert).shift(1).rolling(20, min_periods=20).median().to_numpy()
atr_0 = pd.Series(rng_d).shift(1).rolling(20, min_periods=20).median().to_numpy()
win_half = [int(np.sum(np.array(half)[max(0, k - 20):k])) for k in idx]
OUT["1c_atr"] = dict(max_abs_diff_vs_independent=float(np.nanmax(diff)),
                     nan_atr_days_total=int(np.isnan(D["atr"]).sum()),
                     nan_atr_days_2026=int(np.isnan(D["atr"][d26]).sum()),
                     first_valid_date=str(D["dates"][np.flatnonzero(~np.isnan(D["atr"]))[0]].date()),
                     perturb_same_day_unchanged=bool(atr_p[k0] == atr_0[k0]),
                     perturb_next_day_changed=bool(atr_p[k0 + 1] != atr_0[k0 + 1]),
                     perturb_day21_unchanged=bool(atr_p[k0 + 21] == atr_0[k0 + 21]),
                     days_first_bar_not_0930=first_not_open, dup_sip_starts=int((np.diff(ns) == 0).sum()),
                     event_days_with_halfday_in_window=int(sum(1 for w in win_half if w > 0)))

# ═════════════════════════ 2. MATCHED NULL ═════════════════════════
month = (D["dates"].year - 2025) * 12 + D["dates"].month - 1
month = np.asarray(month)


def pool_bf(a):
    mem = np.flatnonzero(month == month[a])
    if len(mem) - 1 < 10:
        mem = np.r_[np.flatnonzero(month == month[a] - 1), mem]
    return mem[mem != a]


ext = {}
for m in np.unique(month):
    k = int(np.flatnonzero(month == m)[0])
    cnt = int((month == m).sum())
    if cnt - 1 < 10:
        ext[str(D["dates"][k].strftime("%Y-%m"))] = dict(days=cnt, pool=int(len(pool_bf(k)) + 1))
csv = pd.read_csv(ROOT / "results/events_primary.csv", parse_dates=["date"])
nb = dict(maxabs={}, own_included_differs=0, events=0, csv_maxrel={}, csv_rows_fresh=0, csv_rows_file=len(csv),
          pool_nonnan_min=10 ** 9, pool_nonnan_median=[], entry_not_sig_plus1=0, null_cells_nan=0, null_cells=0)
fresh_all = []
for d in S.D_GRID:
    ev = S.primary_events(D, d)
    df = S.outcomes(D, ev, vm=True)
    df["D"] = d
    fresh_all.append(df)
    nb["entry_not_sig_plus1"] += int((ev["j"] != ev["sig"] + 1).sum())
    for e, (a, j) in enumerate(zip(ev["day"], ev["j"])):
        pl = pool_bf(a)
        nb["events"] += 1
        vals = D["T"]["RC"][pl, j]
        nb["null_cells"] += len(vals); nb["null_cells_nan"] += int(np.isnan(vals).sum())
        nn = int((~np.isnan(vals)).sum())
        nb["pool_nonnan_min"] = min(nb["pool_nonnan_min"], nn); nb["pool_nonnan_median"].append(nn)
        for key in S.FIXED:
            v = D["T"][key][pl, j]
            bf = np.nanmean(v) if (~np.isnan(v)).any() else np.nan
            got = df["N_" + key].iloc[e]
            dlt = 0.0 if (np.isnan(bf) and np.isnan(got)) else abs(bf - got)
            nb["maxabs"][key] = max(nb["maxabs"].get(key, 0.0), dlt)
        incl = np.nanmean(D["T"]["RC"][np.r_[pl, a], j])
        nb["own_included_differs"] += int(not np.isclose(incl, df["N_RC"].iloc[e], atol=1e-14))
F = pd.concat(fresh_all, ignore_index=True)
nb["csv_rows_fresh"] = len(F)
for col in ("day", "j", "p0", "RC", "CONT", "UP3", "DN3", "RACE3", "N_RC", "N_CONT", "N_UP3", "N_RACE3",
            "V_RC", "HALF", "N_HALF", "FULL", "N_FULL"):
    a, b = F[col].to_numpy(float), csv[col].to_numpy(float)
    both = ~np.isnan(a) & ~np.isnan(b)
    nb["csv_maxrel"][col] = dict(maxrel=float(np.max(np.abs(a[both] - b[both]) / np.maximum(np.abs(a[both]), 1e-9))) if both.any() else None,
                                 nan_mismatch=int((np.isnan(a) != np.isnan(b)).sum()))
nb["pool_nonnan_median"] = float(np.median(nb["pool_nonnan_median"]))
F26 = F[np.asarray(S.in_period(F["date"], "2026"))]
nb["cont_ties_C_eq_P0_2026"] = dict(events=int(len(F26)), ties=int((F26["CONT"] == 0.5).sum()),
                                    note="code scores a tie 0.5; BRIEF §4 says 1[C<P0] (tie -> 0)")
nb["months_extended_with_prev"] = ext
# V_ brute force (sample)
vbad, vn = 0, 0
smp = rng.choice(len(F), 400, replace=False)
for i in smp:
    a, j = int(F["day"].iloc[i]), int(F["j"].iloc[i])
    pl = pool_bf(a)
    pl = pl[~np.isnan(D["T"]["RC"][pl, j])]
    if len(pl) < 5:
        continue
    rngv = np.array([(np.max(D["H"][x, :j][~np.isnan(D["H"][x, :j])]) - np.min(D["L"][x, :j][~np.isnan(D["L"][x, :j])])) / D["O"][x, 0]
                     if j > 0 else 0.0 for x in np.r_[pl, a]])
    pk = pl[np.argsort(np.abs(rngv[:-1] - rngv[-1]), kind="stable")[:5]]
    vn += 1
    vbad += int(not np.isclose(np.nanmean(D["T"]["RC"][pk, j]), F["V_RC"].iloc[i], atol=1e-12))
nb["vol_matched_bruteforce"] = dict(checked=vn, mismatches=vbad)
# independent first-passage check on random cells
bad = 0
for _ in range(3000):
    k = int(rng.integers(n)); j = int(rng.integers(NB))
    p = D["O"][k, j]
    if np.isnan(p):
        continue
    hh, ll = D["H"][k, j:], D["L"][k, j:]
    for x in S.XS:
        up = np.flatnonzero(hh >= p * (1 + x)); dn = np.flatnonzero(ll <= p * (1 - x))
        fu = j + up[0] if len(up) else NB + 1; fd = j + dn[0] if len(dn) else NB + 1
        bad += int(fu != D["FUP"][x][k, j]) + int(fd != D["FDN"][x][k, j])
nb["first_passage_bruteforce_mismatch"] = bad
OUT["2_null"] = nb

# 2b auction pseudo-bar: how many UP/DN/RACE outcomes are decided only by bar 390, and effect sensitivity
G = copy_dict(D)
G["H"][:, NB] = np.nan; G["L"][:, NB] = np.nan          # keep O/C (closing price) so RC unchanged
S.finish(G)
auc = {}
for d in S.D_GRID:
    ev = S.primary_events(D, d)
    eg = S.primary_events(G, d)
    same = evmap(ev) == evmap(eg)
    a, j = ev["day"], ev["j"]
    s26 = d26[a]
    fo, fg = S.outcomes(D, ev), S.outcomes(G, eg)
    row = dict(events_identical=same, n2026=int(s26.sum()),
               up3_only_at_auction=int((D["FUP"][0.03][a, j] == NB)[s26].sum()),
               dn3_only_at_auction=int((D["FDN"][0.03][a, j] == NB)[s26].sum()))
    for key in ("UP3", "DN3", "RACE3"):
        e1 = (fo[key] - fo["N_" + key])[s26].mean()
        e2 = (fg[key] - fg["N_" + key])[s26].mean()
        row[key + "_eff_with_auction"] = float(e1); row[key + "_eff_without"] = float(e2)
    auc[f"{d*100:g}"] = row
closing = D["O"][:, NB]; last = D["C"][:, NB - 1]
auc["auction_vs_1559close_abs_pct_median"] = float(np.nanmedian(np.abs(closing / last - 1)) * 100)
auc["auction_vs_1559close_abs_pct_p95"] = float(np.nanpercentile(np.abs(closing / last - 1), 95) * 100)
auc["share_cells_UP3_first_at_auction"] = float((D["FUP"][0.03][:, :NB] == NB).sum() / (D["FUP"][0.03][:, :NB] <= NB).sum())
OUT["2b_auction_bar"] = auc

# 2c touch trigger base mismatch: event base = touch price in bar i, null base = open of bar i+1
tb = {}
for d in S.D_GRID:
    ev = S.primary_events(D, d, trig="touch")
    s = d26[ev["day"]]
    resid = D["O"][ev["day"], ev["j"]] / ev["p0"] - 1
    tb[f"{d*100:g}"] = dict(n2026=int(s.sum()), mean_touch_to_next_open_pct=float(resid[s].mean() * 100),
                            gap_open_below_line=int((D["O"][ev["day"], ev["sig"]] < ev["p0"] + 1e-12)[s].sum()))
OUT["2c_touch_base"] = tb

# ═════════════════════════ 3. TRADE FILLS / MIDNIGHT ═════════════════════════
def fake_day(mods, auction=100.0):
    G = dict(dates=pd.to_datetime(["2026-03-02"]), O=np.full((1, NB + 1), 100.0), H=np.full((1, NB + 1), 100.0),
             L=np.full((1, NB + 1), 100.0), C=np.full((1, NB + 1), 100.0), atr=np.array([0.05]), m_mid=np.array([30]))
    for (X, m), v in mods.items():
        G[X][0, m] = v
    for X in "OHLC":
        G[X][0, NB] = auction
    S.finish(G)
    return G


ev1 = dict(day=np.array([0]), j=np.array([0]))
cases = {}
G = fake_day({("H", 10): 104.0, ("L", 10): 96.0})
cases["same_bar_both_buy_B3"] = float(S.trade_returns(G, ev1, "buy", 0.03)[0])
cases["same_bar_both_sell_B3"] = float(S.trade_returns(G, ev1, "sell", 0.03)[0])
G = fake_day({("O", 10): 105.0, ("H", 10): 106.0, ("L", 10): 104.5, ("C", 10): 105.0})
cases["tp_gap_up_buy_B3"] = float(S.trade_returns(G, ev1, "buy", 0.03)[0])
cases["stop_gap_up_sell_B3"] = float(S.trade_returns(G, ev1, "sell", 0.03)[0])
G = fake_day({("O", 10): 95.0, ("H", 10): 95.5, ("L", 10): 94.0, ("C", 10): 95.0})
cases["stop_gap_down_buy_B3"] = float(S.trade_returns(G, ev1, "buy", 0.03)[0])
cases["tp_gap_down_sell_B3"] = float(S.trade_returns(G, ev1, "sell", 0.03)[0])
G = fake_day({}, auction=104.0)
cases["tp_only_at_auction_buy_B3"] = float(S.trade_returns(G, ev1, "buy", 0.03)[0])
cases["cost_close_buy_0.001"] = float(S.trade_returns(G, ev1, "buy", "close", 0.001)[0])
OUT["3a_fill_unit_cases"] = dict(cases=cases, expect=dict(
    same_bar_both_buy_B3=-0.03, same_bar_both_sell_B3=-0.03, tp_gap_up_buy_B3="code 0.05 (open); resting limit would get 0.03",
    stop_gap_up_sell_B3=-0.05, stop_gap_down_buy_B3=-0.05, tp_gap_down_sell_B3="code 0.05; resting limit 0.03",
    tp_only_at_auction_buy_B3=0.04, cost_close_buy_0_001=0.04 - 0.002))


def alt_returns(D, ev, side, x):
    """TP filled at the level (resting limit) unless first touch is the closing auction (then auction price)."""
    O = D["O"]; day, j = ev["day"], ev["j"]; p0 = O[day, j]; c = D["close"][day]
    fu, fd = D["FUP"][x][day, j], D["FDN"][x][day, j]
    out = np.empty(len(day))
    for e in range(len(day)):
        a, b = fu[e], fd[e]
        if side == "buy":
            if b <= NB and b <= a:
                px = min(O[day[e], b], p0[e] * (1 - x))
            elif a <= NB:
                px = p0[e] * (1 + x) if a < NB else O[day[e], a]
            else:
                px = c[e]
            out[e] = px / p0[e] - 1
        else:
            if a <= NB and a <= b:
                px = max(O[day[e], a], p0[e] * (1 + x))
            elif b <= NB:
                px = p0[e] * (1 - x) if b < NB else O[day[e], b]
            else:
                px = c[e]
            out[e] = -(px / p0[e] - 1)
    return out


R = np.load(ROOT / "results/grid_2026.npy")
days26 = np.flatnonzero(d26)
posd = {d: i for i, d in enumerate(days26)}
names, R_alt, nev, cost_ok, MASKS = [], [], [], True, []
gap = dict(tp_gap_fills=0, tp_fills=0, tp_excess_sum=0.0, stop_gap_fills=0, stop_fills=0, stop_excess_sum=0.0,
           same_bar_both=0, bracket_trades=0)
for r in S.ref_list():
    for u in S.U_GRID:
        for t in S.T_GRID:
            ev = S.detect(D, ref=r[0], d=r[1] or 0, u=u, t=t, k=r[2])
            keep = np.isin(ev["day"], days26)
            ev = {kk: v[keep] for kk, v in ev.items()}
            rows = np.array([posd[d] for d in ev["day"]], int)
            for side in S.SIDES:
                for ex in S.EXITS:
                    nm = f"{S.ref_name(r)}|U{u*100:g}|{t}|{side}|{ex if ex == 'close' else 'B' + format(ex*100, 'g')}"
                    names.append(nm); nev.append(len(rows))
                    mk = np.zeros(len(days26), bool); mk[rows] = True; MASKS.append(mk)
                    col = np.zeros(len(days26))
                    if ex == "close":
                        col[rows] = S.trade_returns(D, ev, side, ex)
                    else:
                        col[rows] = alt_returns(D, ev, side, ex)
                        base = S.trade_returns(D, ev, side, ex)
                        if len(rows):
                            c1 = S.trade_returns(D, ev, side, ex, 0.001)
                            cost_ok &= bool(np.allclose(c1 - base, -0.002, atol=1e-15))
                            dj, jj = ev["day"], ev["j"]; p0 = D["O"][dj, jj]
                            fu, fd = D["FUP"][ex][dj, jj], D["FDN"][ex][dj, jj]
                            gap["bracket_trades"] += len(rows)
                            gap["same_bar_both"] += int(((fu == fd) & (fu <= NB)).sum())
                            tpb = (fu < fd) if side == "buy" else (fd < fu)
                            tpbar = fu if side == "buy" else fd
                            stb = ~tpb & (np.minimum(fu, fd) <= NB)
                            stbar = fd if side == "buy" else fu
                            o_tp = D["O"][dj, np.minimum(tpbar, NB)]
                            lvl_tp = p0 * (1 + ex) if side == "buy" else p0 * (1 - ex)
                            gtp = tpb & (tpbar < NB) & ((o_tp > lvl_tp) if side == "buy" else (o_tp < lvl_tp))
                            gap["tp_fills"] += int((tpb & (tpbar <= NB)).sum()); gap["tp_gap_fills"] += int(gtp.sum())
                            gap["tp_excess_sum"] += float((base - col[rows])[gtp].sum())
                            o_st = D["O"][dj, np.minimum(stbar, NB)]
                            lvl_st = p0 * (1 - ex) if side == "buy" else p0 * (1 + ex)
                            gst = stb & ((o_st < lvl_st) if side == "buy" else (o_st > lvl_st))
                            gap["stop_fills"] += int(stb.sum()); gap["stop_gap_fills"] += int(gst.sum())
                            ex_st = (o_st / lvl_st - 1) if side == "buy" else -(o_st / lvl_st - 1)
                            gap["stop_excess_sum"] += float(ex_st[gst].sum())
                    R_alt.append(col)
R_alt = np.column_stack(R_alt)
nev = np.array(nev)
sc = np.array([S.score(R[:, c]) for c in range(R.shape[1])])
sc_alt = np.array([S.score(R_alt[:, c]) for c in range(R_alt.shape[1])])
ch, ch_alt = int(np.argmax(sc)), int(np.argmax(sc_alt))
top_code, top_alt = set(np.argsort(-sc)[:20]), set(np.argsort(-sc_alt)[:20])
gap.update(cost_minus_nocost_equals_2x_cost=cost_ok,
           chosen_code=names[ch], chosen_code_total=float(np.prod(1 + R[:, ch]) - 1),
           chosen_code_total_with_tp_at_level=float(np.prod(1 + R_alt[:, ch]) - 1),
           chosen_with_tp_at_level=names[ch_alt], top20_overlap=len(top_code & top_alt))
OUT["3b_fill_bias_grid2026"] = gap

# zero-return trades silently dropped by `r != 0`
nz = (R != 0).sum(0)
OUT["3c_zero_return_trades"] = dict(events_total=int(nev.sum()), nonzero_total=int(nz.sum()),
                                    dropped_as_zero=int(nev.sum() - nz.sum()),
                                    configs_live_by_nonzero=int((nz >= 5).sum()), configs_live_by_events=int((nev >= 5).sum()),
                                    configs_with_any_dropped=int((nev != nz).sum()))
MASKS = np.column_stack(MASKS)


def score_incl(c, floor=0.01):
    r = R[MASKS[:, c], c]
    return -np.inf if len(r) < 5 else r.mean() / max(r.std(ddof=1), floor) * np.sqrt(len(r))


sc_in = np.array([score_incl(c) for c in range(2000)])
OUT["3c_zero_return_trades"].update(chosen_if_zero_trades_counted=names[int(np.argmax(sc_in))],
                                    top20_overlap_if_counted=len(set(np.argsort(-sc)[:20]) & set(np.argsort(-sc_in)[:20])))
# auction fallback days (no bar starting at the close time)
fb = 0
for k in range(n):
    cl_ns = D["open_ns"][k] + NB * S.NS_MIN
    q = np.searchsorted(ns, cl_ns)
    fb += int(not (q < len(ns) and ns[q] == cl_ns))
OUT["2b_auction_bar"]["days_without_1600_bar_fallback"] = fb
# latent intrabar use of bar i's high in touch mode (U and first60 use HM[i]/HT[i])
lat = {}
for d in (0.03, 0.05, 0.08):
    for u, t in ((0.03, "any"), (0.0, "first60")):
        ev = S.detect(D, d=d, u=u, t=t, trig="touch")
        i_ = ev["sig"]; a_ = ev["day"]
        prevHM = np.where(i_ > 0, D["HM"][a_, np.maximum(i_ - 1, 0)], D["O"][a_, 0])
        prevHT = np.where(i_ > 0, D["HT"][a_, np.maximum(i_ - 1, 0)], 0)
        dep = (prevHM / D["O"][a_, 0] - 1 < u - 1e-12) if u > 0 else np.zeros(len(a_), bool)
        if t == "first60":
            dep |= (D["HT"][a_, i_] < 60) & (prevHT >= 60)
        lat[f"D{d*100:g}_U{u*100:g}_{t}"] = dict(events=int(len(a_)), qualify_only_via_bar_i_high=int(dep.sum()))
OUT["1d_touch_intrabar_latent"] = dict(cases=lat, used_in_study=False,
                                       note="study.py runs touch only with u=0,t=any (primary J6), where HM/O-1>=0 is vacuous")

# midnight stop
from zoneinfo import ZoneInfo  # noqa: E402
off = [pd.Timestamp(int(x), tz="UTC").tz_convert(ZoneInfo("America/New_York")).utcoffset().total_seconds() / 3600
       for x in D["open_ns"]]
exp = np.where(np.array(off) == -4, 90, 30)
mid = dict(m_mid_mismatch_vs_zoneinfo=int((exp != D["m_mid"]).sum()))
dst_days = {}
for dstr in ("2025-03-07", "2025-03-10", "2025-10-31", "2025-11-03", "2026-03-06", "2026-03-09", "2026-10-30", "2026-11-02"):
    w = np.flatnonzero(D["dates"] == pd.Timestamp(dstr))
    if len(w):
        dst_days[dstr] = int(D["m_mid"][w[0]])
mid["dst_edges"] = dst_days
mj = json.loads((ROOT / "results/main.json").read_text(encoding="utf-8"))["midnight_stop"]
per = {}
for d in S.D_GRID:
    rows = []
    for k in range(n):
        mm = int(D["m_mid"][k]); j = D["nxt"][k, mm]
        if j < 0:
            continue
        lvl = D["HM"][k, mm - 1] * (1 - d)
        code_ex = bool((D["C"][k, :mm] <= lvl).any() or D["O"][k, j] <= lvl)
        lit_ex = bool(D["C"][k, mm - 1] <= lvl or D["O"][k, j] <= lvl)
        # 'manual share' reading: a primary close-trigger event (running high) fired before midnight
        man_ex = bool((D["C"][k, :mm] <= D["HM"][k, :mm] * (1 - d)).any() or D["O"][k, j] <= lvl)
        pm = D["O"][k, j]
        hit = np.flatnonzero(D["L"][k, j:NB + 1] <= lvl)
        hold = D["close"][k] / pm - 1
        stop = min(D["O"][k, j + hit[0]], lvl) / pm - 1 if len(hit) else hold
        rows.append(dict(k=k, y26=bool(d26[k]), code_ex=code_ex, lit_ex=lit_ex, man_ex=man_ex, hit=bool(len(hit)),
                         auction_only=bool(len(hit) and j + hit[0] == NB), hold=hold, diff=stop - hold,
                         week=D["week"][k]))
    df = pd.DataFrame(rows)
    x = df[df.y26]
    c_in, l_in = x[~x.code_ex], x[~x.lit_ex]
    only_lit = x[x.code_ex & ~x.lit_ex]
    b_l = S.boot(l_in[l_in.hit]["diff"], l_in[l_in.hit]["week"], 1)
    per[f"{d*100:g}"] = dict(
        days_code=int(len(c_in)), days_code_mainjson=mj[f"{d*100:g}"]["2026"]["days"],
        hits_code=int(c_in.hit.sum()), hits_mainjson=mj[f"{d*100:g}"]["2026"]["hits"],
        auction_only_hits=int(c_in.auction_only.sum()),
        diff_mean_hit_code=float(c_in[c_in.hit]["diff"].mean()) if c_in.hit.any() else None,
        diff_mean_hit_mainjson=mj[f"{d*100:g}"]["2026"]["diff_mean_hit"],
        days_literal=int(len(l_in)), hits_literal=int(l_in.hit.sum()),
        diff_mean_hit_literal=b_l["mean"], lit_lo=b_l["lo"], lit_hi=b_l["hi"],
        days_manual_event_rule=int((~x.man_ex).sum()), hits_manual_event_rule=int((~x.man_ex & x.hit).sum()),
        diff_mean_hit_manual_event_rule=float(x[~x.man_ex & x.hit]["diff"].mean()) if (~x.man_ex & x.hit).any() else None,
        excluded_by_code_not_literal=int(len(only_lit)),
        their_hold_mean_pct=float(only_lit.hold.mean() * 100) if len(only_lit) else None)
mid["by_D_2026"] = per
OUT["3d_midnight_stop"] = mid

# ═════════════════════════ 4. BOOT / HOLM / JUDGE ═════════════════════════
b4 = {}
# boot replication by loop
x = F[(F.D == 0.05) & S.in_period(F["date"], "2026")]
eff = (x["RC"] - x["N_RC"]).to_numpy(); wk = x["week"].to_numpy()
ref_b = S.boot(eff, wk, 123, B=3000)
u_, inv = np.unique(wk, return_inverse=True)
g = np.random.default_rng(123); idxs = g.integers(0, len(u_), (3000, len(u_)))
ms = np.array([sum(eff[inv == q].sum() for q in row) / sum((inv == q).sum() for q in row) for row in idxs])
b4["boot_replicated"] = bool(np.isclose(np.quantile(ms, .025), ref_b["lo"]) and
                             np.isclose(2 * min((ms <= 0).mean(), (ms >= 0).mean()), ref_b["p"]))
b4["p_resolution"] = "2/B = 0.0004; p=0 possible when no resample crosses 0"
# size under a week-sign-flip null
size = {}
for d in (0.03, 0.05, 0.07, 0.10):
    x = F[(F.D == d) & S.in_period(F["date"], "2026")]
    e = (x["RC"] - x["N_RC"]).to_numpy(); w = x["week"].to_numpy()
    ok = ~np.isnan(e); e, w = e[ok] - e[ok].mean(), w[ok]
    uw, iv = np.unique(w, return_inverse=True)
    g = np.random.default_rng(int(d * 1000))
    ps = []
    for rep in range(400):
        sg = g.choice([-1.0, 1.0], len(uw))[iv]
        ps.append(S.boot(e * sg, w, rep, B=2000)["p"])
    ps = np.array(ps)
    size[f"{d*100:g}"] = dict(n=int(len(e)), weeks=int(len(uw)), reject05=float((ps < 0.05).mean()),
                              reject005=float((ps < 0.005).mean()))
b4["size_signflip_400"] = size
# week vs month clusters (null pools are shared within a month -> cross-week dependence)
cl = {}
mid_month = np.asarray(F["date"].dt.year * 100 + F["date"].dt.month)
for d in S.D_GRID:
    sel = (F.D == d).to_numpy() & np.asarray(S.in_period(F["date"], "2026"))
    e = (F["RC"] - F["N_RC"]).to_numpy()[sel]
    bw = S.boot(e, F["week"].to_numpy()[sel], S.seed_of("P|HIGH_" + f"{d*100:g}", "2026", "RC", "N_"))
    bm = S.boot(e, mid_month[sel], 99)
    cl[f"{d*100:g}"] = dict(week_ci=[bw["lo"], bw["hi"]], week_p=bw["p"], month_ci=[bm["lo"], bm["hi"]], month_p=bm["p"],
                            width_ratio_month_over_week=(bm["hi"] - bm["lo"]) / (bw["hi"] - bw["lo"]))
b4["cluster_week_vs_month"] = cl


def holm_bf(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj


hb = 0
g = np.random.default_rng(5)
for _ in range(2000):
    p = g.uniform(0, 0.2, int(g.integers(2, 15)))
    hb += int(not np.allclose(S.holm(p), holm_bf(p)))
b4["holm_mismatch_2000_random"] = hb
b4["holm_nan_behaviour"] = js(list(S.holm([0.01, np.nan, 0.03])))
try:
    from statsmodels.stats.multitest import multipletests
    p = g.uniform(0, 0.1, 10)
    b4["holm_vs_statsmodels"] = bool(np.allclose(multipletests(p, method="holm")[1], S.holm(p)))
except Exception as ex:  # noqa: BLE001
    b4["holm_vs_statsmodels"] = f"statsmodels unavailable: {type(ex).__name__}"

# judge re-derivation from summary.csv (my own reading of BRIEF §6)
Sm = pd.read_csv(ROOT / "results/summary.csv")
J = mj_all = json.loads((ROOT / "results/main.json").read_text(encoding="utf-8"))["judge"]
rw = json.loads((ROOT / "results/rw_null.json").read_text(encoding="utf-8"))["res"]


def g1(tag, per, key):
    r = Sm[(Sm.tag == tag) & (Sm.period == per) & (Sm.outcome == key)]
    return r.iloc[0]


ps = [g1(f"P|HIGH_{d*100:g}", "2026", "RC")["p"] for d in S.D_GRID]
adj = holm_bf(ps)
jd, mism, j4alt = {}, [], {}
for i, d in enumerate(S.D_GRID):
    tg = f"P|HIGH_{d*100:g}"; dk = f"{d*100:g}"
    rc, ct, r3 = g1(tg, "2026", "RC"), g1(tg, "2026", "CONT"), g1(tg, "2026", "RACE3")
    rob = [g1(f"{tg}|{v}", "2026", "RC")["effect"] for v in ("touch", "delay2", "delay5", "VM")]
    mine = dict(J1=bool(rc.effect < 0 and rc.hi < 0 and adj[i] < 0.05 and ct.effect > 0),
                J2=bool(g1(tg, "H1", "RC").effect < 0 and g1(tg, "H2", "RC").effect < 0),
                J3=bool(g1(tg, "Q4", "RC").effect < 0),
                J4=bool(r3.event < 0.5 and r3.effect < 0),
                J6=bool(all(v < 0 for v in rob)))
    rr = rw[dk]["RC"]
    mine["J5"] = bool(rr["unbiased"] and rr["pct_real"] < 0.05)
    up5 = bool(rr["unbiased"] and rr["pct_real"] > 0.95)
    for kk in ("J1", "J2", "J3", "J4", "J6"):
        if mine[kk] != J[dk]["down"][kk]:
            mism.append(f"{dk}:{kk}")
    j4alt[dk] = dict(event=float(r3.event), null=float(r3.null), effect=float(r3.effect),
                     sign_agree=bool((r3.event - r3.null < 0) == (r3.effect < 0)))
    jd[dk] = dict(down=mine, all_down=all(mine.values()), up_J5=up5,
                  all_up=bool(all(J[dk]["up"].values()) and up5), rw_unbiased=rr["unbiased"], rw_pct_real=rr["pct_real"])
thr_down = [k for k, v in jd.items() if v["all_down"]]
b4["judge_rederived"] = jd
b4["judge_mismatch_vs_mainjson"] = mism
b4["J4_effect_vs_meandiff"] = j4alt
b4["threshold_down"] = thr_down or "none"
b4["threshold_up"] = [k for k, v in jd.items() if v["all_up"]] or "none"
OUT["4_stats"] = b4

# ═════════════════════════ 5. TRADING GRID NAMES / PBO ═════════════════════════
g5 = dict(shape=list(R.shape), names_unique=len(set(names)) == len(names) == 2000)
# recompute random columns from parsed names (independent of loop order)
mism_cols, maxdiff = 0, 0.0
for c in rng.choice(2000, 80, replace=False):
    nm = names[c]
    refp, up_, tp_, side, exs = nm.split("|")
    refk, rest = refp.split("_")
    k = float(rest[1:]) if rest.startswith("k") else None
    d = 0 if k is not None else min(S.D_GRID, key=lambda z: abs(z - float(rest) / 100))
    u = min(S.U_GRID, key=lambda z: abs(z - float(up_[1:]) / 100))
    ex = "close" if exs == "close" else min(S.XS, key=lambda z: abs(z - float(exs[1:]) / 100))
    ev = S.detect(D, ref=refk, d=d, u=u, t=tp_, k=k)
    keep = np.isin(ev["day"], days26)
    ev = {kk: v[keep] for kk, v in ev.items()}
    col = np.zeros(len(days26))
    col[[posd[x] for x in ev["day"]]] = S.trade_returns(D, ev, side, ex)
    dmax = float(np.max(np.abs(col - R[:, c])))
    maxdiff = max(maxdiff, dmax); mism_cols += int(dmax > 1e-12)
g5["recomputed_cols"] = 80; g5["recomputed_mismatch"] = mism_cols; g5["recomputed_maxdiff"] = maxdiff
g5["chosen_by_score"] = names[ch]
g5["chosen_mainjson"] = json.loads((ROOT / "results/main.json").read_text(encoding="utf-8"))["overfit"]["chosen"]
from gbrc import overfit  # noqa: E402
variants = {}
for lab, mask in (("code_nonzero>=5", nz >= 5), ("events>=5", nev >= 5), ("nonzero>=1", nz >= 1),
                  ("all_2000", np.ones(2000, bool))):
    cols = np.flatnonzero(mask)
    Rl = R[:, cols]
    chl = int(np.flatnonzero(cols == ch)[0])
    p = overfit.cscv_pbo(Rl, 8)
    eff_n = overfit.effective_trials(Rl)
    ds = overfit.deflated_sharpe(Rl[:, chl], overfit._metric(Rl, "sharpe"), eff_n)
    variants[lab] = dict(configs=int(len(cols)), pbo=p["pbo"], median_oos_pct=p["median_oos_percentile"],
                         eff_trials=eff_n, all_zero_cols=int((np.abs(Rl).sum(0) == 0).sum()),
                         dsr=ds["dsr"], sr=ds["sr"], sr0=ds["sr0"])
# effective trials with all-zero columns removed (effective_trials counts each zero column as a new trial)
g5["pbo_variants"] = variants
g5["note"] = ("effective_trials() normalises zero-variance columns to 0 vectors, so each all-zero column passes the "
              "correlation test and is counted as a separate trial; the >=5 filter avoids that")
OUT["5_grid"] = g5

OUT["runtime_s"] = round(time.time() - T0, 1)
(HERE / "audit.json").write_text(json.dumps(js(OUT), ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(js(OUT), ensure_ascii=False, indent=1)[:20000])
