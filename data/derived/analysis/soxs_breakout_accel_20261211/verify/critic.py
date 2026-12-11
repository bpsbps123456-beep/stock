"""Adversarial critic of soxs_breakout_accel_20261211 conclusions (a)-(f). Jul-Dec 2026 only.

py data/derived/analysis/soxs_breakout_accel_20261211/verify/critic.py   -> verify/critic.json
Does not modify code/ or results/. Imports code/breakout.py as B.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))
import breakout as B  # noqa: E402

A, S, NB = B.A, B.S, B.NB
OUT = HERE / "critic.json"
RNG_B = 20000
BOOT = 5000
A_CELLS = [c for c in B.cells() if c[0] == "A"]
ALL_CELLS = B.cells()


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(round(float(x), 6))


# ───────────────────────── shared tables ─────────────────────────

def null_table(D, key):
    """Same-month-other-days same-minute mean (exactly what A.outcomes builds per event), full (n, NB) table."""
    T, Ssum = D["T"][key], D["S"][key]
    N = np.full(T.shape, np.nan)
    for k in range(D["n"]):
        s, c = Ssum[int(D["month"][k])]
        own = T[k]
        has = ~np.isnan(own)
        s2, c2 = s - np.where(has, own, 0.0), c - has
        N[k] = np.where(c2 > 0, s2 / np.where(c2 > 0, c2, 1), np.nan)
    return N


def per_of(dates):
    d = pd.DatetimeIndex(dates)
    return np.where(d >= pd.Timestamp("2026-10-01"), "Q4", "A")


def cell_events(D, cell, N30):
    ev = B.detect(D, cell)
    F30 = D["T"]["F30"][ev["day"], ev["j"]]
    exc = F30 - N30[ev["day"], ev["j"]]
    return dict(ev=ev, F30=F30, exc=exc, week=D["week"][ev["day"]], per=per_of(D["dates"][ev["day"]]))


# ───────────────────────── sign-flip machinery ─────────────────────────

def week_matrix(series, weeks_all):
    """series: list of (weeks, values). Returns W (C x nW) week sums and n (C,) counts (NaN dropped)."""
    widx = {w: i for i, w in enumerate(weeks_all)}
    W = np.zeros((len(series), len(weeks_all)))
    n = np.zeros(len(series))
    for c, (wk, v) in enumerate(series):
        v = np.asarray(v, float)
        ok = ~np.isnan(v)
        np.add.at(W[c], np.array([widx[x] for x in np.asarray(wk)[ok]], int), v[ok])
        n[c] = ok.sum()
    return W, n


def signflip_1(v, wk, seed, B_=RNG_B):
    v = np.asarray(v, float)
    ok = ~np.isnan(v)
    v, wk = v[ok], np.asarray(wk)[ok]
    _, inv = np.unique(wk, return_inverse=True)
    s = np.bincount(inv, v)
    rng = np.random.default_rng(seed)
    sg = rng.choice([-1.0, 1.0], size=(B_, len(s)))
    nul = sg @ s
    return dict(n=int(len(v)), weeks=int(len(s)), mean=float(v.mean()),
                p2=float(((np.abs(nul) >= abs(s.sum()) - 1e-15).sum() + 1) / (B_ + 1)),
                p1=float(((nul >= s.sum() - 1e-15).sum() + 1) / (B_ + 1)),
                weeks_pos=int((s > 0).sum()), weeks_neg=int((s < 0).sum()))


def week_boot_mean(v, wk, seed, B_=BOOT):
    v = np.asarray(v, float)
    ok = ~np.isnan(v)
    v, wk = v[ok], np.asarray(wk)[ok]
    u, inv = np.unique(wk, return_inverse=True)
    s, c = np.bincount(inv, v), np.bincount(inv)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), (B_, len(u)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


# ───────────────────────── (b) family-level test ─────────────────────────

def family_test(D, EV, N30):
    out = {}
    h2w = np.unique(D["week"][D["dates"] >= B.START])
    names = [B.cname(c) for c in ALL_CELLS]
    an = [B.cname(c) for c in A_CELLS]
    rng = np.random.default_rng(S.seed_of("critic-family"))
    sg = rng.choice([-1.0, 1.0], size=(RNG_B, len(h2w)))
    # 1) mean of the 8 A-cell means, one shared sign per week (respects overlap)
    W, n = week_matrix([(EV[x]["week"], EV[x]["exc"]) for x in an], h2w)
    a = (W / n[:, None]).mean(0)
    obs = a.sum()
    nul = sg @ a
    out["avg_of_8_A_cell_means"] = dict(
        effect=float(obs), p2=float(((np.abs(nul) >= abs(obs) - 1e-15).sum() + 1) / (RNG_B + 1)),
        p1=float(((nul >= obs - 1e-15).sum() + 1) / (RNG_B + 1)),
        note="test statistic = average over 8 A cells of mean(F30-N_F30); same random sign per ISO week for every cell")
    # 2) overlap between nested A cells
    keys = {x: set(zip(EV[x]["ev"]["day"].tolist(), EV[x]["ev"]["j"].tolist())) for x in an}
    days = {x: set(EV[x]["ev"]["day"].tolist()) for x in an}
    ov = {}
    for x in an:
        ov[x] = dict(n=len(keys[x]), share_same_entry_in_other_cells_mean=float(np.mean(
            [len(keys[x] & keys[y]) / len(keys[x]) for y in an if y != x])),
            share_same_day_in_other_cells_mean=float(np.mean([len(days[x] & days[y]) / len(days[x]) for y in an if y != x])))
    uni_e = set().union(*keys.values())
    uni_d = set().union(*days.values())
    out["overlap"] = dict(per_cell=ov, total_events=int(sum(len(keys[x]) for x in an)),
                          distinct_entries=len(uni_e), distinct_days=len(uni_d))
    # 3) union of days: per day mean excess over A cells that fired; and distinct (day, j) entries
    rows = []
    for x in an:
        for k, j, e in zip(EV[x]["ev"]["day"], EV[x]["ev"]["j"], EV[x]["exc"]):
            rows.append((x, int(k), int(j), float(e)))
    R = pd.DataFrame(rows, columns=["cell", "day", "j", "exc"])
    perday = R.groupby("day")["exc"].mean()
    dd = perday.index.to_numpy()
    wk = D["week"][dd]
    sf = signflip_1(perday.to_numpy(), wk, S.seed_of("critic-union"))
    sf["ci95_weekboot"] = week_boot_mean(perday.to_numpy(), wk, S.seed_of("critic-union-b"))
    v = perday.to_numpy()
    sf["median"] = float(np.median(v))
    lo, hi = np.quantile(v, [.05, .95])
    sf["trimmed5_mean"] = float(v[(v >= lo) & (v <= hi)].mean())
    # leave-one-week-out
    uw = np.unique(wk)
    lowo = [float(v[wk != w].mean()) for w in uw]
    sf["leave_one_week_out_min_max"] = [min(lowo), max(lowo)]
    pr = per_of(D["dates"][dd])
    sf["by_period"] = {p: signflip_1(v[pr == p], wk[pr == p], S.seed_of("critic-union", p)) for p in ("A", "Q4")}
    out["union_days_mean_over_cells"] = sf
    ent = R.groupby(["day", "j"])["exc"].first().reset_index()
    sfe = signflip_1(ent["exc"].to_numpy(), D["week"][ent["day"].to_numpy()], S.seed_of("critic-entries"))
    out["distinct_entries"] = sfe
    # 4) Westfall-Young max-T over all 14 cells (self-normalised week-sum stat, shared signs)
    W14, n14 = week_matrix([(EV[x]["week"], EV[x]["exc"]) for x in names], h2w)
    den = np.sqrt((W14 ** 2).sum(1))
    t_obs = W14.sum(1) / den
    tn = (sg @ W14.T) / den
    mx = np.abs(tn).max(1)
    out["westfall_young_14"] = {nm: dict(t=float(t_obs[c]),
                                         p_raw=float(((np.abs(tn[:, c]) >= abs(t_obs[c]) - 1e-12).sum() + 1) / (RNG_B + 1)),
                                         p_wy=float(((mx >= abs(t_obs[c]) - 1e-12).sum() + 1) / (RNG_B + 1)))
                                for c, nm in enumerate(names)}
    # 5) 'all 8 A cells positive in both Jul-Sep and Oct-Dec' under the joint null
    WA, nA = week_matrix([(EV[x]["week"][EV[x]["per"] == "A"], EV[x]["exc"][EV[x]["per"] == "A"]) for x in an], h2w)
    WQ, nQ = week_matrix([(EV[x]["week"][EV[x]["per"] == "Q4"], EV[x]["exc"][EV[x]["per"] == "Q4"]) for x in an], h2w)
    obsA, obsQ = (WA.sum(1) / nA > 0), (WQ.sum(1) / nQ > 0)
    nullA = (sg @ WA.T) > 0
    nullQ = (sg @ WQ.T) > 0
    all16 = (nullA.all(1) & nullQ.all(1))
    all8h2 = ((sg @ W.T) > 0).all(1)
    out["consistency_under_joint_null"] = dict(
        observed_all16_positive=bool(obsA.all() and obsQ.all()),
        p_all16_positive=float((all16.sum() + 1) / (RNG_B + 1)),
        p_all8_H2_positive=float((all8h2.sum() + 1) / (RNG_B + 1)),
        p_all8_H2_same_sign=float((((sg @ W.T) > 0).all(1) | ((sg @ W.T) < 0).all(1)).mean()),
        note="share of joint week sign-flips where all 8 A cells are >0 in BOTH halves (one-sided); "
             "independent-cell intuition would give 0.5^16=1.5e-5")
    return out, R


# ───────────────────────── (b) generic-rebound controls ─────────────────────────

def crash_bars(D, d):
    k0 = np.full(D["n"], 10 ** 6)
    for k in range(D["n"]):
        x = B.crash_bar(D, k, d)
        if x is not None:
            k0[k] = x
    return k0


def rebound_runmax(D, k, k0):
    """R(t)=C_t/runmin(L[k0..t])-1 from k0; running max for first-crossing lookup."""
    lo = np.where(np.isnan(D["L"][k, k0:NB]), np.inf, D["L"][k, k0:NB])
    lm = np.minimum.accumulate(lo)
    c = D["C"][k, k0:NB]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(np.isnan(c), -np.inf, c / lm - 1)
    return np.maximum.accumulate(r)


def generic_controls(D, EV, N30):
    """(i) crash-day same-minute null; (ii) rebound-level-matched first-crossing control on other crash days."""
    out = {}
    h2 = np.flatnonzero(D["dates"] >= B.START)
    T30 = D["T"]["F30"]
    X30 = T30 - N30
    for d in B.D_GRID:
        k0 = crash_bars(D, d)
        rm = {k: rebound_runmax(D, k, int(k0[k])) for k in h2 if k0[k] < NB}
        out[f"_k0_{d}"] = k0
        out[f"_rm_{d}"] = rm
    res, rows = {}, []
    for cell in A_CELLS:
        nm = B.cname(cell)
        d = cell[1]
        k0, rm = out[f"_k0_{d}"], out[f"_rm_{d}"]
        e = EV[nm]
        ev = e["ev"]
        n2, rho, c3, c3x, c3m, ncon, ncr = [], [], [], [], [], [], []
        for k, i, j in zip(ev["day"], ev["sig"], ev["j"]):
            pool = D["pools"][int(D["month"][k])]
            pool = pool[(pool != k) & (k0[pool] <= i) & ~np.isnan(T30[pool, j])]
            n2.append(T30[pool, j].mean() if len(pool) else np.nan)
            ncr.append(len(pool))
            low = np.nanmin(D["L"][k, k0[k]:i + 1])
            rh = D["C"][k, i] / low - 1
            rho.append(rh)
            ex_all, ex_nobo, ex_month = [], [], []
            mpool = set(D["pools"][int(D["month"][k])].tolist())
            for kk, rr in rm.items():
                if kk == k:
                    continue
                t = int(np.searchsorted(rr, rh, side="left"))
                if t >= len(rr):
                    continue
                t = int(k0[kk]) + t
                if t + 1 >= NB:
                    continue
                jj = D["nxt"][kk, t + 1]
                if jj < 0 or np.isnan(X30[kk, jj]):
                    continue
                ex_all.append(X30[kk, jj])
                if bo_map_other(EVsig=EV[nm], kk=kk) != t:
                    ex_nobo.append(X30[kk, jj])
                if kk in mpool:
                    ex_month.append(X30[kk, jj])
            c3.append(np.mean(ex_all) if ex_all else np.nan)
            c3x.append(np.mean(ex_nobo) if ex_nobo else np.nan)
            c3m.append(np.mean(ex_month) if ex_month else np.nan)
            ncon.append(len(ex_all))
        n2, rho, c3, c3x, c3m = map(np.array, (n2, rho, c3, c3x, c3m))
        F30 = e["F30"]
        exc_crash = F30 - n2
        d_reb = e["exc"] - c3
        d_rebx = e["exc"] - c3x
        d_rebm = e["exc"] - c3m
        e["exc_crashnull"], e["d_reb"], e["d_rebx"], e["d_rebm"], e["rho"] = exc_crash, d_reb, d_rebx, d_rebm, rho
        res[nm] = dict(
            n=int(len(F30)), n_crashday_null_median=float(np.median(ncr)), rho_median=float(np.median(rho)), rho_q25_q75=[float(np.quantile(rho, .25)), float(np.quantile(rho, .75))],
            exc_author=float(np.nanmean(e["exc"])),
            crashday_null=dict(mean_null=float(np.nanmean(n2)), all_day_null=float(np.nanmean(F30 - e["exc"])),
                               exc=float(np.nanmean(exc_crash))),
            rebound_matched=dict(control_exc_mean=float(np.nanmean(c3)), diff=float(np.nanmean(d_reb)),
                                 n_controls_median=float(np.median(ncon)),
                                 diff_excl_ctrl_breakouts=float(np.nanmean(d_rebx)),
                                 diff_same_month_controls=float(np.nanmean(d_rebm))))
    # pooled (avg over 8 cells, joint signs) for each alternative
    h2w = np.unique(D["week"][h2])
    rng = np.random.default_rng(S.seed_of("critic-generic"))
    sg = rng.choice([-1.0, 1.0], size=(RNG_B, len(h2w)))
    pooled = {}
    for key in ("exc", "exc_crashnull", "d_reb", "d_rebx", "d_rebm"):
        W, n = week_matrix([(EV[B.cname(c)]["week"], EV[B.cname(c)][key]) for c in A_CELLS], h2w)
        a = (W / n[:, None]).mean(0)
        nul = sg @ a
        pooled[key] = dict(avg_cell_mean=float(a.sum()),
                           p2=float(((np.abs(nul) >= abs(a.sum()) - 1e-15).sum() + 1) / (RNG_B + 1)),
                           per_period={p: float(np.mean([np.nanmean(EV[B.cname(c)][key][EV[B.cname(c)]["per"] == p])
                                                         for c in A_CELLS])) for p in ("A", "Q4")})
    return dict(per_cell=res, pooled=pooled,
                keys=dict(exc="author: F30 - same-month same-minute all-day null",
                          exc_crashnull="F30 - same-month same-minute null restricted to days that had crashed >=D by the signal bar",
                          d_reb="author excess - excess of first close reaching the SAME rebound-from-low level on other Jul-Dec crash>=D days",
                          d_rebx="same, excluding control crossings that are themselves that cell's line-A breakout",
                          d_rebm="same, controls restricted to the event's own month pool")), out


_SIGCACHE = {}


def bo_map_other(EVsig, kk):
    key = id(EVsig)
    if key not in _SIGCACHE:
        _SIGCACHE[key] = dict(zip(EVsig["ev"]["day"].tolist(), EVsig["ev"]["sig"].tolist()))
    return _SIGCACHE[key].get(kk, -1)


# ───────────────────────── (c) placebo: author's conditional design, timing confound ─────────────────────────

def placebo_timing(D, EV, N30):
    """Re-derive the author's fake-line entries with their bar, and split by whether the fake 30-min window
    contains the real breakout bar (a look-ahead: the fake event exists only because price later closed above the real line)."""
    T30 = D["T"]["F30"]
    rows = []
    for cell in ALL_CELLS:
        nm = B.cname(cell)
        ev = EV[nm]["ev"]
        for e, (k, i, j, tref, lv) in enumerate(zip(ev["day"], ev["sig"], ev["j"], ev["tref"], ev["line"])):
            c = D["C"][k, :NB]
            base = D["VWAP"][k] if cell[0] == "VWAP" else np.full(NB, lv)
            for dl in B.DELTAS:
                i2 = B.cross_from_below(c, base * (1 + dl), tref)
                if i2 is None or i2 + 1 >= NB or D["nxt"][k, i2 + 1] < 0:
                    continue
                j2 = int(D["nxt"][k, i2 + 1])
                rows.append(dict(cell=nm, A=cell[0] == "A", dl=dl, day=int(k), i=int(i), i2=int(i2), j=int(j), j2=j2,
                                 F30=T30[k, j], exc=EV[nm]["exc"][e], F30p=T30[k, j2], excp=T30[k, j2] - N30[k, j2],
                                 week=int(D["week"][k])))
    P = pd.DataFrame(rows)
    P["lag"] = P["i"] - P["i2"]
    P["same_bar"] = P["i2"] == P["i"]
    P["contains_real"] = (P["i2"] < P["i"]) & (P["i"] < P["j2"] + 30)
    out = {}
    for dl in B.DELTAS:
        x = P[P.A & (P.dl == dl)]
        g = x.groupby("cell")
        cm = lambda col, sub=None: float((sub if sub is not None else x).groupby("cell")[col].mean().mean())
        cont, ncont = x[x.contains_real], x[~x.contains_real & ~x.same_bar]
        out[f"{dl*100:+g}%"] = dict(
            n_pairs=int(len(x)), lag_median_min=float(x["lag"].median()),
            share_fake_bar_before_real=float((x["i2"] < x["i"]).mean()), share_same_bar=float(x["same_bar"].mean()),
            share_window_contains_real_breakout=float(x["contains_real"].mean()),
            real_F30=cm("F30"), fake_F30=cm("F30p"), real_minus_fake_raw=cm("F30") - cm("F30p"),
            real_exc=cm("exc"), fake_exc=cm("excp"), real_minus_fake_TOD_adjusted=cm("exc") - cm("excp"),
            fake_F30_when_window_contains_real=float(cont["F30p"].mean()) if len(cont) else None,
            n_contains=int(len(cont)),
            fake_F30_otherwise_not_same_bar=float(ncont["F30p"].mean()) if len(ncont) else None,
            n_otherwise=int(len(ncont)))
    # check against the author's events.csv placebo columns
    E = pd.read_csv(ROOT / "results/events.csv")
    chk = []
    for dl in B.DELTAS:
        col = f"PL{dl*100:+g}"
        a = P[P.dl == dl].groupby("cell")["F30p"].mean()
        b = E.groupby("cell")[col].mean()
        chk.append(float((a - b.reindex(a.index)).abs().max()))
    return out, float(max(chk)), P


# ───────────────────────── (c) fairer placebo: unconditional shifted line ─────────────────────────

DL_GRID = (-0.03, -0.02, -0.015, -0.01, -0.0075, -0.005, -0.0025, 0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03)


def line_A_shift(D, k, d, a, f, dl):
    """Exactly breakout.line_A, but the trigger is the first close ABOVE line*(1+dl) after having closed at or
    below it since the failure bar. No conditioning on the real line ever being crossed. dl=0 == line_A."""
    k0 = B.crash_bar(D, k, d)
    if k0 is None:
        return None
    lo, hi, c = D["L"][k, :NB], D["H"][k, :NB], D["C"][k, :NB]
    low, peak, line, tf, armed = lo[k0], -np.inf, None, None, False
    for i in range(k0, NB):
        if lo[i] < low:
            low, peak, line, tf, armed = lo[i], -np.inf, None, None, False
        if line is not None:
            lv = line * (1 + dl)
            if armed and c[i] > lv:
                return i, tf, line
            if c[i] <= lv:
                armed = True
        peak = max(peak, hi[i])
        if peak >= low * (1 + a) and c[i] <= peak * (1 - f):
            line, tf, peak = peak, i, -np.inf
            armed = bool(c[i] <= line * (1 + dl))
    return None


def shifted_placebo(D, EV, N30):
    T30 = D["T"]["F30"]
    days = np.flatnonzero(D["dates"] >= B.START)
    rows = []
    mism = 0
    for cell in A_CELLS:
        nm = B.cname(cell)
        for dl in DL_GRID:
            for k in days:
                r = line_A_shift(D, k, *cell[1:], dl)
                if r is None:
                    continue
                i, tf, line = r
                if i + 1 >= NB or D["nxt"][k, i + 1] < 0:
                    continue
                j = int(D["nxt"][k, i + 1])
                lv = line * (1 + dl)
                cc = D["C"][k, i + 1:min(i + 16, NB)]
                rows.append(dict(cell=nm, dl=dl, day=int(k), i=int(i), j=j, F30=T30[k, j], exc=T30[k, j] - N30[k, j],
                                 week=int(D["week"][k]), per=per_of(D["dates"][[k]])[0],
                                 falsebo=float((cc < lv).any()) if len(cc) else np.nan))
        # dl=0 must reproduce the author's events exactly
        z = pd.DataFrame([x for x in rows if x["cell"] == nm and x["dl"] == 0.0])
        ev = EV[nm]["ev"]
        if not (len(z) == len(ev["day"]) and (z["day"].to_numpy() == ev["day"]).all() and (z["j"].to_numpy() == ev["j"]).all()):
            mism += 1
    P = pd.DataFrame(rows)
    # dose-response: average over 8 cells of the cell mean, per dl; joint week-block bootstrap
    h2w = np.unique(D["week"][days])
    widx = {w: i for i, w in enumerate(h2w)}
    nmA = [B.cname(c) for c in A_CELLS]
    curve = {}
    Ssum = np.zeros((len(DL_GRID), len(nmA), len(h2w)))
    Scnt = np.zeros_like(Ssum)
    for a_, dl in enumerate(DL_GRID):
        for b_, nm in enumerate(nmA):
            x = P[(P.dl == dl) & (P.cell == nm) & P.exc.notna()]
            np.add.at(Ssum[a_, b_], x["week"].map(widx).to_numpy(), x["exc"].to_numpy())
            np.add.at(Scnt[a_, b_], x["week"].map(widx).to_numpy(), 1)
        x = P[(P.dl == dl)]
        curve[f"{dl*100:+g}%"] = dict(
            n_events_sum_over_cells=int(x["exc"].notna().sum()),
            F30=float(x.groupby("cell")["F30"].mean().mean()),
            exc=float(x.groupby("cell")["exc"].mean().mean()),
            exc_A=float(x[x.per == "A"].groupby("cell")["exc"].mean().mean()),
            exc_Q4=float(x[x.per == "Q4"].groupby("cell")["exc"].mean().mean()),
            falsebo=float(x.groupby("cell")["falsebo"].mean().mean()))
    rng = np.random.default_rng(S.seed_of("critic-shift-boot"))
    M = rng.multinomial(len(h2w), np.full(len(h2w), 1 / len(h2w)), size=BOOT).astype(float)   # BOOT x nW
    with np.errstate(invalid="ignore", divide="ignore"):
        bm = np.einsum("bw,dcw->bdc", M, Ssum) / np.einsum("bw,dcw->bdc", M, Scnt)
    pooled = np.nanmean(bm, 2)                        # BOOT x len(DL)
    obs = np.nanmean(Ssum.sum(2) / Scnt.sum(2), 1)
    ix = {dl: n for n, dl in enumerate(DL_GRID)}

    def contrast(name, w):
        o = sum(obs[ix[k]] * v for k, v in w.items())
        b = sum(pooled[:, ix[k]] * v for k, v in w.items())
        b = b[~np.isnan(b)]
        return name, dict(obs=float(o), ci95=[float(np.quantile(b, .025)), float(np.quantile(b, .975))],
                          share_boot_le0=float((b <= 0).mean()))
    con = dict([
        contrast("line(0) - mean(-0.75%,+0.75%)", {0.0: 1, -0.0075: -.5, 0.0075: -.5}),
        contrast("line(0) - mean(-0.25%,+0.25%)", {0.0: 1, -0.0025: -.5, 0.0025: -.5}),
        contrast("line(0) - mean(-0.5%,+0.5%)", {0.0: 1, -0.005: -.5, 0.005: -.5}),
        contrast("line(0) - (-1.5%)", {0.0: 1, -0.015: -1}),
        contrast("line(0) - (-0.75%)", {0.0: 1, -0.0075: -1}),
        contrast("line(0) - (+0.75%)", {0.0: 1, 0.0075: -1}),
        contrast("line(0) - (+1.5%)", {0.0: 1, 0.015: -1}),
        contrast("(+1.5%) - (-1.5%)", {0.015: 1, -0.015: -1}),
        contrast("(+3%) - (-3%)", {0.03: 1, -0.03: -1}),
    ])
    # pre-registered G3 re-done fairly, per cell: real exc - mean over the author's 4 deltas of unconditional fake exc
    g3 = {}
    for b_, nm in enumerate(nmA):
        o = Ssum[ix[0.0], b_].sum() / Scnt[ix[0.0], b_].sum() - np.mean(
            [Ssum[ix[x], b_].sum() / Scnt[ix[x], b_].sum() for x in B.DELTAS])
        bb = bm[:, ix[0.0], b_] - np.nanmean(np.stack([bm[:, ix[x], b_] for x in B.DELTAS], 1), 1)
        bb = bb[~np.isnan(bb)]
        g3[nm] = dict(obs=float(o), ci95=[float(np.quantile(bb, .025)), float(np.quantile(bb, .975))],
                      share_boot_le0=float((bb <= 0).mean()), passes_lo_gt_0=bool(np.quantile(bb, .025) > 0))
    return dict(dl0_reproduces_author_events=(mism == 0), curve=curve, contrasts_exc=con, fair_G3_per_cell=g3,
                note="unconditional: each shifted level is traded on its own, whether or not the real line is ever crossed; "
                     "exc = F30 - same-month same-minute null (time-of-day matched); joint week-block bootstrap 5,000"), P


# ───────────────────────── (d) false-breakout baseline ─────────────────────────

def falsebo_baseline(D, EV):
    res = {}
    Cc = D["C"]
    for cell in ALL_CELLS:
        nm = B.cname(cell)
        ev = EV[nm]["ev"]
        evr, nul, gaps = [], [], []
        for k, i, lv in zip(ev["day"], ev["sig"], ev["line"]):
            if D["dates"][k] < pd.Timestamp(B.START):
                continue
            hi_ = min(i + 16, NB)
            cc = Cc[k, i + 1:hi_]
            evr.append(float((cc < lv).any()) if len(cc) else np.nan)
            g = Cc[k, i] / lv
            gaps.append(g - 1)
            pool = D["pools"][int(D["month"][k])]
            pool = pool[pool != k]
            base = Cc[pool, i]
            ok = ~np.isnan(base)
            fut = Cc[pool[ok]][:, i + 1:hi_]
            with np.errstate(invalid="ignore"):
                hit = (fut < (base[ok] / g)[:, None]).any(1)
            nul.append(hit.mean() if len(hit) else np.nan)
        evr, nul = np.array(evr), np.array(nul)
        res[nm] = dict(n=int(len(evr)), falsebo=float(np.nanmean(evr)), null_same_drop_same_minute=float(np.nanmean(nul)),
                       diff=float(np.nanmean(evr - nul)), gap_above_line_median_pct=float(np.median(gaps) * 100))
    return res


# ───────────────────────── (e) trading ─────────────────────────

def trading_check(D, EV):
    M = json.loads((ROOT / "results/main.json").read_text(encoding="utf-8"))
    pick = M["trading"]["fwd"]["pick"]
    nm, ex = pick.split("|")
    ev = EV[nm]["ev"]
    q4 = D["dates"][ev["day"]] >= pd.Timestamp("2026-10-01")
    t = B.trade(D, ev["day"][q4], ev["j"][q4], ex)
    nl = B.null_trade(D, ev["day"][q4], ev["j"][q4], ex)
    wk = D["week"][ev["day"][q4]]
    out = dict(pick=pick, q4_trades=int(len(t)), q4_compound=float(np.prod(1 + t) - 1), q4_mean=float(t.mean()),
               q4_null_mean=float(np.nanmean(nl)), q4_diff=float(np.nanmean(t - nl)),
               q4_diff_signflip=signflip_1(t - nl, wk, S.seed_of("critic-trade")),
               q4_null_compound_if_same_minutes_other_days=float(np.prod(1 + np.nan_to_num(nl)) - 1),
               q4_compound_cost_0p1_oneway=float(np.prod(1 + t - 0.002) - 1),
               q4_compound_cost_0p25_oneway=float(np.prod(1 + t - 0.005) - 1),
               q4_win_rate=float((t > 0).mean()))
    # does Jul-Sep ranking carry into Oct-Dec at all? (70 configs)
    days = np.flatnonzero(D["dates"] >= B.START)
    pos = {d: i for i, d in enumerate(days)}
    cols, names = [], []
    for cell in ALL_CELLS:
        cn = B.cname(cell)
        e = EV[cn]["ev"]
        rows = np.array([pos[x] for x in e["day"]], int)
        for x in B.EXITS:
            col = np.zeros(len(days))
            col[rows] = B.trade(D, e["day"], e["j"], x)
            cols.append(col)
            names.append(f"{cn}|{x}")
    R = np.column_stack(cols)
    ym = D["dates"][days].year * 100 + D["dates"][days].month
    a = ym <= 202609
    sA = np.array([B.score(R[a, c]) for c in range(R.shape[1])])
    sQ = np.array([B.score(R[~a, c]) for c in range(R.shape[1])])
    cA = np.array([np.prod(1 + R[a, c]) - 1 for c in range(R.shape[1])])
    cQ = np.array([np.prod(1 + R[~a, c]) - 1 for c in range(R.shape[1])])
    ok = np.isfinite(sA) & np.isfinite(sQ)
    rho = pd.Series(sA[ok]).rank().corr(pd.Series(sQ[ok]).rank())
    top5 = np.argsort(-sA)[:5]
    out["selection"] = dict(
        pick_rank_in_Q4_score=int((sQ > sQ[names.index(pick)]).sum() + 1), n_configs=len(names),
        spearman_score_JulSep_vs_OctDec=float(rho),
        top5_JulSep=[dict(name=names[c], A_compound=float(cA[c]), Q4_compound=float(cQ[c])) for c in top5],
        Q4_compound_median_all70=float(np.median(cQ)),
        Q4_compound_share_configs_positive=float((cQ > 0).mean()),
        Q4_buy_open_hold_close_every_day=float(np.prod(1 + (D["close"][days][~a] / D["O"][days, 0][~a] - 1)) - 1))
    return out


# ───────────────────────── (f) part 2 ─────────────────────────

def part2_check(D):
    M = json.loads((ROOT / "results/main.json").read_text(encoding="utf-8"))["part2"]
    dates = D["dates"]
    r = D["close"] / D["O"][:, 0] - 1
    gap = D["PRE"] / D["PREV"] - 1
    cl, rs = pd.Series(D["close"]), pd.Series(r)
    feats = {}
    for k in (1, 3, 5, 10):
        s = rs.shift(1).rolling(k).sum().to_numpy()
        feats[f"prev{k}_up"] = s > 0; feats[f"prev{k}_dn"] = s < 0
    for x in (0.0, 0.01, 0.03):
        feats[f"gap_up{x*100:g}"] = gap > x; feats[f"gap_dn{x*100:g}"] = gap < -x
    for m in (5, 10, 20):
        sma = cl.shift(1).rolling(m).mean().to_numpy()
        feats[f"sma{m}_above"] = cl.shift(1).to_numpy() > sma; feats[f"sma{m}_below"] = cl.shift(1).to_numpy() < sma
    sel = np.asarray(dates >= B.START)
    names = list(feats)
    pairs = [(names[i], names[i + 1]) for i in range(0, len(names), 2)]
    comp = {}
    for u, v in pairs:
        fu, fv = feats[u][sel], feats[v][sel]
        comp[f"{u}/{v}"] = dict(n_up=int(fu.sum()), n_dn=int(fv.sum()), n_neither=int((~fu & ~fv).sum()),
                                exact_complement=bool((fu ^ fv).all()))
    p_auth = {x["rule"]: x["p_perm"] for x in M["rules"]}
    distinct = []
    for (u, v), c in zip(pairs, comp.values()):
        if c["exact_complement"] or c["n_neither"] <= 2:
            distinct.append((f"{u}/{v}", min(p_auth[u], p_auth[v])))
        else:
            distinct += [(u, p_auth[u]), (v, p_auth[v])]
    hol = S.holm([p for _, p in distinct])
    # sma5_above deep check
    f = np.asarray(feats["sma5_above"], bool)
    idx = np.flatnonzero(sel)
    rr, lab, wk = r[idx], f[idx], D["week"][idx]
    ym = (dates.year * 100 + dates.month)[idx]
    obs = rr[lab].mean() - rr[~lab].mean()
    rng = np.random.default_rng(S.seed_of("critic-p2"))

    def perm_within(groups):
        Bn = RNG_B
        PL = np.zeros((Bn, len(idx)), bool)
        for u in np.unique(groups):
            w = np.flatnonzero(groups == u)
            order = np.argsort(rng.random((Bn, len(w))), 1)
            PL[:, w] = lab[w][order]
        ns_, nn_ = PL.sum(1), (~PL).sum(1)
        ok = (ns_ > 0) & (nn_ > 0)
        dd = (PL @ rr) / np.maximum(ns_, 1) - ((~PL) @ rr) / np.maximum(nn_, 1)
        dd = dd[ok]
        return float(((np.abs(dd) >= abs(obs) - 1e-15).sum() + 1) / (len(dd) + 1))
    p_month = perm_within(ym)
    p_week = perm_within(wk)
    circ = []
    for s in range(1, len(idx)):
        L2 = np.roll(lab, s)
        circ.append(rr[L2].mean() - rr[~L2].mean())
    circ = np.array(circ)
    p_circ = float(((np.abs(circ) >= abs(obs) - 1e-15).sum() + 1) / (len(circ) + 1))
    # label persistence
    pers = float((lab[1:] == lab[:-1]).mean())
    # week-block bootstrap CI of the difference
    u, inv = np.unique(wk, return_inverse=True)
    bs = []
    for _ in range(BOOT):
        pick = rng.integers(0, len(u), len(u))
        cnt = np.bincount(pick, minlength=len(u))[inv]
        a_ = (cnt * lab * rr).sum() / max((cnt * lab).sum(), 1)
        b_ = (cnt * ~lab * rr).sum() / max((cnt * ~lab).sum(), 1)
        bs.append(a_ - b_)
    lowo = [rr[(wk != w) & lab].mean() - rr[(wk != w) & ~lab].mean() for w in u]
    q = np.quantile(rr, [.05, .95])
    tr = (rr >= q[0]) & (rr <= q[1])
    sel_q4 = dates[idx] >= pd.Timestamp("2026-10-01")
    sma5 = dict(diff=float(obs), p_author_within_month_perm=p_auth["sma5_above"], p_within_week_perm=p_week,
                p_within_month_perm_recomputed=p_month, p_circular_shift=p_circ, n_circular_shifts=int(len(circ)),
                label_persistence_day_to_day=pers,
                ci95_weekboot=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                leave_one_week_out_min_max=[float(min(lowo)), float(max(lowo))],
                median_sel_minus_median_other=float(np.median(rr[lab]) - np.median(rr[~lab])),
                trimmed5_diff=float(rr[tr & lab].mean() - rr[tr & ~lab].mean()),
                holm_over_distinct_tests=float(hol[[n for n, _ in distinct].index("sma5_above/sma5_below")]),
                hindsight_Q4_compound_selected=float(np.prod(1 + rr[sel_q4 & lab]) - 1),
                hindsight_Q4_compound_every_day=float(np.prod(1 + rr[sel_q4]) - 1))
    mA = sel & np.asarray((dates >= "2026-07-01") & (dates <= "2026-09-30"))
    mB = sel & np.asarray(dates >= "2026-10-01")
    fg = np.asarray(feats["gap_dn0"], bool)
    fwd = dict(pick_author=M["fwd"]["pick"], gap_dn0_Q4_compound=float(np.prod(1 + r[mB & fg]) - 1),
               gap_dn0_Q4_days=int((mB & fg).sum()), every_day_Q4=float(np.prod(1 + r[mB]) - 1),
               gap_dn0_A_compound=float(np.prod(1 + r[mA & fg]) - 1),
               sma5_above_A_diff=float(r[mA & f].mean() - r[mA & ~f].mean()),
               sma5_above_Q4_diff=float(r[mB & f].mean() - r[mB & ~f].mean()))
    return dict(complement_pairs=comp, n_distinct_tests=len(distinct), forward_recheck=fwd,
                distinct_tests=[dict(test=n, p_author=float(p), p_holm_distinct=float(h)) for (n, p), h in zip(distinct, hol)],
                min_holm_distinct=float(min(hol)), sma5=sma5,
                author_p_method_note="BRIEF §4 specifies week sign-flip p; code uses a within-month label permutation")


# ───────────────────────── main ─────────────────────────

def main():
    D = B.load()
    N30 = null_table(D, "F30")
    EV = {B.cname(c): cell_events(D, c, N30) for c in ALL_CELLS}
    # reproduction check vs results/events.csv
    E = pd.read_csv(ROOT / "results/events.csv")
    rep = {}
    for nm, e in EV.items():
        x = E[E.cell == nm]
        rep[nm] = dict(n_match=bool(len(x) == len(e["F30"])),
                       max_abs_diff_F30=float(np.nanmax(np.abs(x["F30"].to_numpy() - e["F30"]))) if len(x) else None,
                       max_abs_diff_NF30=float(np.nanmax(np.abs(x["N_F30"].to_numpy() - (e["F30"] - e["exc"])))) if len(x) else None,
                       eff=float(np.nanmean(e["exc"])))
    print("repro ok", all(v["n_match"] for v in rep.values()), max(v["max_abs_diff_F30"] for v in rep.values()), flush=True)
    fam, _ = family_test(D, EV, N30)
    print("family", json.dumps(fam["avg_of_8_A_cell_means"]), flush=True)
    gen, _ = generic_controls(D, EV, N30)
    print("generic", json.dumps(gen["pooled"]), flush=True)
    rows = [(nm, int(k), int(j), float(x)) for nm in [B.cname(c) for c in A_CELLS]
            for k, j, x in zip(EV[nm]["ev"]["day"], EV[nm]["ev"]["j"], EV[nm]["d_reb"])]
    Rr = pd.DataFrame(rows, columns=["cell", "day", "j", "d"]).dropna()
    pdy = Rr.groupby("day")["d"].mean()
    ent = Rr.groupby(["day", "j"])["d"].first().reset_index()
    gen["pooled_d_reb_union_days"] = signflip_1(pdy.to_numpy(), D["week"][pdy.index.to_numpy()], S.seed_of("critic-dreb-u"))
    gen["pooled_d_reb_distinct_entries"] = signflip_1(ent["d"].to_numpy(), D["week"][ent["day"].to_numpy()],
                                                      S.seed_of("critic-dreb-e"))
    prev = pd.read_csv(ROOT.parent / "soxs_rebound_accel_20261211/results/summary.csv")
    x = prev[prev.tag.str.match(r"^P\|D(5|7)_R\d+$") & (prev.outcome == "F30")]
    gen["earlier_study_generic_rebound_F30_excess"] = {f"{t}|{p}": dict(n=int(n), effect=float(e)) for t, p, n, e in
                                                       zip(x.tag, x.period, x.n, x.effect) if p in ("H2", "A", "Q4")}
    plc, plc_chk, _ = placebo_timing(D, EV, N30)
    print("placebo check vs events.csv max abs diff", plc_chk, flush=True)
    shf, _ = shifted_placebo(D, EV, N30)
    print("shifted", shf["dl0_reproduces_author_events"], json.dumps(shf["contrasts_exc"]), flush=True)
    fb = falsebo_baseline(D, EV)
    tr = trading_check(D, EV)
    p2 = part2_check(D)
    out = dict(
        info=dict(script=str(Path(__file__).name), period="2026-07-01..2026-12-09", sign_flips=RNG_B, boot=BOOT,
                  manifest=B.check_manifest()),
        reproduction=rep,
        b_family_level=fam,
        b_generic_rebound=gen,
        c_placebo_author_design_timing=dict(per_delta_A_cells=plc, max_abs_diff_vs_events_csv=plc_chk),
        c_placebo_unconditional_shifted_line=shf,
        d_falsebo_baseline=fb,
        e_trading=tr,
        f_part2=p2)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
