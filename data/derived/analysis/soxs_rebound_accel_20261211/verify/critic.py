"""Adversarial critic of the soxs_rebound_accel_20261211 conclusions (a)(b)(c).

py data/derived/analysis/soxs_rebound_accel_20261211/verify/critic.py   -> verify/critic.json

Uses only the study's own functions (accel.py / study.py); does not modify code/ or results/.
Everything under "alt_readings" is POST-HOC (defined after the results were seen) and descriptive only.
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
import accel as A  # noqa: E402

S = A.S
NB = A.NB
OUT = HERE / "critic.json"
PERS = {"H2": ("2026-07-01", "2026-12-31"), "A": ("2026-07-01", "2026-09-30"), "Q4": ("2026-10-01", "2026-12-31")}
B_FLIP = 20000
RNG = np.random.default_rng(20261211)


def r4(x):
    if x is None:
        return None
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else round(float(x), 5)
    return x


# ───────────────────────── sign-flip (week clusters) ─────────────────────────

def week_matrix(tests, weeks_all):
    """tests: list of (eff array, week array). Returns (W tests x weeks) of per-week effect sums, n per test."""
    pos = {w: i for i, w in enumerate(weeks_all)}
    W = np.zeros((len(tests), len(weeks_all)))
    n = np.zeros(len(tests), int)
    for t, (e, w) in enumerate(tests):
        e = np.asarray(e, float)
        ok = ~np.isnan(e)
        for v, ww in zip(e[ok], np.asarray(w)[ok]):
            W[t, pos[ww]] += v
        n[t] = ok.sum()
    return W, n


def signflip(W, B=B_FLIP, seed=1):
    """Self-normalised week sign-flip t (sum / sqrt(sum of squared week sums)).
    Returns observed t, per-test two-sided p, Westfall-Young single-step max-|t| adjusted p, #weeks used."""
    norm = np.sqrt((W ** 2).sum(1))
    norm[norm == 0] = np.nan
    Wn = W / norm[:, None]
    t_obs = np.nansum(Wn, 1)
    rng = np.random.default_rng(seed)
    nw = W.shape[1]
    cnt_ind = np.zeros(len(W))
    cnt_fw = np.zeros(len(W))
    done = 0
    while done < B:
        b = min(4000, B - done)
        Sg = rng.choice([-1.0, 1.0], size=(b, nw))
        T = np.abs(np.nan_to_num(Wn) @ Sg.T)          # tests x b
        cnt_ind += (T >= np.abs(t_obs)[:, None] - 1e-12).sum(1)
        mx = T.max(0)
        cnt_fw += (mx[None, :] >= np.abs(t_obs)[:, None] - 1e-12).sum(1)
        done += b
    p_ind = (cnt_ind + 1) / (B + 1)
    p_fw = (cnt_fw + 1) / (B + 1)
    nweeks = (W != 0).sum(1)
    return t_obs, p_ind, p_fw, nweeks


def holm(p):
    return S.holm(np.asarray(p, float))


# ───────────────────────── helpers ─────────────────────────

def in_per(dates, per):
    a, b = PERS[per]
    return (dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(b))


def events_df(D, d, r=None, f=None):
    ev = A.detect(D, d, r, f)
    df = A.outcomes(D, ev)
    df["sig"] = ev["sig"]
    return ev, df


def low_info(D, ev, d):
    """minutes from the bar that set the running low to the trigger bar, and drawdown depth at trigger."""
    sp, depth = [], []
    for k, i in zip(ev["day"], ev["sig"]):
        hm = D["HM"][k]
        lo = np.where(np.isnan(D["L"][k, :NB]), np.inf, D["L"][k, :NB])
        crash = lo <= hm * (1 - d)
        k0 = int(crash.argmax())
        seg = lo[k0:i + 1]
        m = seg.min()
        b = k0 + int(np.flatnonzero(seg == m).max())
        sp.append(i - b)
        depth.append(1 - m / hm[k0])
    return np.array(sp), np.array(depth)


def eff_row(df, key, per, tag, null="N_"):
    x = df[in_per(df["date"], per)]
    if null + key not in x or not len(x):
        return dict(n=0)
    e = (x[key] - x[null + key]).to_numpy()
    b = S.boot(e, x["week"].to_numpy(), S.seed_of("critic", tag, per, key))
    return dict(n=int(np.sum(~np.isnan(e))), weeks=int(x.loc[~np.isnan(e), "week"].nunique()),
                event=r4(float(np.nanmean(x[key]))), null=r4(float(np.nanmean(x.loc[~np.isnan(e), null + key]))),
                effect=r4(b["mean"]), lo=r4(b["lo"]), hi=r4(b["hi"]), p_boot=r4(b["p"]))


def main():
    D = A.load()
    days = np.flatnonzero(D["dates"] >= A.START)
    weeks_all = np.unique(D["week"][days])
    out = dict(note="critic of soxs_rebound_accel_20261211; alt_readings are POST-HOC and descriptive",
               weeks_jul_dec=int(len(weeks_all)),
               weeks_q4=int(len(np.unique(D["week"][days][D["dates"][days] >= "2026-10-01"]))),
               weeks_A=int(len(np.unique(D["week"][days][D["dates"][days] <= "2026-09-30"]))))
    Sm = pd.read_csv(ROOT / "results/summary.csv")
    M = json.loads((ROOT / "results/main.json").read_text(encoding="utf-8"))

    # ── 0. build per-event tables for every looked-at cell (18 primary + 12 F + 6 D12) ──
    cells = [(d, r, None) for d in A.D_GRID for r in A.R_GRID]
    side = [(d, None, f) for d in A.D_GRID for f in A.F_GRID] + [(A.D_DESC, r, None) for r in A.R_GRID]
    tabs = {}
    for d, r, f in cells + side:
        ev, df = events_df(D, d, r, f)
        tabs[A.name(d, r, f)] = (ev, df)

    # ── 1. reproduction spot-checks against summary.csv ──
    rep = []
    for nm, key, per in (("D7_R4", "F15", "Q4"), ("D7_R4", "RC", "Q4"), ("D5_R4", "RC", "H2"), ("D10_R8", "F60", "H2"),
                         ("D10_R6", "RC", "H2")):
        mine = eff_row(tabs[nm][1], key, per, "rep")
        s = Sm[(Sm.tag == f"P|{nm}") & (Sm.period == per) & (Sm.outcome == key)].iloc[0]
        rep.append(dict(cell=nm, outcome=key, period=per, n_mine=mine["n"], n_sum=int(s["n"]), eff_mine=mine["effect"],
                        eff_sum=r4(float(s["effect"])), p_sum=r4(float(s["p"])), weeks=mine["weeks"]))
    out["reproduction"] = rep

    # ── 2. claim (a): to-close effect, G1, power, regime flip ──
    a_rows = []
    for d, r, _ in cells:
        nm = A.name(d, r)
        J = M["judge"][nm]
        a_rows.append(dict(cell=nm, n=J["n"], eff=r4(J["eff"]), lo=r4(J["lo"]), hi=r4(J["hi"]), p=r4(J["p"]),
                           p_holm=r4(J["p_holm"]), A=r4(J["A"]), Q4=r4(J["B"])))
    adf = pd.DataFrame(a_rows)
    # sign-flip on RC for the 18 cells x 3 periods (54 tests)
    tests, labels = [], []
    for per in PERS:
        for d, r, _ in cells:
            x = tabs[A.name(d, r)][1]
            x = x[in_per(x["date"], per)]
            tests.append(((x["RC"] - x["N_RC"]).to_numpy(), x["week"].to_numpy()))
            labels.append((A.name(d, r), per))
    W, n = week_matrix(tests, weeks_all)
    t, p_i, p_fw, nwk = signflip(W, seed=11)
    sf = pd.DataFrame(dict(cell=[l[0] for l in labels], period=[l[1] for l in labels], n=n, weeks=nwk, t=t, p_flip=p_i,
                           p_fw54=p_fw))
    h2 = sf[sf.period == "H2"]
    # joint test of "all cells positive in A" : mean of the 18 cell t's under the same flips
    WA = W[[i for i, l in enumerate(labels) if l[1] == "A"]]
    WQ = W[[i for i, l in enumerate(labels) if l[1] == "Q4"]]

    def mean_t_test(Wsub, seed):
        norm = np.sqrt((Wsub ** 2).sum(1))
        Wn = Wsub / norm[:, None]
        obs = Wn.sum(1).mean()
        rng = np.random.default_rng(seed)
        Sg = rng.choice([-1.0, 1.0], size=(B_FLIP, Wsub.shape[1]))
        sim = (Wn @ Sg.T).mean(0)
        return float(obs), float((np.abs(sim) >= abs(obs) - 1e-12).mean())

    tA, pA = mean_t_test(WA, 21)
    tQ, pQ = mean_t_test(WQ, 22)
    out["claim_a"] = dict(
        G1_pass=int(sum(M["judgement"]["cells"][k]["gates"]["G1"] for k in M["judgement"]["cells"])) if "judgement" in M else
        int(sum(M["judge"][k]["gates"]["G1"] for k in M["judge"])),
        min_raw_p_H2=r4(float(adf.p.min())), min_holm=r4(float(adf.p_holm.min())),
        positive_point_estimates_H2=int((adf.eff > 0).sum()), max_eff_H2=r4(float(adf.eff.max())),
        upper_CI_H2_range=[r4(float(adf.hi.min())), r4(float(adf.hi.max()))],
        median_CI_halfwidth_H2=r4(float(((adf.hi - adf.lo) / 2).median())),
        A_positive=int((adf.A > 0).sum()), Q4_negative=int((adf.Q4 < 0).sum()),
        signflip_H2_min_p=r4(float(h2.p_flip.min())), signflip_fw54_min=r4(float(sf.p_fw54.min())),
        joint_A_mean_t=r4(tA), joint_A_p=r4(pA), joint_Q4_mean_t=r4(tQ), joint_Q4_p=r4(pQ),
        cells=a_rows)

    # ── 3. claim (b): family-wise for the F15 Q4 pattern ──
    fam_rows = []
    all_tests, all_lab = [], []
    KEYS9 = ("RC", "RACE3", "F15", "F30", "F60", "UP3", "UP5", "DN3", "FULL")
    for nm in [A.name(d, r, f) for d, r, f in cells + side]:
        df = tabs[nm][1]
        for per in PERS:
            x = df[in_per(df["date"], per)]
            for key in KEYS9:
                e = (x[key] - x["N_" + key]).to_numpy()
                all_tests.append((e, x["week"].to_numpy()))
                prim = not nm.startswith("D12") and "_F" not in nm
                all_lab.append(dict(cell=nm, period=per, outcome=key, primary=prim))
    W, n = week_matrix(all_tests, weeks_all)
    lab = pd.DataFrame(all_lab)
    lab["n"] = n
    # attach the study's own bootstrap p
    tagmap = {}
    for _, s in Sm.iterrows():
        base = s.tag.split("|")
        if len(base) == 2:
            tagmap[(base[1], s.period, s.outcome)] = (float(s.p), float(s.effect))
    lab["p_boot"] = [tagmap.get((a, b, c), (np.nan, np.nan))[0] for a, b, c in zip(lab.cell, lab.period, lab.outcome)]
    lab["effect"] = [tagmap.get((a, b, c), (np.nan, np.nan))[1] for a, b, c in zip(lab.cell, lab.period, lab.outcome)]
    fams = {
        "F1_F15_Q4_18cells": (lab.primary) & (lab.outcome == "F15") & (lab.period == "Q4"),
        "F2_F15F30F60_x3periods_18cells": (lab.primary) & lab.outcome.isin(["F15", "F30", "F60"]),
        "F3_F15F30F60RC_x3periods_18cells": (lab.primary) & lab.outcome.isin(["F15", "F30", "F60", "RC"]),
        "F4_all9outcomes_x3periods_18cells": lab.primary,
        "F5_all9outcomes_x3periods_36cells(+F,+D12)": np.ones(len(lab), bool),
    }
    target = (lab.cell == "D7_R4") & (lab.outcome == "F15") & (lab.period == "Q4")
    target2 = (lab.cell == "D10_R8") & (lab.outcome == "F60") & (lab.period == "H2")
    fam_out = {}
    for fname, mask in fams.items():
        idx = np.flatnonzero(np.asarray(mask))
        t, p_i, p_fw, nwk = signflip(W[idx], seed=len(idx))
        sub = lab.iloc[idx].copy()
        sub["t"], sub["p_flip"], sub["p_wy"], sub["weeks"] = t, p_i, p_fw, nwk
        pb = sub.p_boot.to_numpy()
        sub["p_boot_holm"] = holm(pb)
        sub["p_boot_bonf"] = np.minimum(pb * len(pb), 1)
        res = dict(tests=int(len(idx)), boot_p_lt_05=int(np.nansum(pb < 0.05)), expected_by_chance=r4(0.05 * len(idx)),
                   flip_p_lt_05=int((p_i < 0.05).sum()), min_wy=r4(float(p_fw.min())),
                   min_boot_holm=r4(float(sub.p_boot_holm.min())))
        for tname, tm in (("D7_R4_F15_Q4", target), ("D10_R8_F60_H2", target2)):
            hit = sub[np.asarray(tm.iloc[idx])]
            if len(hit):
                h = hit.iloc[0]
                res[tname] = dict(n=int(h.n), weeks=int(h.weeks), effect=r4(h.effect), p_boot=r4(h.p_boot),
                                  p_boot_holm=r4(h.p_boot_holm), p_boot_bonf=r4(h.p_boot_bonf), p_flip=r4(h.p_flip),
                                  p_westfall_young=r4(h.p_wy))
        top = sub.sort_values("p_flip").head(8)
        res["top_by_flip"] = [dict(cell=a.cell, per=a.period, out=a.outcome, n=int(a.n), weeks=int(a.weeks),
                                   eff=r4(a.effect), p_boot=r4(a.p_boot), p_flip=r4(a.p_flip), p_wy=r4(a.p_wy))
                              for a in top.itertuples()]
        fam_out[fname] = res
    # D7_R4 F15 Q4 anatomy
    x = tabs["D7_R4"][1]
    x = x[in_per(x["date"], "Q4")].copy()
    x["e15"] = x["F15"] - x["N_F15"]
    wk = x.groupby("week")["e15"].agg(["sum", "count", "mean"])
    loo = [float(x[x.week != w]["e15"].mean()) for w in wk.index]
    # fade: from bar j+15 to close vs same-minute other days
    late_e, late_n = [], []
    for a, j, p0 in zip(x["day"], x["j"], x["p0"]):
        m = min(j + 15, NB)
        pe = A.price_at(D, np.array([a]), np.array([m]))[0]
        late_e.append(D["close"][a] / pe - 1)
        mem = D["pools"][int(D["month"][a])]
        mem = mem[mem != a]
        v = D["close"][mem] / D["O"][mem, m] - 1 if m < NB else np.zeros(len(mem))
        late_n.append(np.nanmean(v))
    x["late_eff"] = np.array(late_e) - np.array(late_n)
    bl = S.boot(x["late_eff"].to_numpy(), x["week"].to_numpy(), S.seed_of("late", "D7_R4"))
    Wl, _ = week_matrix([(x["late_eff"].to_numpy(), x["week"].to_numpy())], weeks_all)
    _, pl, _, _ = signflip(Wl, seed=5)
    # D7 R-grid F15 per period (as claimed)
    d7 = {}
    for r in A.R_GRID:
        df = tabs[A.name(0.07, r)][1]
        d7[A.name(0.07, r)] = {per: eff_row(df, "F15", per, "d7")["effect"] for per in PERS}
    out["claim_b"] = dict(
        families=fam_out,
        D7_F15_by_period=d7,
        D7_R4_Q4_anatomy=dict(n=int(len(x)), weeks=int(len(wk)), min_attainable_flip_p=r4(2 / 2 ** len(wk)),
                              week_sums=[r4(v) for v in wk["sum"]], week_counts=[int(v) for v in wk["count"]],
                              positive_events=int((x.e15 > 0).sum()), median_e15=r4(float(x.e15.median())),
                              leave_one_week_out_mean=[r4(min(loo)), r4(max(loo))],
                              fade_from_min15_to_close=dict(effect=r4(bl["mean"]), lo=r4(bl["lo"]), hi=r4(bl["hi"]),
                                                            p_boot=r4(bl["p"]), p_flip=r4(float(pl[0])))))

    # D10_R8 anatomy (strongest form of the user's hypothesis; F60/UP3/UP5 'acceleration' the claim omits)
    ev, df = tabs["D10_R8"]
    rows = []
    for _, z in df.iterrows():
        rows.append(dict(date=str(z.date.date()), j=int(z.j), F15=r4(z.F15 - z.N_F15), F60=r4(z.F60 - z.N_F60),
                         RC=r4(z.RC - z.N_RC), UP5=r4(z.UP5 - z.N_UP5)))
    out["D10_R8_events"] = rows

    # ── 4. alternative readings (POST-HOC, descriptive) ──
    alt = {}
    # 4a speed: minutes from the low to the R trigger
    sp_rows = []
    sp_tests, sp_lab = [], []
    for d, r, _ in cells:
        ev, df = tabs[A.name(d, r)]
        sp, depth = low_info(D, ev, d)
        df = df.copy()
        df["speed"], df["depth"] = sp, depth
        for cls, msk in (("le10", sp <= 10), ("le20", sp <= 20), ("gt20", sp > 20)):
            sub = df[msk]
            row = dict(cell=A.name(d, r), speed=cls)
            for per in PERS:
                for key in ("RC", "F15", "F30", "F60"):
                    rr = eff_row(sub, key, per, f"sp{cls}{d}{r}")
                    row[f"{per}_{key}"] = rr.get("effect")
                    row[f"{per}_{key}_p"] = rr.get("p_boot")
                    row[f"{per}_n"] = rr.get("n")
                    xx = sub[in_per(sub["date"], per)]
                    sp_tests.append(((xx[key] - xx["N_" + key]).to_numpy(), xx["week"].to_numpy()))
                    sp_lab.append((A.name(d, r), cls, per, key))
            sp_rows.append(row)
    Wsp, nsp = week_matrix(sp_tests, weeks_all)
    t, p_i, p_fw, nwk = signflip(Wsp, seed=33)
    spdf = pd.DataFrame(sp_lab, columns=["cell", "speed", "period", "outcome"])
    spdf["n"], spdf["weeks"], spdf["t"], spdf["p_flip"], spdf["p_wy"] = nsp, nwk, t, p_i, p_fw
    # fast-vs-slow contrast per cell (H2), label permutation among that cell's events
    con = []
    for d, r, _ in cells:
        ev, df = tabs[A.name(d, r)]
        sp, _ = low_info(D, ev, d)
        h = in_per(df["date"], "H2").to_numpy()
        for cut in (10, 20):
            fast = sp[h] <= cut
            for key in ("RC", "F60"):
                e = (df[key] - df["N_" + key]).to_numpy()[h]
                ok = ~np.isnan(e)
                e, fz = e[ok], fast[ok]
                if fz.sum() < 3 or (~fz).sum() < 3:
                    continue
                obs = e[fz].mean() - e[~fz].mean()
                rng = np.random.default_rng(int(d * 1000 + r * 100 + cut))
                sims = np.empty(10000)
                for b in range(len(sims)):
                    pz = rng.permutation(fz)
                    sims[b] = e[pz].mean() - e[~pz].mean()
                con.append(dict(cell=A.name(d, r), cut=cut, outcome=key, n_fast=int(fz.sum()), n_slow=int((~fz).sum()),
                                fast=r4(float(e[fz].mean())), slow=r4(float(e[~fz].mean())), diff=r4(float(obs)),
                                p_perm=r4(float((np.abs(sims) >= abs(obs) - 1e-12).mean()))))
    cdf = pd.DataFrame(con)
    cdf["p_holm"] = holm(cdf.p_perm.to_numpy())
    rc20 = cdf[(cdf.cut == 20) & (cdf.outcome == "RC")]
    alt["speed_contrast_H2"] = dict(
        tests=int(len(cdf)), p_lt_05=int((cdf.p_perm < 0.05).sum()), min_holm=r4(float(cdf.p_holm.min())),
        RC_cut20_fast_gt_slow=f"{int((rc20['diff'] > 0).sum())}/{len(rc20)}",
        RC_cut20_fast_gt_slow_R_ge_4=f"{int((rc20[~rc20.cell.str.endswith(('_R2', '_R3'))]['diff'] > 0).sum())}/"
                                     f"{int((~rc20.cell.str.endswith(('_R2', '_R3'))).sum())}",
        rows=[{k: (r4(v) if isinstance(v, float) else v) for k, v in row.items()} for row in cdf.to_dict("records")])
    alt["speed"] = dict(
        definition="speed = minutes from the bar that set the running low to the first R-trigger bar; classes <=10, <=20, >20 (post-hoc)",
        tests=int(len(spdf)), flip_p_lt_05=int((spdf.p_flip < 0.05).sum()), expected=r4(0.05 * len(spdf)),
        min_wy=r4(float(spdf.p_wy.min())),
        top=[dict(cell=a.cell, speed=a.speed, per=a.period, out=a.outcome, n=int(a.n), weeks=int(a.weeks),
                  t=r4(a.t), p_flip=r4(a.p_flip), p_wy=r4(a.p_wy)) for a in spdf.sort_values("p_flip").head(10).itertuples()],
        RC_H2_fast_le10_positive=int(sum(1 for z in sp_rows if z["speed"] == "le10" and (z["H2_RC"] or 0) > 0)),
        RC_H2_slow_gt20_positive=int(sum(1 for z in sp_rows if z["speed"] == "gt20" and (z["H2_RC"] or 0) > 0)),
        rows=sp_rows)
    # 4b relative to drawdown size: F retracement (existing S| cells + post-hoc F75)
    fr = []
    f_tests, f_lab = [], []
    for d in A.D_GRID:
        for f in A.F_GRID + (0.75,):
            ev, df = tabs.get(A.name(d, f=f)) or events_df(D, d, f=f)
            row = dict(cell=A.name(d, f=f))
            for per in PERS:
                for key in ("RC", "F15", "F30", "F60"):
                    rr = eff_row(df, key, per, f"fr{d}{f}")
                    row[f"{per}_{key}"] = rr.get("effect")
                    row[f"{per}_{key}_p"] = rr.get("p_boot")
                    row[f"{per}_n"] = rr.get("n")
                    xx = df[in_per(df["date"], per)]
                    f_tests.append(((xx[key] - xx["N_" + key]).to_numpy(), xx["week"].to_numpy()))
                    f_lab.append((A.name(d, f=f), per, key))
            fr.append(row)
    Wf, nf = week_matrix(f_tests, weeks_all)
    t, p_i, p_fw, nwk = signflip(Wf, seed=44)
    fdf = pd.DataFrame(f_lab, columns=["cell", "period", "outcome"])
    fdf["n"], fdf["weeks"], fdf["t"], fdf["p_flip"], fdf["p_wy"] = nf, nwk, t, p_i, p_fw
    alt["retracement"] = dict(
        definition="rebound measured as fraction F of the drawdown (high at crash bar minus running low); F 25/38/50/62 pre-registered as descriptive, F75 post-hoc",
        tests=int(len(fdf)), flip_p_lt_05=int((fdf.p_flip < 0.05).sum()), expected=r4(0.05 * len(fdf)),
        min_wy=r4(float(fdf.p_wy.min())),
        top=[dict(cell=a.cell, per=a.period, out=a.outcome, n=int(a.n), weeks=int(a.weeks), t=r4(a.t),
                  p_flip=r4(a.p_flip), p_wy=r4(a.p_wy)) for a in fdf.sort_values("p_flip").head(8).itertuples()],
        RC_H2_positive=int(sum(1 for z in fr if (z["H2_RC"] or 0) > 0)), rows=fr)
    # 4c rebound as a multiple of the drawdown actually realised (R_eff / depth) on the main events: monotone?
    dep = []
    for d in A.D_GRID:
        ev, df = tabs[A.name(d, 0.04)]
        sp, depth = low_info(D, ev, d)
        df = df.copy()
        df["depth"] = depth
        df["rel"] = 0.04 / depth
        x = df[in_per(df["date"], "H2")]
        e = (x["RC"] - x["N_RC"]).to_numpy()
        e60 = (x["F60"] - x["N_F60"]).to_numpy()
        q = np.nanmedian(x["rel"])
        dep.append(dict(cell=A.name(d, 0.04), median_depth=r4(float(np.median(x["depth"]))),
                        rel_hi_n=int((x["rel"] >= q).sum()), rel_hi_RC=r4(float(np.nanmean(e[x["rel"] >= q]))),
                        rel_lo_RC=r4(float(np.nanmean(e[x["rel"] < q]))),
                        rel_hi_F60=r4(float(np.nanmean(e60[x["rel"] >= q]))),
                        rel_lo_F60=r4(float(np.nanmean(e60[x["rel"] < q])))))
    alt["R4_split_by_R_over_depth_median"] = dep
    out["alt_readings_POSTHOC"] = alt

    # ── 5. claim (c): regime-adjusted fairness ──
    pick = "D5_R4|B53"
    adj = A.adj_report(D, pick, "2026-10-01")
    ev = A.detect(D, 0.05, 0.04)
    dt = D["dates"][ev["day"]]
    keep = dt >= pd.Timestamp("2026-10-01")
    ev = {k: v[keep] for k, v in ev.items()}
    t_ev = A.trade_returns(D, ev, "B53")
    nl = A.null_trade(D, ev, "B53")
    # placebo: one random same-pool other day at the same minute per event, compounded
    pools = []
    for k, j in zip(ev["day"], ev["j"]):
        mem = D["pools"][int(D["month"][k])]
        mem = mem[(mem != k) & ~np.isnan(D["O"][mem, j])]
        r_ = A.trade_returns(D, dict(day=mem, j=np.full(len(mem), j)), "B53")
        pools.append(r_)
    tot_ev = float(np.prod(1 + t_ev) - 1)
    sims = np.empty(20000)
    for b in range(len(sims)):
        sims[b] = np.prod([1 + p[RNG.integers(len(p))] for p in pools]) - 1
    # vol-matched null (5 nearest pre-entry range days at the same minute)
    vm = np.full(len(t_ev), np.nan)
    calm = np.full(len(t_ev), np.nan)
    exante = np.full(len(t_ev), np.nan)
    for e, (k, j) in enumerate(zip(ev["day"], ev["j"])):
        mem = D["pools"][int(D["month"][k])]
        mem = mem[(mem != k) & ~np.isnan(D["O"][mem, j])]
        pick5 = mem[np.argsort(np.abs(D["RNG"][mem, j] - D["RNG"][k, j]), kind="stable")[:5]]
        vm[e] = A.trade_returns(D, dict(day=pick5, j=np.full(5, j)), "B53").mean()
        # 'calm' = other days with no >=5% drawdown from the running high before minute j
        Lf = np.where(np.isnan(D["L"][mem, :j]), np.inf, D["L"][mem, :j])
        dd = (Lf <= D["HM"][mem, :j] * 0.95).any(1) if j > 0 else np.zeros(len(mem), bool)
        cm = mem[~dd]
        if len(cm):
            calm[e] = A.trade_returns(D, dict(day=cm, j=np.full(len(cm), j)), "B53").mean()
        # ex-ante: previous 20 sessions only, same minute
        prev = np.arange(max(0, k - 20), k)
        prev = prev[~np.isnan(D["O"][prev, j])]
        exante[e] = A.trade_returns(D, dict(day=prev, j=np.full(len(prev), j)), "B53").mean()
    wk = D["week"][ev["day"]]

    def cmp(nv, tag):
        b = S.boot(t_ev - nv, wk, S.seed_of("c", tag))
        return dict(null_mean=r4(float(np.nanmean(nv))), diff=r4(b["mean"]), lo=r4(b["lo"]), hi=r4(b["hi"]), p=r4(b["p"]))

    # bracket exit anatomy
    fu, fd = D["FUP"][0.05][ev["day"], ev["j"]], D["FDN"][0.03][ev["day"], ev["j"]]
    tp_first = (fu <= NB) & ~((fd <= NB) & (fd <= fu))
    sl_first = (fd <= NB) & (fd <= fu)
    nl_tp, nl_sl = [], []
    for k, j in zip(ev["day"], ev["j"]):
        mem = D["pools"][int(D["month"][k])]
        mem = mem[(mem != k) & ~np.isnan(D["O"][mem, j])]
        a, b = D["FUP"][0.05][mem, j], D["FDN"][0.03][mem, j]
        nl_tp.append(((a <= NB) & ~((b <= NB) & (b <= a))).mean())
        nl_sl.append(((b <= NB) & (b <= a)).mean())
    # hold-to-close regime for the same minutes
    rc_ev = D["close"][ev["day"]] / D["O"][ev["day"], ev["j"]] - 1
    rc_null = np.array([np.nanmean(D["T"]["RC"][np.setdiff1d(D["pools"][int(D["month"][k])], [k]), j])
                        for k, j in zip(ev["day"], ev["j"])])
    # PBO recompute
    from gbrc import overfit
    R = np.load(ROOT / "results/grid_jul.npy")
    pbo = overfit.cscv_pbo(R[:, (R != 0).sum(0) >= 5], 8)
    # D10_R8|f60 (full-sample best) sign-flip
    ev8 = A.detect(D, 0.10, 0.08)
    t8 = A.trade_returns(D, ev8, "f60")
    n8 = A.null_trade(D, ev8, "f60")
    W8, _ = week_matrix([(t8 - n8, D["week"][ev8["day"]])], weeks_all)
    _, p8, _, nw8 = signflip(W8, seed=8)
    out["claim_c"] = dict(
        reproduced=dict(n=adj["n"], trade=r4(adj["trade"]), null=r4(adj["null"]), diff=r4(adj["diff"]), p=r4(adj["p"]),
                        total=r4(adj["total"])),
        null_compounded_same_n=r4(float((1 + np.nanmean(nl)) ** len(t_ev) - 1)),
        placebo_random_sameminute_day=dict(event_total=r4(tot_ev), median=r4(float(np.median(sims))),
                                           q05=r4(float(np.quantile(sims, .05))), q95=r4(float(np.quantile(sims, .95))),
                                           pct_event=r4(float((sims <= tot_ev).mean())),
                                           p_ge_event=r4(float((sims >= tot_ev).mean()))),
        same_month_null=cmp(nl, "same"), vol_matched_null=cmp(vm, "vm"), calm_days_null=cmp(calm, "calm"),
        exante_prev20_null=cmp(exante, "exante"),
        exits=dict(event_tp_first=r4(float(tp_first.mean())), event_sl_first=r4(float(sl_first.mean())),
                   null_tp_first=r4(float(np.mean(nl_tp))), null_sl_first=r4(float(np.mean(nl_sl)))),
        hold_to_close=dict(event=r4(float(np.mean(rc_ev))), null=r4(float(np.nanmean(rc_null)))),
        pbo_recomputed=r4(float(pbo["pbo"])), pbo_reported=M["overfit"]["pbo"]["pbo"],
        A_period_same_pick=next(x for x in M["regime_adjusted"] if x["period"].startswith("2026-07-01~2026-09-30")),
        fullsample_best_D10_R8_f60=dict(n=int(len(t8)), weeks=int(nw8[0]), mean=r4(float(t8.mean())),
                                        null=r4(float(np.nanmean(n8))), p_boot_reported=M["regime_adjusted"][2]["p"],
                                        p_flip=r4(float(p8[0])), bonferroni150_of_boot=r4(min(1, 150 * M["regime_adjusted"][2]["p"]))))
    # ── 6. definitional edge cases in detect() ──
    tot = same = amb = 0
    amb_days = set()
    for d, r, _ in cells:
        ev = tabs[A.name(d, r)][0]
        for k, i in zip(ev["day"], ev["sig"]):
            lo = np.where(np.isnan(D["L"][k, :NB]), np.inf, D["L"][k, :NB])
            k0 = int((lo <= D["HM"][k] * (1 - d)).argmax())
            tot += 1
            same += int(i == k0)
            if D["H"][k, k0] >= D["HM"][k, k0] - 1e-12:
                amb += 1
                amb_days.add(str(D["dates"][k].date()))
    out["edge_cases"] = dict(events_18cells=tot, trigger_on_crash_bar=same, crash_bar_sets_running_high=amb,
                             ambiguous_days=sorted(amb_days))
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=lambda o: r4(float(o)) if isinstance(o, (np.floating, float)) else int(o)), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("reproduction",)}, default=str, indent=0)[:3000])


if __name__ == "__main__":
    main()
