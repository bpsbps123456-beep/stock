"""Independent recomputation of rank_tilt_20261208 (verifier, 2026-12-08).

Does NOT import or copy code/run.py. Uses only the frozen engine inputs:
engine.load_book (snapshot prices), engine.rankings, engine.rule_walk (selection), and
desk.strategies.project_caps (caps). Weight formulas come from BRIEF.md's table; the daily
simulator (open fills after open-to-open drift, close marks), window metrics, rank diagnostic,
shuffle control (20 seeds) and finalist-lead checks are written here from the documented definitions.

Run: py data/derived/analysis/rank_tilt_20261208/code/verify/recompute.py
Writes results/verify.json.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.abspath(os.path.join(HERE, "..", ".."))
ANALYSIS = os.path.dirname(STUDY)
RESULTS = os.path.join(STUDY, "results")
sys.path.insert(0, os.path.join(ANALYSIS, "core_swing_20261208", "code", "core_topn"))
import engine as E  # noqa: E402
from desk import config  # noqa: E402
from desk import strategies as S  # noqa: E402

TOL = 1e-6
THROUGH = "2026-12-07"
WINDOWS = {  # BRIEF: common.WINDOWS; restated and checked against the import below
    "Y26": ("2026-01-02", "2026-12-07"), "SEL": ("2026-01-02", "2026-08-31"),
    "CONF": ("2026-09-01", "2026-12-07"), "H1": ("2026-01-02", "2026-06-30"),
    "H2": ("2026-07-01", "2026-12-07"), "Q": ("2026-09-08", "2026-12-07"),
    "JUL": ("2026-06-22", "2026-07-29"), "OCTNOV": ("2026-10-05", "2026-11-20"),
    "REB": ("2026-11-20", "2026-12-07"),
}
assert WINDOWS == E.C.WINDOWS
FOCUS_WIN = ["Y26", "SEL", "CONF", "Q", "H2"]
FOCUS = ["BASE", "EQ", "LIN_a2", "GEO_g0.7", "SOFT_t1", "HLIN_a2", "REV_a3"]


# ───────────── book (drop TIME PDFs dated after the snapshot; see deviations) ─────────────
def load_book():
    orig = S.load_fund_snapshots

    def through_snapshot(fid, until):
        snaps = orig(fid, until)
        return {d: v for d, v in snaps.items() if d <= THROUGH}

    S.load_fund_snapshots = through_snapshot
    try:
        return E.load_book()
    finally:
        S.load_fund_snapshots = orig


# ───────────── weight formulas (BRIEF table) ─────────────
def variant_specs():
    v = {"BASE": ("BASE", None), "EQ": ("EQ", None)}
    for a in (0.5, 1, 2, 3, 6):
        v[f"LIN_a{a:g}"] = ("LIN", a)
    for g in (0.9, 0.8, 0.7, 0.6, 0.5):
        v[f"GEO_g{g:g}"] = ("GEO", g)
    for k in (1, 2, 3):
        v[f"TOP_k{k}"] = ("TOP", k)
    for c in (0.25, 1):
        v[f"SCR_c{c:g}"] = ("SCR", c)
    for t in (0.5, 1, 2):
        v[f"SOFT_t{t:g}"] = ("SOFT", t)
    for a in (1, 2, 3):
        v[f"HLIN_a{a:g}"] = ("HLIN", a)
    for g in (0.8, 0.6):
        v[f"HGEO_g{g:g}"] = ("HGEO", g)
    v["HSOFT_t1"] = ("HSOFT", 1)
    for a in (1, 3):
        v[f"REV_a{a:g}"] = ("REV", a)
    return v


def multiplier(kind, p, r, s):
    """r: ranks 1..7 (array), s: scores in rank order. Returns the tilt multiplier (before TIME weight)."""
    r = np.asarray(r, float)
    if kind in ("LIN", "HLIN"):
        return 1 + p * (7 - r) / 6
    if kind in ("GEO", "HGEO"):
        return p ** (r - 1)
    if kind == "TOP":
        return np.where(r <= p, 2.0, 1.0)
    if kind == "REV":
        return 1 + p * (r - 1) / 6
    if kind == "SCR":
        lo, hi = s.min(), s.max()
        return np.ones(len(s)) if hi - lo <= 0 else (s - lo) / (hi - lo) + p
    if kind in ("SOFT", "HSOFT"):
        sd = s.std()  # population std (ddof=0)
        z = np.zeros(len(s)) if sd <= 0 else (s - s.mean()) / sd
        return np.exp(z / p)
    if kind in ("EQ",):
        return np.ones(len(r))
    raise ValueError(kind)


def raw_weights(kind, p, tw, r, s, perm=None):
    """perm: permutation of the 7 rank slots applied to the multiplier (shuffle control)."""
    if kind == "BASE":
        w = tw.copy()
    else:
        m = multiplier(kind, p, r, s)
        if perm is not None:
            m = m[perm]
        w = tw * m if kind.startswith("H") else m
    return w / w.sum()


# ───────────── own simulator ─────────────
class Prices:
    def __init__(self, book, k0):
        self.days = book.days[k0:]
        self.k0 = k0
        self.tick = dict(book.ticker)
        self.o = book.opn
        self.c = book.cls

    def open(self, key, t):
        tk = self.tick[key]
        if tk not in self.o.columns:
            return float("nan")
        return float(self.o[tk].iloc[self.k0 + t])

    def close(self, key, t):
        tk = self.tick[key]
        if tk not in self.c.columns:
            return float("nan")
        return float(self.c[tk].iloc[self.k0 + t])


def _fin(x):
    return x is not None and math.isfinite(x)


def simulate(px, targets, cost):
    """targets: {t (session index from k0): {key: w}} applied at open t after overnight drift.
    Holdings are dollar positions; cash earns 0. Cost = one-way cost x sum|target - drifted weight|."""
    pos, cash, val = {}, 1.0, 1.0
    n = len(px.days)
    close = np.empty(n)
    opened = np.empty(n)
    inv = np.zeros(n)
    turn = np.zeros(n)
    held = []
    hist = []
    for t in range(n):
        if t > 0:
            for key in list(pos):
                a, b = px.open(key, t - 1), px.open(key, t)
                if _fin(a) and _fin(b) and a > 0:
                    pos[key] *= b / a
            val = sum(pos.values()) + cash
        if t in targets:
            tgt = targets[t]
            keys = set(tgt) | set(pos)
            tr = sum(abs(tgt.get(k, 0.0) - pos.get(k, 0.0) / val) for k in keys)
            turn[t] = tr
            val = val * (1 - cost * tr)
            pos = {k: w * val for k, w in tgt.items() if w != 0}
            cash = val - sum(pos.values())
        opened[t] = val
        inv[t] = sum(pos.values()) / val
        held.append(frozenset(k for k, x in pos.items() if x > 1e-12 * val))
        hist.append(dict(pos))
        mark = cash
        for key, x in pos.items():
            a, b = px.open(key, t), px.close(key, t)
            mark += x * (b / a) if (_fin(a) and _fin(b) and a != 0 and b != 0) else x
        close[t] = mark
    return {"close": close, "open": opened, "invested": inv, "turnover": turn,
            "reb": np.array([t in targets for t in range(n)]), "held": held, "pos_hist": hist}


def wslice(days, name):
    a, b = WINDOWS[name]
    idx = [i for i, d in enumerate(days) if a <= d <= b]
    return idx[0], idx[-1]


def metrics(days, sim, name):
    i0, i1 = wslice(days, name)
    start = 1.0 if i0 == 0 else sim["close"][i0 - 1]
    curve = np.r_[start, sim["close"][i0:i1 + 1]]
    peak = np.maximum.accumulate(curve)
    m = sim["reb"][i0:i1 + 1]
    return {"ret": float(curve[-1] / curve[0] - 1), "mdd": float((curve / peak - 1).min()),
            "avg_invested": float(sim["invested"][i0:i1 + 1].mean()),
            "weekly_turnover": float(sim["turnover"][i0:i1 + 1][m].mean()) if m.any() else 0.0,
            "distinct_names": len(set().union(*sim["held"][i0:i1 + 1]))}


# ───────────── weekly clipped returns (finalist-lead checks) ─────────────
def weekly(days, sim, name, reb_t):
    i0, i1 = wslice(days, name)
    cuts = sorted({i0} | {t for t in reb_t if i0 < t <= i1})
    out = []
    for j, a in enumerate(cuts):
        b = (cuts[j + 1] - 1) if j + 1 < len(cuts) else i1
        prev = 1.0 if a == 0 else sim["close"][a - 1]
        out.append((days[a], sim["close"][b] / prev - 1))
    return out


def main():
    book = load_book()
    assert config.RULE["stock_cap"] == 0.25
    k0 = E.decision_days(book)
    ranks = E.rankings(book, k0)
    decs = E.rule_walk(book, k0, ranks)
    px = Prices(book, k0)
    days = px.days
    weeks = []
    for k in sorted(decs):
        d = decs[k]
        names = sorted(d["selected"], key=lambda key: d["rank"][key])
        assert len(names) == 7, (d["day"], names)
        row = {r["key"]: r for r in d["ranked"]}
        tw = np.array([row[key]["time_weight"] for key in names], float)
        tw = tw / tw.sum()
        weeks.append({"k": k, "t": k - k0, "day": d["day"], "names": names,
                      "r": np.arange(1, 8), "rule_rank": [d["rank"][x] for x in names],
                      "s": np.array([row[key]["score"] for key in names], float), "tw": tw,
                      "target_ref": d["target"]})
    specs = variant_specs()

    def targets_for(name, perms=None):
        kind, p = specs[name]
        out = {}
        for i, w in enumerate(weeks):
            raw = raw_weights(kind, p, w["tw"], w["r"], w["s"], None if perms is None else perms[i])
            out[w["t"]] = S.project_caps(dict(zip(w["names"], raw)), book.sector)
        return out

    # BASE targets must equal rule_walk's targets (the §3 sizing)
    base_t = targets_for("BASE")
    base_diff = max(abs(base_t[w["t"]].get(x, 0) - w["target_ref"].get(x, 0))
                    for w in weeks for x in set(base_t[w["t"]]) | set(w["target_ref"]))

    ref = json.load(open(os.path.join(RESULTS, "summary.json"), encoding="utf-8"))
    sims, tg = {}, {}
    comp = {}
    max_ret = max_mdd = max_aux = 0.0
    mism = []
    for name in specs:
        tg[name] = targets_for(name)
        for cost, lab in ((0.001, "10bp"), (0.0, "0bp")):
            sim = simulate(px, tg[name], cost)
            sims[(name, lab)] = sim
            for wn in WINDOWS:
                mine = metrics(days, sim, wn)
                r = ref["variants"][name]["cap25"][lab][wn]
                dr, dm = abs(mine["ret"] - r["ret"]), abs(mine["mdd"] - r["mdd"])
                da = max(abs(mine["avg_invested"] - r["avg_invested"]),
                         abs(mine["weekly_turnover"] - r["weekly_turnover"]))
                dn = mine["distinct_names"] != r["distinct_names"]
                max_ret, max_mdd, max_aux = max(max_ret, dr), max(max_mdd, dm), max(max_aux, da)
                if dr > TOL or dm > TOL or da > TOL or dn:
                    mism.append(f"{name} {lab} {wn}: ret {mine['ret']:.9f} vs {r['ret']:.9f}, "
                                f"mdd {mine['mdd']:.9f} vs {r['mdd']:.9f}, names {mine['distinct_names']} vs {r['distinct_names']}")
                if name in FOCUS and wn in FOCUS_WIN:
                    comp.setdefault(name, {}).setdefault(lab, {})[wn] = {
                        "ret": mine["ret"], "ref_ret": r["ret"], "abs_diff_ret": dr,
                        "mdd": mine["mdd"], "ref_mdd": r["mdd"], "abs_diff_mdd": dm}

    # finalist rule: SEL return #1 among 26 (REV excluded), cap25, 10bp; Calmar = ret / |mdd|
    cands = [n for n in specs if not n.startswith("REV")]
    sel = {n: metrics(days, sims[(n, "10bp")], "SEL") for n in cands}
    by_ret = sorted(cands, key=lambda n: -sel[n]["ret"])
    by_cal = sorted(cands, key=lambda n: -sel[n]["ret"] / abs(sel[n]["mdd"]))
    finalist = {
        "n_candidates": len(cands), "sel_ret_top5": [[n, sel[n]["ret"]] for n in by_ret[:5]],
        "sel_calmar_top5": [[n, sel[n]["ret"] / abs(sel[n]["mdd"])] for n in by_cal[:5]],
        "ref_sel_ret_top5": ref["finalist"]["sel_ret_top5"],
        "ref_sel_calmar_top5": ref["finalist"]["sel_calmar_top5"],
        "best_tilt_sel_ret": [n for n in by_ret if n not in ("BASE", "EQ")][0],
    }
    finalist["matches"] = (
        [n for n, _ in finalist["sel_ret_top5"]] == [n for n, _ in ref["finalist"]["sel_ret_top5"]]
        and [n for n, _ in finalist["sel_calmar_top5"]] == [n for n, _ in ref["finalist"]["sel_calmar_top5"]]
        and all(abs(a[1] - b[1]) < TOL for a, b in zip(finalist["sel_ret_top5"], ref["finalist"]["sel_ret_top5"]))
        and all(abs(a[1] - b[1]) < 1e-5 for a, b in zip(finalist["sel_calmar_top5"], ref["finalist"]["sel_calmar_top5"])))
    if not finalist["matches"]:
        mism.append("finalist ranking differs")

    # finalist (BASE) SEL lead over competitors: excess, drop top contributor, drop top-3 weeks
    reb_t = [w["t"] for w in weeks]
    lead_ref = ref["finalist"].get("sel_lead", {})

    def contributions(sa, sb):
        """SEL starts at session 0 (value 1.0 at the first open): dollar P&L difference per stock =
        sum of (dollar position A - B) x open-to-open return, plus the last intraday mark."""
        i0, i1 = wslice(days, "SEL")
        assert i0 == 0
        out = {}
        ha, hb = sa["pos_hist"], sb["pos_hist"]
        for t in range(1, i1 + 1):
            for key in set(ha[t - 1]) | set(hb[t - 1]):
                a, b = px.open(key, t - 1), px.open(key, t)
                r = b / a - 1 if (_fin(a) and _fin(b) and a > 0) else 0.0
                out[key] = out.get(key, 0.0) + (ha[t - 1].get(key, 0.0) - hb[t - 1].get(key, 0.0)) * r
        for key in set(ha[i1]) | set(hb[i1]):
            a, b = px.open(key, i1), px.close(key, i1)
            r = b / a - 1 if (_fin(a) and _fin(b) and a != 0 and b != 0) else 0.0
            out[key] = out.get(key, 0.0) + (ha[i1].get(key, 0.0) - hb[i1].get(key, 0.0)) * r
        top = sorted(out.items(), key=lambda kv: -kv[1])[:3]
        return [(book.ticker[k], v) for k, v in top]

    def lead(comp_name, drop_key):
        b = sims[("BASE", "10bp")]
        c = sims[(comp_name, "10bp")]
        exc = metrics(days, b, "SEL")["ret"] - metrics(days, c, "SEL")["ret"]
        wb, wc = weekly(days, b, "SEL", reb_t), weekly(days, c, "SEL", reb_t)
        diffs = [x[1] - y[1] for x, y in zip(wb, wc)]
        top3 = set(np.argsort(diffs)[-3:])
        prod_b = np.prod([1 + (wc[i][1] if i in top3 else wb[i][1]) for i in range(len(wb))])
        prod_c = np.prod([1 + y[1] for y in wc])
        d = np.array(diffs)
        held = {t: dict(v) for t, v in tg["BASE"].items()}
        for t in held:
            cw = tg[comp_name][t].get(drop_key, 0.0)
            if cw > 0:
                held[t][drop_key] = cw
            else:
                held[t].pop(drop_key, None)
        dropped = simulate(px, held, 0.001)
        return {"top3_contributors": contributions(b, c),
                "excess": exc, "excess_without_top3_weeks": float(prod_b - prod_c),
                "weekly_diff_mean": float(d.mean()), "weekly_diff_t": float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))),
                "win_week_share": float((d > 0).mean()), "dropped": drop_key,
                "excess_without_top_contributor": metrics(days, dropped, "SEL")["ret"] - metrics(days, c, "SEL")["ret"]}

    lead_checks = {}
    for comp_name, key in (("EQ", "SNDK"), ("TOP_k2", "SNDK"), ("HLIN_a1", "CIEN"), ("HLIN_a2", "CIEN"),
                           ("HGEO_g0.8", "CIEN"), ("HSOFT_t1", "CIEN")):
        # resolve the ticker label to a book key
        bk = [k for k in book.keys if book.ticker[k] == key][0]
        mine = lead(comp_name, bk)
        mine["dropped"] = key
        r = lead_ref.get(comp_name, {})
        cmpd = {}
        for fld in ("excess", "excess_without_top3_weeks", "excess_without_top_contributor",
                    "weekly_diff_t", "win_week_share"):
            if fld in r:
                cmpd[fld] = {"mine": mine[fld], "ref": r[fld], "abs_diff": abs(mine[fld] - r[fld])}
                if abs(mine[fld] - r[fld]) > TOL:
                    mism.append(f"sel_lead {comp_name} {fld}: {mine[fld]:.6f} vs {r[fld]:.6f}")
        rc = [(x["symbol"], x["contribution"]) for x in r.get("top3_contributors", [])]
        if rc:
            same = [a for a, _ in mine["top3_contributors"]] == [a for a, _ in rc]
            cd = max(abs(x[1] - y[1]) for x, y in zip(mine["top3_contributors"], rc))
            cmpd["top3_contributors"] = {"mine": mine["top3_contributors"], "ref": rc, "same_order": same, "max_abs_diff": cd}
            if not same or cd > TOL:
                mism.append(f"sel_lead {comp_name} contributors differ: {mine['top3_contributors']} vs {rc}")
        lead_checks[comp_name] = {"mine": mine, "compare": cmpd,
                                  "ref_top_contributor": r.get("top_contributor")}

    # equity.csv columns
    eq_cols = {"BASE_close_10bp": ("BASE", "10bp"), "BASE_close_0bp": ("BASE", "0bp"),
               "EQ_close_10bp": ("EQ", "10bp"), "EQ_close_0bp": ("EQ", "0bp"),
               "HLIN_a1_close_10bp": ("HLIN_a1", "10bp"), "HLIN_a1_close_0bp": ("HLIN_a1", "0bp")}
    eq_max = 0.0
    with open(os.path.join(RESULTS, "equity.csv"), encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["session"] for r in rows] == days
    for col, key in eq_cols.items():
        if col in rows[0]:
            mine = sims[key]["close"]
            eq_max = max(eq_max, max(abs(float(r[col]) - m) for r, m in zip(rows, mine)))
    if eq_max > 1e-8:  # csv rounded to 1e-10
        mism.append(f"equity.csv max diff {eq_max}")

    # ───────── diagnostic 2: next-week returns by rank in 7 ─────────
    rr = []
    for i, w in enumerate(weeks):
        t0 = w["t"]
        last = i + 1 >= len(weeks)
        t1 = None if last else weeks[i + 1]["t"]
        for j, key in enumerate(w["names"]):
            a = px.open(key, t0)
            b = px.close(key, len(days) - 1) if last else px.open(key, t1)
            rr.append({"day": w["day"], "rank": j + 1, "sym": book.ticker[key], "score": w["s"][j],
                       "tw": w["tw"][j], "ret": b / a - 1, "partial": last, "rule_rank": w["rule_rank"][j]})
    with open(os.path.join(RESULTS, "rank_returns.csv"), encoding="utf-8") as f:
        ref_rr = list(csv.DictReader(f))
    assert len(ref_rr) == len(rr)
    rr_max = 0.0
    rr_id = True
    for a, b in zip(rr, ref_rr):
        rr_id &= (a["day"] == b["decision_session"] and str(a["rank"]) == b["rank_in7"]
                  and a["sym"] == b["symbol"] and str(a["rule_rank"]) == b["rule_rank"]
                  and str(a["partial"]) == b["partial"])
        rr_max = max(rr_max, abs(a["ret"] - float(b["next_ret"])), abs(a["score"] - float(b["score"])),
                     abs(a["tw"] - float(b["time_weight_raw"])))
    if not rr_id or rr_max > 1e-6:
        mism.append(f"rank_returns.csv: ids_match={rr_id} max_abs={rr_max}")

    def spearman(x, y):
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        return float(np.corrcoef(rx, ry)[0, 1])

    diag = {}
    diag_max = 0.0
    for wn in ("Y26", "SEL", "CONF", "Q", "H2"):
        a, b = WINDOWS[wn]
        wk = [w for w in sorted({x["day"] for x in rr if not x["partial"]}) if a <= w <= b]
        by = {r: np.mean([x["ret"] for x in rr if x["day"] in wk and x["rank"] == r]) for r in range(1, 8)}
        ics, spread = [], []
        for d in wk:
            g = sorted([x for x in rr if x["day"] == d], key=lambda x: x["rank"])
            ics.append(spearman([x["score"] for x in g], [x["ret"] for x in g]))
            spread.append(np.mean([g[0]["ret"], g[1]["ret"]]) - np.mean([g[5]["ret"], g[6]["ret"]]))
        ics = np.array(ics)
        mine = {"n_weeks": len(wk), "mean_next_ret_by_rank": {str(r): float(v) for r, v in by.items()},
                "ic_mean": float(ics.mean()), "ic_t": float(ics.mean() / (ics.std(ddof=1) / math.sqrt(len(ics)))),
                "ic_pos_share": float((ics > 0).mean()), "top2_minus_bottom2_mean": float(np.mean(spread))}
        r = ref["rank_diagnostic"][wn]
        dd = max([abs(mine["mean_next_ret_by_rank"][k] - r["mean_next_ret_by_rank"][k]) for k in r["mean_next_ret_by_rank"]]
                 + [abs(mine[f] - r[f]) for f in ("ic_mean", "ic_t", "ic_pos_share", "top2_minus_bottom2_mean")]
                 + [abs(mine["n_weeks"] - r["n_weeks"])])
        diag_max = max(diag_max, dd)
        diag[wn] = {"mine": mine, "max_abs_diff_vs_ref": dd}
        if dd > TOL:
            mism.append(f"rank_diagnostic {wn} max diff {dd}")

    # ───────── shuffle control, 20 seeds (range check only) ─────────
    shuf = {}
    shuf_ok = True
    for name in ("LIN_a2", "GEO_g0.7", "SOFT_t1", "HLIN_a2"):
        vals = {wn: [] for wn in FOCUS_WIN}
        for seed in range(20):
            rng = np.random.default_rng(10_000 + seed)  # own seeds (not the builder's 0-199)
            perms = [rng.permutation(7) for _ in weeks]
            sim = simulate(px, targets_for(name, perms), 0.001)
            for wn in FOCUS_WIN:
                vals[wn].append(metrics(days, sim, wn)["ret"])
        out = {}
        for wn in FOCUS_WIN:
            v = np.array(vals[wn])
            r = ref["shuffle_control"][name]["10bp"][wn]
            real = metrics(days, sims[(name, "10bp")], wn)["ret"]
            p50 = float(np.median(v))
            in_band = r["shuffle_p10"] <= p50 <= r["shuffle_p90"]
            frac_in = float(((v >= r["shuffle_p10"]) & (v <= r["shuffle_p90"])).mean())
            pct = 100 * (np.sum(v < real) + 0.5 * np.sum(v == real)) / len(v)
            ok = in_band and 0.5 <= frac_in and abs(real - r["real"]) < TOL
            shuf_ok &= ok
            out[wn] = {"real_mine": real, "real_ref": r["real"], "mine_p50": p50, "mine_min": float(v.min()),
                       "mine_max": float(v.max()), "mine_mean": float(v.mean()), "ref_mean": r["shuffle_mean"],
                       "ref_p10": r["shuffle_p10"], "ref_p50": r["shuffle_p50"], "ref_p90": r["shuffle_p90"],
                       "share_of_my_20_in_ref_p10_p90": frac_in, "my_percentile_20": float(pct),
                       "ref_percentile_200": r["percentile"], "consistent": bool(ok)}
        shuf[name] = out
    if not shuf_ok:
        mism.append("shuffle distribution out of builder range for some variant/window")

    result = {
        "what": "independent recomputation v2 (own weight formulas from BRIEF table, own dollar-position daily "
                "simulator, own window metrics, own rank diagnostic, own 20-seed shuffle); code/run.py not imported or copied",
        "inputs": "engine.load_book (frozen price snapshot; TIME PDFs dated > 2026-12-07 dropped because the 12/08 PDF adds NET "
                  "which the snapshot lacks; decisions use PDFs strictly before each session so nothing used changes), "
                  "engine.rankings, engine.rule_walk (selection only), desk.strategies.project_caps (cap25)",
        "tolerance_abs": TOL,
        "matches": not mism,
        "mismatches": mism,
        "weeks": len(weeks), "sessions": len(days),
        "base_targets_vs_rule_walk_max_abs_diff": base_diff,
        "variants_rechecked_all_windows": len(specs),
        "max_abs_diff_ret_all": max_ret, "max_abs_diff_mdd_all": max_mdd,
        "max_abs_diff_invested_turnover_all": max_aux,
        "focus_variants": comp,
        "finalist_rule": finalist,
        "finalist_sel_lead": lead_checks,
        "equity_csv_max_abs_diff": eq_max,
        "rank_returns_csv": {"rows": len(rr), "ids_match": rr_id, "max_abs_diff": rr_max},
        "rank_diagnostic": diag, "rank_diagnostic_max_abs_diff": diag_max,
        "shuffle_20_seeds": {"seeds": "np.random.default_rng(10000+i), i=0..19, one permutation of the 7 rank-slot "
                                      "multipliers per week, TIME weight stays with its stock for H*; 10bp",
                             "criterion": "my 20-seed median inside builder p10..p90, >=50% of my draws inside p10..p90, real equal",
                             "all_consistent": bool(shuf_ok), "by_variant": shuf},
        "notes": [
            "SOFT/HSOFT z uses population std (ddof=0); the BRIEF does not fix ddof, the builder states ddof=0.",
            "Calmar = SEL ret / |SEL mdd|.",
            "sel_lead: finalist BASE minus competitor on SEL (10bp); top contributor held at the competitor's target weight "
            "inside BASE's targets (difference to/from cash); top-3 weeks get the competitor's weekly return.",
        ],
    }
    with open(os.path.join(RESULTS, "verify.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: result[k] for k in ("matches", "mismatches", "max_abs_diff_ret_all", "max_abs_diff_mdd_all",
                                             "max_abs_diff_invested_turnover_all", "base_targets_vs_rule_walk_max_abs_diff",
                                             "equity_csv_max_abs_diff", "rank_returns_csv", "rank_diagnostic_max_abs_diff")},
                     ensure_ascii=False, indent=1))
    print(json.dumps(finalist, ensure_ascii=False))
    print(json.dumps({k: {f: v["compare"].get(f, {}).get("mine") for f in ("excess", "excess_without_top_contributor", "excess_without_top3_weeks", "top3_contributors")}
                      for k, v in lead_checks.items()}))
    print(json.dumps({n: {w: [round(x["mine_p50"], 4), round(x["ref_p10"], 4), round(x["ref_p90"], 4), x["consistent"]]
                          for w, x in v.items()} for n, v in shuf.items()}))


if __name__ == "__main__":
    main()
