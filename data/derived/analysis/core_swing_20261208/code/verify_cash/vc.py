"""Independent verification of the cash-slot study (task V, 2026-12-08).

Own reimplementation: rule walk, three weightings, cash flags, simulator, controls.
Uses only desk.strategies (load_book / momentum_ranking / select / project_caps / run_model)
and the frozen desk price snapshot. Does not import code/cash_slot or code/core_topn.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.abspath(os.path.join(BASE, "../../../.."))
sys.path.insert(0, ROOT)

from desk import config, marketdata  # noqa: E402
from desk import strategies as S  # noqa: E402

SNAP = os.path.join(BASE, "cache", "core_topn", "desk_prices")
OUT = os.path.join(BASE, "results", "verify_cash")
THROUGH = "2026-12-07"
WIN = {
    "Y26": ("2026-01-02", "2026-12-07"),
    "SEL": ("2026-01-02", "2026-08-31"),
    "CONF": ("2026-09-01", "2026-12-07"),
    "Q": ("2026-09-08", "2026-12-07"),
    "JUL": ("2026-06-22", "2026-07-29"),
    "OCTNOV": ("2026-10-05", "2026-11-20"),
}
CUR = {"stock_cap": 0.25, "sector_cap": 0.60, "semis_cap": 0.50}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def snapshot(tickers, force=False):
    out = {f: pd.read_csv(os.path.join(SNAP, f"prices_{f.replace(' ', '_').lower()}.csv"),
                          index_col=0, parse_dates=True) for f in marketdata.FIELDS}
    miss = set(tickers) - set(out["Open"].columns)
    if miss:
        raise KeyError(sorted(miss))
    return out


def with_rule(**kw):
    class Ctx:
        def __enter__(self):
            self.saved = dict(config.RULE)
            config.RULE.update(kw)

        def __exit__(self, *a):
            config.RULE.clear()
            config.RULE.update(self.saved)
    return Ctx()


# ───────────── rule walk (own) ─────────────
def walk(book, k0, ranks, n, buf, drop=frozenset()):
    decs, current, have = {}, set(), False
    with with_rule(n=n, buffer=buf):
        for k in range(k0, len(book.days)):
            if have and S.iso_week(book.days[k]) == S.iso_week(book.days[k - 1]):
                continue
            ranked = ranks[k]
            if drop:
                ranked = [r for r in ranked if r["key"] not in drop]
            if not ranked:
                continue
            sel = S.select(ranked, current)
            tw = {r["key"]: r["time_weight"] for r in ranked}
            tot = sum(tw[x] for x in sel)
            raw = {x: tw[x] / tot for x in sel}
            decs[k] = {"sel": sel, "raw": raw, "rows": {r["key"]: r for r in ranked},
                       "rank": [r["key"] for r in ranked]}
            current, have = set(sel), True
    return decs


def caps(raw, sector, c):
    with with_rule(**c):
        return S.project_caps(raw, sector)


def scaled(n):
    up = lambda v: max(v, math.ceil(v * n - 1e-9) / n)  # noqa: E731
    return {"stock_cap": max(0.25, 1.0 / n), "sector_cap": up(0.60), "semis_cap": up(0.50)}


def targets(book, decs, n, wt):
    out = {}
    for k, d in decs.items():
        if wt == "a":
            out[k] = caps(d["raw"], book.sector, CUR)
        elif wt == "b":
            out[k] = caps(d["raw"], book.sector, scaled(n))
        else:
            out[k] = {x: 1.0 / n for x in d["sel"]}
    return out


# ───────────── flags (info at close k-1) ─────────────
def flags(book, decs):
    out = {}
    for k, d in decs.items():
        rec = {}
        for x in d["sel"]:
            px = book.adj[book.ticker[x]].to_numpy(float)
            r60 = px[k - 1] / px[k - 61] - 1 if k - 61 >= 0 and px[k - 61] > 0 else np.nan
            m120 = d["rows"][x]["mom120"]
            seg50 = px[k - 50:k]
            rec[x] = {"C1": d["rows"][x]["score"] <= 0,
                      "C2": bool(np.isfinite(r60) and r60 <= 0),
                      "C3": bool(m120 is not None and m120 <= 0),
                      "C5": bool(np.isfinite(seg50).all() and px[k - 1] < seg50.mean())}
        out[k] = rec
    return out


# ───────────── simulator (own) ─────────────
class Px:
    def __init__(self, book):
        self.keys = list(book.keys)
        self.ix = {x: i for i, x in enumerate(self.keys)}
        o = np.column_stack([book.opn[book.ticker[x]].to_numpy(float) for x in self.keys])
        c = np.column_stack([book.cls[book.ticker[x]].to_numpy(float) for x in self.keys])
        with np.errstate(all="ignore"):
            on = np.zeros_like(o)
            on[1:] = o[1:] / o[:-1] - 1
            good = np.zeros_like(o, bool)
            good[1:] = np.isfinite(o[1:]) & np.isfinite(o[:-1]) & (o[:-1] > 0)
            self.on = np.where(good, on, 0.0)
            idr = c / o - 1
            self.idr = np.where(np.isfinite(idr) & (o > 0) & (c > 0), idr, 0.0)


def sim(px, tg, k0, nd, cost):
    w = np.zeros(len(px.keys))
    v = 1.0
    val, cl, ex_open, ex_close = (np.empty(nd - k0) for _ in range(4))
    for t, k in enumerate(range(k0, nd)):
        if t:
            r = px.on[k]
            tot = w @ (1 + r) + 1 - w.sum()
            v *= 1 + w @ r
            w = w * (1 + r) / tot
        if k in tg:
            new = np.zeros_like(w)
            for x, q in tg[k].items():
                new[px.ix[x]] = q
            v *= 1 - cost * np.abs(new - w).sum()
            w = new
        val[t] = v
        ex_open[t] = w.sum()
        ri = px.idr[k]
        cl[t] = v * (1 + w @ ri)
        tot = w @ (1 + ri) + 1 - w.sum()
        ex_close[t] = (w @ (1 + ri)) / tot
    return {"value": val, "close": cl, "inv": ex_open, "inv_close": ex_close}


def control(base, var):
    """Base segment returns x (variant exposure / base exposure); 0/0 -> 1."""
    def ratio(a, b):
        r = np.ones_like(a)
        np.divide(a, b, out=r, where=b > 0)
        r[(b <= 0) & (a > 0)] = 0.0
        return r
    fo, fi = ratio(var["inv_close"], base["inv_close"]), ratio(var["inv"], base["inv"])
    bv, bc = base["value"], base["close"]
    v, cl = 1.0, np.empty(len(bv))
    for t in range(len(bv)):
        if t:
            v *= 1 + fo[t - 1] * (bv[t] / bc[t - 1] - 1)
        cl[t] = v * (1 + fi[t] * (bc[t] / bv[t] - 1))
        v = cl[t]
    return {"close": cl, "inv": var["inv"]}


def wmet(days, s, w):
    a, b = WIN[w]
    idx = np.flatnonzero((days >= a) & (days <= b))
    i0, i1 = idx[0], idx[-1]
    start = 1.0 if i0 == 0 else s["close"][i0 - 1]
    curve = np.r_[start, s["close"][i0:i1 + 1]]
    out = {"ret": float(curve[-1] / curve[0] - 1),
           "mdd": float((curve / np.maximum.accumulate(curve) - 1).min())}
    if "inv" in s:
        out["inv"] = float(s["inv"][i0:i1 + 1].mean())
    return out


def allw(days, s):
    return {w: wmet(days, s, w) for w in WIN}


def weekly(days, s, w):
    """{iso week: return} inside window, close-to-close."""
    a, b = WIN[w]
    idx = np.flatnonzero((days >= a) & (days <= b))
    out, prev = {}, (1.0 if idx[0] == 0 else s["close"][idx[0] - 1])
    wk = None
    for i in idx:
        key = S.iso_week(days[i])
        if wk is not None and key != wk:
            out[wk] = s["close"][i - 1] / prev - 1
            prev = s["close"][i - 1]
        wk = key
    out[wk] = s["close"][idx[-1]] / prev - 1
    return out


def drop_weeks(days, var, base, w, m=3):
    rv, rb = weekly(days, var, w), weekly(days, base, w)
    ex = {k: (1 + rv[k]) / (1 + rb[k]) - 1 for k in rv}
    tot = float(np.prod([1 + e for e in ex.values()]) - 1)
    best = sorted(ex, key=lambda k: -ex[k])[:m]
    worst = sorted(ex, key=lambda k: ex[k])[:m]
    no_best = float(np.prod([1 + ex[k] for k in ex if k not in best]) - 1)
    no_worst = float(np.prod([1 + ex[k] for k in ex if k not in worst]) - 1)
    return {"n_weeks": len(ex), "rel_total": tot, "rel_drop_best3": no_best, "rel_drop_worst3": no_worst,
            "best3": {f"{k[0]}-W{k[1]:02d}": round(ex[k], 4) for k in best},
            "worst3": {f"{k[0]}-W{k[1]:02d}": round(ex[k], 4) for k in worst}}


def r4(x):
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r4(v) for v in x]
    if isinstance(x, float):
        return round(x, 5)
    return x


def main():
    os.makedirs(OUT, exist_ok=True)
    marketdata.history = snapshot
    book = S.load_book(through=THROUGH)
    days_all = book.days
    k0 = days_all.index([d for d in days_all if d >= config.MODEL_START][0])
    nd = len(days_all)
    days = np.asarray(days_all[k0:])
    px = Px(book)
    log("book", len(days_all), "days, k0", k0, days_all[k0])
    ranks = {k: S.momentum_ranking(book, k, days_all[k])[1] for k in range(k0, nd)}
    log("ranks done")
    res = {"meta": {"days": [str(days[0]), str(days[-1]), len(days)]}}

    # baseline vs run_model
    path = S.run_model(book)
    decs7 = walk(book, k0, ranks, 7, 5)
    tg7 = targets(book, decs7, 7, "a")
    b0 = sim(px, tg7, k0, nd, 0.0)
    err = float(np.max(np.abs(b0["close"] - path.close)))
    rm_reb = {d: t for d, t in path.rebalances.items()}
    my_reb = {days_all[k]: t for k, t in tg7.items()}
    same_dec = set(rm_reb) == set(my_reb) and all(
        set(rm_reb[d]) == set(my_reb[d]) and max(abs(rm_reb[d][x] - my_reb[d][x]) for x in rm_reb[d]) < 1e-12
        for d in rm_reb)
    res["baseline_check"] = {"max_abs_close_err_vs_run_model": err, "decisions_identical": same_dec,
                             "Y26_0bp": wmet(days, b0, "Y26")["ret"],
                             "run_model_Y26": float(path.close[-1] - 1)}
    log("baseline", res["baseline_check"])

    COSTS = {"0bp": 0.0, "10bp": 0.001}
    sims, tgs, decs_all = {}, {}, {}
    for buf in (5, 0):
        for n in range(1, 13):
            d = walk(book, k0, ranks, n, buf)
            decs_all[(n, buf)] = d
            for wt in "abc":
                tg = targets(book, d, n, wt)
                name = f"Q1_{wt}_b{buf}_N{n}"
                tgs[name] = tg
                for c, cv in COSTS.items():
                    sims[(name, c)] = sim(px, tg, k0, nd, cv)
    log("Q1 sims", len(sims))
    BASE_NAME = "Q1_a_b5_N7"
    q1 = {name: {c: allw(days, sims[(name, c)]) for c in COSTS} for name in tgs}
    res["q1"] = r4({k: v for k, v in q1.items() if "_b5_" in k})

    # selection on SEL (ret/|mdd|), 10bp and 0bp
    def ss(m):
        return m["ret"] / abs(m["mdd"]) if m["mdd"] < 0 else float("inf")
    sel = {}
    for c in COSTS:
        pools = {f"{wt}_b5": [f"Q1_{wt}_b5_N{n}" for n in range(1, 13)] for wt in "abc"}
        pools["all72"] = list(tgs)
        for pn, names in pools.items():
            best = max(names, key=lambda x: ss(q1[x][c]["SEL"]))
            sel[f"{pn}_{c}"] = {"chosen": best, "SEL_score": ss(q1[best][c]["SEL"]),
                                "CONF": q1[best][c]["CONF"]["ret"], "Q": q1[best][c]["Q"]["ret"],
                                "base_CONF": q1[BASE_NAME][c]["CONF"]["ret"], "base_Q": q1[BASE_NAME][c]["Q"]["ret"]}
        # predictive value of SEL across all 72
        names = list(tgs)
        a = pd.Series([ss(q1[x][c]["SEL"]) for x in names])
        for w in ("CONF", "Q"):
            bb = pd.Series([q1[x][c][w]["ret"] for x in names])
            sel[f"spearman_SELscore_vs_{w}_{c}"] = float(a.rank().corr(bb.rank()))
            sel[f"share_beating_base_{w}_{c}"] = float((bb > q1[BASE_NAME][c][w]["ret"] + 1e-12).mean())
            ib = int(bb.idxmax())
            sel[f"expost_best_{w}_{c}"] = {"name": names[ib], "ret": float(bb.max())}
            sel[f"base_rank_{w}_{c}"] = int((bb > q1[BASE_NAME][c][w]["ret"] + 1e-12).sum()) + 1
    res["selection"] = r4(sel)
    log("selection done")

    # full investment N=1..3 (b, c) summary 10bp
    res["full_N1_3"] = r4({f"{wt}_N{n}": {w: q1[f"Q1_{wt}_b5_N{n}"]["10bp"][w] for w in ("Y26", "SEL", "CONF", "Q", "JUL")}
                           for wt in "bc" for n in (1, 2, 3)})

    # Q2 cash rules on N7 keep sizing
    fl = flags(book, decs7)
    q2, q2sims = {}, {}
    rng = np.random.default_rng(20261208)
    for rule in ("C1", "C2", "C3", "C5"):
        cashed = {k: {x for x, f in rec.items() if f[rule]} for k, rec in fl.items()}
        tg = {k: {x: q for x, q in tg7[k].items() if x not in cashed[k]} for k in tg7}
        weeks = [k for k in cashed if cashed[k]]
        out = {"cash_weeks": len(weeks), "of_weeks": len(cashed),
               "cash_weeks_CONF": sum(1 for k in weeks if days_all[k] >= "2026-09-01"),
               "cash_weeks_SEL": sum(1 for k in weeks if days_all[k] <= "2026-08-31")}
        for c, cv in COSTS.items():
            s = sim(px, tg, k0, nd, cv)
            q2sims[(rule, c)] = s
            base = sims[(BASE_NAME, c)]
            ctrl = control(base, s)
            out[c] = {"var": allw(days, s), "same_exposure": {w: wmet(days, ctrl, w)["ret"] for w in WIN}}
            if c == "10bp" and weeks:
                draws = {w: [] for w in ("SEL", "CONF", "Q")}
                for _ in range(500):
                    rc = {k: set(rng.choice(decs7[k]["sel"], size=len(cashed[k]), replace=False).tolist())
                          if cashed[k] else set() for k in cashed}
                    tr = {k: {x: q for x, q in tg7[k].items() if x not in rc[k]} for k in tg7}
                    sr = sim(px, tr, k0, nd, cv)
                    for w in draws:
                        draws[w].append(wmet(days, sr, w)["ret"])
                out["random_pct"] = {}
                for w in draws:
                    arr = np.array(draws[w])
                    v = out[c]["var"][w]["ret"]
                    out["random_pct"][w] = float(((arr < v).sum() + 0.5 * (arr == v).sum()) / len(arr) * 100)
                out["random_median"] = {w: float(np.median(draws[w])) for w in draws}
            out[c]["drop_weeks_CONF"] = drop_weeks(days, s, base, "CONF")
            out[c]["drop_weeks_Q"] = drop_weeks(days, s, base, "Q")
        q2[rule] = out
    res["q2"] = r4(q2)
    log("Q2 done")

    # few weeks dependence for Q1 key variants (10bp)
    fw = {}
    for name in ["Q1_b_b5_N1", "Q1_b_b5_N2", "Q1_c_b5_N2", "Q1_a_b5_N2", "Q1_a_b5_N8", "Q1_b_b5_N6",
                 "Q1_c_b5_N10", "Q1_c_b5_N12", "Q1_a_b5_N1"]:
        fw[name] = {w: drop_weeks(days, sims[(name, "10bp")], sims[(BASE_NAME, "10bp")], w) for w in ("CONF", "Q")}
        fw[name]["same_exposure_CONF_Q"] = {w: wmet(days, control(sims[(BASE_NAME, "10bp")], sims[(name, "10bp")]), w)["ret"]
                                            for w in ("CONF", "Q")}
    res["few_weeks"] = r4(fw)

    # leave-one-stock-out (10bp): baseline, a N2, b N2, b N1, C2/C3/C5 keep N7
    held = set()
    for name in ("Q1_a_b5_N7", "Q1_b_b5_N2", "Q1_b_b5_N1"):
        for k, t in tgs[name].items():
            if days_all[k] >= "2026-08-01":
                held |= set(t)
    loo = {}
    for x in sorted(held, key=lambda z: book.ticker[z]):
        rec = {}
        for (n, wt) in ((7, "a"), (2, "a"), (2, "b"), (1, "b")):
            d = walk(book, k0, ranks, n, 5, drop=frozenset({x}))
            s = sim(px, targets(book, d, n, wt), k0, nd, 0.001)
            rec[f"{wt}N{n}"] = {w: wmet(days, s, w)["ret"] for w in ("CONF", "Q")}
            if (n, wt) == (7, "a"):
                tgx = targets(book, d, 7, "a")
                flx = flags(book, d)
                for rule in ("C2", "C3", "C5"):
                    tr = {k: {y: q for y, q in tgx[k].items() if not flx[k][y][rule]} for k in tgx}
                    sr = sim(px, tr, k0, nd, 0.001)
                    rec[rule] = {w: wmet(days, sr, w)["ret"] for w in ("CONF", "Q")}
        loo[book.ticker[x]] = rec
    # summary: for each variant, range of (variant - base) under LOO
    loo_sum = {}
    for v in ("aN2", "bN2", "bN1", "C2", "C3", "C5"):
        for w in ("CONF", "Q"):
            diffs = {t: r[v][w] - r["aN7"][w] for t, r in loo.items()}
            tmax = max(diffs, key=diffs.get)
            tmin = min(diffs, key=diffs.get)
            loo_sum[f"{v}_{w}"] = {"min_diff": diffs[tmin], "min_drop": tmin, "max_diff": diffs[tmax],
                                   "max_drop": tmax, "share_var_beats_base": float(np.mean([d > 0 for d in diffs.values()]))}
    res["loo"] = r4({"held_since_Aug": len(held), "summary": loo_sum, "detail": loo})
    log("LOO done", len(held))

    # CONF vs Q overlap
    ic = set(np.flatnonzero((days >= WIN["CONF"][0]) & (days <= WIN["CONF"][1])))
    iq = set(np.flatnonzero((days >= WIN["Q"][0]) & (days <= WIN["Q"][1])))
    wk_c = {S.iso_week(days[i]) for i in ic}
    wk_q = {S.iso_week(days[i]) for i in iq}
    allnames = [(n, c) for n in tgs for c in COSTS]
    cr = np.array([q1[n][c]["CONF"]["ret"] for n, c in allnames])
    qr = np.array([q1[n][c]["Q"]["ret"] for n, c in allnames])
    extra_days = sorted(str(days[i]) for i in ic - iq)
    diffret = {n: q1[n]["10bp"]["CONF"]["ret"] - q1[n]["10bp"]["Q"]["ret"] for n in tgs}
    res["conf_vs_q"] = r4({"CONF_days": len(ic), "Q_days": len(iq), "Q_subset_of_CONF": iq <= ic,
                           "CONF_only_days": extra_days, "CONF_weeks": len(wk_c), "Q_weeks": len(wk_q),
                           "pearson_ret_144": float(np.corrcoef(cr, qr)[0, 1]),
                           "spearman_ret_144": float(pd.Series(cr).rank().corr(pd.Series(qr).rank())),
                           "CONF_minus_Q_10bp_range": [min(diffret.values()), max(diffret.values())]})

    # rolling monthly choice of N per weighting (own definition: trailing 1m/3m return on 10bp close curves,
    # pick at each month's first session, compound picked curve's daily close returns; switching cost ignored)
    roll = {}
    months = sorted({d[:7] for d in days})
    for wt in "abc":
        names = [f"Q1_{wt}_b5_N{n}" for n in range(1, 13)]
        curves = {x: sims[(x, "10bp")]["close"] for x in names}
        for lb in (1, 3):
            pick, daily = {}, np.ones(len(days))
            for m in months[lb:]:
                i_start = int(np.flatnonzero(np.char.startswith(days.astype(str), m))[0])
                prev_m = months[months.index(m) - lb]
                i_lb = int(np.flatnonzero(np.char.startswith(days.astype(str), prev_m))[0])
                start_val = (lambda cv: cv[i_lb - 1] if i_lb > 0 else 1.0)
                best = max(names, key=lambda x: curves[x][i_start - 1] / start_val(curves[x]))
                pick[m] = best
                nxt = months.index(m) + 1
                i_end = (int(np.flatnonzero(np.char.startswith(days.astype(str), months[nxt]))[0])
                         if nxt < len(months) else len(days))
                cv = curves[best]
                daily[i_start:i_end] = cv[i_start:i_end] / np.r_[cv[i_start - 1], cv[i_start:i_end - 1]]
            curve = {"close": np.cumprod(daily)}
            roll[f"{wt}_trail{lb}m"] = {"picks": {m: p.split("_")[-1] for m, p in pick.items()},
                                        "CONF": wmet(days, curve, "CONF")["ret"], "Q": wmet(days, curve, "Q")["ret"],
                                        "base_CONF": q1[BASE_NAME]["10bp"]["CONF"]["ret"],
                                        "base_Q": q1[BASE_NAME]["10bp"]["Q"]["ret"]}
    res["rolling_own"] = r4(roll)

    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    log("written")


if __name__ == "__main__":
    main()
