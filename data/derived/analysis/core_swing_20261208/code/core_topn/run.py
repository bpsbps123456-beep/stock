"""Stream A1 core_topn: keep only the top N of the weekly 7-stock rule (and S/E controls).

py -X utf8 data/derived/analysis/core_swing_20261208/code/core_topn/run.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E  # noqa: E402
from desk import strategies as S  # noqa: E402

COST = 0.001
NS = range(1, 8)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def build_targets(book, decs_base, decs_s, ranks_unused=None):
    """name -> {"targets": {k: tgt}, "rows": [weekly rows]}."""
    out = {}
    base_t = {k: d["target"] for k, d in decs_base.items()}
    rows = []
    for k, d in decs_base.items():
        names = E.order_names(d, "R")
        for key in names:
            rows.append({"decision_session": d["day"], "symbol": book.ticker[key], "rank": d["rank"][key],
                         "weight": d["target"].get(key, 0.0), "not_kept": ""})
    out["BASE"] = {"targets": base_t, "rows": rows}
    for sizing in ("slot", "orig", "full"):
        for order in ("R", "W"):
            for n in NS:
                name = f"K_{sizing}_{order}_N{n}"
                tg, rows = {}, []
                for k, d in decs_base.items():
                    t, kept, rest = E.k_target(book, d, n, order, sizing)
                    tg[k] = t
                    rest_r = " ".join(book.ticker[x] for x in sorted(rest, key=lambda x: d["rank"][x]))
                    for key in kept:
                        rows.append({"decision_session": d["day"], "symbol": book.ticker[key],
                                     "rank": d["rank"][key], "weight": t.get(key, 0.0), "not_kept": rest_r})
                out[name] = {"targets": tg, "rows": rows}
    for bname, decs_n in decs_s.items():
        for n in NS:
            name = f"S_{bname}_N{n}"
            tg, rows = {}, []
            for k, d in decs_n[n].items():
                tg[k] = d["target"]
                for key in sorted(d["selected"], key=lambda x: d["rank"][x]):
                    rows.append({"decision_session": d["day"], "symbol": book.ticker[key], "rank": d["rank"][key],
                                 "weight": d["target"].get(key, 0.0), "not_kept": ""})
            out[name] = {"targets": tg, "rows": rows}
    for n in NS:
        name = f"E_N{n}"
        tg, rows = {}, []
        for k, d in decs_base.items():
            t, top = E.e_target(book, d, n)
            tg[k] = t
            for key in top:
                rows.append({"decision_session": d["day"], "symbol": book.ticker[key], "rank": d["rank"][key],
                             "weight": t.get(key, 0.0), "not_kept": ""})
        out[name] = {"targets": tg, "rows": rows}
    return out


def decisions_all(book, k0, ranks):
    base = E.rule_walk(book, k0, ranks)
    s = {"b5": {n: E.rule_walk(book, k0, ranks, n=n, buffer=5) for n in NS},
         "bs": {n: E.rule_walk(book, k0, ranks, n=n, buffer=int(round(5 * n / 7))) for n in NS}}
    return base, s


def run_all(book, variants, k0, panel):
    sims = {}
    for name, v in variants.items():
        for c, tag in ((0.0, "0bp"), (COST, "10bp")):
            sim = E.simulate(book, panel, v["targets"], k0, cost=c)
            mask = np.zeros(len(sim["value"]), bool)
            for k in v["targets"]:
                mask[k - k0] = True
            sim["rebalance_mask"] = mask
            sims[(name, tag)] = sim
    return sims


def control(base, var):
    """Baseline stock book at the variant's exposure: base returns x (variant / base invested)."""
    bv, bc = base["value"], base["close"]
    n = len(bv)
    fo = np.divide(var["invested_close"], base["invested_close"], out=np.zeros(n), where=base["invested_close"] > 0)
    fi = np.divide(var["invested"], base["invested"], out=np.zeros(n), where=base["invested"] > 0)
    out_v, out_c = np.empty(n), np.empty(n)
    v = 1.0
    for t in range(n):
        if t > 0:
            v = v * (1 + fo[t - 1] * (bv[t] / bc[t - 1] - 1))
        out_v[t] = v
        out_c[t] = v * (1 + fi[t] * (bc[t] / bv[t] - 1))
        v = out_c[t]
    return {"value": out_v, "close": out_c}


def month_starts(days):
    out = []
    for i, d in enumerate(days):
        if i == 0 or d[:7] != days[i - 1][:7]:
            out.append(i)
    return out


def rolling(days, sims, names, tag, lookback_m):
    """Each month from April: use the variant with the best trailing return (closes at the end of
    the previous month vs lookback_m months before). Chain close-to-close returns; on a switch,
    charge the 10bp one-way cost on the weight difference after that open (10bp book only)."""
    ms = month_starts(days)
    mi = {days[i][:7]: i for i in ms}
    months = [m for m in sorted(mi) if m >= "2026-04"]
    close = {n: sims[(n, tag)]["close"] for n in names}
    W = {n: sims[(n, tag)]["W"] for n in names}

    def c_at(n, i):  # close at index i, i = -1 -> initial 1.0
        return 1.0 if i < 0 else close[n][i]

    curve = np.full(len(days), np.nan)
    v = 1.0
    picks = []
    prev = None
    first_i = mi[months[0]]
    for j, m in enumerate(months):
        i0 = mi[m]
        i1 = mi[months[j + 1]] - 1 if j + 1 < len(months) else len(days) - 1
        all_m = sorted(mi)
        pos = all_m.index(m)
        back = all_m[pos - lookback_m] if pos - lookback_m >= 0 else None
        e_prev = i0 - 1
        s_prev = (mi[back] - 1) if back is not None else -1
        score = {n: c_at(n, e_prev) / c_at(n, s_prev) - 1 for n in names}
        best = max(names, key=lambda n: (score[n], -names.index(n)))
        picks.append({"month": m, "variant": best, "trailing_ret": score[best]})
        for i in range(i0, i1 + 1):
            r = close[best][i] / c_at(best, i - 1) - 1
            if i == i0 and prev is not None and prev != best and tag == "10bp":
                v *= 1 - E_COST * float(np.abs(W[best][i] - W[prev][i]).sum())
            v *= 1 + r
            curve[i] = v
        prev = best
    return curve, picks, first_i


E_COST = COST


def curve_window(days, curve, name, first_valid):
    a, b = E.C.WINDOWS[name]
    d = np.asarray(days)
    idx = np.flatnonzero((d >= a) & (d <= b) & (np.arange(len(d)) >= first_valid))
    if len(idx) == 0:
        return None
    i0, i1 = idx[0], idx[-1]
    start = curve[i0 - 1] if i0 > 0 and np.isfinite(curve[i0 - 1]) else 1.0
    c = np.r_[start, curve[i0:i1 + 1]]
    return {"ret": float(c[-1] / c[0] - 1), "mdd": float((c / np.maximum.accumulate(c) - 1).min()),
            "from": days[i0], "to": days[i1]}


def contributions(book, panel, sim, k0):
    """Dollar P&L per key along the open-to-open path (+ final intraday mark)."""
    W, val = sim["W"], sim["value"]
    n = len(val)
    pnl = np.zeros(W.shape[1])
    for t in range(1, n):
        pnl += val[t - 1] * W[t - 1] * panel.r_on[k0 + t]
    pnl += val[-1] * W[-1] * panel.r_id[k0 + n - 1]
    return pnl


def main():
    book = E.load_book()
    ref = S.run_model(book)
    k0 = E.decision_days(book)
    days = book.days[k0:]
    ranks = E.rankings(book, k0)
    panel = E.Panel(book)
    base_dec, s_dec = decisions_all(book, k0, ranks)
    variants = build_targets(book, base_dec, s_dec)
    log("variants", len(variants))
    sims = run_all(book, variants, k0, panel)
    # exact reproduction of run_model
    err = float(max(np.max(np.abs(sims[("BASE", "0bp")]["close"] - ref.close)),
                    np.max(np.abs(sims[("BASE", "0bp")]["value"] - ref.value))))
    assert err < 1e-9, err
    for n7 in ("K_slot_R_N7", "K_orig_R_N7", "K_orig_W_N7", "K_full_R_N7", "S_b5_N7", "S_bs_N7"):
        if n7.startswith("K_slot"):
            continue
        e2 = float(np.max(np.abs(sims[(n7, "0bp")]["close"] - ref.close)))
        assert e2 < 1e-9, (n7, e2)
    log("baseline reproduced, err", err, "final", ref.close[-1] - 1)

    # metrics
    base0, base10 = sims[("BASE", "0bp")], sims[("BASE", "10bp")]
    summary_var = {}
    for (name, tag), sim in sims.items():
        rec = summary_var.setdefault(name, {})
        rec[tag] = E.all_windows(days, sim)
        if name != "BASE":
            ctl = control(base0 if tag == "0bp" else base10, sim)
            rec[tag + "_control"] = {w: (lambda m: m and {"ret": m["ret"], "mdd": m["mdd"]})(
                E.window_metrics(days, ctl, w)) for w in E.C.WINDOWS}
    os.makedirs(E.OUT, exist_ok=True)
    # equity + weekly files
    for name, v in variants.items():
        s0, s1 = sims[(name, "0bp")], sims[(name, "10bp")]
        pd.DataFrame({"session": days, "open": s0["value"], "close": s0["close"], "open_10bp": s1["value"],
                      "close_10bp": s1["close"], "invested": s0["invested"]}).to_csv(
            os.path.join(E.OUT, f"equity_{name}.csv"), index=False, float_format="%.10f")
        pd.DataFrame(v["rows"]).to_parquet(os.path.join(E.OUT, f"weekly_{name}.parquet"), index=False)
    log("files written")

    # forward (i): best on SEL by ret/|mdd| among all variants (10bp, BASE excluded as duplicate of N7)
    cand = [n for n in variants if n != "BASE"]

    def score(n, tag="10bp"):
        m = summary_var[n][tag]["SEL"]
        return m["ret"] / abs(m["mdd"]) if m["mdd"] < 0 else np.inf

    fwd = {}
    for tag in ("10bp", "0bp"):
        ranked = sorted(cand, key=lambda n: -score(n, tag))
        best = ranked[0]
        fwd[tag] = {"chosen": best, "sel_score": score(best, tag),
                    "top5": [(n, score(n, tag)) for n in ranked[:5]],
                    "chosen_metrics": {w: summary_var[best][tag][w] for w in ("SEL", "CONF", "Q", "Y26")},
                    "baseline_metrics": {w: summary_var["BASE"][tag][w] for w in ("SEL", "CONF", "Q", "Y26")},
                    "baseline_sel_score": summary_var["BASE"][tag]["SEL"]["ret"] / abs(summary_var["BASE"][tag]["SEL"]["mdd"]),
                    "baseline_rank_on_sel": ranked.index("K_orig_R_N7") + 1}
    # forward (ii): rolling monthly
    roll = {}
    for tag in ("10bp", "0bp"):
        for lb in (3, 1):
            curve, picks, fi = rolling(days, sims, cand, tag, lb)
            base_curve = sims[("BASE", tag)]["close"]
            roll[f"{tag}_trail{lb}m"] = {
                "picks": picks,
                "Y_Apr_Dec": curve_window(days, curve, "Y26", fi),
                "Q": curve_window(days, curve, "Q", fi),
                "CONF": curve_window(days, curve, "CONF", fi),
                "baseline_Y_Apr_Dec": curve_window(days, base_curve, "Y26", fi),
                "baseline_Q": curve_window(days, base_curve, "Q", fi),
            }
    log("forward done")

    # leave-one-stock-out for K_slot_R_N4
    target_name = "K_slot_R_N4"
    pnl = contributions(book, panel, sims[(target_name, "0bp")], k0)
    top5 = [panel.keys[i] for i in np.argsort(-pnl)[:5]]
    loo = {"contributors": [{"symbol": book.ticker[k], "pnl_usd_per_1": float(pnl[panel.idx[k]])} for k in top5],
           "full": {w: summary_var[target_name]["0bp"][w] for w in ("Y26", "SEL", "CONF", "Q")},
           "baseline_full": {w: summary_var["BASE"]["0bp"][w] for w in ("Y26", "SEL", "CONF", "Q")},
           "drops": []}
    for key in top5:
        dec = E.rule_walk(book, k0, ranks, drop=frozenset([key]))
        tg = {k: E.k_target(book, d, 4, "R", "slot")[0] for k, d in dec.items()}
        sim = E.simulate(book, panel, tg, k0)
        base_drop = E.simulate(book, panel, {k: d["target"] for k, d in dec.items()}, k0)
        tg_cash = {k: {x: w for x, w in t.items() if x != key} for k, t in variants[target_name]["targets"].items()}
        sim_cash = E.simulate(book, panel, tg_cash, k0)
        loo["drops"].append({"symbol": book.ticker[key],
                             "universe_drop": {w: E.window_metrics(days, sim, w) for w in ("Y26", "SEL", "CONF", "Q")},
                             "baseline_universe_drop": {w: E.window_metrics(days, base_drop, w) for w in ("Y26", "SEL", "CONF", "Q")},
                             "slot_as_cash": {w: E.window_metrics(days, sim_cash, w) for w in ("Y26", "SEL", "CONF", "Q")}})
    log("loo done")

    # lookahead check
    pb = E.perturbed_book(book)
    pranks = E.rankings(pb, k0)
    pbase, ps = decisions_all(pb, k0, pranks)
    pvars = build_targets(pb, pbase, ps)
    ppanel = E.Panel(pb)
    cut = int(np.searchsorted(np.asarray(days), "2026-09-01"))
    la = {"cut_index": cut, "cut_day": days[cut], "checked": [], "all_identical": True}
    for name in list(variants):
        same_dec = all(pvars[name]["targets"][k] == variants[name]["targets"][k]
                       for k in variants[name]["targets"] if k - k0 < cut)
        ps_sim = E.simulate(pb, ppanel, pvars[name]["targets"], k0, cost=COST)
        s = sims[(name, "10bp")]
        same_eq = bool(np.array_equal(ps_sim["value"][:cut], s["value"][:cut]) and
                       np.array_equal(ps_sim["close"][:cut], s["close"][:cut]))
        after_diff = bool(not np.allclose(ps_sim["close"][cut:], s["close"][cut:]))
        la["checked"].append({"variant": name, "decisions_identical": same_dec, "equity_identical": same_eq,
                              "post_cut_changed": after_diff})
        la["all_identical"] &= same_dec and same_eq
    la["n_variants"] = len(la["checked"])
    la["n_post_cut_changed"] = sum(c["post_cut_changed"] for c in la["checked"])
    log("lookahead", la["all_identical"])

    meta = {
        "baseline_reproduction_max_abs_err": err,
        "baseline_close_last_minus_1": float(ref.close[-1] - 1),
        "days": [days[0], days[-1], len(days)],
        "n_rebalances": len(base_dec),
        "n_variants": len(variants) - 1,
        "n_configs_with_cost": 2 * (len(variants) - 1),
        "families": {"K": "3 sizing x 2 order x N1..7 = 42", "S": "2 buffers x N1..7 = 14", "E": "N1..7 = 7"},
        "cost_model": "one-way 0.10% x sum|target - drifted weight| at each weekly open (10bp); 0bp none",
        "notes": [
            "K_slot: each kept name exactly 1/7, no caps (semis can reach 4/7=57% at N>=4, above the 50% cap)",
            "K_full, S, E: project_caps after renormalising, so N<=3 holds cash (25% stock cap)",
            "E: top N of the residual-momentum ranking without buffer",
            "S_bs buffer = round(5N/7) -> N1..7: 1,1,2,3,4,4,5",
            "control: baseline returns x (variant invested / baseline invested), overnight uses prior-close fraction",
            "rolling: chain chosen variant's close-to-close returns; 10bp book charges switch turnover at the month's first open",
        ],
    }
    summary = {"meta": meta, "variants": summary_var, "forward_sel": fwd, "rolling": roll,
               "leave_one_out_K_slot_R_N4": loo, "lookahead": la}
    with open(os.path.join(E.OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=float)
    log("done")


if __name__ == "__main__":
    main()
