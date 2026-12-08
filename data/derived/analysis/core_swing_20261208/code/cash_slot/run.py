"""Cash-slot study: N=1..12 x weightings (Q1) and cash as a slot competitor (Q2).

py -X utf8 data/derived/analysis/core_swing_20261208/code/cash_slot/run.py
Definitions: lib.py docstring (pre-declared). Outputs: results/cash_slot/.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib as L  # noqa: E402
E = L.E
import importlib.util  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "core_topn"))
_spec = importlib.util.spec_from_file_location("core_topn_run", os.path.join(os.path.dirname(HERE), "core_topn", "run.py"))
R = importlib.util.module_from_spec(_spec)  # core_topn/run.py (same file name as this one)
_spec.loader.exec_module(R)
import switch_path as SP  # noqa: E402
from desk import strategies as S  # noqa: E402

OUT = os.path.join(E.C.RESULTS, "cash_slot")
COSTS = (("0bp", 0.0), ("10bp", 0.001))
NS = list(range(1, 13))
WEIGHTINGS = ("cur", "scaled", "eq")
BUFFERS = (5, 0)
Q2_N = (4, 5, 6, 7, 8, 10)
N_PLACEBO = 500
WIN = list(E.C.WINDOWS)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def metrics(days, sim, name):
    m = E.window_metrics(days, sim, name)
    if m is None:
        return None
    a, b = E.C.WINDOWS[name]
    d = np.asarray(days)
    idx = np.flatnonzero((d >= a) & (d <= b))
    m["avg_names"] = float((sim["W"][idx] > 1e-12).sum(axis=1).mean())
    m.pop("distinct_names", None)
    return m


def sim_all(book, panel, targets, k0):
    out = {}
    for tag, c in COSTS:
        s = E.simulate(book, panel, targets, k0, cost=c)
        mask = np.zeros(len(s["value"]), bool)
        for k in targets:
            mask[k - k0] = True
        s["rebalance_mask"] = mask
        out[tag] = s
    return out


def ret_windows(days_arr, close, names=WIN):
    out = {}
    for w in names:
        a, b = E.C.WINDOWS[w]
        idx = np.flatnonzero((days_arr >= a) & (days_arr <= b))
        i0, i1 = idx[0], idx[-1]
        start = 1.0 if i0 == 0 else close[i0 - 1]
        out[w] = close[i1] / start - 1
    return out


def sel_score(m):
    return m["ret"] / abs(m["mdd"]) if m["mdd"] < 0 else float("inf")


def build_q1(book, k0, ranks):
    decs, targets = {}, {}
    for b in BUFFERS:
        for n in NS:
            decs[(b, n)] = E.rule_walk(book, k0, ranks, n=n, buffer=b)
            for w in WEIGHTINGS:
                targets[f"Q1_{w}_b{b}_N{n}"] = L.weighting_targets(book, decs[(b, n)], n, w)
    return decs, targets


def build_q2(book, decs, q1_targets):
    """name -> (targets, base_name, N, sizing, rule, cashed, decs)."""
    out = {}
    flags = {n: L.flag_table(book, decs[(5, n)]) for n in Q2_N}
    for n in Q2_N:
        rules = L.FLAGS if n == 7 else ("C1", "C2")
        for rule in rules:
            cashed = L.cashed_by(flags[n], rule)
            for sizing, base in (("keep", f"Q1_cur_b5_N{n}"), ("slot", f"Q1_eq_b5_N{n}")):
                tg = L.cash_targets(decs[(5, n)], q1_targets[base], cashed, n, sizing)
                out[f"Q2_{rule}_{sizing}_N{n}"] = {"targets": tg, "base": base, "n": n, "sizing": sizing,
                                                   "rule": rule, "cashed": cashed}
    return out, flags


def main():
    book = E.load_book()
    ref = S.run_model(book)
    k0 = E.decision_days(book)
    days = book.days[k0:]
    darr = np.asarray(days)
    ranks = E.rankings(book, k0)
    panel = E.Panel(book)
    log("book", days[0], days[-1], len(days))

    # ── Q1 ──
    decs, q1_t = build_q1(book, k0, ranks)
    sims = {name: sim_all(book, panel, t, k0) for name, t in q1_t.items()}
    err = float(max(np.max(np.abs(sims["Q1_cur_b5_N7"]["0bp"]["close"] - ref.close)),
                    np.max(np.abs(sims["Q1_cur_b5_N7"]["0bp"]["value"] - ref.value))))
    assert err < 1e-9, err
    log("Q1 sims", len(q1_t), "baseline err", err)

    # ── Q2 ──
    q2, flags = build_q2(book, decs, q1_t)
    for name, v in q2.items():
        sims[name] = sim_all(book, panel, v["targets"], k0)
    log("Q2 sims", len(q2))

    summary = {}
    for name, s in sims.items():
        summary[name] = {tag: {w: metrics(days, s[tag], w) for w in WIN} for tag, _ in COSTS}

    # Q2 controls: same exposure and random-cash placebo
    rng = np.random.default_rng(20261208)
    q2_extra = {}
    for name, v in q2.items():
        base = sims[v["base"]]
        rec = {"same_exposure": {}, "placebo_pct": {}, "placebo_median": {}}
        for tag, _ in COSTS:
            ctl = L.control(base[tag], sims[name][tag])
            rec["same_exposure"][tag] = {w: (lambda m: m and {"ret": m["ret"], "mdd": m["mdd"]})(
                E.window_metrics(days, ctl, w)) for w in WIN}
        counts = {k: len(c) for k, c in v["cashed"].items()}
        draws = {tag: {w: [] for w in WIN} for tag, _ in COSTS}
        if sum(counts.values()) > 0:
            for _ in range(N_PLACEBO):
                cashed = L.random_cashed(decs[(5, v["n"])], counts, rng)
                tg = L.cash_targets(decs[(5, v["n"])], q1_t[v["base"]], cashed, v["n"], v["sizing"])
                for tag, c in COSTS:
                    s = E.simulate(book, panel, tg, k0, cost=c)
                    for w, x in ret_windows(darr, s["close"]).items():
                        draws[tag][w].append(x)
            for tag, _ in COSTS:
                act = ret_windows(darr, sims[name][tag]["close"])
                rec["placebo_pct"][tag] = {w: float(100 * (np.mean(np.asarray(draws[tag][w]) < act[w])
                                                           + 0.5 * np.mean(np.asarray(draws[tag][w]) == act[w])))
                                           for w in WIN}
                rec["placebo_median"][tag] = {w: float(np.median(draws[tag][w])) for w in WIN}
        n_weeks = len(v["cashed"])
        cash_weeks = [k for k, c in v["cashed"].items() if c]
        y = (darr >= "2026-01-02")
        rec["weeks"] = n_weeks
        rec["weeks_with_cash"] = len(cash_weeks)
        rec["avg_cash_slots_per_week"] = float(np.mean([len(c) for c in v["cashed"].values()]))
        rec["avg_invested_Y26"] = float(sims[name]["0bp"]["invested"][y].mean())
        rec["base_avg_invested_Y26"] = float(sims[v["base"]]["0bp"]["invested"][y].mean())
        rec["avg_cash_share_added_Y26"] = rec["base_avg_invested_Y26"] - rec["avg_invested_Y26"]
        rec["weeks_with_cash_by_window"] = {w: sum(1 for k in cash_weeks if E.C.WINDOWS[w][0] <= book.days[k] <= E.C.WINDOWS[w][1])
                                            for w in WIN}
        q2_extra[name] = rec
        log("placebo", name, rec["weeks_with_cash"], "cash weeks")

    # ── forward ──
    fwd = {"q1": {}, "q2": {}}
    for tag, _ in COSTS:
        groups = {f"{w}_b{b}": [f"Q1_{w}_b{b}_N{n}" for n in NS] for w in WEIGHTINGS for b in BUFFERS}
        groups["all72"] = [x for g in list(groups.values()) for x in g]
        for g, names in groups.items():
            best = max(names, key=lambda n: (sel_score(summary[n][tag]["SEL"]), -names.index(n)))
            fwd["q1"][f"{tag}_{g}"] = {"chosen": best, "sel_score": sel_score(summary[best][tag]["SEL"]),
                                       "metrics": {w: summary[best][tag][w] for w in ("SEL", "CONF", "Q", "Y26")},
                                       "ranking_sel": sorted(((n, sel_score(summary[n][tag]["SEL"])) for n in names),
                                                             key=lambda x: -x[1])[:5]}
        names2 = list(q2)
        best2 = max(names2, key=lambda n: (sel_score(summary[n][tag]["SEL"]), -names2.index(n)))
        fwd["q2"][tag] = {"chosen": best2, "sel_score": sel_score(summary[best2][tag]["SEL"]),
                          "metrics": {w: summary[best2][tag][w] for w in ("SEL", "CONF", "Q", "Y26")},
                          "base": q2[best2]["base"],
                          "base_metrics": {w: summary[q2[best2]["base"]][tag][w] for w in ("SEL", "CONF", "Q", "Y26")},
                          "baseline_rule_sel_score": sel_score(summary["Q1_cur_b5_N7"][tag]["SEL"]),
                          "ranking_sel": sorted(((n, sel_score(summary[n][tag]["SEL"])) for n in names2),
                                                key=lambda x: -x[1])[:8]}
    # rolling monthly choice
    flat = {}
    for name, s in sims.items():
        for tag, _ in COSTS:
            flat[(name, tag)] = s[tag]
    roll = {}
    pools = {f"q1_{w}_b5": [f"Q1_{w}_b5_N{n}" for n in NS] for w in WEIGHTINGS}
    pools["q2_N7_plus_base"] = ["Q1_cur_b5_N7"] + [n for n in q2 if q2[n]["n"] == 7]
    for pool, names in pools.items():
        for tag, _ in COSTS:
            for lb in (3, 1):
                curve, picks, fi = R.rolling(days, flat, names, tag, lb)
                base_curve = flat[("Q1_cur_b5_N7", tag)]["close"]
                roll[f"{pool}_{tag}_trail{lb}m"] = {
                    "picks": picks,
                    "Apr_Dec": R.curve_window(days, curve, "Y26", fi),
                    "CONF": R.curve_window(days, curve, "CONF", fi),
                    "Q": R.curve_window(days, curve, "Q", fi),
                    "baseline_Apr_Dec": R.curve_window(days, base_curve, "Y26", fi),
                    "baseline_CONF": R.curve_window(days, base_curve, "CONF", fi),
                    "baseline_Q": R.curve_window(days, base_curve, "Q", fi)}
    log("forward done")

    # ── switch path (§3.1) ──
    b = pd.read_csv(SP.BASKETS).query("recipe == 'balance' and size == 'published'")
    basket_syms = {s for x in b.executable.dropna() for s in x.split("|")}
    sdays, syms, o, c = SP.panel(book, k0, basket_syms)
    loc = {s: i for i, s in enumerate(syms)}
    gate = SP.soxx_gate(book, k0)
    alt = SP.basket_plans(sdays, loc)

    def vec_plan(targets):
        out = {}
        for k, t in targets.items():
            w = np.zeros(len(syms))
            for key, x in t.items():
                w[loc[book.ticker[key]]] += x
            out[k - k0] = w
        return out

    sw_names = ["Q1_cur_b5_N7", fwd["q2"]["10bp"]["chosen"], fwd["q2"]["0bp"]["chosen"],
                fwd["q1"]["10bp_all72"]["chosen"], fwd["q1"]["0bp_all72"]["chosen"],
                fwd["q1"]["10bp_cur_b5"]["chosen"], fwd["q1"]["10bp_scaled_b5"]["chosen"],
                fwd["q1"]["10bp_eq_b5"]["chosen"], "Q2_C1_keep_N7", "Q2_C2_keep_N7"]
    sw_names = list(dict.fromkeys(sw_names))
    tg_all = {**q1_t, **{n: v["targets"] for n, v in q2.items()}}
    switch = {}
    for nm in sw_names:
        sched = SP.switched_targets(sdays, o, vec_plan(tg_all[nm]), alt, gate)
        for tag, cost in COSTS:
            s = SP.price(sdays, o, c, sched, cost)
            switch.setdefault(nm, {})[tag] = {w: E.window_metrics(sdays, s, w) for w in WIN}
    prior = json.load(open(os.path.join(E.OUT, "switch_summary.json"), encoding="utf-8"))["variants"]["BASE"]
    sw_repro = max(abs(switch["Q1_cur_b5_N7"][t][w]["ret"] - prior[t][w]["ret"]) for t in ("0bp", "10bp") for w in WIN)
    log("switch done, repro err vs core_topn switch_summary", sw_repro)

    # ── lookahead ──
    pb = E.perturbed_book(book)
    pranks = E.rankings(pb, k0)
    pdecs, pq1 = build_q1(pb, k0, pranks)
    pq2, _ = build_q2(pb, pdecs, pq1)
    ppanel = E.Panel(pb)
    cut = int(np.searchsorted(darr, "2026-09-01"))
    ptg = {**pq1, **{n: v["targets"] for n, v in pq2.items()}}
    la = {"cut_day": days[cut], "n_checked": 0, "decisions_identical": True, "equity_identical": True,
          "post_cut_changed": 0}
    for nm, t in tg_all.items():
        same = all(ptg[nm].get(k) == t[k] for k in t if k - k0 < cut) and \
            set(k for k in ptg[nm] if k - k0 < cut) == set(k for k in t if k - k0 < cut)
        ps = E.simulate(pb, ppanel, ptg[nm], k0, cost=0.001)
        s = sims[nm]["10bp"]
        eq = bool(np.array_equal(ps["close"][:cut], s["close"][:cut]) and np.array_equal(ps["value"][:cut], s["value"][:cut]))
        la["n_checked"] += 1
        la["decisions_identical"] &= same
        la["equity_identical"] &= eq
        la["post_cut_changed"] += int(not np.allclose(ps["close"][cut:], s["close"][cut:]))
    log("lookahead", la)

    # ── outputs ──
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name, rec in summary.items():
        for tag, ws in rec.items():
            for w, m in ws.items():
                rows.append({"config": name, "cost": tag, "window": w, **(m or {})})
    tab = pd.DataFrame(rows)
    tab[tab.config.str.startswith("Q1_")].to_csv(os.path.join(OUT, "q1_table.csv"), index=False, float_format="%.6f")
    q2rows = []
    for name, rec in q2_extra.items():
        for tag, _ in COSTS:
            for w in WIN:
                m = summary[name][tag][w]
                bm = summary[q2[name]["base"]][tag][w]
                q2rows.append({"config": name, "cost": tag, "window": w, "ret": m["ret"], "mdd": m["mdd"],
                               "avg_invested": m["avg_invested"], "base_ret": bm["ret"],
                               "same_exposure_ret": rec["same_exposure"][tag][w]["ret"],
                               "placebo_pct": rec["placebo_pct"].get(tag, {}).get(w),
                               "placebo_median": rec["placebo_median"].get(tag, {}).get(w),
                               "cash_weeks_in_window": rec["weeks_with_cash_by_window"][w]})
    pd.DataFrame(q2rows).to_csv(os.path.join(OUT, "q2_table.csv"), index=False, float_format="%.6f")
    flag_rows = []
    for n, ft in flags.items():
        for k, rec in ft.items():
            for key, f in rec.items():
                flag_rows.append({"N": n, "decision_session": book.days[k], "symbol": book.ticker[key], **f})
    pd.DataFrame(flag_rows).to_csv(os.path.join(OUT, "q2_flags_weekly.csv"), index=False)
    meta = {
        "baseline_reproduction_max_abs_err": err,
        "days": [days[0], days[-1], len(days)],
        "n_q1_configs": len(q1_t), "n_q2_configs": len(q2), "costs": [t for t, _ in COSTS],
        "n_sims_main": 2 * (len(q1_t) + len(q2)),
        "placebo_draws_per_q2_config": N_PLACEBO,
        "n_placebo_sims": sum(2 * N_PLACEBO for v in q2.values() if any(v["cashed"].values())),
        "scaled_caps": {n: L.scaled_caps(n) for n in NS},
        "definitions": L.__doc__,
        "control_note": "same_exposure = base book returns x (variant invested / base invested); base = Q1_cur (sizing keep) or Q1_eq (sizing slot) at the same N",
        "placebo_note": "each week the same number of selected names as the rule flagged go to cash, chosen uniformly at random; percentile = share of draws below the variant (+half ties)",
        "switch_note": "§3.1: weekly plan while SOXX prev close >= SMA100 else FINVIZ monthly balance basket; Nov basket held 12/01-12/07",
        "switch_baseline_repro_err_vs_core_topn": sw_repro,
    }
    out = {"meta": meta, "summary": summary, "q2_controls": q2_extra, "forward": fwd, "rolling": roll,
           "switch": switch, "lookahead": la}
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    log("done")


if __name__ == "__main__":
    main()
