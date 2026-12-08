"""Supplementary checks after run.py (decided after seeing run.py output, labelled as such in the JSON).

1. Random-cash placebo inside the §3.1 switch path for the SEL-chosen Q2 variant (C5 keep N7): the switch
   path improved, but in the weekly-only book C5 was at the 11th placebo percentile in CONF/Q.
2. Same-exposure control for the rolling monthly choice of N (weighting a holds cash at N<=3).
3. Per-name P&L of the rolling 3-month choice under weightings b/c in CONF (few-name dependence).

py -X utf8 data/derived/analysis/core_swing_20261208/code/cash_slot/supp.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib as L  # noqa: E402
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("cash_slot_run", os.path.join(HERE, "run.py"))
RUN = importlib.util.module_from_spec(_spec)  # this folder's run.py (core_topn has a run.py too)
_spec.loader.exec_module(RUN)
E = L.E
R = RUN.R
SP = RUN.SP

N_DRAWS = 500
WIN = ("Y26", "SEL", "CONF", "Q", "JUL", "OCTNOV", "REB")


def main():
    book = E.load_book()
    k0 = E.decision_days(book)
    days = book.days[k0:]
    darr = np.asarray(days)
    ranks = E.rankings(book, k0)
    panel = E.Panel(book)
    decs, q1_t = RUN.build_q1(book, k0, ranks)
    q2, _ = RUN.build_q2(book, decs, q1_t)
    out = {"note": "supplementary checks chosen after reading run.py results"}

    # 1. switch-path placebo
    b = pd.read_csv(SP.BASKETS).query("recipe == 'balance' and size == 'published'")
    basket_syms = {s for x in b.executable.dropna() for s in x.split("|")}
    sdays, syms, o, c = SP.panel(book, k0, basket_syms)
    loc = {s: i for i, s in enumerate(syms)}
    gate = SP.soxx_gate(book, k0)
    alt = SP.basket_plans(sdays, loc)

    def vec_plan(targets):
        res = {}
        for k, t in targets.items():
            w = np.zeros(len(syms))
            for key, x in t.items():
                w[loc[book.ticker[key]]] += x
            res[k - k0] = w
        return res

    def sw_rets(targets, cost):
        s = SP.price(sdays, o, c, SP.switched_targets(sdays, o, vec_plan(targets), alt, gate), cost)
        return RUN.ret_windows(darr, s["close"], WIN)

    rng = np.random.default_rng(7)
    sw = {}
    for name in ("Q2_C5_keep_N7", "Q2_C3_keep_N7"):
        v = q2[name]
        counts = {k: len(x) for k, x in v["cashed"].items()}
        gate_on_weeks = {k: bool(gate[k - k0]) for k in v["cashed"]}
        draws = {t: {w: [] for w in WIN} for t, _ in RUN.COSTS}
        for _ in range(N_DRAWS):
            cashed = L.random_cashed(decs[(5, 7)], counts, rng)
            tg = L.cash_targets(decs[(5, 7)], q1_t["Q1_cur_b5_N7"], cashed, 7, "keep")
            for t, cost in RUN.COSTS:
                for w, x in sw_rets(tg, cost).items():
                    draws[t][w].append(x)
        rec = {"cash_weeks_total": sum(1 for x in counts.values() if x),
               "cash_weeks_gate_on": sum(1 for k, x in counts.items() if x and gate_on_weeks[k]),
               "cash_weeks_gate_on_by_window": {w: sum(1 for k, x in counts.items() if x and gate_on_weeks[k]
                                                      and E.C.WINDOWS[w][0] <= book.days[k] <= E.C.WINDOWS[w][1])
                                                for w in WIN}}
        for t, cost in RUN.COSTS:
            act = sw_rets(v["targets"], cost)
            base = sw_rets(q1_t["Q1_cur_b5_N7"], cost)
            rec[t] = {w: {"variant": act[w], "base": base[w], "placebo_median": float(np.median(draws[t][w])),
                          "placebo_pct": float(100 * (np.mean(np.asarray(draws[t][w]) < act[w])
                                                      + 0.5 * np.mean(np.asarray(draws[t][w]) == act[w])))}
                      for w in WIN}
        sw[name] = rec
        print(name, {w: round(rec["10bp"][w]["placebo_pct"]) for w in WIN}, rec["cash_weeks_gate_on_by_window"])
    out["switch_placebo"] = sw

    # 2./3. rolling monthly choice of N: same-exposure control and per-name P&L in CONF
    sims = {}
    for name in q1_t:
        if "_b5_" in name:
            sims[name] = RUN.sim_all(book, panel, q1_t[name], k0)
    flat = {(n, t): s[t] for n, s in sims.items() for t, _ in RUN.COSTS}
    roll = {}
    for wt in RUN.WEIGHTINGS:
        names = [f"Q1_{wt}_b5_N{n}" for n in RUN.NS]
        for lb in (3, 1):
            tag = "10bp"
            curve, picks, fi = R.rolling(days, flat, names, tag, lb)
            # invested fraction path of the chosen variant each day
            month_pick = {p["month"]: p["variant"] for p in picks}
            inv = np.zeros(len(days))
            inv_c = np.zeros(len(days))
            W = np.zeros((len(days), len(panel.keys)))
            for i, d in enumerate(days):
                v = month_pick.get(d[:7])
                if v is None:
                    continue
                inv[i] = flat[(v, tag)]["invested"][i]
                inv_c[i] = flat[(v, tag)]["invested_close"][i]
                W[i] = flat[(v, tag)]["W"][i]
            base = flat[("Q1_cur_b5_N7", tag)]
            ctl = L.control(base, {"invested": inv, "invested_close": inv_c})
            ctl_curve = ctl["close"]
            # per-name P&L (close-to-close approximation along the rolling curve) in CONF
            a, bnd = E.C.WINDOWS["CONF"]
            idx = np.flatnonzero((darr >= a) & (darr <= bnd))
            pnl = np.zeros(len(panel.keys))
            for i in idx:
                prev = curve[i - 1]
                r_cc = np.where(np.isfinite(panel.c[k0 + i]) & np.isfinite(panel.c[k0 + i - 1]) & (panel.c[k0 + i - 1] > 0),
                                panel.c[k0 + i] / panel.c[k0 + i - 1] - 1, 0.0)
                pnl += prev * W[i - 1] * r_cc
            top = np.argsort(pnl)
            roll[f"{wt}_trail{lb}m_{tag}"] = {
                "picks": [(p["month"], p["variant"]) for p in picks],
                "rolling": {w: R.curve_window(days, curve, w, fi) for w in ("Y26", "CONF", "Q")},
                "same_exposure_control": {w: R.curve_window(days, ctl_curve, w, fi) for w in ("Y26", "CONF", "Q")},
                "avg_invested_CONF": float(inv[idx].mean()),
                "conf_pnl_top3": [(book.ticker[panel.keys[j]], float(pnl[j])) for j in top[::-1][:3]],
                "conf_pnl_bottom3": [(book.ticker[panel.keys[j]], float(pnl[j])) for j in top[:3]],
                "conf_pnl_total_approx": float(pnl.sum()),
                "conf_start_value": float(curve[idx[0] - 1]),
            }
            r = roll[f"{wt}_trail{lb}m_{tag}"]
            print(wt, lb, {w: round(r["rolling"][w]["ret"] * 100, 1) for w in r["rolling"]},
                  "ctl", {w: round(r["same_exposure_control"][w]["ret"] * 100, 1) for w in r["rolling"]},
                  "inv", round(r["avg_invested_CONF"], 2), r["conf_pnl_top3"], r["conf_pnl_bottom3"])
    out["rolling_checks"] = roll
    with open(os.path.join(RUN.OUT, "supp.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
