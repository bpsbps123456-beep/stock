"""Stream T: run the pre-declared design (BRIEF.md) on the build stream's inputs.

py -X utf8 data/derived/analysis/finviz_smallcap_20261208/code/test/st_run.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import st_engine as G  # noqa: E402

I, SP, E = G.I, G.SP, G.E
T0 = time.time()
COSTS = {"0bp": 0.0, "10bp": 0.001, "25bp": 0.0025}
DEC_MODES = ("dec_rebuilt", "hold_nov")
BREADTH = {"S1": 4, "S0": 3, "S3": 2, "S2": 1}   # tie -> broader band (S1 superset of S0 and S3; S3 superset of S2)
N_PLACEBO = 500


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ───────────────────────── reproduction ─────────────────────────
def reproduce(w, desk_t):
    """Switch-path ledger of core_swing switch_path.py: USD 0bp Y26 +208.9% (Nov basket held in Dec),
    KRW 10bp 1/2..11/19 vs desk_etf_validation_20261121 res60/timely/switch krw10 (+169.4%)."""
    b = pd.read_csv(SP.BASKETS).query("recipe == 'balance' and size == 'published'")
    basket_syms = {s for x in b.executable.dropna() for s in x.split("|")}
    days, syms, o, c = SP.panel(w.book, w.k0, basket_syms)
    loc = {s: i for i, s in enumerate(syms)}
    alt = SP.basket_plans(days, loc)

    def vec(targets):
        out = {}
        for k, t in targets.items():
            v = np.zeros(len(syms))
            for key, x in t.items():
                v[loc[w.book.ticker[key]]] += x
            out[k - w.k0] = v
        return out
    sched = SP.switched_targets(days, o, vec(desk_t), alt, w.gate)
    s0 = SP.price(days, o, c, sched, 0.0)
    s10 = SP.price(days, o, c, sched, 0.001)
    y26 = s0["close"][-1] - 1
    i19 = days.index("2026-11-19")
    krw10 = s10["close"][i19] * w.fx[i19] - 1
    led = pd.read_csv(SP.LEDGER).query("rule == 'res60' and execution == 'timely' and strategy == 'switch'").set_index("date")
    usd_err = float(np.max(np.abs(pd.Series(s0["close"], index=days).reindex(led.index) / led.usd - 1)))
    krw_err = float(np.max(np.abs(pd.Series(s10["close"] * w.fx, index=days).reindex(led.index) / led.krw10 - 1)))
    out = {"usd_0bp_Y26_hold_nov": float(y26), "krw_10bp_0102_1119": float(krw10),
           "ledger_krw10_1119": float(led.krw10.loc["2026-11-19"] - 1),
           "max_rel_err_usd_vs_validation_ledger": usd_err, "max_rel_err_krw10_vs_validation_ledger": krw_err}
    assert abs(y26 - 2.0894528) < 5e-6, out
    assert abs(krw10 - 1.694) < 6e-4, out
    assert usd_err < 1e-8, out
    return out, pd.Series(s0["close"], index=days), pd.Series(s10["close"], index=days)


# ───────────────────────── helpers ─────────────────────────
def lists_for(w, variant, live=False, drop=()):
    return {s: w.ranked(s, variant, live=live, drop=drop) for s in I.SIGNALS}


def plans_for(w, P, lists, dec_mode):
    sigs = I.SIGNALS if dec_mode == "dec_rebuilt" else I.SIGNALS[:-1]
    plan, held = G.basket_plan(w, P, lists, sigs)
    return G.finalize(P, plan), held


def run_paths(w, P, desk_vec, alt, cost):
    sched = G.switched_targets(w.days, P.o, desk_vec, alt, w.gate)
    return G.price(P, sched, cost), G.price(P, alt, cost)


def metrics(w, sim, tag):
    out = {}
    for ccy, fx in (("USD", None), ("KRW", w.fx)):
        for name, (a, b) in G.WINDOWS.items():
            m = G.window(w.days, sim, a, b, fx)
            out[f"{ccy}_{name}_ret"] = m["ret"]
            out[f"{ccy}_{name}_mdd"] = m["mdd"]
            if ccy == "USD":
                out[f"{name}_avg_invested"] = m["avg_invested"]
        for e in G.episode_returns(w.days, w.gate, sim, fx):
            out[f"{ccy}_ep_{e['exit_open']}_ret"] = e["ret"]
    return out


def weekly(days, curve, a, b):
    s = pd.Series(curve, index=pd.to_datetime(days))
    s = s[(s.index >= pd.Timestamp(a) - pd.Timedelta(days=10)) & (s.index <= b)]
    wk = s.groupby(s.index.to_period("W-FRI")).last()
    r = wk.pct_change()
    first = pd.Timestamp(a).to_period("W-FRI")
    # first week starts from the close before the window
    d = np.asarray(days)
    i0 = np.flatnonzero(d >= a)[0]
    r.loc[first] = wk.loc[first] / curve[i0 - 1] - 1
    return r[r.index >= first]


# ───────────────────────── main ─────────────────────────
def main():
    G.RESULTS.mkdir(parents=True, exist_ok=True)
    w = G.World()
    log("world", len(w.days), w.days[0], w.days[-1])
    ranks = E.rankings(w.book, w.k0)
    desk_t, desk_dec = w.desk_targets(ranks)
    log("desk decisions", len(desk_t))
    repro, base_usd0, _ = reproduce(w, desk_t)
    log("reproduction", repro)

    # ---- ranked lists
    L = {v: lists_for(w, v) for v in G.VARIANTS}
    L["S0L"] = lists_for(w, "S0", live=True)
    L["S0Lo"] = lists_for(w, "S0o", live=True)
    syms = {s for lst in L.values() for sig in lst.values() for s, _ in sig}
    P = G.Panel(w, syms)
    log("panel", len(P.syms), "settled", P.settled)
    missing = [s for s, src in P.source.items() if src == "missing"]
    dvec = G.desk_vec(w, P, desk_t)
    spec_of = {**{v: v for v in G.VARIANTS}, "S0L": "S0", "S0Lo": "S0o"}

    # ---- reproduction through the new panel: live S0 tight, Nov held in Dec
    mb = pd.read_csv(SP.BASKETS).query("size == 'published'")
    for recipe, key in (("balance", "S0L"), ("original", "S0Lo")):
        _, held = plans_for(w, P, L[key], "hold_nov")
        ref = mb[mb.recipe.eq(recipe)].set_index("signal_date").executable.fillna("")
        for sig, names in held.items():
            if sig in ref.index:
                assert "|".join(names) == ref.loc[sig], (recipe, sig, names, ref.loc[sig])
    alt, _ = plans_for(w, P, L["S0L"], "hold_nov")
    sw0, _ = run_paths(w, P, dvec, alt, 0.0)
    err = float(np.max(np.abs(sw0["close"] / base_usd0.to_numpy() - 1)))
    assert err < 1e-9, err
    repro["new_panel_max_rel_err_vs_switch_path"] = err
    log("new panel reproduces", err)

    # ---- all variants
    cost_sc = np.where(np.isin(P.syms, sorted(w.smallcap)), 0.004, 0.001)
    rows, daily, held_all, sims = [], {}, {}, {}
    names_all = list(G.VARIANTS) + ["S0L", "S0Lo"]
    for v in names_all:
        for dm in DEC_MODES:
            alt, held = plans_for(w, P, L[v], dm)
            held_all[(v, dm)] = held
            for ctag, cost in {**COSTS, "sc40": cost_sc}.items():
                sw, al = run_paths(w, P, dvec, alt, cost)
                sims[(v, dm, ctag)] = (sw, al)
                for ledger, sim in (("switch", sw), ("finviz_always", al)):
                    rows.append({"variant": v, "dec_mode": dm, "cost": ctag, "ledger": ledger, **metrics(w, sim, ctag)})
                if ctag == "10bp" and dm == "dec_rebuilt":
                    daily[f"{v}_switch_usd"] = sw["close"]
                    daily[f"{v}_always_usd"] = al["close"]
                    daily[f"{v}_switch_invested"] = sw["invested"]
    table = pd.DataFrame(rows)
    table.to_csv(G.RESULTS / "variant_metrics.csv", index=False, float_format="%.8f")
    dd = pd.DataFrame(daily, index=w.days)
    dd["fx_norm"] = w.fx
    dd["gate_on"] = w.gate
    dd.to_csv(G.RESULTS / "daily_10bp_dec_rebuilt.csv", index_label="date", float_format="%.8f")
    log("variants done", len(table))

    # ---- baskets, small-cap counts, dollar volume
    brow = []
    for v in names_all:
        size, fin = G.SPEC[spec_of[v]]
        for sig in I.SIGNALS:
            day = w.df[w.df.signal_date.eq(sig)].set_index("symbol")
            passing = [s for s, _ in L[v][sig]]
            held = held_all[(v, "dec_rebuilt")][sig]
            sc_sel = [s for s in held if s in w.smallcap]
            brow.append({"variant": v, "signal": sig, "trade_open": w.trade_open[sig], "passed": len(passing),
                         "passed_smallcap_roster": sum(s in w.smallcap for s in passing),
                         "passed_cap_le_2b": int(sum(day.at[s, "cap_usd"] <= 2e9 for s in passing)),
                         "held": len(held), "held_smallcap_roster": len(sc_sel),
                         "held_cap_le_2b": int(sum(day.at[s, "cap_usd"] <= 2e9 for s in held)),
                         "selected": "|".join(s for s, _ in L[v][sig][:7]), "held_names": "|".join(held),
                         "held_smallcap_names": "|".join(sc_sel),
                         "median_dollar_volume_20d_smallcap_held": float(np.median([day.at[s, "dollar_volume_20d"] for s in sc_sel])) if sc_sel else None})
    baskets = pd.DataFrame(brow)
    baskets.to_csv(G.RESULTS / "baskets.csv", index=False)

    def m(v, ledger, col, dm="dec_rebuilt", cost="10bp"):
        r = table[(table.variant == v) & (table.dec_mode == dm) & (table.cost == cost) & (table.ledger == ledger)]
        return float(r[col].iloc[0])

    # ---- pre-declared selection: H1 FINVIZ-always cost-after return, avg exposure >= 60%
    def select(fin_suffix, a, b, cost="10bp"):
        cands = []
        for s in ("S0", "S1", "S2", "S3"):
            v = s + fin_suffix
            sim = sims[(v, "dec_rebuilt", cost)][1]
            mm = G.window(w.days, sim, a, b)
            cands.append({"variant": v, "ret": mm["ret"], "avg_invested": mm["avg_invested"],
                          "eligible": mm["avg_invested"] >= 0.6})
        el = [c for c in cands if c["eligible"]]
        pick = max(el, key=lambda c: (round(c["ret"], 12), BREADTH[c["variant"][:2]]))["variant"] if el else "S0" + fin_suffix
        return pick, cands

    def eval_switch(v, a, b, cost="10bp", dm="dec_rebuilt"):
        return G.window(w.days, sims[(v, dm, cost)][0], a, b)["ret"]

    selection = {}
    for fin_suffix, live in (("", "S0L"), ("o", "S0Lo")):
        pick, cands = select(fin_suffix, *G.WINDOWS["H1"])
        sel = {"train": "H1 finviz_always 10bp", "candidates": cands, "picked": pick,
               "H2_switch_10bp": {v: eval_switch(v, *G.WINDOWS["H2"]) for v in (pick, "S0" + fin_suffix, live)},
               "H2_switch_25bp": {v: eval_switch(v, *G.WINDOWS["H2"], cost="25bp") for v in (pick, "S0" + fin_suffix, live)},
               "H2_switch_10bp_hold_nov": {v: eval_switch(v, *G.WINDOWS["H2"], dm="hold_nov") for v in (pick, "S0" + fin_suffix, live)}}
        qs = []
        for tr, te in (("Q1", "Q2"), ("Q2", "Q3"), ("Q3", "Q4")):
            p, c = select(fin_suffix, *G.WINDOWS[tr])
            qs.append({"train": tr, "test": te, "picked": p, "candidates": c,
                       "test_switch_10bp": {v: eval_switch(v, *G.WINDOWS[te]) for v in dict.fromkeys((p, "S0" + fin_suffix, live))}})
        sel["quarter_forward"] = qs
        selection["tight" if not fin_suffix else "original"] = sel
    log("selection", {k: v["picked"] for k, v in selection.items()})

    # ---- adoption bars (vs live S0 = current production screen; also vs S0 on the expanded universe)
    h2a, h2b = G.WINDOWS["H2"]

    def bars_for(v, live, s0x):
        out = {"variant": v}
        for cost in ("10bp", "25bp"):
            for ref in (live, s0x):
                out[f"a_{cost}_vs_{ref}"] = eval_switch(v, h2a, h2b, cost) - eval_switch(ref, h2a, h2b, cost)
        # (b) exposure-matched control from the live S0 ranking
        counts = {sig: len(held_all[(v, "dec_rebuilt")][sig]) for sig in I.SIGNALS}
        ctrl_alt = G.finalize(P, G.fill_plan(w, P, L[live], counts))
        ctrl_sw, _ = run_paths(w, P, dvec, ctrl_alt, 0.001)
        out["b_control_H2_10bp"] = G.window(w.days, ctrl_sw, h2a, h2b)["ret"]
        out["b_margin"] = eval_switch(v, h2a, h2b) - out["b_control_H2_10bp"]
        short = {sig: (k, len([1 for _ in L[live][sig]])) for sig, k in counts.items() if len(L[live][sig]) < k}
        out["b_months_live_short_of_names"] = short
        # (c1) drop the 3 weeks where the variant beat S0 the most
        vs = weekly(w.days, sims[(v, "dec_rebuilt", "10bp")][0]["close"], h2a, h2b)
        rs = weekly(w.days, sims[(live, "dec_rebuilt", "10bp")][0]["close"], h2a, h2b)
        best = (vs - rs).sort_values(ascending=False).index[:3]
        keep = ~vs.index.isin(best)
        out["c1_dropped_weeks"] = [str(p.end_time.date()) for p in best]
        out["c1_variant"] = float((1 + vs[keep]).prod() - 1)
        out["c1_S0"] = float((1 + rs[keep]).prod() - 1)
        out["c1_margin"] = out["c1_variant"] - out["c1_S0"]
        # (c2) remove the top H2 contributor among the variant's FINVIZ holdings (cash slot, no promotion)
        sw = sims[(v, "dec_rebuilt", "10bp")][0]
        d = np.asarray(w.days)
        h = (d >= h2a) & (d <= h2b)
        fv = {s for sig in I.SIGNALS for s in held_all[(v, "dec_rebuilt")][sig]}
        contrib = pd.Series(sw["pnl"][h].sum(axis=0) / sw["close"][np.flatnonzero(h)[0] - 1], index=P.syms)
        contrib = contrib[[s for s in P.syms if s in fv]].sort_values(ascending=False)
        top = contrib.index[0]
        out["c2_top_stock"] = top
        out["c2_top_contribution"] = float(contrib.iloc[0])
        out["c2_top_also_in_live_S0"] = bool(any(top in held_all[(live, "dec_rebuilt")][sig] for sig in I.SIGNALS))
        res = {}
        for name, lst in ((v, L[v]), (live, L[live])):
            if name == live and not out["c2_top_also_in_live_S0"]:
                res[name] = eval_switch(live, h2a, h2b)
                continue
            # keep the original slot count (cash slot, no promotion): drop from the top-7 only
            plan, _ = G.basket_plan(w, P, {sig: [x if x[0] != top else ("__CASH__", -1) for x in lst[sig]] for sig in I.SIGNALS})
            sw2, _ = run_paths(w, P, dvec, G.finalize(P, plan), 0.001)
            res[name] = G.window(w.days, sw2, h2a, h2b)["ret"]
        out["c2_variant"] = res[v]
        out["c2_S0"] = res[live]
        out["c2_margin"] = res[v] - res[live]
        out["pass_a"] = all(out[f"a_{c}_vs_{live}"] > 0 for c in ("10bp", "25bp"))
        out["pass_a_vs_expanded_S0"] = all(out[f"a_{c}_vs_{s0x}"] > 0 for c in ("10bp", "25bp"))
        out["pass_b"] = out["b_margin"] > 0
        out["pass_c"] = out["c1_margin"] > 0 and out["c2_margin"] > 0
        out["adopt"] = out["pass_a"] and out["pass_b"] and out["pass_c"]
        return out

    # Primary comparator: the production screen S0L (S0 tight on the prior large+mid sample) for every
    # variant. Original-financial variants are also compared with S0Lo (same financial level).
    bars = []
    for v in G.VARIANTS:
        bars.append({"comparator": "production_S0L", **bars_for(v, "S0L", "S0")})
        if v.endswith("o"):
            bars.append({"comparator": "same_fin_S0Lo", **bars_for(v, "S0Lo", "S0o")})
    pd.DataFrame(bars).to_csv(G.RESULTS / "bars.csv", index=False)
    log("bars", [(b["variant"], b["comparator"], b["adopt"]) for b in bars])

    # ---- random-7 placebo (per month, from each variant's passing set), 10bp, Dec rebuilt
    rng = np.random.default_rng(20261208)
    prow = []
    for v in G.VARIANTS + ["S0L"]:
        sw, al = sims[(v, "dec_rebuilt", "10bp")]
        act = {"switch_Y26": G.window(w.days, sw, *G.WINDOWS["Y26"])["ret"],
               "switch_H2": G.window(w.days, sw, h2a, h2b)["ret"],
               "always_Y26": G.window(w.days, al, *G.WINDOWS["Y26"])["ret"]}
        draws = {k: [] for k in act}
        for _ in range(N_PLACEBO):
            rl = {}
            for sig in I.SIGNALS:
                lst = L[v][sig]
                if len(lst) > 7:
                    idx = rng.choice(len(lst), 7, replace=False)
                    lst = [lst[i] for i in sorted(idx)]
                rl[sig] = lst
            plan, _ = G.basket_plan(w, P, rl)
            alt = G.finalize(P, plan)
            s1, a1 = run_paths(w, P, dvec, alt, 0.001)
            draws["switch_Y26"].append(G.window(w.days, s1, *G.WINDOWS["Y26"])["ret"])
            draws["switch_H2"].append(G.window(w.days, s1, h2a, h2b)["ret"])
            draws["always_Y26"].append(G.window(w.days, a1, *G.WINDOWS["Y26"])["ret"])
        for k in act:
            arr = np.asarray(draws[k])
            prow.append({"variant": v, "metric": k, "actual": act[k], "placebo_median": float(np.median(arr)),
                         "placebo_p5": float(np.percentile(arr, 5)), "placebo_p95": float(np.percentile(arr, 95)),
                         "percentile_of_actual": float((arr < act[k]).mean() + 0.5 * (arr == act[k]).mean()),
                         "months_with_gt7_passing": int(sum(len(L[v][s]) > 7 for s in I.SIGNALS))})
        log("placebo", v)
    pd.DataFrame(prow).to_csv(G.RESULTS / "placebo.csv", index=False, float_format="%.6f")

    # ---- episodes table (10bp, dec rebuilt) for all variants
    erow = []
    for v in names_all:
        for ccy, fx in (("USD", None), ("KRW", w.fx)):
            for e in G.episode_returns(w.days, w.gate, sims[(v, "dec_rebuilt", "10bp")][0], fx):
                erow.append({"variant": v, "ccy": ccy, **e})
    pd.DataFrame(erow).to_csv(G.RESULTS / "episodes.csv", index=False, float_format="%.6f")

    # ---- summary
    def short(v, ledger="switch", cost="10bp", dm="dec_rebuilt"):
        return {k: round(m(v, ledger, k, dm, cost), 4) for k in
                ("USD_Y26_ret", "USD_H1_ret", "USD_H2_ret", "USD_Q4_ret", "USD_OPEN_ret", "USD_Y26_mdd",
                 "KRW_Y26_ret", "KRW_H2_ret", "KRW_Q4_ret", "KRW_OPEN_ret", "KRW_Y26_mdd", "H1_avg_invested")}
    summary = {
        "reproduction": repro,
        "episodes": [{k: e[k] for k in ("exit_open", "last_off", "end_mark", "status", "sessions_off")}
                     for e in G.episode_returns(w.days, w.gate, sims[("S0L", "dec_rebuilt", "10bp")][0])],
        "panel": {"symbols": len(P.syms), "missing_prices": missing,
                  "settled": {k: list(v) for k, v in P.settled.items()}},
        "test_scope": {"variants": 8, "plus_controls": ["S0L (live S0 tight, no S&P 600 rows)", "S0Lo"],
                       "signals": 12, "costs": list(COSTS) + ["sc40 (S&P 600 roster names 0.40%, others 0.10%)"],
                       "december_modes": list(DEC_MODES), "gate_off_spells": len(G.spells(w.days, w.gate)),
                       "placebo_draws": N_PLACEBO},
        "switch_10bp_dec_rebuilt": {v: short(v) for v in names_all},
        "switch_10bp_hold_nov": {v: short(v, dm="hold_nov") for v in names_all},
        "switch_25bp_dec_rebuilt": {v: short(v, cost="25bp") for v in names_all},
        "switch_sc40_dec_rebuilt": {v: short(v, cost="sc40") for v in names_all},
        "switch_0bp_dec_rebuilt": {v: short(v, cost="0bp") for v in names_all},
        "always_10bp_dec_rebuilt": {v: short(v, ledger="finviz_always") for v in names_all},
        "selection": selection,
        "bars": bars,
        "placebo": prow,
    }
    (G.RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main()
