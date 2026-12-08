"""Stream V2 critic: extra checks on A1 core_topn / A5 combo claims (0bp unless noted).

1) random-subset placebo: each week pick N names at random from the rule's 7 selected (same sizing),
   1000 draws -> percentile of K_slot/K_orig/K_full R and W (selection effect at equal count, not
   just equal exposure).
2) per-rank-slot: each rank position (1..7 among the selected, ordered by rank) held alone at 100%.
3) drop-best-3-weeks (variant's own best weeks, and baseline's best weeks) for key variants.
4) weekly paired difference variant - same-exposure control: mean, t (CONF, Q).
5) S_b5_N2 / E_N3 symbol contributions in CONF.
6) combo rolling baseline window bug: baseline 2026-04-01..12-07.
py -X utf8 data/derived/analysis/core_swing_20261208/code/critic/checks_topn.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(CODE, "core_topn"))
import engine as E  # noqa: E402
import run as R  # noqa: E402
from desk import strategies as S  # noqa: E402

C = E.C
OUT = os.path.join(C.RESULTS, "verify")
T0 = time.time()
WINS = ["Y26", "SEL", "CONF", "Q", "JUL", "OCTNOV", "REB"]
NDRAW = 1000


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def wret(days, close, name):
    m = E.window_metrics(days, {"close": close}, name)
    return None if m is None else m["ret"]


def weekly_returns(days, close, dec_idx):
    """close-to-close returns between consecutive decision sessions (last block to the end)."""
    starts = sorted(dec_idx)
    out = []
    for j, s in enumerate(starts):
        e = starts[j + 1] - 1 if j + 1 < len(starts) else len(days) - 1
        prev = close[s - 1] if s > 0 else 1.0
        out.append((days[s], close[e] / prev - 1))
    return out


def compound_excl(wk, a, b, excl):
    v = 1.0
    for d, r in wk:
        if a <= d <= b and d not in excl:
            v *= 1 + r
    return v - 1


def main():
    book = E.load_book()
    k0 = E.decision_days(book)
    days = book.days[k0:]
    ranks = E.rankings(book, k0)
    panel = E.Panel(book)
    base_dec, s_dec = R.decisions_all(book, k0, ranks)
    variants = R.build_targets(book, base_dec, s_dec)
    sims = {n: E.simulate(book, panel, variants[n]["targets"], k0) for n in variants}
    base = sims["BASE"]
    log("sims", len(sims))
    out = {}

    # windows overlap
    d = np.asarray(days)
    cnt = {w: int(((d >= C.WINDOWS[w][0]) & (d <= C.WINDOWS[w][1])).sum()) for w in C.WINDOWS}
    out["window_sessions"] = cnt
    out["Q_share_of_CONF"] = cnt["Q"] / cnt["CONF"]

    # 1) random subset placebo
    rng = np.random.default_rng(20261208)
    decs = sorted(base_dec)
    plc = {}
    for sizing in ("slot", "orig", "full"):
        for n in (2, 3, 4, 5):
            res = {w: [] for w in WINS}
            for _ in range(NDRAW):
                tg = {}
                for k in decs:
                    dd = base_dec[k]
                    sel = list(dd["selected"])
                    pick = list(rng.choice(sel, size=min(n, len(sel)), replace=False))
                    if sizing == "slot":
                        tg[k] = {x: 1.0 / 7 for x in pick}
                    elif sizing == "orig":
                        tg[k] = {x: dd["target"][x] for x in pick if dd["target"].get(x, 0) > 0}
                    else:
                        tot = sum(dd["raw"][x] for x in pick)
                        tg[k] = S.project_caps({x: dd["raw"][x] / tot for x in pick}, book.sector)
                sim = E.simulate(book, panel, tg, k0)
                for w in WINS:
                    res[w].append(wret(days, sim["close"], w))
            rec = {}
            for order in ("R", "W"):
                name = f"K_{sizing}_{order}_N{n}"
                act = {w: wret(days, sims[name]["close"], w) for w in WINS}
                rec[name] = {w: {"actual": act[w], "placebo_median": float(np.median(res[w])),
                                 "placebo_p05": float(np.percentile(res[w], 5)),
                                 "placebo_p95": float(np.percentile(res[w], 95)),
                                 "pct_below_actual": float(np.mean(np.asarray(res[w]) < act[w]))}
                             for w in WINS}
            plc[f"{sizing}_N{n}"] = rec
            log("placebo", sizing, n)
    out["random_subset_placebo"] = {"n_draws": NDRAW, "note": "each week N random names from the rule's 7 selected, same sizing; 0bp",
                                    "results": plc}

    # 2) per-rank-slot single-name books
    slots = {}
    for j in range(7):
        tg = {}
        for k in decs:
            names = E.order_names(base_dec[k], "R")
            if j < len(names):
                tg[k] = {names[j]: 1.0}
            else:
                tg[k] = {}
        sim = E.simulate(book, panel, tg, k0)
        slots[f"rank_slot_{j + 1}"] = {w: wret(days, sim["close"], w) for w in WINS}
    out["rank_slot_alone_100pct"] = slots
    log("slots")

    # 3) drop best 3 weeks + 4) weekly diff vs control
    dec_idx = [k - k0 for k in decs]
    key = ["BASE", "K_slot_R_N4", "K_slot_W_N4", "K_orig_R_N4", "K_full_W_N4", "K_slot_R_N3", "K_full_R_N3",
           "E_N3", "S_b5_N2"]
    wk_base = weekly_returns(days, base["close"], dec_idx)
    drop = {}
    for name in key:
        sim = sims[name]
        wk = weekly_returns(days, sim["close"], dec_idx)
        rec = {}
        for w in ("Y26", "SEL", "CONF", "Q", "OCTNOV"):
            a, b = C.WINDOWS[w]
            inwin = [(dd, r) for dd, r in wk if a <= dd <= b]
            best3 = {dd for dd, _ in sorted(inwin, key=lambda x: -x[1])[:3]}
            base_in = [(dd, r) for dd, r in wk_base if a <= dd <= b]
            base_best3 = {dd for dd, _ in sorted(base_in, key=lambda x: -x[1])[:3]}
            rec[w] = {"all": compound_excl(wk, a, b, set()), "drop_own_best3": compound_excl(wk, a, b, best3),
                      "drop_base_best3": compound_excl(wk, a, b, base_best3), "n_weeks": len(inwin),
                      "own_best3": sorted(best3)}
        if name != "BASE":
            ctl = R.control(base, sim)
            wk_c = weekly_returns(days, ctl["close"], dec_idx)
            for w in ("SEL", "CONF", "Q", "Y26"):
                a, b = C.WINDOWS[w]
                diff = np.array([r1 - r2 for (dd, r1), (_, r2) in zip(wk, wk_c) if a <= dd <= b])
                rec[w]["weekly_diff_vs_control_mean"] = float(diff.mean())
                rec[w]["weekly_diff_vs_control_t"] = float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))))
                rec[w]["weeks_variant_beats_control"] = int((diff > 0).sum())
                rec[w]["control_ret"] = wret(days, ctl["close"], w)
        drop[name] = rec
    out["drop_best_weeks_and_control_diff"] = drop
    log("drop")

    # 5) symbol contribution in CONF for S_b5_N2, E_N3, K_slot_R_N3
    contrib = {}
    i_conf = int(np.searchsorted(np.asarray(days), C.WINDOWS["CONF"][0]))
    for name in ("S_b5_N2", "E_N3", "K_slot_R_N3", "K_slot_R_N4"):
        sim = sims[name]
        W, val = sim["W"], sim["value"]
        pnl = np.zeros(W.shape[1])
        for t in range(i_conf, len(val)):
            if t > 0:
                pnl += close_prev(sim, t) * W[t - 1] * panel.r_on[k0 + t] if False else val[t - 1] * W[t - 1] * panel.r_on[k0 + t]
        pnl += val[-1] * W[-1] * panel.r_id[k0 + len(val) - 1]
        start_val = sim["close"][i_conf - 1]
        order = np.argsort(-np.abs(pnl))[:6]
        contrib[name] = {"conf_start_value": float(start_val),
                         "top_abs": [{"symbol": book.ticker[panel.keys[i]], "pnl_pct_of_start": float(pnl[i] / start_val * 100)} for i in order]}
    out["conf_symbol_contrib_open_to_open"] = contrib

    # 6) combo rolling baseline bug check
    cb = pd.read_csv(os.path.join(C.RESULTS, "combo", "equity_BASE.csv"))
    cc = cb["close"].to_numpy()
    sd = cb["session"].tolist()
    i_apr = sd.index(next(x for x in sd if x >= "2026-04-01"))
    out["combo_rolling_baseline_fix"] = {
        "reported_baseline_Apr_Dec": json.load(open(os.path.join(C.RESULTS, "combo", "summary.json"), encoding="utf-8"))["rolling"]["trail3m"]["baseline"]["Y26"],
        "correct_baseline_Apr_Dec_10bp": float(cc[-1] / cc[i_apr - 1] - 1),
        "baseline_full_Y26_10bp": float(cc[-1] - 1),
        "cause": "combo/run.py curve_window: start = curve[i0-1] if i0 > first else 1.0 -> for the baseline curve at i0 == first (April) it chains from 1.0 at Jan 2",
    }
    with open(os.path.join(OUT, "critic_topn_checks.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    log("done")


def close_prev(sim, t):
    return sim["close"][t - 1]


if __name__ == "__main__":
    main()
