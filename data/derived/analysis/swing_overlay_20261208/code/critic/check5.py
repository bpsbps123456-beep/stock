"""Critic 5 (2026-12-08): verdict at cost 0% (docs/desk_system.md §1, committed 22:45 the same day: research default
cost = 0%, 10bp only as sensitivity; 'same-day study frames using 10bp are overridden').
Re-runs the BRIEF selection (SEL return #1), c1-c4 and the c1 multiple-comparison block at 0bp, with both the
run.py spell null and the per-week null (check4). Writes critic/check5.json."""
from __future__ import annotations
import importlib.util, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("swing_run", os.path.join(CODE, "run.py"))
SR = importlib.util.module_from_spec(spec); spec.loader.exec_module(SR)
spec4 = importlib.util.spec_from_file_location("c4mod", os.path.join(HERE, "check4.py"))
O, E, R = SR.O, SR.E, SR.R
book = SR.load_book(); st = SR.setup(book)
days, T, m = st["days"], st["T"], st["m"]
cfgs = O.configs(); names = [c["name"] for c in cfgs]; ix = {n: i for i, n in enumerate(names)}
P = SR.run_configs(st, cfgs, keep_W=True)
TOL = SR.TOL
out = {}
week_cuts = list(np.flatnonzero(st["reb"]))


def split_masks(Zc, cuts, seeds):
    plan = []
    for i in range(m):
        for s0, s1 in O.runs(st["in_tgt"][:, i]):
            b = [s0] + [c for c in cuts if s0 < c < s1] + [s1]
            for a0, a1 in zip(b[:-1], b[1:]):
                ls = [y - x for x, y in O.runs(Zc[a0:a1, i])]
                if ls:
                    plan.append((i, a0, a1 - a0, ls))
    o = np.zeros((len(seeds), T, m), bool)
    for si, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        for i, s0, H, ls in plan:
            mm = len(ls); free = H - sum(ls)
            order = rng.permutation(mm); pos = np.sort(rng.choice(free + mm, mm, replace=False)); cur = 0
            for j in range(mm):
                L = ls[order[j]]; a = s0 + (pos[j] - j) + cur
                o[si, a:a + L, i] = True; cur += L
    return o


for tag, cost in (("0bp", 0.0), ("10bp", 0.001)):
    b = st["base"][tag]
    ctl = O.control(b["value"], b["close"], st["base"]["0bp"]["invested"], st["base"]["0bp"]["invested_close"],
                    P["inv"], P["inv_close"])
    cl = P["close_" + tag]
    R_ = {w: O.win_ret(days, cl, w) for w in ("SEL", "CONF", "Q", "H2")}
    C_ = {w: O.win_ret(days, ctl, w) for w in ("CONF", "Q")}
    B_ = {w: float(O.win_ret(days, b["close"], w)) for w in ("SEL", "CONF", "Q", "H2")}
    order = np.argsort(-R_["SEL"], kind="stable")
    fin = int(order[0])
    c1v = ((R_["CONF"] > B_["CONF"] + TOL) & (R_["CONF"] > C_["CONF"] + TOL) &
           (R_["Q"] > B_["Q"] + TOL) & (R_["Q"] > C_["Q"] + TOL))
    rows = {}
    pick = [fin] + [j for j in np.flatnonzero(c1v & (R_["SEL"] >= B_["SEL"] - TOL)) if j != fin] + [ix["A_E20x15_E20y0_R2"]]
    for j in dict.fromkeys(pick):
        n = names[j]
        rec = {"SEL": float(R_["SEL"][j]), "CONF": float(R_["CONF"][j]), "CONF_ctl": float(C_["CONF"][j]),
               "Q": float(R_["Q"][j]), "Q_ctl": float(C_["Q"][j]), "c1": bool(c1v[j])}
        for lab, cuts in (("spell", []), ("week", week_cuts)):
            Zr = split_masks(P["Z"][j], cuts, list(range(200)))
            pr = O.batch_path(st["r_on"], st["r_id"], st["reb"], st["tgt_vec"], st["Wb"], st["in_tgt"], Zr)
            _, cr = O.price_path(pr, cost)
            rec["CONF_pct_" + lab] = SR.pct(float(R_["CONF"][j]), O.win_ret(days, cr, "CONF"))
        var = {"close": cl[j], "value": P["value_" + tag][j], "W": P["W"][j]}
        cc = SR.concentration({**st, "base": {"10bp": b}}, P["Z"][j], var, "CONF", cost=cost)
        rec["CONF_excess"] = cc["excess"]; rec["CONF_ex_top3w"] = cc["excess_without_top3_weeks"]
        rec["CONF_top_contrib"] = cc["top_contributor"]; rec["CONF_ex_top_contrib"] = cc["excess_without_top_contributor"]
        rec["c2_spell"] = rec["CONF_pct_spell"] >= 90; rec["c2_week"] = rec["CONF_pct_week"] >= 90
        rec["c3"] = bool(cc["excess"] > TOL and cc["excess_without_top3_weeks"] > TOL and cc["excess_without_top_contributor"] > TOL)
        rows[n] = rec
    sims = {(n, tag): {"close": cl[j], "W": P["W"][j]} for j, n in enumerate(names)}
    c4 = {}
    for lb in (1, 3):
        curve, picks, fi = R.rolling(days, sims, names, tag, lb)
        h = SR.curve_window(days, curve, "H2", fi)["ret"]
        bh = SR.curve_window(days, b["close"], "H2", fi)["ret"]
        c4[f"trail{lb}m"] = (h, bh, h > bh + TOL)
    out[tag] = {"finalist": names[fin], "SEL_top5": [(names[k], float(R_["SEL"][k])) for k in order[:5]],
                "BASE": B_, "n_pass_c1": int(c1v.sum()), "rows": rows, "c4": c4,
                "c4_pass": all(v[2] for v in c4.values())}
    print(tag, "finalist", names[fin], "c1 pass", int(c1v.sum()), "c4", c4)
    for n, r in rows.items():
        print("  ", n, {k: (round(100 * v, 2) if isinstance(v, float) and abs(v) < 50 and not k.startswith("CONF_pct") else v)
                        for k, v in r.items()})
json.dump(out, open(os.path.join(HERE, "check5.json"), "w", encoding="utf-8"), indent=1, default=str)
