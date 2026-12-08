"""Critic 2: (a) alt R1 reading (previous-close sell condition applied at the weekly reset to every name of the new
target that was in the old target, also names already sold), finalist re-selection; (b) the 3 configs that pass c1 and
keep SEL >= BASE: CONF/Q excess, random percentile, concentration."""
from __future__ import annotations
import importlib.util, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("swing_run", os.path.join(CODE, "run.py"))
SR = importlib.util.module_from_spec(spec); spec.loader.exec_module(SR)
O = SR.O
book = SR.load_book(); st = SR.setup(book)
days, T, m, k0 = st["days"], st["T"], st["m"], st["k0"]
cfgs = O.configs(); names = [c["name"] for c in cfgs]; ix = {n: i for i, n in enumerate(names)}
out = {}
base10 = st["base"]["10bp"]
P = SR.run_configs(st, cfgs, keep_W=True)

def alt_Z(cfg):
    s, b = O.config_signals(cfg, st["lib"], slice(k0, None))
    it, reb = st["in_tgt"], st["reb"]
    Z = np.zeros((T, m), bool); sold = np.zeros(m, bool)
    for t in range(T):
        if t > 0:
            held_prev = it[t-1] & ~sold
            sell_prev = held_prev & s[t-1]
            buy_prev = sold & b[t-1]
            if reb[t] and cfg["mode"] == "R1":
                sold = it[t-1] & s[t-1] & it[t]
            else:
                sold = ((sold & ~buy_prev) | sell_prev) & it[t]
        Z[t] = sold
    return Z
r1 = [j for j, c in enumerate(cfgs) if c["mode"] == "R1"]
Za = P["Z"].copy()
for j in r1:
    Za[j] = alt_Z(cfgs[j])
nchg = int(sum(not np.array_equal(Za[j], P["Z"][j]) for j in r1))
pa = O.batch_path(st["r_on"], st["r_id"], st["reb"], st["tgt_vec"], st["Wb"], st["in_tgt"], Za)
_, ca = O.price_path(pa, 0.001)
sel_a = O.win_ret(days, ca, "SEL"); conf_a = O.win_ret(days, ca, "CONF"); q_a = O.win_ret(days, ca, "Q")
ctl = O.control(base10["value"], base10["close"], st["base"]["0bp"]["invested"], st["base"]["0bp"]["invested_close"], pa["inv"], pa["inv_close"])
bC, bQ = O.win_ret(days, base10["close"], "CONF"), O.win_ret(days, base10["close"], "Q")
order = np.argsort(-sel_a, kind="stable")
fa = order[0]
out["altR1_changed_configs"] = nchg
out["altR1_top5_SEL"] = [(names[k], round(float(sel_a[k]) * 100, 1)) for k in order[:5]]
out["altR1_finalist"] = {"name": names[fa], "SEL": float(sel_a[fa]), "CONF": float(conf_a[fa]), "Q": float(q_a[fa]),
                         "BASE_CONF": float(bC), "BASE_Q": float(bQ), "ctl_CONF": float(O.win_ret(days, ctl[fa], "CONF")),
                         "ctl_Q": float(O.win_ret(days, ctl[fa], "Q"))}
jf = ix["A_RSI85_E5y0_R1"]
out["altR1_orig_finalist_SEL"] = float(sel_a[jf])
print(json.dumps(out, indent=1))

# (b) c1 passers with SEL >= BASE
cand = ["A_RSI80_E5y0_R1", "A_RSI80_E5y3_R1", "A_BB2.0_E10y0_R1"]
M = {}
ctl0 = O.control(base10["value"], base10["close"], st["base"]["0bp"]["invested"], st["base"]["0bp"]["invested_close"], P["inv"], P["inv_close"])
sells, _ = O.events(P["Z"], st["in_tgt"])
for n in cand:
    j = ix[n]
    rec = {w: {"ret": round(float(O.win_ret(days, P["close_10bp"][j], w)) * 100, 2),
               "base": round(float(O.win_ret(days, base10["close"], w)) * 100, 2),
               "ctl": round(float(O.win_ret(days, ctl0[j], w)) * 100, 2),
               "sells": int(O.win_count(days, sells[j], w)[0])} for w in ("SEL", "CONF", "Q", "H2", "NOV")}
    Zr, _ = O.random_masks(P["Z"][j], st["in_tgt"], list(range(200)))
    pr = O.batch_path(st["r_on"], st["r_id"], st["reb"], st["tgt_vec"], st["Wb"], st["in_tgt"], Zr)
    _, cr = O.price_path(pr, 0.001)
    rec["rand_pct_CONF"] = SR.pct(float(O.win_ret(days, P["close_10bp"][j], "CONF")), O.win_ret(days, cr, "CONF"))
    var = {"close": P["close_10bp"][j], "value": P["value_10bp"][j], "W": P["W"][j]}
    cc = SR.concentration(st, P["Z"][j], var, "CONF")
    rec["conc_CONF"] = (round(cc["excess"] * 100, 2), round(cc["excess_without_top3_weeks"] * 100, 2), cc["top_contributor"],
                        round(cc["excess_without_top_contributor"] * 100, 2))
    M[n] = rec
    print(n, rec)
out["c1_and_SEL_ge_BASE"] = M
json.dump(out, open(os.path.join(HERE, "check2.json"), "w", encoding="utf-8"), indent=1, default=str)
