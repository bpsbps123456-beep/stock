"""Critic checks for rank_tilt_20261208 (read-only; prints numbers, writes critic.json).

py -X utf8 data/derived/analysis/rank_tilt_20261208/code/critic/check.py
"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
STUDY = os.path.dirname(CODE)
spec = importlib.util.spec_from_file_location("rt", os.path.join(CODE, "run.py"))
rt = importlib.util.module_from_spec(spec)
sys.modules["rt"] = rt
spec.loader.exec_module(rt)
E, S, config = rt.E, rt.S, rt.config

out = {}
book = rt.load_book()
k0 = E.decision_days(book)
days = book.days[k0:]
ranks = E.rankings(book, k0)
panel = E.Panel(book)
decs = E.rule_walk(book, k0, ranks)
ks = sorted(decs)
dec_t = [k - k0 for k in ks]

# ② rank definition: kept names (rule rank > 7) and where they sit
kept_rows = []
for k in ks:
    d = decs[k]
    names, r, s, tw = rt.week_info(d)
    rr = [d["rank"][x] for x in names]
    assert rr == sorted(rr)
    assert list(s) == sorted(s, reverse=True), (d["day"], s)
    for x, ri in zip(names, r):
        if d["rank"][x] > 7:
            kept_rows.append((d["day"], book.ticker[x], d["rank"][x], int(ri)))
out["kept_beyond7"] = {"n": len(kept_rows), "weeks": len({x[0] for x in kept_rows}), "examples": kept_rows[:6]}
print("kept beyond 7:", out["kept_beyond7"])

# targets / sims for a few variants (cap25, 10bp) + state leak check: run cap35 in between and recompute
names = ["BASE", "EQ", "HLIN_a1", "TOP_k2", "HGEO_g0.8", "TOP_k3", "LIN_a2"]
tg = {n: rt.variant_targets(book, decs, n, 0.25)[0] for n in names}
_ = rt.variant_targets(book, decs, "TOP_k1", 0.35)
tg2 = rt.variant_targets(book, decs, "HLIN_a1", 0.25)[0]
out["cap_leak_HLIN_a1_identical"] = all(tg2[k] == tg["HLIN_a1"][k] for k in ks)
assert config.RULE["stock_cap"] == 0.25
sims = {n: rt.sim(book, panel, tg[n], k0, 0.001) for n in names}
print("cap leak identical:", out["cap_leak_HLIN_a1_identical"])

# ④ shuffle: multiset of multipliers preserved, H* keeps TIME weight attached to stock
rng = np.random.default_rng(0)
ok = True
for k in ks:
    nm, r, s, tw = rt.week_info(decs[k])
    p = rng.permutation(7)
    for n in ("LIN_a2", "SCR_c0.25", "HLIN_a1", "SOFT_t1"):
        f, hyb, _ = rt.VARIANTS[n]
        m = np.asarray(f(r, s), float) * np.ones_like(s)
        x = rt.raw_weights(n, r, s, tw, p)
        y = m[p] * tw if hyb else m[p]
        ok &= np.allclose(x, y / y.sum()) and np.allclose(np.sort(m[p]), np.sort(m))
out["shuffle_multiset_preserved"] = bool(ok)
print("shuffle multiset preserved:", ok)

# ⑥ BASE lead on SEL: which weeks/stocks? (BASE as 'variant', competitor as 'base')
out["sel_lead"] = {}
for comp in ("HLIN_a1", "TOP_k2", "EQ"):
    c = rt.concentration(book, panel, k0, days, dec_t, sims, "BASE", comp, "SEL", tg["BASE"], tg[comp], 0.001)
    out["sel_lead"][comp] = {k: c[k] for k in ("excess", "weekly_diff_t", "win_week_share", "top3_weeks", "top3_diffs",
                                                "excess_without_top3_weeks")}
    out["sel_lead"][comp]["contributors"] = [(d["symbol"], round(d["contribution"], 4), round(d["excess_after_drop"], 4))
                                             for d in c["top3_contributors"]]
    print("SEL lead BASE vs", comp, json.dumps(out["sel_lead"][comp]))

# ⑥ CONF loss of BASE: per-stock contribution of (EQ - BASE) and (HLIN_a1 - BASE)
def contrib(sv, sb, w):
    i0, i1 = rt.win_idx(days, w)
    a, b = rt.close_at(sv["close"], i0 - 1), rt.close_at(sb["close"], i0 - 1)
    c = np.zeros(len(panel.keys))
    for t in range(max(i0, 1), i1 + 1):
        c += (sv["value"][t - 1] / a * sv["W"][t - 1] - sb["value"][t - 1] / b * sb["W"][t - 1]) * panel.r_on[k0 + t]
    c += (sv["value"][i1] / a * sv["W"][i1] - sb["value"][i1] / b * sb["W"][i1]) * panel.r_id[k0 + i1]
    o = np.argsort(c)
    return {"sum": float(c.sum()), "top": [(book.ticker[panel.keys[i]], round(100 * c[i], 2)) for i in o[::-1][:5]],
            "bottom": [(book.ticker[panel.keys[i]], round(100 * c[i], 2)) for i in o[:5]]}

out["conf_contrib"] = {n: contrib(sims[n], sims["BASE"], "CONF") for n in ("EQ", "HLIN_a1", "HGEO_g0.8", "TOP_k3")}
for n, v in out["conf_contrib"].items():
    print("CONF contrib", n, v)
out["sel_contrib_BASE_minus"] = {n: contrib(sims["BASE"], sims[n], "SEL") for n in ("HLIN_a1", "EQ")}
for n, v in out["sel_contrib_BASE_minus"].items():
    print("SEL contrib BASE -", n, v)

# BASE TIME-weight concentration: share of the top TIME-weight name per week, CONF vs SEL
tops = []
for k in ks:
    t = tg["BASE"][k]
    key = max(t, key=t.get)
    tops.append((decs[k]["day"], book.ticker[key], round(t[key], 3)))
out["base_top_name_by_week"] = tops
print("BASE top name per week (last 15):", tops[-15:])

# recent-quarter IC with ties etc. — weekly IC of score vs next return for Q and OCTNOV decisions
rr = pd.read_csv(os.path.join(STUDY, "results", "rank_returns.csv"))
from scipy import stats
for w in ("Q", "OCTNOV", "REB"):
    a, b = E.C.WINDOWS[w]
    x = rr[(~rr.partial) & (rr.decision_session >= a) & (rr.decision_session <= b)]
    ics = [stats.spearmanr(g.score, g.next_ret).statistic for _, g in x.groupby("decision_session")]
    out.setdefault("ic", {})[w] = {"n": len(ics), "mean": float(np.mean(ics)) if ics else None}
print("IC:", out["ic"])

with open(os.path.join(HERE, "critic.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1, default=str)
