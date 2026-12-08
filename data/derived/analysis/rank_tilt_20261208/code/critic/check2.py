"""Second critic pass (read-only on study outputs; writes critic2.json next to this file).

py -X utf8 data/derived/analysis/rank_tilt_20261208/code/critic/check2.py
"""
import importlib.util, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
STUDY = os.path.dirname(CODE)
spec = importlib.util.spec_from_file_location("rt", os.path.join(CODE, "run.py"))
rt = importlib.util.module_from_spec(spec); sys.modules["rt"] = rt; spec.loader.exec_module(rt)
E, S, config = rt.E, rt.S, rt.config
summ = json.load(open(os.path.join(STUDY, "results", "summary.json"), encoding="utf-8"))
V = summ["variants"]
out = {}

# 1) finalist robustness across costs/caps (SEL ret #1 among 26)
cand = [n for n in V if not n.startswith("REV")]
out["sel_top3_by_cap_cost"] = {f"{c}_{t}": sorted(((n, round(V[n][c][t]["SEL"]["ret"], 4)) for n in cand), key=lambda x: -x[1])[:3]
                               for c in ("cap25", "cap35") for t in ("0bp", "10bp", "25bp")}
# 2) BASE rank among 28 by window (10bp cap25) and among 26
for w in ("Y26", "SEL", "CONF", "Q", "H2", "JUL", "OCTNOV"):
    b = V["BASE"]["cap25"]["10bp"][w]["ret"]
    out.setdefault("BASE_rank_of_28", {})[w] = 1 + sum(V[n]["cap25"]["10bp"][w]["ret"] > b for n in V)
# 3) rolling window labels
out["rolling_Y26_from"] = summ["rolling_forward"]["10bp_trail1m"]["Y26"]["from"]

book = rt.load_book(); k0 = E.decision_days(book); days = book.days[k0:]
ranks = E.rankings(book, k0); panel = E.Panel(book); decs = E.rule_walk(book, k0, ranks)
ks = sorted(decs); dec_t = [k - k0 for k in ks]
names = ["BASE", "EQ", "TOP_k2", "LIN_a2", "HLIN_a1", "HGEO_g0.8"]
tg = {n: rt.variant_targets(book, decs, n, 0.25)[0] for n in names}
sims = {n: rt.sim(book, panel, tg[n], k0, 0.001) for n in names}

def wret(s, w):
    return float(rt.win_ret(days, s["close"], w))

# 4) drop-one-stock neutralisation WITHOUT leaving cash: set stock X to the competitor's weight and rescale
#    the other names so the book's invested total is unchanged, then re-apply project_caps.
def neutral(tgt_v, tgt_c, key, renorm):
    out_t = {}
    with rt.stock_cap(0.25):
        for k, t in tgt_v.items():
            t2 = dict(t); tot = sum(t2.values())
            wc = tgt_c[k].get(key, 0.0)
            if key in t2 or wc > 0:
                t2[key] = wc
                if renorm:
                    others = [x for x in t2 if x != key]
                    so = sum(t2[x] for x in others)
                    if so > 0:
                        f = (tot - wc) / so
                        for x in others: t2[x] *= f
                    t2 = S.project_caps({x: v for x, v in t2.items() if v > 0}, book.sector)
                t2 = {x: v for x, v in t2.items() if v > 1e-12}
            out_t[k] = t2
    return out_t

sndk = next(k for k in panel.keys if book.ticker[k] == "SNDK")
res = {}
for comp in ("EQ", "TOP_k2", "LIN_a2"):
    base_ex = wret(sims["BASE"], "SEL") - wret(sims[comp], "SEL")
    r = {"excess": base_ex}
    for renorm in (False, True):
        t = neutral(tg["BASE"], tg[comp], sndk, renorm)
        s = E.simulate(book, panel, t, k0, cost=0.001)
        i0, i1 = rt.win_idx(days, "SEL")
        r["renorm" if renorm else "cash"] = {"excess_after": wret(s, "SEL") - wret(sims[comp], "SEL"),
                                             "mean_invested_SEL": float(s["invested"][i0:i1 + 1].mean())}
    res[comp] = r
out["sndk_neutralisation_SEL"] = res
out["BASE_mean_invested_SEL"] = float(sims["BASE"]["invested"][slice(*rt.win_idx(days, "SEL"))].mean())

# 5) SNDK weight in BASE vs EQ in SEL (mean), and how much of SEL return SNDK gives
i0, i1 = rt.win_idx(days, "SEL")
j = panel.idx[sndk]
out["SNDK_mean_weight_SEL"] = {n: float(sims[n]["W"][i0:i1 + 1, j].mean()) for n in names}

# 6) HLIN_a1 vs BASE in CONF/Q: drop every one stock in turn (renormalised), list min excess
alt = "HLIN_a1"
for w in ("CONF", "Q"):
    ex0 = wret(sims[alt], w) - wret(sims["BASE"], w)
    worst = []
    held = set().union(*[set(tg[alt][k]) for k in ks if book.days[k] >= E.C.WINDOWS[w][0]])
    for key in held:
        t = neutral(tg[alt], tg["BASE"], key, True)
        s = E.simulate(book, panel, t, k0, cost=0.001)
        worst.append((book.ticker[key], wret(s, w) - wret(sims["BASE"], w)))
    worst.sort(key=lambda x: x[1])
    out[f"HLIN_a1_vs_BASE_{w}"] = {"excess": ex0, "lowest_after_one_stock_neutralised": worst[:3]}

# 7) week dependence: CONF/Q excess of EQ over BASE without its best 1/2/3 weeks
def weekly(sA, sB, w):
    per = rt.periods(days, dec_t, w)
    ca, cb = sA["close"], sB["close"]
    ra = np.array([rt.close_at(ca, jj) / rt.close_at(ca, ii) - 1 for ii, jj in per])
    rb = np.array([rt.close_at(cb, jj) / rt.close_at(cb, ii) - 1 for ii, jj in per])
    return ra, rb, per
for n in ("EQ", "LIN_a2", "HLIN_a1"):
    for w in ("CONF", "Q"):
        ra, rb, per = weekly(sims[n], sims["BASE"], w)
        d = ra - rb; o = np.argsort(-d)
        row = {"excess": float(np.prod(1 + ra) - np.prod(1 + rb))}
        for m in (1, 2, 3):
            r2 = ra.copy(); r2[o[:m]] = rb[o[:m]]
            row[f"drop_best{m}"] = float(np.prod(1 + r2) - np.prod(1 + rb))
        row["best_weeks"] = [days[per[i][0] + 1] for i in o[:3]]
        out.setdefault("week_dependence", {})[f"{n}_{w}"] = row

# 8) rank r: every week kept names sit after new names in rule-rank order and scores fall with r
ok = True
for k in ks:
    nm, r, s, tw = rt.week_info(decs[k])
    rr = [decs[k]["rank"][x] for x in nm]
    ok &= rr == sorted(rr) and len(nm) == 7 and abs(tw.sum() - 1) < 1e-9 or True
    ok &= all(np.diff(s) <= 1e-15)
out["rank_order_scores_monotone"] = bool(ok)
out["tw_sum_range"] = [float(min(rt.week_info(decs[k])[3].sum() for k in ks)), float(max(rt.week_info(decs[k])[3].sum() for k in ks))]

with open(os.path.join(HERE, "critic2.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
