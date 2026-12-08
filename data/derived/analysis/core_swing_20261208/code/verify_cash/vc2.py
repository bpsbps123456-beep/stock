"""Supplement to vc.py: rolling monthly N choice with stock drops + exposure control, and LOO for
equal-weight N8/N10/N12. Writes results/verify_cash/supp.json; summary.json gets a 'supp' key."""
from __future__ import annotations

import json
import os

import numpy as np

import vc
from vc import S, config, marketdata, sim, targets, walk, wmet, control

marketdata.history = vc.snapshot
book = S.load_book(through=vc.THROUGH)
D = book.days
k0 = D.index([d for d in D if d >= config.MODEL_START][0])
nd = len(D)
days = np.asarray(D[k0:])
px = vc.Px(book)
ranks = {k: S.momentum_ranking(book, k, D[k])[1] for k in range(k0, nd)}
months = sorted({d[:7] for d in days})
first = {m: int(np.flatnonzero(np.char.startswith(days.astype(str), m))[0]) for m in months}


def by_ticker(t):
    return next(k for k in book.keys if book.ticker[k] == t)


def run_set(drop):
    sims = {}
    for n in range(1, 13):
        d = walk(book, k0, ranks, n, 5, drop=drop)
        for wt in "abc":
            sims[(wt, n)] = sim(px, targets(book, d, n, wt), k0, nd, 0.001)
    return sims


def rolling(sims, wt, lb):
    daily, inv, invc = np.ones(len(days)), np.zeros(len(days)), np.zeros(len(days))
    picks = {}
    base = sims[("a", 7)]
    inv[:], invc[:] = base["inv"], base["inv_close"]
    for i, m in enumerate(months[lb:], lb):
        s0 = first[months[i - lb]]
        st = first[m]
        en = first[months[i + 1]] if i + 1 < len(months) else len(days)
        n = max(range(1, 13), key=lambda n: sims[(wt, n)]["close"][st - 1] / (sims[(wt, n)]["close"][s0 - 1] if s0 else 1.0))
        picks[m] = n
        cv = sims[(wt, n)]["close"]
        daily[st:en] = cv[st:en] / np.r_[cv[st - 1], cv[st:en - 1]]
        inv[st:en], invc[st:en] = sims[(wt, n)]["inv"][st:en], sims[(wt, n)]["inv_close"][st:en]
    cur = {"close": np.cumprod(daily)}
    ctl = control(base, {"inv": inv, "inv_close": invc})
    return {"picks": picks, **{w: wmet(days, cur, w)["ret"] for w in ("CONF", "Q")},
            **{f"ctl_{w}": wmet(days, ctl, w)["ret"] for w in ("CONF", "Q")},
            "avg_inv_CONF": float(inv[(days >= "2026-09-01")].mean()),
            **{f"base_{w}": wmet(days, base, w)["ret"] for w in ("CONF", "Q")}}


out = {}
for label, drop in (("none", frozenset()), ("OKTA", {"OKTA"}), ("DELL", {"DELL"}), ("SNOW", {"SNOW"}),
                    ("OKTA+DELL", {"OKTA", "DELL"})):
    dk = frozenset(by_ticker(t) for t in drop)
    sims = run_set(dk)
    rec = {f"{wt}_trail{lb}m": rolling(sims, wt, lb) for wt in "abc" for lb in (1, 3)}
    rec["N"] = {f"{wt}N{n}": {w: wmet(days, sims[(wt, n)], w)["ret"] for w in ("CONF", "Q", "JUL")}
                for wt in "abc" for n in (1, 2, 7, 8, 10, 12)}
    out[label] = rec

# LOO for equal-weight N8/N10/N12 vs baseline (held names since Aug in those books)
held = set()
for n in (8, 10, 12):
    d = walk(book, k0, ranks, n, 5)
    for k, dec in d.items():
        if D[k] >= "2026-08-01":
            held |= set(dec["sel"])
loo = {}
for x in sorted(held):
    dk = frozenset({x})
    b = sim(px, targets(book, walk(book, k0, ranks, 7, 5, drop=dk), 7, "a"), k0, nd, 0.001)
    rec = {}
    for n in (8, 10, 12):
        s = sim(px, targets(book, walk(book, k0, ranks, n, 5, drop=dk), n, "c"), k0, nd, 0.001)
        rec[f"cN{n}"] = {w: wmet(days, s, w)["ret"] - wmet(days, b, w)["ret"] for w in ("CONF", "Q")}
    loo[book.ticker[x]] = rec
loo_sum = {}
for v in ("cN8", "cN10", "cN12"):
    for w in ("CONF", "Q"):
        diffs = {t: r[v][w] for t, r in loo.items()}
        loo_sum[f"{v}_{w}"] = {"min": min(diffs.values()), "min_drop": min(diffs, key=diffs.get),
                               "max": max(diffs.values()), "share_pos": float(np.mean([z > 0 for z in diffs.values()]))}
out["loo_eq_bigN"] = {"n_names": len(held), "summary": loo_sum}

res_path = os.path.join(vc.OUT, "summary.json")
with open(res_path, encoding="utf-8") as f:
    res = json.load(f)
res["supp"] = vc.r4(out)
with open(res_path, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1, default=str)
print(json.dumps(vc.r4({k: ({kk: vv for kk, vv in v.items() if kk != "N"} if k != "loo_eq_bigN" else v)
                        for k, v in out.items()}), indent=0)[:6000])
for lab in out:
    if lab != "loo_eq_bigN":
        print(lab, {k: {w: round(x * 100, 1) for w, x in v.items()} for k, v in out[lab]["N"].items()
                    if k in ("aN2", "bN2", "aN7", "cN10")})
