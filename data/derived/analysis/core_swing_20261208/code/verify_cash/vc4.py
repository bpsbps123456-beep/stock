"""Supplement 3: random-cash percentile seed sensitivity for C3/C5 (N7 keep, 10bp), 3 seeds x 500."""
import json, os
import numpy as np
import vc
from vc import S, config, marketdata, sim, targets, walk, wmet, flags
marketdata.history = vc.snapshot
book = S.load_book(through=vc.THROUGH)
D = book.days; k0 = D.index([d for d in D if d >= config.MODEL_START][0]); nd = len(D)
days = np.asarray(D[k0:]); px = vc.Px(book)
ranks = {k: S.momentum_ranking(book, k, D[k])[1] for k in range(k0, nd)}
decs = walk(book, k0, ranks, 7, 5); tg = targets(book, decs, 7, "a"); fl = flags(book, decs)
out = {}
for rule in ("C3", "C5"):
    cashed = {k: {x for x, f in r.items() if f[rule]} for k, r in fl.items()}
    v = sim(px, {k: {x: q for x, q in tg[k].items() if x not in cashed[k]} for k in tg}, k0, nd, 0.001)
    vr = {w: wmet(days, v, w)["ret"] for w in ("SEL", "CONF", "Q")}
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed); dr = {w: [] for w in vr}
        for _ in range(500):
            rc = {k: set(rng.choice(decs[k]["sel"], size=len(cashed[k]), replace=False).tolist()) if cashed[k] else set() for k in cashed}
            s = sim(px, {k: {x: q for x, q in tg[k].items() if x not in rc[k]} for k in tg}, k0, nd, 0.001)
            for w in dr: dr[w].append(wmet(days, s, w)["ret"])
        out[f"{rule}_seed{seed}"] = {w: float(((np.array(dr[w]) < vr[w]).mean() + 0.5 * (np.array(dr[w]) == vr[w]).mean()) * 100) for w in vr}
p = os.path.join(vc.OUT, "summary.json")
res = json.load(open(p, encoding="utf-8")); res["supp3_placebo_seeds"] = vc.r4(out)
json.dump(res, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(out)
