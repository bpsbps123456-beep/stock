"""Supplement 2: current-cap N1/N2 (part cash) vs same-exposure control in every window, and with OKTA/DELL/SNOW dropped."""
import json, os
import numpy as np
import vc
from vc import S, config, marketdata, sim, targets, walk, wmet, control
marketdata.history = vc.snapshot
book = S.load_book(through=vc.THROUGH)
D = book.days; k0 = D.index([d for d in D if d >= config.MODEL_START][0]); nd = len(D)
days = np.asarray(D[k0:]); px = vc.Px(book)
ranks = {k: S.momentum_ranking(book, k, D[k])[1] for k in range(k0, nd)}
key = {book.ticker[k]: k for k in book.keys}
out = {}
for lab, drop in (("none", ()), ("OKTA", ("OKTA",)), ("DELL", ("DELL",)), ("SNOW", ("SNOW",))):
    dk = frozenset(key[t] for t in drop)
    base = sim(px, targets(book, walk(book, k0, ranks, 7, 5, drop=dk), 7, "a"), k0, nd, 0.001)
    for n in (1, 2, 3):
        v = sim(px, targets(book, walk(book, k0, ranks, n, 5, drop=dk), n, "a"), k0, nd, 0.001)
        c = control(base, v)
        out[f"{lab}_aN{n}"] = {w: {"var": wmet(days, v, w)["ret"], "ctl": wmet(days, c, w)["ret"],
                                   "base": wmet(days, base, w)["ret"], "inv": wmet(days, v, w)["inv"]}
                               for w in ("Y26", "SEL", "CONF", "Q", "JUL", "OCTNOV")}
p = os.path.join(vc.OUT, "summary.json")
res = json.load(open(p, encoding="utf-8")); res["supp2_partcash_aN"] = vc.r4(out)
json.dump(res, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in out.items():
    print(k, " ".join(f"{w}:{x['var']*100:+.1f}/c{x['ctl']*100:+.1f}/b{x['base']*100:+.1f}/i{x['inv']*100:.0f}" for w, x in v.items()))
