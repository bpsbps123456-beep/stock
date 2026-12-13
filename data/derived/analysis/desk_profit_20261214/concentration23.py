"""Post-hoc concentration of the eight-sell example, without changing its selection list."""

from __future__ import annotations
from itertools import combinations
import source23 as src
from overlay23 import Environment, paths
from sweep23 import command, curve, MODES, TOL
from collections import defaultdict
import numpy as np


def build(root):
    e = Environment()
    p = e.p
    results = []
    checks = []
    model = "sector5"
    for mode in MODES:
        base = paths(e, model, "defense", "hold", mode)
        ref = curve(base, p.nov, p.t)[0].mean()
        for rule in ("K8", "L8", "V2"):
            books = paths(e, model, "defense", rule, mode, audit=True)
            actual = curve(books, p.nov, p.t)[0].mean()
            known = {p.tickers[f.j] for z in books for f in z.fills if f.date >= p.nov}
            groups = defaultdict(list)
            for size in (2, 3):
                # Every pair and triple of the issuers with an actual exit. Only K8 has
                # the full triple audit. The L8 and V2 pair checks are reference cases.
                if rule != "K8" and size == 3:
                    continue
                for names in combinations(sorted(known), size):
                    cut = {(i, p.id[sym]) for sym in names for i in range(p.nov, p.t)}
                    b = paths(e, model, "defense", rule, mode, omit=cut)
                    ret, dd = curve(b, p.nov, p.t)
                    row = dict(
                        model=model,
                        mode=mode,
                        rule=rule,
                        size=size,
                        names="|".join(names),
                        ret=ret.mean(),
                        dd=dd.mean(),
                        edge=ret.mean() - ref,
                        loss=actual - ret.mean(),
                        share=(actual - ret.mean()) / (actual - ref),
                    )
                    groups[size].append(row)
                    results.append(row)
            for n, g in groups.items():
                low = min(g, key=lambda x: x["edge"])
                print(mode, rule, n, len(g), low["names"], round(low["edge"] * 100, 4), flush=True)
                checks.append(
                    dict(
                        mode=mode,
                        rule=rule,
                        size=n,
                        subsets=len(g),
                        ahead=sum(x["edge"] > TOL for x in g),
                        smallest=low["edge"],
                        worst=low["names"],
                        avg=np.mean([x["edge"] for x in g]),
                    )
                )
    src.save(root, "suppressed_groups", results)
    src.save(root, "concentration", checks)


if __name__ == "__main__":
    command(__doc__, build)
