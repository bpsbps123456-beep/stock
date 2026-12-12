"""Restart the unchanged 35-rank size experiment on every possible session."""

from __future__ import annotations

import numpy as np
from cap import attach, verify
from selection import setup, Features, SIZES, save, table, volumes
from evaluate import realize, average
from restarts import HORIZONS


def main():
    print(verify(), flush=True)
    p = setup()
    x = Features(p)
    attach(p)
    fresh, windows = [], []
    for n in SIZES:
        spec = volumes(n)
        for start in range(p.july, p.t - min(HORIZONS) + 1):
            src = x.plan(spec, start=start)
            for method in ("open", "quote"):
                sims = realize(p, src, method)
                base = {"n": n, "name": f"all_{n:02d}", "method": method, "start": p.days[start]}
                for h in (*HORIZONS, None):
                    end = start + h if h else p.t
                    if end > p.t:
                        continue
                    d = average(sims, start, end)
                    dest = windows if h else fresh
                    dest.append(
                        dict(
                            **base,
                            h=end - start,
                            end=p.days[end - 1],
                            **{
                                k: d[k]
                                for k in (
                                    "ret",
                                    "dd",
                                    "low",
                                    "worst",
                                    "turn",
                                    "missed",
                                    "cancelled",
                                )
                            },
                        )
                    )
        print("sizes", n, len(fresh), len(windows), flush=True)
    a = save("size_starts", fresh)
    z = save("size_windows", windows)
    assert len(a) == 4520 and len(z) == 17040
    for k, v in [(a, table("starts").query("window=='end'")), (z, table("restarts"))]:
        keys = ["start", "name", "method"]
        if k is z:
            keys.append("h")
        sub = v[v.name.isin(k.name)]
        merged = k.merge(sub, on=keys, validate="1:1")
        assert len(merged) == len(sub) > 0
        for field in ("ret", "dd", "low", "turn"):
            np.testing.assert_allclose(merged[field + "_x"], merged[field + "_y"], atol=1e-9)
    print("20 sizes, all starts and fixed horizons OK", flush=True)


if __name__ == "__main__":
    main()
