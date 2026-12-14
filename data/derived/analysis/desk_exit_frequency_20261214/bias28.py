"""Treat the stock-list and model-switch extensions as a later search on the same days."""

from __future__ import annotations
import pandas as pd
import numpy as np
import source27 as f
from source28 import seal
from plans28 import GEN, LEAD
from bias27 import primary, samples, evaluations, union, measure


def build(root):
    """Include the extra 56, their joint grid with the earlier 145 and all prior H2 variants."""
    print(seal(), flush=True)
    total, prev, _, _, _ = primary()
    z, once, raw = samples("open", True)
    q = samples("quote", True)[0]
    report = evaluations(z, q, once, raw, GEN, LEAD)
    both = pd.concat([prev, z], axis=1)
    full = pd.concat([total, z], axis=1)
    assert both.shape == (115, 201) and full.shape == (115, 10144)
    report["together"] = measure(both, f.LEAD, GEN)
    print(report["together"]["line"], flush=True)
    report.update(
        union(full, GEN, LEAD, [f.LEAD, "sector5.dual.cal.week", "sector5__K8", "sector5__V2"])
    )
    for prog in ("open", "quote"):
        m = samples(prog, True)[0]
        data = f.read("extra_results")
        sel = data[data["mode"].eq(prog) & data.period.eq("H2")].set_index("code")
        np.testing.assert_allclose((1 + m).prod(axis=0) - 1, sel.loc[m.columns, "ret"], atol=1e-10)
    f.src.dump(root, "bias28", report)


if __name__ == "__main__":
    f.run(build)
