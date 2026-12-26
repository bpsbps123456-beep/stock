"""Diagnostic of the 9 + 9 December split after seeing December's winners."""

import pandas as pd
import numpy as np
from common37 import HERE, FIRST, LIVE, factors, verify_all, ret, dd, score, fixed, switch, save
from carry37 import CarryBook
from study37 import mix


def main():
    print(verify_all())
    m = CarryBook()
    rules = factors()
    original = {
        "4_25_0_all": "A",
        "4_20_1_all": "B",
        "5_25_0_up1": "C",
        "5_25_0_up08": "D",
        "5_25_0_all": "live",
        "long": "F",
    }
    post = {}
    for k, r in rules.items():
        y = {}
        for mode, p in [
            ("new", switch(r, LIVE)),
            ("keep", switch(r, LIVE, keep=True)),
            ("cash", fixed(r, LIVE)),
        ]:
            path = mix(m, p).loc[LIVE:]
            assert len(path) == 9
            y[mode], y[mode + "_dd"] = ret(path), dd(path)
            y[mode + "_names"] = m.single(p, 1).at[LIVE, "names"]
        post[k] = y
    out = pd.DataFrame(post).T
    out["code"] = pd.Series(original)
    for name, keep in (("new", False), ("keep", True)):
        before = pd.DataFrame({k: mix(m, switch(r, FIRST, keep=keep)) for k, r in rules.items()})
        first = before.loc[FIRST:"2026-12-11"]
        later = before.loc[LIVE:]
        assert len(first) == len(later) == 9
        values = score(first)
        out[name + "_early_return"] = ret(first)
        out[name + "_early_dd"] = dd(first)
        out[name + "_early_score"] = values
        out[name + "_rank"] = values.rank(ascending=False, method="min")
        out[name + "_continued"] = ret(later)
        out[name + "_continued_rank"] = score(later).rank(ascending=False, method="min")
        best = values.idxmax()
        core = values.loc[list(original)].idxmax()
        print(name, core, best)
        for key in (best, core):
            print(
                key,
                "score",
                round(values[key], 6),
                "continued",
                round(ret(later[key]), 6),
                "implemented",
                round(out.at[key, name], 6),
            )
        old = pd.read_csv(HERE / ("carry_grid.csv" if keep else "common_grid.csv"), index_col=0)
        np.testing.assert_allclose(
            (1 + ret(first)) * (1 + ret(later)) - 1, old.loc[before.columns, "Dec"], atol=1e-10
        )
    save(out.rename_axis("rule"), "split")


if __name__ == "__main__":
    main()
