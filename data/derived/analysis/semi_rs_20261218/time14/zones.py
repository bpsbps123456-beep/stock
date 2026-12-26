"""Post-hoc test of reducing the timing menu to the eight fixed intervals and the open."""

import numpy as np
import pandas as pd

from prices import D, ZONES, book, output, quotes, read, read_inputs
from performance import BASE, apply, as_frame, dd, periods, selections, total
from signals import predict


def main():
    a, op, cl = read_inputs()
    b = book(a, op, cl, quotes())
    f = predict(a, op, cl)
    f = f[f["rank"] == 1].reset_index(drop=True)
    keys = [BASE] + ["Z" + z + "_F23" for z in ZONES]
    full = read(D / "grid.csv")
    rows = []
    # Reuse the same 20/40 day paths. Restricting the menu is a follow-up, not a new qualifying test.
    from wallet import entry_menu, combine
    from signals import exits

    def sub(mode):
        buys = entry_menu(b, mode)
        sell = exits(b.a, b.op, f)["F23"]
        return {k: combine(buys[k.split("_")[0]], sell) for k in keys}

    mid = as_frame(sub("mid"), b.a.e)
    np.testing.assert_allclose(
        total(mid.loc["2026-11":]), full.set_index("strategy").loc[keys, "Nov+"], atol=1e-9
    )
    paths, choices = selections(mid)
    paths = {k: v for k, v in paths.items() if k.startswith("entry-")}
    output(choices[choices.path.isin(paths)], "zone_decisions")
    for mode in ("mid", "ask", "print"):
        menu = sub(mode)
        d = as_frame(menu, b.a.e)
        results = apply(menu, paths, b.a.e)
        for w, m in periods(b.a.e).items():
            if w not in ("Nov+", "Nov", "Dec", "last5"):
                continue
            for n in (0, 20, 40):
                part = results.loc[m, results.columns.str.startswith("entry-" + str(n) + "-")]
                values = total(part)
                bench = total(d.loc[m, BASE])
                rows.append(
                    dict(
                        mode=mode,
                        window=w,
                        train=n,
                        benchmark=bench,
                        mean=values.mean(),
                        worst=values.min(),
                        ahead=(values > bench + 1e-10).sum(),
                        count=len(values),
                        mdd=dd(part).min(),
                    )
                )
    output(pd.DataFrame(rows), "zone_forward")


if __name__ == "__main__":
    main()
