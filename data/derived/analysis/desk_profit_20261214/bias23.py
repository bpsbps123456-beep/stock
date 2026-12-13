"""Count the actual search on comparable daily data. No DSR extrapolation at one trial."""

from __future__ import annotations
import source23 as src
import pandas as pd
import numpy as np
from sweep23 import command
from controls23 import seal, CONTROLS
from review23 import mixed, daily, MAIN
from gbrc import overfit
import bias20


def measure(frame, lead, gen, threshold=0.80):
    r = frame.to_numpy(float)
    assert frame.columns.is_unique and np.isfinite(r).all()
    idx = int(frame.columns.get_loc(lead))
    n = overfit.effective_trials(r, threshold)
    probe = overfit.cscv_pbo(r)
    try:
        line = overfit.report_line(r, idx, gen, threshold=threshold)
    except ValueError:
        if n != 1:
            raise
        line = (
            f"PBO {probe['pbo']:.0%}(표본 밖 백분위 중앙 {probe['median_oos_percentile']:.0%}, 조합 {probe['splits']}) · "
            f"유효 시행 1/{r.shape[1]} · DSR 미정의(유효 시행 1) · 같은 창 탐색 {gen}세대"
        )
    ratio = r.mean(axis=0) / r.std(axis=0, ddof=1)
    dsr = overfit.deflated_sharpe(r[:, idx], ratio, n)["dsr"] if n >= 2 else None
    return dict(
        line=line,
        **probe,
        eff=n,
        dsr=dsr,
        threshold=threshold,
        lead=lead,
        days=len(frame),
        first=frame.index[0],
        last=frame.index[-1],
    )


def base():
    g = src.reg.g
    old = bias20.prior_grid()
    before = (
        src.read("daily", src.PREV)
        .set_index("day")
        .drop(columns=[a.name for a in g.BASES.values()])
    )
    incumbent = src.read("daily", src.DEF).set_index("day")[src.reg.NAMES].add_prefix("switch.")
    all_old = pd.concat([old, before, incumbent], axis=1)
    assert all_old.shape == (115, 9156) and all_old.columns.is_unique
    return all_old


def prior_union(prior, new, specs):
    discarded = []
    for model, long in specs.items():
        name = model + "__hold"
        np.testing.assert_allclose(new[name], prior["switch." + long], atol=2e-11, rtol=1e-11)
        discarded.append(name)
    out = pd.concat([prior, new.drop(columns=discarded)], axis=1)
    assert out.columns.is_unique and len(out) == 115
    return out


def build(root):
    seal()
    prior = base()
    extra = bias20.prior_diagnostic()
    cal = src.read("calendar").set_index("day")
    for gen, specs, marker in ((23, src.SPECS, "sector8__L3h"), (24, CONTROLS, "rv5__L3h")):
        new = mixed(daily("defense", "open", gen == 24))
        assert new.index.equals(cal.index)
        daily_quotes = mixed(daily("defense", "quote", gen == 24))
        assert new.shape == (115, 149 * len(specs))
        chosen = [marker] + ([m + "__" + rule for m, rule in MAIN.items()] if gen == 23 else [])
        joined = prior_union(prior, new, specs)
        assert joined.shape == (115, 9600 if gen == 23 else 9896)
        # The standard 80% grouping can collapse a whole panel to one trial.
        # Reuse the canonical routine for the cumulative library and its deduplication.
        pool = src.reg.g.sw.describe(joined, joined, gen, marker, {n: new[n] for n in chosen})
        report = {k: pool[k] for k in ("combined", "distinct")}
        sub = new.loc[cal.defense]
        cases = {
            "this": new,
            "defense": sub,
            "nov": new.loc["2026-11-02":],
            "fresh": mixed(daily("fresh", "open", gen == 24)),
            "quote": daily_quotes,
            "quote_nov": daily_quotes.loc["2026-11-02":],
            "inc19": pd.concat([joined.loc[extra.index], extra], axis=1),
        }
        if gen == 23:
            other = mixed(daily("always", "open"))
            cases.update(always=other)
            cases["with_always"] = pd.concat(
                [joined, other.drop(columns=[m + "__hold" for m in specs]).add_prefix("plain.")],
                axis=1,
            )
        for name, frame in cases.items():
            report[name] = measure(frame, marker, gen)
            print(name, report[name]["line"], flush=True)
        for t in (0.9, 0.95):
            report[f"corr{int(t * 100)}"] = measure(new, marker, gen, t)
            print(t, report[f"corr{int(t * 100)}"]["line"], flush=True)
        for m in specs:
            for name, frame in (("h2", new), ("off", sub), ("nov", cases["nov"])):
                section = frame.filter(regex="^" + m + "__")
                report[m + "_" + name] = measure(section, m + "__L3h", gen)
        src.dump(root, f"bias{gen}", report)
        prior = joined


if __name__ == "__main__":
    command(__doc__, build)
