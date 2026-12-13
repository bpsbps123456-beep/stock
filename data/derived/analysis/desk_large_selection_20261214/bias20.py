"""Cross-sectional selection bias diagnostics, from continuous KRW accounts only."""

import pandas as pd
import numpy as np

import grid20 as g
import largecap as c
import history as h
import matched
from engine import run
from verify import close
from gbrc import overfit


def prior_grid():
    earlier, union = g.sw.combined()
    split = h.T.table("split_daily").set_index("day")
    aliases = []
    for a in h.u.h.grid():
        if a.trigger == a.band:
            close(split[a.name], earlier[a.baseline().name])
            aliases.append(a.name)
    out = pd.concat([union, split.drop(columns=aliases)], axis=1)
    assert len(aliases) == 30 and out.shape == (115, 5223) and out.columns.is_unique
    return out


def prior_diagnostic():
    """Rebuild the 69 universe comparisons and 9 additional sector controls on common dates."""
    s = h.u.Study()
    p = s.p
    first = p.first[9]  # Later start for the 5/20-disclosure purchase filters.
    check = h.u.read("returns").query("method == 'open' and period == 'Q4'").set_index(g.rp.KEY)
    out = {}

    def record(label, plan, reference):
        assert min(plan) <= first
        x = run(p, plan).krw
        close((1 + x[p.oct :]).prod() - 1, reference)
        out["prev_" + "_".join(label)] = x[first:]

    for key in h.u.designs():
        record(key, s.plan(key), check.loc[key, "ret"])
    table = h.u.read("sector_results").query("period == 'Q4'").set_index(["rule", "portfolio"])
    for rule in h.u.RULES:
        if rule in h.u.PRIOR:
            narrow = s.plan(("known", "sector", "inside", rule))
        else:
            for scope in ["large", "inside"]:
                narrow = {i: matched.choose(s, i, rule, scope) for i in range(p.july + 1, p.t)}
                record((rule, scope), narrow, table.loc[(rule, scope), "ret"])
        sig = "down" if rule == "down" else "rv"
        mirror = {i: matched.copy_slots(s, i, row, sig)[0] for i, row in narrow.items()}
        record((rule, "mirror"), mirror, table.loc[(rule, "matched"), "ret"])
    assert len(out) == 78
    return pd.DataFrame(out, index=p.days[first:])


def compute():
    h.lock(with_quotes=False)
    all_new = h.read("daily").set_index("day")
    new = all_new[[a.name for a in c.designs() if a.generation == 20]]
    price = all_new[[a.name for a in c.designs() if a.generation == 21]]
    assert new.shape == (115, 1464) and price.shape == (115, 504)
    first = prior_grid()
    for rule, a in g.BASES.items():
        # sweep.combined keeps the generation-16 name for the daily 25-rank
        # baseline and drops its duplicate in generation 17.
        prior = h.T.pair.cap.LEAD if rule == "base" else h.u.PRIOR[rule]
        close(new[a.name], first[prior.name])
    lead = c.MAIN.name
    mains = new[[a.name for a in g.CANDIDATES if a.generation == 20]]
    names = list(
        dict.fromkeys(
            [a.name for a in (*c.MAIN4, c.B, c.D)] + [v["name"] for v in g.info().values()]
        )
    )
    comp = {n: new[n] for n in names}
    union = pd.concat([first, new.drop(columns=[a.name for a in g.BASES.values()])], axis=1)
    assert union.shape == (115, 6684) and union.columns.is_unique
    report = g.sw.describe(new, union, 20, lead, comp)
    extra = {
        n: price[n]
        for n in [c.PRICE_MAIN.name, c.PRICE4[2].name] + [v["name"] for v in g.info(21).values()]
    }
    joined = pd.concat([union, price], axis=1)
    assert joined.shape == (115, 7188) and joined.columns.is_unique
    other_report = g.sw.describe(price, joined, 21, c.PRICE_MAIN.name, extra)
    for value in other_report.values():
        value.update(days=len(price), first=price.index[0], last=price.index[-1])
    other = prior_diagnostic()
    all_series = pd.concat([union.loc[other.index], other], axis=1)
    assert all_series.columns.is_unique and np.isfinite(all_series.to_numpy()).all()
    add = {}
    for tag, df in [
        ("core", mains),
        ("inc19", all_series),
        ("inc19_price", pd.concat([all_series, price.loc[other.index]], axis=1)),
    ]:
        generation = 21 if tag == "inc19_price" else 20
        lead = c.PRICE_MAIN.name if generation == 21 else c.MAIN.name
        loc = int(df.columns.get_loc(lead))
        line = overfit.report_line(df.to_numpy(), loc, generation)
        print(tag, line, flush=True)
        add[tag] = dict(
            days=len(df),
            first=df.index[0],
            last=df.index[-1],
            line=line,
            **overfit.cscv_pbo(df.to_numpy()),
            eff=overfit.effective_trials(df.to_numpy()),
        )
    for key, value in report.items():
        value.update(days=len(new), first=new.index[0], last=new.index[-1])
    other_report["inc19"] = add.pop("inc19_price")
    report.update(add)
    h.dump("bias20", report)
    h.dump("bias21", other_report)
    return report


if __name__ == "__main__":
    compute()
