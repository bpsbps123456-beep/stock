"""Fixed 720-design comparison, robust selection and historical search diagnostics."""

from __future__ import annotations

from dataclasses import replace
from math import lcm
import numpy as np
import pandas as pd

import turnover as t
import ledger as l
from selection import volumes
from gbrc import overfit

GEN = 17
FITS = ("Q3", "fit9", "fit10", "fit11", "fit12")
MODES = ("open", "quote", "lag")


def scenarios(p):
    return {
        None: {key: p.windows[key] for key in ("H2", "Q3", "Q4", "Nov+", "Dec")},
        p.nov: {"new11": (p.nov, p.t), "first11": (p.nov, p.dec), "from11": (p.dec, p.t)},
        p.dec: {"new12": (p.dec, p.t)},
    }


def fits(p):
    return {
        "Q3": p.windows["Q3"],
        **{f"fit{m}": (p.first[m - 2], p.first[m]) for m in range(9, 13)},
    }


def one(v, a, mode):
    p = v.p
    rows, phases, training, daily = [], [], {}, None
    for start, spans in scenarios(p).items():
        groups = l.models(v, a, start=start)
        paths = l.paths(v, groups, mode)
        for k, (lo, hi) in spans.items():
            row = l.stat(paths, lo, hi)
            if mode == "quote":
                for m, c in enumerate(t.CLOCKS):
                    row[f"m{c}"] = float(
                        np.mean([np.prod(1 + r.krw[lo:hi]) - 1 for r in paths[m::3]])
                    )
                assert abs(np.mean([row[f"m{c}"] for c in t.CLOCKS]) - row["ret"]) < 1e-10
            rows.append(dict(name=a.name, period=k, **row))
            if mode == "open" and k in ("Q3", "Q4", "new11", "new12"):
                for nn, r in enumerate(paths):
                    rr = l.stat([r], lo, hi, False)
                    phases.append(
                        dict(
                            name=a.name,
                            phase=nn,
                            period=k,
                            **{x: rr[x] for x in ("ret", "dd", "turn", "trades")},
                        )
                    )
        if start is None and mode == "open":
            daily = l.mixed(paths, p.july, p.t)
            for key, (lo, hi) in fits(p).items():
                s = l.stat(paths, lo, hi, False)
                training[key] = {x: s[x] for x in ("score", "turn", "trades")}
    return rows, phases, training, daily


def choose(fit, key):
    y = {a: s[key] for a, s in fit.items()}
    base = y[t.BASE]
    options = []
    for a, b in y.items():
        if a.band in (t.BANDS[0], t.BANDS[-1]) or any(
            b[k] > 0.7 * base[k] + 1e-10 for k in ("turn", "trades")
        ):
            continue
        j = t.BANDS.index(a.band)
        values = [y[replace(a, band=h)]["score"] for h in t.BANDS[j - 1 : j + 2]]
        options.append((min(values), -b["turn"], -b["trades"], a.name, values))
    if not options:
        return dict(name=t.BASE.name, eligible=0, floor=None, neighbors=None, **base)
    best = min(options, key=lambda x: (-x[0], -x[1], -x[2], x[3]))
    return dict(
        name=best[3],
        eligible=len(options),
        floor=best[0],
        neighbors=best[4],
        **y[t.Spec.parse(best[3])],
    )


def rolling(v, picks, parse=t.Spec.parse):
    """Fresh selection only on model change. Hold a fixed global phase in each path."""
    p = v.p
    blocks = []
    for m in range(9, 13):
        a = parse(picks[f"fit{m}"]["name"])
        if not blocks or blocks[-1][1] != a:
            blocks.append((p.first[m], a))
    total = lcm(*(a.phases for _, a in blocks))
    models = []
    for phase in range(total):
        src, keep = {}, set()
        for b, (lo, a) in enumerate(blocks):
            hi = blocks[b + 1][0] if b + 1 < len(blocks) else p.t
            orders = v.plan(a, phase % a.phases, lo, hi)
            if a.weight == "keep":
                keep.update(i for i in orders if i > lo)
            src.update(orders)
        models.append((src, keep))
    return models


def gate(data, specs=None):
    z = pd.DataFrame(
        [
            dict(
                name=a.name,
                policy=a.policy,
                band=a.band,
                limit=a.limit,
                weight=a.weight,
                phases=a.phases,
            )
            for a in (specs or t.grid())
        ]
    ).set_index("name")
    both = []
    for period in ("Q4", "new11"):
        f = data[data.period == period].set_index("name")
        b = f.loc[t.BASE.name]
        for k in ("ret", "dd", "turn", "trades"):
            z[f"{period}_{k}"] = f[k] - b[k] if k in ("ret", "dd") else f[k] / b[k]
        z[period + "_low"] = (z[period + "_turn"] <= 0.7 + 1e-10) & (
            z[period + "_trades"] <= 0.7 + 1e-10
        )
        z[period + "_pass"] = (
            z[period + "_low"] & (z[period + "_ret"] >= -1e-10) & (z[period + "_dd"] >= -1e-10)
        )
        both.append(z[period + "_pass"])
    z["new12_ret"] = data[data.period == "new12"].set_index("name").ret
    z["low"] = z.Q4_low & z.new11_low
    z["passed"] = both[0] & both[1] & (z.new12_ret >= 0)
    return z.reset_index()


def search(v, mode):
    p = v.p
    output, location, fits_by_model, returns = [], [], {}, {}
    for i, a in enumerate(t.grid(), 1):
        rows, phases, fit, daily = one(v, a, mode)
        output.extend(rows)
        if mode == "open":
            location.extend(phases)
            fits_by_model[a] = fit
            returns[a.name] = daily
        if i % 120 == 0:
            print(mode, i, flush=True)
    f = t.save(mode, output)
    assert len(f) == 720 * 9 and np.isfinite(f.ret).all()
    if mode == "open":
        t.save("phase", location)
        t.save(
            "training",
            [
                dict(name=a.name, fit=tag, **b)
                for a, s in fits_by_model.items()
                for tag, b in s.items()
            ],
        )
        picks = {k: choose(fits_by_model, k) for k in FITS}
        t.dump("picks", picks)
        t.save(
            "daily", pd.DataFrame(returns, index=p.days[p.july :]).rename_axis("day").reset_index()
        )
        g = t.save("gate", gate(f))
        print(
            "chosen",
            [d["name"] for d in picks.values()],
            "low",
            int(g.low.sum()),
            "passed",
            int(g.passed.sum()),
            flush=True,
        )
    return f


def combined():
    new = t.table("daily").set_index("day")
    old = t.pair.cap.merged(t.pair.table("cap_daily").set_index("day"))
    assert new.index.equals(old.index) and new.shape == (115, 720)
    aliases = {
        t.BASE.name: t.pair.cap.LEAD.name,
        t.Spec(weight="eq").name: volumes(5, rule="buffer").name,
        t.Spec(band=35, weight="eq").name: volumes(5).name,
    }
    for key, val in aliases.items():
        t.pair.close(new[key], old[val])
    # Show both nominal designs and exact empirical overlaps. Daily figures in
    # previous tables were written to 11 significant figures. Group only paths
    # whose largest absolute daily discrepancy is below serialization tolerance.
    union = pd.concat([old, new.drop(columns=list(aliases))], axis=1)
    assert union.shape == (115, 5103) and union.columns.is_unique
    return new, union


def describe(new, union, gen, lead, comparisons):

    def collapsed(z):
        from scipy.spatial import cKDTree

        mat = z.to_numpy().T
        links = cKDTree(mat).query_pairs(r=2e-11, p=np.inf)
        keep = np.ones(len(mat), bool)
        for i, j in sorted(links):
            if keep[i]:
                keep[j] = False
        return z.loc[:, keep]

    unique = collapsed(union)
    cache = {}
    for key, z in (("this", new), ("combined", union), ("distinct", unique)):
        r = z.to_numpy()
        assert np.isfinite(r).all()
        loc = np.flatnonzero(np.max(np.abs(r - new[lead].to_numpy()[:, None]), axis=0) < 2e-11)[0]
        line = overfit.report_line(r, int(loc), gen)
        eff = overfit.effective_trials(r)
        sharpes = r.mean(axis=0) / r.std(axis=0, ddof=1)
        dsr = {}
        for n, daily in comparisons.items():
            series = daily.to_numpy()
            dsr[n] = overfit.deflated_sharpe(series, sharpes, eff)["dsr"]
        cache[key] = dict(line=line, **overfit.cscv_pbo(r), eff=eff, dsr=dsr)
        print(key, line, flush=True)
    return cache


def overfit_report():
    new, union = combined()
    keys = [
        t.BASE.name,
        t.MAIN.name,
        t.KEEP.name,
        t.read("picks")["Q3"]["name"],
        "batch3.25.5.inv",
        "batch4.35.5.eq",
        "down.50.3.inv",
    ]
    cache = describe(new, union, GEN, t.MAIN.name, {k: new[k] for k in keys})
    t.dump("overfit", cache)
    return cache


if __name__ == "__main__":
    v = t.Selector(t.pair.Features(t.panel()))
    for mode in MODES:
        search(v, mode)
        if mode == "open":
            overfit_report()
    print("Locked", t.lock())
