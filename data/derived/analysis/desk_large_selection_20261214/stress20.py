"""Same start, same omitted dates, same forbidden issuers. All are diagnostics after selection."""

from __future__ import annotations

import numpy as np

import largecap as c
import history as h
import grid20 as g
import focus20 as f
import defense_stress as days
from verify import close


def shocks(p):
    curves = h.read("curves")
    focus = h.read("focus")
    checks = focus.set_index(["group", "name", "period", "method"])
    report = []
    for group, key, lo in (
        ("fresh11", "new11", p.nov),
        ("carry", "Q4", p.oct),
        ("switch", "Q4", p.oct),
        ("switch", "Nov+", p.nov),
        ("fresh12", "new12", p.dec),
    ):
        z = curves[(curves.group == group) & (curves.day >= p.days[lo])]
        for mode, cols in (("open", ["open"]), ("quote", ["m5", "m15", "m25"])):
            arrays = {}
            for name, part in z.groupby("name"):
                assert list(part.day) == list(p.days[lo:])
                arrays[name] = part[cols].to_numpy().T
                close(
                    (1 + arrays[name]).prod(axis=1).mean() - 1,
                    checks.loc[(group, name, key, mode), "ret"],
                )
            for test, idx in days.cases(p.t - lo):
                out = {n: days.omit(a, idx) for n, a in arrays.items()}
                for ref in [c.A.name, "desk"] if group == "switch" else [c.A.name]:
                    for name, values in out.items():
                        if name == ref:
                            continue
                        margin = values - out[ref]
                        low = int(np.argmin(margin))
                        below = int(np.argmin(values))
                        keep = np.ones(p.t - lo, dtype=bool)
                        keep[idx[low]] = False
                        for label in (name, ref):
                            close(
                                np.prod(1 + arrays[label][:, keep], axis=1).mean() - 1,
                                out[label][low],
                            )
                        report.append(
                            dict(
                                group=group,
                                period=key,
                                method=mode,
                                name=name,
                                ref=ref,
                                test=test,
                                scenarios=len(idx),
                                ahead=int((margin > 1e-10).sum()),
                                positive=int((values > 0).sum()),
                                min_ret=values[below],
                                min_ret_dates=" ".join(p.days[lo + idx[below]]),
                                min_edge=margin[low],
                                median_edge=np.median(margin),
                                worst_dates=" ".join(p.days[lo + idx[low]]),
                                ret=values[low],
                                ref_ret=out[ref][low],
                            )
                        )
    h.save("shocks", report)
    print("same omitted dates", len(report), flush=True)


def exclusion(s, cases):
    p = s.p
    table = h.read("contribution")
    notfx = table[(table.method == "open") & (table.symbol != "FX")].copy()
    out = []
    for group, key, start, lo in (
        ("carry", "Q4", None, p.oct),
        ("fresh11", "new11", p.nov, p.nov),
        ("fresh12", "new12", p.dec, p.dec),
    ):
        subset = notfx[
            (notfx.group == group)
            & (notfx.period == key)
            & notfx.name.isin([a.name for a in cases])
        ].copy()
        subset["issuer"] = [s.issuer[p.id[t]] for t in subset.symbol]
        subset["industry"] = [s.sector[p.id[t]] for t in subset.symbol]
        issuers = subset.pivot_table(
            index="issuer", columns="name", values="contribution", aggfunc="sum", fill_value=0.0
        )
        sectors = subset.pivot_table(
            index="industry", columns="name", values="contribution", aggfunc="sum", fill_value=0.0
        )
        cache = {}

        def calc(a, excluded):
            key = (a, excluded)
            if key not in cache:
                plan = s.plan(a, start, excluded=excluded)
                assert all(s.issuer[j] not in excluded for w in plan.values() for j in w)
                cache[key] = {
                    mode: g.rp.metrics(g.rp.results(s, plan, mode), lo, p.t)
                    for mode in ("open", "quote")
                }
            return cache[key]

        for a in cases:
            for kind, frame in [("gain", issuers), ("edge", issuers), ("sector", sectors)]:
                if a == c.A and kind == "edge":
                    continue
                score = frame[a.name]
                if kind == "edge":
                    score = score - frame[c.A.name]
                for n in [1] if kind == "sector" else [1, 3]:
                    ids = score.nlargest(n).index
                    if kind == "sector":
                        banned = frozenset(p.issuer[p.sector == ids[0]].tolist())
                        symbols = p.sectors[ids[0]]
                    else:
                        banned = frozenset(ids.tolist())
                        symbols = " ".join(
                            "/".join(p.tickers[: p.n][(p.issuer == k) & p.large]) for k in ids
                        )
                    for mode in ("open", "quote"):
                        b = calc(c.A, banned)[mode]
                        r = calc(a, banned)[mode]
                        out.append(
                            dict(
                                group=group,
                                period=key,
                                method=mode,
                                name=a.name,
                                test=kind,
                                n=n,
                                symbols=symbols,
                                removed=score.loc[ids].sum(),
                                ref=b["ret"],
                                ret=r["ret"],
                                dd=r["dd"],
                                ref_dd=b["dd"],
                                edge=r["ret"] - b["ret"],
                            )
                        )
    h.save("exclusions", out)
    print("same prohibited issuers", len(out), flush=True)


def starts(s, cases):
    p = s.p
    rows = []
    for i in range(p.oct, p.t - 4):
        for a in cases:
            plan = s.plan(a, i)
            for mode in ("open", "quote"):
                paths = g.rp.results(s, plan, mode)
                for width in (5, 10, 20, 0):
                    hi = i + width if width else p.t
                    if hi > p.t:
                        continue
                    stat = g.rp.metrics(paths, i, hi)
                    rows.append(
                        dict(
                            name=a.name,
                            method=mode,
                            first=p.days[i],
                            last=p.days[hi - 1],
                            width=width,
                            n=hi - i,
                            **{
                                k: stat[k]
                                for k in (
                                    "ret",
                                    "dd",
                                    "usd",
                                    "low",
                                    "turn",
                                    "trades",
                                    "fee10",
                                    "fee25",
                                )
                            },
                        )
                    )
    z = h.save("starts", rows)
    paired = []
    for label, first in [("Q4", p.oct), ("Nov+", p.nov), ("Dec", p.dec)]:
        sub = z[z["first"] >= p.days[first]]
        for (mode, w), t in sub.groupby(["method", "width"]):
            base = t[t.name == c.A.name].set_index("first")
            for name, frame in t.groupby("name"):
                y = frame.set_index("first")
                assert y.index.equals(base.index)
                assert len(y) == p.t - first - (w or 5) + 1
                delta = y.ret - base.ret
                draw = y.dd - base.dd
                paired.append(
                    dict(
                        name=name,
                        method=mode,
                        width=w,
                        period=label,
                        starts=len(y),
                        positive=int((y.ret > 0).sum()),
                        ahead=int((delta > 1e-10).sum()),
                        both=int(((delta > 1e-10) & (draw >= -1e-10)).sum()),
                        median=y.ret.median(),
                        worst=y.ret.min(),
                        median_dd=y.dd.median(),
                        median_edge=delta.median(),
                        mean_edge=delta.mean(),
                        min_edge=delta.min(),
                        worst_day=delta.idxmin(),
                        best_day=delta.idxmax(),
                    )
                )
    h.save("start_summary", paired)
    print("paired starts", len(z), len(paired), flush=True)


def run():
    p = h.market()
    s = c.Research(p)
    cases = f.shortlist()
    shocks(p)
    exclusion(s, cases)
    starts(s, cases)


if __name__ == "__main__":
    run()
