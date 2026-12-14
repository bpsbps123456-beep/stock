"""Reverse direction overlap and first-available single-account comparisons."""

import numpy as np
import pandas as pd
from market import OCT, END, WIN, save, prior, interval, lock_inputs
from rules import Engine, BASE, Spec, after, join, windows, rows
from grid import read_picks, stream
from account import Clock


def from_peers(e, peers):
    flags = e.z.buy
    signals = e.t[flags]
    base = e.simulate(BASE)
    start = np.asarray([x.entry for x in base])
    done = np.asarray([x.exit for x in base])
    for key in ("b50", "r1"):
        book = peers[key]
        a = e.alerts[key].set_index("entry")
        t = np.asarray([x.plan for x in book])
        original = a.signal.loc[t].values
        assert np.all(original <= t)
        k = e.t.searchsorted(t, "right") - 1
        n = start.searchsorted(t, "right") - 1
        up = e.z.long.values[k]
        valid = e.z.long_ok.values[k]
        cases = {
            "all": np.ones(len(t), bool),
            "score70": (up >= 70) & valid,
            "bull": up > e.z.short.values[k],
            "active": (n >= 0) & (done[n] > t),
            "signal0": after(original, signals, 0),
        }
        for mins in (0, 5, 15, 30, 60, 120):
            ok = after(t, signals, mins)
            cases[f"past{mins}"] = ok
            cases[f"alone{mins}"] = ~ok
        for name, keep in cases.items():
            yield key, name, [x for x, v in zip(book, keep) if v]


def mixtures(e, peers):
    plans = read_picks()
    a = e.simulate(BASE)
    r, b = peers["r1"], peers["b50"]
    for key, book in [
        ("base", a),
        ("sl3", e.simulate(Spec(sl=3))),
        ("fixed", stream(e, plans["all"], "fixed")),
        ("rolling", stream(e, plans["all"], "rolling")),
    ]:

        def crop(xs):
            return interval(xs, OCT, END) if key in ("fixed", "rolling") else xs

        x, y = crop(r), crop(b)
        for k, comb in (("r1", [x, book]), ("b50", [y, book]), ("both", [y, x, book])):
            yield key, k, join(*comb)
            yield key, k + "_astra_first", join(book, *comb[:-1])
    yield "peers", "both", join(b, r)
    yield "peers", "r1", r
    yield "peers", "b50", b


def same_times(e):
    for rule in ("r1", "b50", "both", "either", "alone"):
        for n in (0, 5, 15, 30, 60, 120, "active"):
            key = rule + str(n)
            yield key, e.simulate(Spec(gate=key))


def summary(e, peers):
    metrics = []
    trades = []
    paired = []
    c = Clock(e.m)
    base = e.simulate(BASE)
    for group, name, book in from_peers(e, peers):
        metrics.extend(windows(e.m, book, "reverse_" + group, name))
    for key, book in same_times(e):
        metrics.extend(windows(e.m, book, "forward", key))
    for group, name, book in mixtures(e, peers):
        va = c.curve(book)[0]
        forward = group in ("fixed", "rolling")
        for line in windows(e.m, book, "mix_" + group, name, forward):
            a, b = WIN[line["window"]]
            seg = interval(book, a, b)
            r = sum(x.rule == "r1" for x in seg)
            h = sum(x.rule == "b50" for x in seg)
            metrics.append(dict(**line, r1=r, b50=h, astra=len(seg) - r - h))
        if group in ("base", "sl3", "fixed", "rolling"):
            trades.extend(rows(e.m, book, group + "_" + name))
            for k, ref in (("base", base), ("r1", peers["r1"]), ("b50", peers["b50"])):
                vb = c.curve(interval(ref, OCT, END) if forward else ref)[0]
                paired.append(dict(group=group, rule=name, vs=k, **c.paired(va, vb, OCT, END)))
    return metrics, trades, paired


if __name__ == "__main__":
    lock_inputs()
    e = Engine(prior.tape("SOXS"))
    p = prior.references(e.m)["lag1"]
    lines, ledger, diffs = summary(e, p)
    save(lines, "overlap.csv")
    save(ledger, "mix_ledger.csv")
    save(diffs, "mix_check.csv")
    z = pd.DataFrame(lines)
    print(
        z[
            (z.window == "Q4")
            & (
                z.group.str.startswith("mix")
                | z.rule.isin(["past0", "either0", "either60", "bothactive", "r10", "b500"])
            )
        ][["group", "rule", "n", "cum", "mdd", "cost25", "r1", "b50", "astra"]]
        .round(4)
        .to_string(index=False)
    )
