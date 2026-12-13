"""Isolate size, signal, rank thresholds and sector limits at fixed rules."""

from dataclasses import replace
from itertools import product


import history as h
import largecap as c
import grid20 as g
from verify import close


def pair(group, reference):
    z = group
    base = reference.reset_index(drop=True)
    z = z.reset_index(drop=True)
    assert len(z) == len(base)
    diff = z.ret - base.ret
    delta = z.dd - base.dd
    return dict(
        pairs=len(z),
        ret=z.ret.median(),
        q25=z.ret.quantile(0.25),
        q75=z.ret.quantile(0.75),
        dd=z.dd.median(),
        trades=z.trades.median(),
        turn=z.turn.median(),
        positive=int((z.ret > 0).sum()),
        edge=diff.median(),
        mean_edge=diff.mean(),
        edge_dd=delta.median(),
        ahead=int((diff > 1e-10).sum()),
        shallower=int((delta > 1e-10).sum()),
        both=int(((diff > 1e-10) & (delta >= -1e-10)).sum()),
        trade_difference=(z.trades - base.trades).median(),
        turn_difference=(z.turn - base.turn).median(),
    )


def decompose(z, generation, keys):
    """Average the effect of changing each feature first and second, then check additivity."""
    grid = c.MAIN4 if generation == 20 else c.PRICE4
    for col in ("ret", "dd", "trades", "turn", "fee10", "fee25"):
        b, n, s, both = (z.at[a.name, col] for a in grid)
        size = ((n - b) + (both - s)) / 2
        signal = ((s - b) + (both - n)) / 2
        close(size + signal, both - b)
        yield dict(
            **keys,
            generation=generation,
            measure=col,
            baseline=b,
            only_size=n,
            only_signal=s,
            both=both,
            diff=both - b,
            size=size,
            signal=signal,
            interaction=both - n - s + b,
        )


def analyze():
    h.lock()
    specs = h.read("specs").set_index("name")
    sizes, models, effects, combos = [], [], [], []
    for mode in g.sw.MODES:
        frame = h.read("grid_" + mode)
        for period, block in frame.groupby("period", sort=False):
            z = specs.join(block.set_index("name"), validate="one_to_one")
            assert z.ret.notna().all()
            keys = dict(method=mode, period=period)
            for generation in (20, 21):
                combos.extend(decompose(z, generation, keys))
            main = z[z.control == "main"]
            for gen, r in product((0, 20, 21), ("all", "A", "B", "D")):
                subset = main
                if gen:
                    subset = subset[subset.generation == gen]
                if r != "all":
                    subset = subset[subset.rule == r]
                for n, group in subset.groupby("n"):
                    five = main.loc[[replace(c.Spec.parse(k), n=5).name for k in group.index]]
                    sizes.append(dict(**keys, generation=gen, rule=r, n=n, **pair(group, five)))
            for r in ("all", "A", "B", "D"):
                view = main if r == "all" else main[main.rule == r]
                for sig, group in view.groupby("signal"):
                    rv = main.loc[[replace(c.Spec.parse(k), signal="rv").name for k in group.index]]
                    models.append(dict(**keys, signal=sig, rule=r, **pair(group, rv)))
            for typ in ("fixed", "two"):
                controls = z[z.control == typ]
                for (n, r), group in controls.groupby(["n", "rule"]):
                    a = [c.Spec.parse(k) for k in group.index]
                    same = main.loc[[replace(x, control="main").name for x in a]]
                    five = main.loc[[replace(x, control="main", n=5).name for x in a]]
                    for ref, base in (("scaled", same), ("five", five)):
                        effects.append(
                            dict(**keys, control=typ, n=n, rule=r, ref=ref, **pair(group, base))
                        )
    for label, rows in (
        ("by_size", sizes),
        ("by_signal", models),
        ("by_threshold", effects),
        ("decomposition", combos),
    ):
        h.save(label, rows)
        print(label, len(rows), flush=True)


def screen():
    gate = h.read("gate_open")
    for method in ("quote", "lag"):
        additional = h.read("gate_" + method).set_index("name")
        gate[method] = gate.name.map(additional.passed)
    frames = {}
    for mode in g.sw.MODES:
        frames[mode] = h.read("grid_" + mode).set_index(["name", "period"]).sort_index()
    passlist = []
    for group, frame in gate.groupby(["generation", "control"]):
        trial = frame[frame.name != c.A.name]
        names = trial.name.tolist()
        rows = dict(
            generation=group[0],
            control=group[1],
            comparisons=len(names),
            open_gate=int(trial.passed.sum()),
            quote_gate=int(trial["quote"].sum()),
            lag_gate=int(trial.lag.sum()),
            both=int((trial.passed & trial["quote"]).sum()),
            all_three=int((trial.passed & trial["quote"] & trial.lag).sum()),
        )
        for period in ("Q4", "new11", "new12"):
            for mode, tab in frames.items():
                y = tab.xs(period, level="period")
                t, b = y.loc[names], y.loc[c.A.name]
                prefix = period + "_" + mode + "_"
                rows[prefix + "up"] = int((t.ret > b.ret + 1e-10).sum())
                rows[prefix + "both"] = int(
                    ((t.ret > b.ret + 1e-10) & (t.dd >= b.dd - 1e-10)).sum()
                )
                rows[prefix + "up_less"] = int(
                    ((t.ret > b.ret + 1e-10) & (t.trades < b.trades)).sum()
                )
        passlist.append(rows)
    h.save("screen", passlist)
    h.save("qualified", gate[(gate.name != c.A.name) & gate.passed])


if __name__ == "__main__":
    analyze()
    screen()
