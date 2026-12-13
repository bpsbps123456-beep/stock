"""Replay fixed selectors. No forward prices, quotes or fees in the fit criterion."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import largecap as c
import history as h
import replay_pool as rp
import sweep as sw
from verify import close

CANDIDATES = [a for a in c.designs() if a.control == "main"]
CENTERS = [a for a in CANDIDATES if 5 <= a.n <= 16]
BASES = {"base": c.D, "A": c.A, "B": c.B}


def info(generation=20):
    assert generation in (20, 21)
    return json.loads((h.TARGET / f"picks{generation}.json").read_bytes())


def one(s, a, mode, events=None):
    p = s.p
    rows, training, daily = [], [], []
    for start, spans in sw.scenarios(p).items():
        paths = rp.results(s, s.plan(a, start=start), mode)
        if mode == "quote" and events is not None:
            for minute, path in zip(h.T.CLOCKS, paths, strict=True):
                for i, j, reason in path.events:
                    events.append(
                        dict(
                            name=a.name,
                            start=p.days[start or p.july],
                            day=p.days[i],
                            minute=minute,
                            symbol=p.tickers[j],
                            reason=reason,
                            has_open=bool(np.isfinite(p.op[i, j])),
                            blank=(i, j) in p.blank[minute],
                        )
                    )
        for k, (lo, hi) in spans.items():
            rows.append(dict(name=a.name, period=k, **rp.metrics(paths, lo, hi)))
        if mode == "open":
            daily.extend(paths[0].krw[start or p.july :])
        else:
            for path in paths:
                daily.extend(
                    np.rint(1e6 * np.log1p(path.krw[start or p.july :]).cumsum()).astype(np.int32)
                )
        if start is None and mode == "open":
            for key, (lo, hi) in sw.fits(p).items():
                z = rp.l.stat(paths, lo, hi, False)
                close(z["score"], z["ret"] + z["dd"])
                training.append(
                    dict(
                        name=a.name,
                        fit=key,
                        **{k: z[k] for k in ("ret", "dd", "score", "turn", "trades")},
                    )
                )
    return rows, training, np.asarray(daily)


def choose(z, neighbors=True):
    """Only the rows and training scores passed here are visible to the chooser."""
    z = z.set_index("name")
    assert z.index.is_unique
    candidates = CENTERS if neighbors else CANDIDATES
    scores = z.score.to_dict()
    options = []
    for a in candidates:
        name = a.name
        if name not in scores:
            continue
        values = [float(scores[n]) for n in (a.adjacent if neighbors else (name,))]
        trades, turn = int(z.at[name, "trades"]), float(z.at[name, "turn"])
        options.append((-round(min(values), 11), trades, round(turn, 10), name, values))
    _, n, _, name, values = min(options)
    return dict(
        name=name,
        eligible=len(options),
        floor=min(values),
        neighbors=values,
        score=float(scores[name]),
        trades=n,
        turn=float(z.at[name, "turn"]),
    )


def gate(data, specs):
    z = specs.set_index("name").copy()
    for k in ("Q4", "new11", "new12"):
        table = data[data.period == k].set_index("name")
        assert set(z.index) == set(table.index)
        b = table.loc[c.A.name]
        for field in ("ret", "dd", "trades", "turn"):
            z[k + "_" + field] = table[field]
            z[k + "_delta_" + field] = table[field] - b[field]
        z[k + "_edge"] = z[k + "_delta_ret"] + z[k + "_delta_dd"]
        z[k + "_pass"] = (z[k + "_delta_ret"] >= -1e-10) & (z[k + "_delta_dd"] >= -1e-10)
    z["passed"] = z.Q4_pass & z.new11_pass & (z.new12_ret >= 0)
    z["floor"] = z[["Q4_edge", "new11_edge"]].min(axis=1)
    d = z.floor.to_dict()
    z["near"] = pd.Series({a.name: min(d[n] for n in a.adjacent) for a in CENTERS})
    return z.reset_index()


def choose_all(training, gates, generation):
    gates = gates[gates.generation == generation]
    training = training[training.name.isin(gates.name)]
    picks = {k: choose(training[training.fit == k]) for k in sw.FITS}
    for typ, score, near in [
        ("single", "floor", False),
        ("stable", "floor", True),
        ("peak", "new11_ret", False),
    ]:
        z = gates[["name", score, "new11_trades", "new11_turn"]].copy()
        z.columns = ["name", "score", "trades", "turn"]
        picks[typ] = choose(z, near)
    return picks


def prior_check(frame, mode):
    base = pd.read_csv(h.PAST / "returns.csv")
    z = base.query("clock == 'dated' and cap == 'sector' and pool == 'large' and method == @mode")
    compared = []
    fields = [
        "ret",
        "dd",
        "usd",
        "turn",
        "trades",
        "fee10",
        "fee25",
        "low",
        "exposure",
        "missed",
        "cancelled",
    ]
    if mode == "quote":
        fields.extend(["m5", "m15", "m25"])
    for rule, a in BASES.items():
        old = z[z.rule == rule].set_index("period")
        new = frame[frame.name == a.name].set_index("period")
        assert len(new) == 9 and new.index.is_unique
        close(new[fields].to_numpy(float), old.loc[new.index, fields].to_numpy(float))
        compared.append(new[fields].size)
    return sum(compared)


def search(s, mode):
    p = s.p
    results, fit, daily = [], [], {}
    events = []
    specs = pd.DataFrame([a.description() for a in c.designs()])
    assert specs.name.nunique() == len(specs) == 1968 and len(CANDIDATES) == 1512
    assert specs.groupby("generation").size().to_dict() == {20: 1464, 21: 504}
    for i, a in enumerate(c.designs(), 1):
        rows, block, path = one(s, a, mode, events)
        results.extend(rows)
        daily[a.name] = path
        if mode == "open":
            fit.extend(block)
        if i % 168 == 0:
            print(mode, i, flush=True)
    frame = pd.DataFrame(results)
    assert len(frame) == len(specs) * 9 and np.isfinite(frame.ret).all()
    assert not frame.duplicated(["name", "period"]).any()
    checks = prior_check(frame, mode)
    h.save("grid_" + mode, frame)
    if mode != "open":
        # Log wealth, in millionths. Kept separate for all clocks and start dates.
        tags = [
            (p.days[start], m, d)
            for start in (p.july, p.nov, p.dec)
            for m in (h.T.CLOCKS if mode == "quote" else (0,))
            for d in p.days[start:]
        ]
        block = pd.DataFrame(tags, columns=["start", "minute", "day"])
        streams = pd.DataFrame(daily)
        assert len(streams) == len(tags)
        h.save("wealth_" + mode, pd.concat([block, streams], axis=1))
    if mode == "quote":
        h.save(
            "grid_events",
            pd.DataFrame(
                events,
                columns=["name", "start", "day", "minute", "symbol", "reason", "has_open", "blank"],
            ),
        )
        print("events", len(events), flush=True)
    # Consistently base all published decisions on the locked precision.
    gates = h.save("gate_" + mode, gate(h.read("grid_" + mode), specs))
    if mode == "open":
        h.save("specs", specs)
        h.save("training", fit)
        paths = pd.DataFrame(daily)
        offset = 0
        for first, label in ((p.july, "daily"), (p.nov, "fresh11"), (p.dec, "fresh12")):
            rows = paths.iloc[offset : offset + p.t - first].copy()
            rows.index = p.days[first:]
            h.save(label, rows.rename_axis("day").reset_index())
            offset += len(rows)
        assert offset == len(paths)
        for generation in (20, 21):
            picks = choose_all(h.read("training"), h.read("gate_open"), generation)
            h.dump(f"picks{generation}", picks)
            print(generation, {k: v["name"] for k, v in picks.items()}, flush=True)
    print(
        mode,
        "verified",
        checks,
        "pass",
        gates.groupby(["generation", "control"]).passed.sum().to_dict(),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("modes", nargs="+", choices=sw.MODES)
    args = ap.parse_args()
    market = h.market(with_quotes="quote" in args.modes)
    study = c.Research(market)
    print(market.generation20, study.missing, flush=True)
    for mode in args.modes:
        search(study, mode)
