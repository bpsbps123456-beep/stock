"""Daily lookbacks as a group, including a frequency-matched control and weekly uncertainty."""

import numpy as np
import pandas as pd
from market import OCT, END, WIN, prior, save, dates
from rules import Engine, join, windows, metrics
from adapting import decide, menus, replay, family, LENS
from liquidity import locked_quotes
from stress import offers
from placebo import panels, vector_replay, COUNT
from forecasts import locked
from account import Clock


def shuffle(e, plan, xs):
    d = plan.sort_values("from_t").reset_index(drop=True)
    assert len(d) == 52
    states = d.key.map({"a0.75": 0, "a1.5": 1, "a3": 2}).to_numpy(np.int8)
    # The initial five minutes precede the first Q4 choice. Do not reshuffle the September vote.
    months = pd.to_datetime(d.from_t, utc=True).dt.tz_convert("America/New_York").dt.month
    seq = np.tile(states, (COUNT + 1, 1))
    cycle = seq.copy()
    rng = np.random.default_rng(20261214)
    for _, g in d.iloc[1:].groupby(months.iloc[1:]):
        order = rng.random((COUNT, len(g))).argsort(axis=1)
        seq[1:, g.index] = states[g.index][order]
        ix = (np.arange(len(g)) + rng.integers(len(g), size=(COUNT, 1))) % len(g)
        cycle[1:, g.index] = states[g.index][ix]
    targets = d.from_t.values
    ret, exits, valid = panels(e, targets)
    take = [i for i, x in enumerate(valid) if x[0] >= OCT]
    cols = [(t, i, targets.searchsorted(t, side="right") - 1) for t, i, p in valid if t >= OCT]
    new = (ret[take], exits[take], cols)
    actual = metrics(e.m, xs, OCT, END)["cum"]
    results = []
    for label, s in (("shuffle", seq), ("rotation", cycle)):
        values = vector_replay(e, new, s)[2]
        assert np.isclose(values[0], actual)
        v = values[1:]
        results.append(
            dict(
                test=label,
                cum=actual,
                ge=(np.sum(v >= actual - 1e-12) + 1) / (COUNT + 1),
                median=np.median(v),
                p025=np.quantile(v, 0.025),
                p975=np.quantile(v, 0.975),
                narrow=(states[1:] == 0).sum(),
                base=(states[1:] == 1).sum(),
                wide=(states[1:] == 2).sum(),
            )
        )
    return results


def run(e, q):
    m = e.m
    clock = Clock(m)
    training = family(e)[0]
    picked = {label: decide(e, training, keys) for label, keys in menus().items()}
    stats = []
    stress = []
    shuffle_results = []
    paths = {
        "date": [
            pd.Timestamp(int(i), tz="UTC").tz_convert("America/New_York").strftime("%Y-%m-%d")
            for i in dates()
            if i >= OCT
        ]
    }
    at = (e.horizons[e.horizons >= OCT] - clock.t[0]) // (clock.t[1] - clock.t[0])
    for case in ("lag1", "lag5", "regular", "ask_tick", "hybrid", "manual"):
        pool, raw = family(e, case, q)
        bases = {
            k: [x for x in pool[k] if x.plan >= OCT]
            for k in ("b50", "r1", "a1.5", "a3", "b3", "b1.5")
        }
        paths_case = {k: clock.curve(xs) for k, xs in bases.items()}
        if case == "lag1":
            for k, (v, active) in paths_case.items():
                paths[k] = v[at]
        for label in ("small", "sl", "b50", "mixed", "small_b50"):
            z = picked["small" if label == "small_b50" else label]
            books = []
            for n in LENS:
                config = z[z["mode"] == f"d{n}"]
                book = replay(config, raw if label in ("small", "sl", "small_b50") else pool)
                if label == "small_b50":
                    book = join(bases["b50"], book)
                books.append(book)
                if label == "small" and case == "lag1":
                    shuffle_results.extend(
                        dict(lookback=n, **row) for row in shuffle(e, config, book)
                    )
                if case == "lag1":
                    paths[label + str(n)] = clock.curve(book)[0][at]
                for row in windows(m, book, label, f"d{n}", True):
                    stress.append(dict(case=case, **row))
            for win in ("Q4", "M10", "M11", "M12", "Nov+", "recent"):
                a, b = WIN[win]
                # Start each evaluation window with three equal funded slots, no rebalancing or return addition.
                clip = [[x for x in xs if a <= x.entry < b] for xs in books]
                path = clock.portfolio(clip)
                metrics3 = [metrics(m, xs, a, b) for xs in clip]
                line = clock.stats(path, a, b)
                assert np.isclose(line["cum"], np.mean([v["cum"] for v in metrics3]))
                line.update(
                    window=win,
                    case=case,
                    group=label,
                    mean_cost10=np.mean([v["cost10"] for v in metrics3]),
                    mean_cost25=np.mean([v["cost25"] for v in metrics3]),
                    min_cum=min(v["cum"] for v in metrics3),
                    max_cum=max(v["cum"] for v in metrics3),
                    worst_dd=min(v["mdd"] for v in metrics3),
                )
                if win == "Q4":
                    for k in ("b50", "a1.5", "a3"):
                        r = clock.paired(path[0], paths_case[k][0], a, b)
                        line.update({k + "_" + key: y for key, y in r.items()})
                stats.append(line)
                if win == "Q4" and case == "lag1":
                    paths[label] = path[0][at]
    save(stats, "mean_lookback.csv")
    save(stress, "lookback_detail.csv")
    save(shuffle_results, "lookback_timing.csv")
    save(paths, "lookback_curves.csv")
    print(
        pd.DataFrame(stats)
        .query("window=='Q4' and case=='lag1'")[
            ["group", "cum", "mdd", "mean_cost25", "worst_dd", "a3_delta", "b50_delta"]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(pd.DataFrame(shuffle_results).round(4).to_string(index=False))


if __name__ == "__main__":
    locked()
    run(Engine(prior.tape("SOXS")), offers(locked_quotes()))
