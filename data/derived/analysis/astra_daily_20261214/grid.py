"""Five one-factor studies, their prespecified cross product, and monthly re-selection."""

import json
from pathlib import Path
from tempfile import gettempdir
import time
import numpy as np
import pandas as pd
from market import JUL, OCT, END, MONTHS, HERE, PRIOR, lock_inputs, prior, save, write_json
from rules import BASE, Spec, designs, Engine, schedule, metrics, windows, rows
from account import Clock
from gbrc import overfit

TEMP = Path(gettempdir()) / "gbrc_astra_daily_dec14"
METRICS = ("n", "pending", "cum", "mdd", "cost10", "cost25", "ex_best", "worst", "win", "held")
TRAIN = {"q3": (JUL, OCT), **{f"t{i + 7}": (MONTHS[i - 2], MONTHS[i]) for i in (3, 4, 5)}}


def trial_sets():
    g = designs()
    g["single"] = list(dict.fromkeys(c for k, ls in g.items() if k != "joint" for c in ls))
    g["all"] = list(dict.fromkeys(g["single"] + g["joint"]))
    assert all(Spec.parse(c.tag) == c for c in g["all"])
    return g


def marked(m, xs, start, end):
    return (
        np.prod(
            [
                ((x.sold if x.exit < end else m.mark(end)) / x.paid)
                for x in xs
                if start <= x.entry < end
            ]
        )
        - 1
    )


def grid(engine, g):
    """Flat start for each training window and Q4. Never use an exit after that set's endpoint."""
    begin = time.monotonic()
    series = []
    records = []
    m = engine.m
    for k, c in enumerate(g["all"]):
        xs = engine.simulate(c)
        daily = engine.daily(xs)
        series.append(daily)
        d = {"tag": c.tag}

        def fresh(a, b):
            if any(x.entry < a < x.exit for x in xs):
                return engine.simulate(c, lo=a, hi=b)
            return [x for x in xs if a <= x.entry < b]

        q4 = fresh(OCT, END)
        for name, a, b, book in (
            ("full", JUL, END, xs),
            ("q3", JUL, OCT, xs),
            ("q4", OCT, END, q4),
        ):
            perf = metrics(m, book, a, b)
            d.update({name + "_" + key: perf[key] for key in METRICS})
        assert abs(np.prod(1 + daily) - 1 - d["full_cum"]) < 1e-8
        for label, (a, b) in TRAIN.items():
            if label == "q3":
                assert np.isclose(d["q3_cum"], marked(m, xs, a, b), atol=1e-10, rtol=0)
            else:
                d[label + "_cum"] = marked(m, fresh(a, b), a, b)
        for i, (a, b) in enumerate(zip(MONTHS, MONTHS[1:])):
            d[f"m{i + 7}"] = marked(m, xs if i < 3 else q4, a, b)
        d["floor"] = min(d[x] for x in ("m7", "m8", "m9"))
        records.append(d)
        if k % 500 == 0:
            print(k, len(g["all"]), round(time.monotonic() - begin, 1), flush=True)
    df = pd.DataFrame(records).set_index("tag")
    save(df.reset_index(), "grid.csv")
    matrix = np.array(series).T
    np.testing.assert_allclose(
        matrix[:, 0], pd.read_csv(PRIOR / "minute_daily.csv").SOXS_lag1_15m_70, atol=1e-10
    )
    TEMP.mkdir(parents=True, exist_ok=True)
    np.save(TEMP / "grid.npy", matrix)
    return df, matrix


def read_picks():
    return json.loads((HERE / "picks.json").read_bytes())


def select(df, g):
    plans = {}
    detail = []
    for key, ls in g.items():
        sub = df.loc[[c.tag for c in ls]]

        def order(field, n=1):
            return (
                sub[field].round(12).sort_values(ascending=False, kind="stable").index[:n].tolist()
            )

        pick = order("q3_cum", 5)
        plans[key] = dict(
            fixed=pick[0],
            robust=order("floor")[0],
            five=pick,
            rolling=[order(f"t{i}_cum")[0] for i in (10, 11, 12)],
            hindsight=order("q4_cum")[0],
            fullbest=order("full_cum")[0],
        )
        v = sub.q4_cum
        base = v.iloc[0]
        detail.append(
            dict(
                group=key,
                configs=len(sub),
                positive=(v > 0).sum(),
                above=(v > base + 1e-12).sum(),
                train_rank_q4=(v > v[pick[0]] + 1e-12).sum() + 1,
                median=v.median(),
                q10=v.quantile(0.1),
                q90=v.quantile(0.9),
                fixed=v[pick[0]],
                fixed_train=sub.at[pick[0], "q3_cum"],
                best=v.max(),
                fixed_tag=pick[0],
                best_tag=plans[key]["hindsight"],
            )
        )
    write_json(plans, "picks.json")
    save(detail, "selection.csv")
    return plans


def stream(e, pick, mode, **opts):
    if mode == "rolling":
        seq = [(MONTHS[i], MONTHS[i + 1], Spec.parse(c)) for i, c in enumerate(pick[mode], 3)]
        return schedule(e, seq, **opts)
    return e.simulate(Spec.parse(pick[mode]), lo=OCT, **opts)


def sleeves(e, pick, **opts):
    return [e.simulate(Spec.parse(t), lo=OCT, **opts) for t in pick["five"]]


def portfolio(e, clock, books):
    curve = clock.portfolio(books)
    q = clock.stats(curve, OCT, END)
    stats = [metrics(e.m, book, OCT, END) for book in books]
    for k in ("cum", "cost10", "cost25"):
        v = np.mean([s[k] for s in stats])
        if k == "cum":
            assert np.isclose(q["cum"], v)
        q[k] = v
    q["n"] = sum(s["n"] for s in stats)
    return q


def forward(e, plans):
    c = Clock(e.m)
    agg = []
    misc = []
    trades = []
    checks = []
    prev = e.simulate(BASE, lo=OCT)
    a = c.curve(prev)[0]
    for key, d in plans.items():
        for mode in ("fixed", "rolling", "robust", "hindsight", "five"):
            for case, opts in (
                ("lag1", {}),
                ("lag5", dict(delay=5)),
                ("regular", dict(regular=True)),
                ("late", dict(late=True)),
                ("anchor", dict(price=lambda t, i, close: close)),
            ):
                if mode == "hindsight" and case != "lag1":
                    continue
                if mode == "five":
                    bs = sleeves(e, d, **opts)
                    score = portfolio(e, c, bs)
                    va = c.portfolio(bs)[0]
                else:
                    xs = stream(e, d, mode, **opts)
                    score = metrics(e.m, xs, OCT, END)
                    if case == "lag1":
                        va = c.curve(xs)[0]
                        agg.extend(windows(e.m, xs, key, mode, True))
                        trades.extend(rows(e.m, xs, key + "_" + mode))
                misc.append(dict(group=key, mode=mode, case=case, **score))
                if case == "lag1":
                    checks.append(dict(group=key, mode=mode, **c.paired(va, a, OCT, END)))
        full = e.simulate(Spec.parse(d["fullbest"]))
        agg.extend(windows(e.m, full, key, "fullbest"))
    base = e.simulate(BASE)
    agg.extend(windows(e.m, base, "base", "base"))
    trades.extend(rows(e.m, base, "base"))
    for key, xs in prior.references(e.m)["lag1"].items():
        agg.extend(windows(e.m, xs, "previous", key))
    save(agg, "forward.csv")
    save(misc, "execution.csv")
    save(trades, "forward_ledger.csv")
    save(checks, "against_base.csv")


def diagnosis(x, generation, tag):
    j = int(np.argmax(np.prod(1 + x, axis=0)))
    line = overfit.report_line(x, j, generation)
    out = dict(tag=tag, report=line, chosen=j, **overfit.cscv_pbo(x, metric="return"))
    print(tag, line, round(out["pbo"], 3), flush=True)
    return out


def run():
    lock_inputs()
    e = Engine(prior.tape("SOXS"))
    g = trial_sets()
    print({k: len(v) for k, v in g.items()})
    df, r = grid(e, g)
    p = select(df, g)
    forward(e, p)
    stats = []
    for key, gen in (("weight", 12), ("atr", 12), ("single", 12), ("joint", 13), ("all", 13)):
        cols = df.index.get_indexer([x.tag for x in g[key]])
        stats.append(diagnosis(r[:, cols], gen, key))
    prev = pd.read_csv(PRIOR / "minute_daily.csv")
    stats.append(diagnosis(np.column_stack((prev.iloc[:, 1:].values, r)), 13, "incl_previous"))
    write_json(stats, "bias.json")


if __name__ == "__main__":
    run()
