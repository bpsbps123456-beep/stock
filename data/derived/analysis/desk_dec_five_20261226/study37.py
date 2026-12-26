"""Backtest, attribute and test the December comparisons on frozen inputs."""

from itertools import permutations, product
from dataclasses import replace
import numpy as np
import pandas as pd
from common37 import (
    Book,
    FIRST,
    NOV,
    LIVE,
    END,
    TIMES,
    PATHS,
    UNIQUE,
    BASE,
    CHOICE,
    KEYS,
    Plan,
    fixed,
    switch,
    phase,
    factors,
    variants,
    extras,
    cases,
    ret,
    dd,
    average,
    weeks,
    score,
    read,
    save,
    verify_inputs,
    describe,
)
from study import stats

PERIODS = {
    "H2": ("2026-07", END),
    "Q4": ("2026-10", END),
    "NovPlus": (NOV, END),
    "Nov": (NOV, "2026-11-30"),
    "Dec": (FIRST, END),
    "early": (FIRST, "2026-12-11"),
    "late": (LIVE, END),
}


def mix(m, plan, **kw):
    return average([m.single(plan, j, **kw).krw for j in TIMES])


def plans():
    return {
        **cases(),
        **{"fixed" + k: fixed(v) for k, v in extras().items()},
        **{"switch" + k: switch(v) for k, v in extras().items()},
    }


def measure(m, p, detail=False):
    holdings = []
    trace_log = []
    for j in TIMES:

        def trace(t, prev, value, previous, opening, position, filled, last, price):
            if t < FIRST:
                return
            before = after = 0
            for k in sorted(set(opening) | set(position)):
                q = opening.get(k, 0)
                n = position.get(k, 0)
                sold, execution = filled.get(k, (0.0, 0.0))
                bid = price(k)
                overnight = q * (bid - previous.get(k, 0))
                spread = max(n - q, 0) * (price(k, True) - bid)
                day = (n - sold) * last.get(k, 0) + sold * execution - n * bid - spread
                before += overnight
                after += day
                trace_log.append(
                    (
                        t,
                        j,
                        k,
                        prev,
                        value,
                        overnight,
                        day,
                        spread,
                        q * previous.get(k, 0),
                        n * bid,
                        (n - sold) * last.get(k, 0),
                        sold * execution,
                    )
                )
            assert abs(before + after - (value - prev)) < 1e-10

        holdings.append(m.single(p, j, trace=trace if detail else None))
    nav = [(1 + b.krw).cumprod() for b in holdings]
    daily = average([b.krw for b in holdings])
    before = [v.shift().fillna(1) for v in nav]
    turn = sum(b.turn * v for b, v in zip(holdings, before)) / sum(before)
    gross = sum(b.exposure * v for b, v in zip(holdings, nav)) / sum(nav)
    exits = sum(b.exits for b in holdings) / len(holdings)
    out = {}
    opener = m.single(p, 0).krw
    for span, (start, end) in PERIODS.items():
        sl = slice(start, end)
        x = daily.loc[sl]
        out[span] = ret(x)
        out["dd" + span] = dd(x)
        if span not in ("Dec", "NovPlus", "late"):
            continue
        out["turn" + span] = turn.loc[sl].sum()
        out["held" + span] = gross.loc[sl].mean()
        out["exits" + span] = exits.loc[sl].sum()
        out["changes" + span] = holdings[0].changed.loc[sl].sum()
        out["worst" + span] = min(ret(b.krw.loc[sl]) for b in holdings)
        out["op" + span] = ret(opener.loc[sl])
    for cost in (0.001, 0.0025):
        z = average(
            [b.krw - (1 + b.krw) * b.turn.where(b.index >= FIRST, 0) * cost for b in holdings]
        )
        out["cost" + str(int(cost * 1e4))] = ret(z.loc[FIRST:])
    if not detail:
        return out, daily, None, None
    frame = pd.DataFrame(
        trace_log,
        columns="day minute ticker prev value night intraday spread old target close sale".split(),
    )
    start = frame[frame.day == FIRST].drop_duplicates("minute").prev.sum()
    fx = np.prod([1 + m.fx[t] for t in m.days if t >= FIRST])
    frame["amount"] = frame.night + frame.intraday
    dp = (
        frame.groupby(["day", "ticker"])[["night", "intraday", "spread", "amount"]].sum()
        * fx
        / start
    )
    assert abs(dp.amount.sum() + fx - 1 - out["Dec"]) < 1e-10
    weight = frame.drop_duplicates(["day", "minute"]).groupby("day")[["prev", "value"]].sum()
    agg = frame.groupby(["day", "ticker"])[["old", "target", "close", "sale"]].sum()
    for c in agg:
        agg[c] = agg[c].div(weight["value" if c == "close" else "prev"], level="day")
    dp = dp.join(agg)
    calendar = holdings[0].loc[FIRST:, ["names", "changed"]].copy()
    calendar["return"] = daily.loc[FIRST:]
    calendar["held"] = gross.loc[FIRST:]
    calendar["turn"] = turn.loc[FIRST:]
    for j, b in zip(TIMES, holdings):
        calendar["sold" + str(j)] = b.loc[FIRST:, "sold"]
    return out, daily, dp, calendar


def comparisons():
    for k in PATHS:
        for base in ("live", "moving_reset" if k in "BE" else "reset", "match" + k):
            yield "raw" + k, base
    for k in list(UNIQUE) + list(extras()):
        for base in ("live", "reset"):
            yield "switch" + k, base
    for k in ("B", "E"):
        yield "raw" + k, "hold" + k
    for k in ("C", "D"):
        yield "keep" + k, "live"
    for k, b in (
        ("A", "equal"),
        ("B", "A"),
        ("D", "C"),
        ("BD", "B"),
        ("AD", "A"),
        ("BD", "AD"),
        ("BD", "D"),
        ("Alock", "A"),
    ):
        yield "switch" + k, "switch" + b


def drop_best(u, v):
    excess = np.log1p(u) - np.log1p(v)
    best = excess.idxmax()
    without = ret(u.drop(best)) - ret(v.drop(best))
    return best, without, int((u > v + 1e-11).sum()), int((u < v - 1e-11).sum())


def diagnostics(X, attrib):
    tables = {}
    totals = []
    W = (1 + X).groupby(weeks(X)).prod() - 1
    for a, b in comparisons():
        u, v = X[a], X[b]
        diff = attrib[a].subtract(attrib[b], fill_value=0)
        by = (
            diff.groupby(level="ticker")
            .sum()[["night", "intraday", "spread", "amount"]]
            .sort_values("amount", ascending=False)
        )
        assert abs(by.amount.sum() - (ret(u) - ret(v))) < 1e-10
        tables[a, b] = by
        totals.append(
            [
                a,
                b,
                ret(u) - ret(v),
                *drop_best(u, v),
                *drop_best(W[a], W[b]),
                by.index[0],
                by.amount.max(),
                by.index[-1],
                by.amount.min(),
                by.night.sum(),
                by.intraday.sum(),
                by.spread.sum(),
            ]
        )
    save(pd.concat(tables, names=["plan", "ref", "ticker"]), "by_stock")
    save(
        pd.DataFrame(
            totals,
            columns=(
                "plan ref edge best_day ex_day win_day lose_day best_week ex_week "
                "win_week lose_week best best_amount worst worst_amount night intraday spread"
            ).split(),
        ),
        "robust",
        False,
    )
    save(W, "weeks")


def omitted(m, allplans, attrib):
    rows = []
    cache = {}
    for a, b in comparisons():
        if not (a.startswith("switch") or a.startswith("raw")):
            continue
        if b.startswith("hold") or b == "live":
            continue
        for k in sorted(
            attrib[a]
            .index.get_level_values("ticker")
            .union(attrib[b].index.get_level_values("ticker"))
            .unique()
        ):

            def run(code):
                p = replace(allplans[code], omit=k)
                if p not in cache:
                    cache[p] = ret(mix(m, p).loc[FIRST:])
                return cache[p]

            u, v = run(a), run(b)
            rows.append((a, b, k, u, v, u - v))
    save(pd.DataFrame(rows, columns="plan ref omit own base gap".split()), "omit", False)


def summarize_fresh(frame):
    rows = []
    for (key, span), z in frame.groupby(["rule", "horizon"]):
        for group, sub in (
            ("11-12", z),
            ("11", z[z["start"].str[5:7] == "11"]),
            ("12", z[z["start"].str[5:7] == "12"]),
        ):
            if sub.empty:
                continue
            d = sub.gap
            rows.append(
                (
                    key,
                    span,
                    group,
                    len(d),
                    int((d > 1e-11).sum()),
                    int((d < -1e-11).sum()),
                    d.min(),
                    d.median(),
                    d.mean(),
                    d.max(),
                    sub.ddgap.median(),
                )
            )
    return pd.DataFrame(
        rows, columns="rule horizon month n wins losses worst median mean best med_dd_gap".split()
    )


def fresh(m):
    rows = []
    for t in m.days:
        if t < NOV:
            continue
        series = pd.DataFrame({k: mix(m, fixed(r, t)) for k, r in variants().items()})
        for horizon, n in [("5d", 5), ("10d", 10), ("to_end", len(series)), ("all", len(series))]:
            if (horizon != "all" and n < 5) or len(series) < n:
                continue
            s = series.iloc[:n]
            result, loss = ret(s), dd(s)
            for k in series:
                if k == "0":
                    continue
                rows.append(
                    (
                        k,
                        t,
                        s.index[-1],
                        n,
                        horizon,
                        result[k],
                        result["0"],
                        result[k] - result["0"],
                        loss[k],
                        loss["0"],
                        loss[k] - loss["0"],
                    )
                )
    frame = pd.DataFrame(
        rows, columns="rule start end days horizon own base gap drawdown base_dd ddgap".split()
    )
    save(frame[~((frame.horizon == "all") & (frame.days >= 5))], "fresh", False)
    save(summarize_fresh(frame[frame.horizon != "all"]), "fresh_summary", False)


def shapley(grid):
    def value(active):
        return grid.at[
            f"{4 if 'count' in active else 5}_{20 if 'keep' in active else 25}_{int('lock' in active)}_all",
            "Dec",
        ]

    rows = []
    for order in permutations(["count", "keep", "lock"]):
        row = {"sequence": "+".join(order)}
        for i, x in enumerate(order):
            row[x] = value(order[: i + 1]) - value(order[:i])
        rows.append(row)
    tab = pd.DataFrame(rows).set_index("sequence")
    tab.loc["average"] = tab.mean()
    np.testing.assert_allclose(
        tab.sum(axis=1), value(("count", "keep", "lock")) - value(()), atol=1e-10
    )
    save(tab, "margins")


def grid_walk(m):
    rules = factors()
    out = {}
    values = {}
    for key, r in rules.items():
        out[key] = measure(m, switch(r))[0]
        values[key] = mix(m, fixed(r))
    g = pd.DataFrame(out).T
    save(g, "common_grid")
    shapley(g)
    X = pd.DataFrame(values)
    save(stats(X), "fixed_grid")
    for k, label in {
        "4_25_0_all": "A",
        "4_20_1_all": "B",
        "5_25_0_up1": "C",
        "5_25_0_up08": "D",
    }.items():
        np.testing.assert_allclose(X[k], mix(m, fixed(CHOICE[label])), atol=1e-10, rtol=0)
    x = {"live": X["5_25_0_all"]}
    fit = []
    for strategy in ("JulyOct", "JulyNov", "November", "moving"):
        events = []
        for date in ("2026-09-01", "2026-10-01", NOV, FIRST):
            if strategy == "JulyOct" and date != NOV:
                continue
            if strategy in ("JulyNov", "November") and date != FIRST:
                continue
            train = X.loc[X.index < date]
            if strategy == "moving":
                train = train.loc["2026-%02d" % (int(date[5:7]) - 2) :]
            elif strategy == "November":
                train = train.loc[NOV:]
            z = score(train)
            name = z.idxmax()
            fit.append(
                (
                    strategy,
                    date,
                    train.index[0],
                    train.index[-1],
                    name,
                    z[name],
                    sum(abs(z - z.max()) < 1e-10),
                )
            )
            # Force a reset for all rows, including an unchanged strategy, on each decision day.
            events.append((date, phase(rules[name], date)))
        x[strategy] = mix(m, Plan(events=tuple(events)))
        x["reset" + strategy] = mix(
            m, Plan(events=tuple((day, phase(BASE, day)) for day, _ in events))
        )
    save(pd.DataFrame(fit, columns="method day first last rule score ties".split()), "fit29", False)
    save(stats(pd.DataFrame(x)), "walk29")
    return X


def selection(m, panel, grid):
    reports = []
    ranks = []
    for gen in (33, 35, 37):
        X = grid if gen == 37 else read("quotes_daily" + str(gen))
        if gen != 37:
            a = read("choices" + str(gen))
            for r in a.itertuples():
                train = X.loc[X.index < r.day]
                if r.method == "November":
                    train = train.loc[NOV:]
                if r.method == "moving":
                    train = train.loc["2026-%02d" % (int(r.day[5:7]) - 2) :]
                z = score(train)
                assert z.max() - z[r.rule] < 1e-10
                dec = ret(X.loc[FIRST:])
                ranks.append(
                    (
                        gen,
                        r.method,
                        r.day,
                        train.index[0],
                        train.index[-1],
                        r.rule,
                        z[r.rule],
                        sum(abs(z - z.max()) < 1e-10),
                        1 + sum(dec > dec[r.rule] + 1e-10),
                    )
                )
            for k, (generation, method) in PATHS.items():
                if generation != gen:
                    continue
                daily = panel["raw" + k]
                published = read("forward" + str(gen)).loc[method]
                np.testing.assert_allclose(
                    stats(daily.to_frame()).iloc[0].to_numpy(),
                    published.to_numpy(),
                    atol=1e-10,
                    rtol=0,
                )
        codes = (
            {
                "AC": "4_25_0_up1",
                "BC": "4_20_1_up1",
                "BD": "4_20_1_up08",
                "AD": "4_25_0_up08",
                "equal": "equal",
                "lock": "5_25_1_all",
                "Alock": "4_25_1_all",
            }
            if gen == 37
            else {k: KEYS[k] for k in "ABCDF" if PATHS[k][0] == gen}
        )
        for start in ("07", "11", "12"):
            p = X.loc["2026-" + start :]
            for kind in ("absolute", "excess"):
                base = "5_25_0_all" if gen == 37 else BASE.key
                z = p if kind == "absolute" else (1 + p).div(1 + p[base], axis=0) - 1
                if kind == "excess":
                    z = z.loc[:, z.abs().max() > 1e-11]
                for k, v in codes.items():
                    a = describe(z.to_numpy(), z.columns.get_loc(v), gen)
                    reports.append(
                        (
                            gen,
                            k,
                            start,
                            kind,
                            len(z),
                            z.shape[1],
                            z.T.round(9).drop_duplicates().shape[0],
                            a,
                        )
                    )
    save(
        pd.DataFrame(
            reports, columns="generation rule since basis days trials distinct report".split()
        ),
        "bias",
        False,
    )
    save(
        pd.DataFrame(
            ranks, columns="generation method day first last rule score ties dec_fixed_rank".split()
        ),
        "refit",
        False,
    )


def flips(panel):
    groups = {
        "Dec_live": (FIRST, "live", "switch"),
        "Dec_reset": (FIRST, "reset", "switch"),
        "NovPlus": (NOV, "live", "fixed"),
        "Dec_fixed": (FIRST, "live", "fixed"),
    }
    rows = []
    for group, (start, ref, prefix) in groups.items():
        for rule_set in (list(UNIQUE), list(UNIQUE) + list(extras())):
            t = panel.loc[start:]
            x = np.log1p(t[[prefix + k for k in rule_set]]).sub(np.log1p(t[ref]), axis=0)
            gap = x.groupby(weeks(x)).sum().to_numpy()
            perm = np.array(list(product([-1, 1], repeat=len(gap)))) @ gap
            p1 = (perm >= perm[-1] - 1e-12).mean(axis=0)
            pmax = (perm.max(axis=1)[:, None] >= perm[-1] - 1e-12).mean(axis=0)
            for i, k in enumerate(rule_set):
                rows.append(
                    (
                        group,
                        len(rule_set),
                        k,
                        len(gap),
                        int((gap[:, i] > 1e-10).sum()),
                        len(perm),
                        np.expm1(perm[-1, i]),
                        p1[i],
                        pmax[i],
                    )
                )
    save(
        pd.DataFrame(
            rows,
            columns="group tested rule weeks wins permutations relative_return p p_max".split(),
        ),
        "signs",
        False,
    )


def analyze():
    print("data", verify_inputs(), flush=True)
    m = Book()
    profile, daily, attrib, calendar = {}, {}, {}, {}
    for key, plan in plans().items():
        row, x, dp, c = measure(m, plan, True)
        profile[key], daily[key], attrib[key], calendar[key] = row, x, dp, c
    panel = pd.DataFrame(daily)
    save(pd.DataFrame(profile).T, "profiles")
    save(panel, "daily")
    save(pd.concat(attrib, names=["plan", "day", "ticker"]), "contribution")
    save(pd.concat(calendar, names=["plan", "day"]), "calendar")
    diagnostics(panel.loc[FIRST:], attrib)
    flips(panel)
    print("attribution done", flush=True)
    grid = grid_walk(m)
    selection(m, panel, grid)
    print("selection done", flush=True)
    fresh(m)
    print("cash starts done", flush=True)
    omitted(m, plans(), attrib)
    print("cash omissions done")


if __name__ == "__main__":
    analyze()
