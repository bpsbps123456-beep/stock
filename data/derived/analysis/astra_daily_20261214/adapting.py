"""Post hoc follow-up. Compare unmodified rules, limited stop families and the older indicator.
All decisions use only marked accounts ending before the new decision."""

import numpy as np
import pandas as pd
from market import (
    JUL,
    OCT,
    END,
    MIN,
    MONTHS,
    PRIOR,
    dates,
    read,
    save,
    write_json,
    prior,
    et,
    lock_inputs,
)
from rules import BASE, Spec, LEVELS, Engine, join, windows, rows
from grid import marked, diagnosis
from account import Clock
from stress import single, peers, offers
from liquidity import locked_quotes
from forecasts import locked
from grade import accounts, calls, daily_truth
from combined import from_peers, mixtures
from placebo import settings, policy
from risk_vote import risk

LENS = (20, 40, 60)
SLS = (1.5,) + tuple(x for x in LEVELS if x != 1.5)


def family(e, case="lag1", q=None):
    ref = peers(e.m, case)
    b, r = ref["b50"], ref["r1"]
    accounts = {"b50": b, "r1": r, "both": join(b, r)}
    allalerts = {}
    for sl in SLS:
        raw = single(e, Spec(sl=sl), case, q)
        chosen = join(raw)
        code = f"{sl:g}"
        for stem, p in (("a", []), ("b", b), ("r_", r), ("br", accounts["both"])):
            assert stem + code not in accounts
            accounts[stem + code] = join(p, chosen)
            allalerts[stem + code] = join(p, raw)
        allalerts["a" + code] = raw
    assert len(accounts) == 83
    return accounts, allalerts


def menus():
    basic = [f"a{x:g}" for x in SLS]
    return dict(
        small=["a1.5", "a0.75", "a3"],
        sl=basic,
        b50=["b50"] + [f"b{x:g}" for x in SLS],
        mixed=["b50", "r1", "both"] + [f"{k}{x:g}" for x in SLS for k in ("a", "b", "r_", "br")],
    )


def decide(e, pool, menu):
    m = e.m
    out = []
    ret = np.array([e.daily(pool[key]) for key in menu]).T

    def pick(a, b, stop, tag):
        scores = np.array([marked(m, pool[k], a, b) for k in menu])
        i = int(scores.round(12).argmax())
        out.append(
            dict(
                mode=tag,
                learn_start=a,
                learn_end=b,
                from_t=b,
                until=stop,
                key=menu[i],
                score=scores[i],
            )
        )

    pick(JUL, OCT, END, "fixed")
    for k in (3, 4, 5):
        pick(MONTHS[k - 2], MONTHS[k], MONTHS[k + 1], "rolling")
    d = dates()
    for length in LENS:
        changes = d + 5 * MIN
        for j in range(np.searchsorted(d, OCT) - 1, len(d)):
            assert j > length and e.horizons[j - 1] <= d[j]
            scores = np.prod(1 + ret[j - length : j], axis=0) - 1
            i = int(scores.round(12).argmax())
            start = max(OCT, changes[j])
            stop = changes[j + 1] if j + 1 < len(d) else END
            out.append(
                dict(
                    mode=f"d{length}",
                    learn_start=e.horizons[j - length - 1],
                    learn_end=e.horizons[j - 1],
                    from_t=start,
                    until=stop,
                    key=menu[i],
                    score=scores[i],
                )
            )
    return pd.DataFrame(out)


def replay(plan, books):
    trades = []
    assert plan.from_t.iloc[0] == OCT and plan.until.iloc[-1] == END
    assert (plan.learn_end <= plan.from_t).all()
    np.testing.assert_array_equal(plan.from_t.values[1:], plan.until.values[:-1])
    for x in plan.itertuples():
        for y in books[x.key]:
            if x.from_t <= y.plan < x.until and (not trades or y.plan >= trades[-1].exit):
                trades.append(y)
    return trades


def adaptive(e, quotes):
    normal, _ = family(e)
    assert set(normal) == set(menus()["mixed"])
    c = Clock(e.m)
    selection = []
    summary = []
    ledger = []
    comparison = []
    for label, keys in menus().items():
        z = decide(e, normal, keys)
        z["menu"] = label
        selection.append(z)
    merged = pd.concat(selection, ignore_index=True)
    merged["when"] = merged.from_t.map(et)
    merged["asof"] = merged.learn_end.map(et)
    save(merged, "adapt_selection.csv")
    universe = []
    for rule, xs in normal.items():
        universe.extend(windows(e.m, xs, "pool", rule))
    save(universe, "adapt_pool.csv")
    for case in ("lag1", "lag5", "regular", "ask_tick", "hybrid", "manual"):
        catalog, raw = family(e, case, quotes)
        for (group, mode), u in merged.groupby(["menu", "mode"]):
            # Standalone stops apply directly to live signals; mixed rules receive each strategy's booked trades.
            book = replay(u, raw if group in ("sl", "small") else catalog)
            if case == "lag1":
                ledger.extend(rows(e.m, book, group + "_" + mode))
                for k in ("a1.5", "a3", "b50"):
                    a = c.curve(book)[0]
                    b = c.curve([x for x in normal[k] if x.plan >= OCT])[0]
                    comparison.append(
                        dict(group=group, mode=mode, benchmark=k, **c.paired(a, b, OCT, END))
                    )
            for result in windows(e.m, book, group, mode, True):
                summary.append(dict(case=case, **result))
    save(summary, "adapt.csv")
    save(comparison, "adapt_paired.csv")
    save(ledger, "adapt_ledger.csv")
    print(
        pd.DataFrame(summary)
        .query('case=="lag1" and window=="Q4"')
        .pivot(index="group", columns="rule", values="cum")
        .round(4)
    )


def bias(e, d, s, rr):
    # The outcome-independent, full-span paths only. Exclude partial-period winners and their selections.
    rg = read("regret_calls.csv")
    decisions = calls(d, s, rg)
    reference = prior.references(e.m)["lag1"]
    series = {}
    for key, mode, xs in accounts(e, daily_truth(e.m, d), decisions):
        series[key + "_" + mode] = e.daily(xs)
    for key, name, xs in from_peers(e, reference):
        series["rev_" + key + "_" + name] = e.daily(xs)
    for key, name, xs in mixtures(e, reference):
        if key in ("base", "sl3", "peers"):
            series["mix_" + key + "_" + name] = e.daily(xs)
    b = reference["b50"]
    z, states = settings(d, rr)
    for k, v in {**states, "valid3": np.full(len(z), 2)}.items():
        book = e.simulate(BASE, manage=policy(e, z, v))
        series[k + "_stop"] = e.daily(book)
        series[k + "_b50"] = e.daily(join(b, book))
    new = np.column_stack(list(series.values()))
    family0 = family(e)[0]
    family_col = np.column_stack([e.daily(xs) for xs in family0.values()])
    from grid import TEMP, trial_sets, grid

    f = TEMP / "grid.npy"
    if not f.exists():
        grid(e, trial_sets())
    core = np.load(f)
    df = read("grid.csv")
    np.testing.assert_allclose(np.prod(1 + core, axis=0) - 1, df.full_cum, atol=1e-10)
    prev = pd.read_csv(PRIOR / "minute_daily.csv").iloc[:, 1:].to_numpy()
    total = np.column_stack((core, new, family_col))
    rounds = [
        diagnosis(new, 14, "ai_and_overlap"),
        diagnosis(family_col, 15, "stop_or_peer"),
        diagnosis(total, 15, "12_to_15"),
        diagnosis(np.column_stack((prev, total)), 15, "11_to_15"),
    ]
    save(
        pd.DataFrame({**series, **{"menu_" + k: e.daily(x) for k, x in family0.items()}}),
        "additional_daily.csv",
    )
    write_json(rounds, "bias_extra.json")


if __name__ == "__main__":
    lock_inputs()
    e = Engine(prior.tape("SOXS"))
    quotes = offers(locked_quotes())
    adaptive(e, quotes)
    d, s = locked()
    bias(e, d, s, risk())
