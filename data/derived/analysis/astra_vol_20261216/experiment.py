"""Selections and chronological replay for the prespecified 151 Astra stop rules."""

import numpy as np
import pandas as pd
from model import (
    mk,
    Lab,
    lock,
    tape,
    FIX,
    DYN,
    GRID,
    BOOKS,
    SPANS,
    INVERSE,
    MONTHS,
    OCT,
    JUL,
    END,
    LAST,
    INF,
    save,
    performance,
)
from gbrc import overfit


def train(m, pool, names, a, b):
    def value(name):
        return np.prod([1 + x.ret(m, b) for x in mk.interval(pool[name], a, b)]) - 1

    return max(((key, value(key)) for key in names), key=lambda p: p[1])


def pick(lab, pool):
    records, methods = [], {}
    for family, names in (("fixed", FIX), ("adaptive", DYN)):
        q, r = train(lab.m, pool, names, JUL, OCT)
        methods["Q3_" + family] = q
        records.append(dict(family=family, test="Q4", since=mk.et(JUL), cut=mk.et(OCT), rule=q, train=r))
        choices = []
        for i in range(3, 6):
            a, b = MONTHS[i - 2], MONTHS[i]
            rule, val = train(lab.m, pool, names, a, b)
            choices.append(rule)
            records.append(
                dict(
                    family=family,
                    test=("Oct", "Nov", "Dec")[i - 3],
                    since=mk.et(a),
                    cut=mk.et(b),
                    rule=rule,
                    train=val,
                )
            )
        methods["walk_" + family] = lambda t, c=tuple(choices): c[
            int(t >= MONTHS[4]) + int(t >= MONTHS[5])
        ]
    return methods, records


def daily(lab, book, period):
    a, b = SPANS[period]
    xs = mk.interval(book, a, b)
    r = lab.e.daily(xs)
    dates = lab.e.horizons
    take = (dates >= a) & (dates <= b)
    series = pd.Series(r[take], index=[mk.et(t)[:10] for t in dates[take]])
    total = np.prod([1 + x.ret(lab.m, b) for x in xs])
    np.testing.assert_allclose((1 + series).prod(), total, atol=1e-11, rtol=0)
    return series


def bias(lab, pool):
    rows, dfs = [], []
    for period in ("Q3", "Q4"):
        daily_ret = pd.DataFrame({k: daily(lab, pool[k], period) for k in GRID})
        r = daily_ret.values
        winner = int(np.argmax((1 + r).prod(axis=0)))
        line = overfit.report_line(r, winner, generation=21)
        pbo = overfit.cscv_pbo(r, metric="return")["pbo"]
        rows.append(dict(period=period, days=len(r), best=GRID[winner], report=line, pbo_by_profit=pbo))
        dfs.append(daily_ret)
    save("grid_daily", pd.concat(dfs).rename_axis("date_et").reset_index())
    save("bias", rows)
    return rows


def details(lab, books):
    rows = []
    for name, book in books.items():
        for x in book:
            rows.append(
                dict(
                    method=name,
                    rule=x.rule,
                    signal=mk.kst(x.plan),
                    entry=mk.kst(x.entry),
                    exit=mk.kst(x.exit) if x.exit != INF else "",
                    cause=x.why,
                    anchor=x.base,
                    paid=x.paid,
                    sold=x.sold,
                    atr=x.atr,
                    k=x.start,
                    stop_open=x.base - x.start * x.atr,
                    stop_last=x.base - x.final * x.atr,
                    t1=x.t1,
                    t2=x.t2,
                    changes=x.updates,
                    tie=x.tie,
                    ret=x.ret(lab.m, LAST),
                    signal_ns=x.plan,
                    entry_ns=x.entry,
                    exit_ns=x.exit,
                )
            )
    save("ledger", rows)


def matched(lab, books, methods):
    lookup = {s.t: s for s in lab.alerts[1]}
    rows, stats = [], []
    for window in ("Q3", "Q4", "Dec", "extra"):
        a, b = SPANS[window]
        ref = mk.interval(books["F150"], a, b)
        stops = [x for x in ref if x.exit <= b and x.why == "stop"]
        for name, book in books.items():
            if name == "F150" or (window == "Q3" and name in methods):
                continue
            xs = mk.interval(book, a, b)
            policy = methods.get(name, name)
            keys = {x.plan for x in xs}
            matched_ret = []
            for x in stops:
                rule = policy if isinstance(policy, str) else policy(x.plan)
                y = lab.one(lookup[x.plan], rule)
                assert x.paid == y.paid and x.t1 == y.t1 and x.t2 == y.t2
                old, new = x.ret(lab.m, b), y.ret(lab.m, b)
                if new > 0:
                    flag = "profit"
                elif new < old - 1e-10:
                    flag = "worse"
                elif new > old + 1e-10:
                    flag = "smaller_loss"
                else:
                    flag = "equal"
                record = dict(
                    period=window,
                    method=name,
                    signal=mk.kst(x.plan),
                    entry=x.paid,
                    old_stop=x.base - 1.5 * x.atr,
                    new_stop=y.base - y.start * y.atr,
                    t1=x.t1,
                    t2=x.t2,
                    k=y.start,
                    reason=y.why if y.exit <= b else "mark",
                    old_end=mk.kst(x.exit),
                    new_end=mk.kst(min(y.exit, b)),
                    original=old,
                    changed=new,
                    difference=new - old,
                    flag=flag,
                    actual=x.plan in keys,
                )
                matched_ret.append(record)
                rows.append(record)
            count = {
                field: sum(x["flag"] == field for x in matched_ret)
                for field in ("profit", "worse", "smaller_loss", "equal")
            }
            ref_keys = {x.plan for x in ref}
            stats.append(
                dict(
                    period=window,
                    method=name,
                    total=len(stops),
                    **count,
                    targets=sum(x["reason"] == "target" for x in matched_ret),
                    original_only=len(ref_keys - keys),
                    new_only=len(keys - ref_keys),
                    shared=len(ref_keys & keys),
                    stops_in_both=sum(x["actual"] for x in matched_ret),
                    net_pp=sum(x["difference"] for x in matched_ret) * 100,
                )
            )
    save("same_entry", rows)
    save("rescue", stats)


def stress(lab, policies):
    rows = []
    for case in ("line", "fill", "visible", "lag5", "regular", "ask", "old_first", "visible_regular"):
        for name, rule in policies.items():
            book = lab.run(rule, case, lo=OCT if name.startswith("walk_") else JUL)
            for p in ("Q4", "Dec", "Q4plus", "DecPlus"):
                if case == "ask" and SPANS[p][1] > END:
                    continue
                rows.append(dict(case=case, method=name, period=p, **performance(book, lab.m, p)))
    save("stress", rows)


def weeks(lab, books):
    dr = pd.DataFrame({name: daily(lab, xs, "Q4") for name, xs in books.items()})
    index = pd.DatetimeIndex(dr.index).to_period("W-FRI").end_time.strftime("%Y-%m-%d")
    periods = (1 + dr).groupby(index).prod() - 1
    save("weekly", periods.rename_axis("friday_et").reset_index())
    table = []
    for key in periods:
        one = periods[key]
        rets = (1 + one).prod() / (1 + one) - 1
        row = dict(
            method=key,
            weeks=len(one),
            positive=(one > 0).sum(),
            ex_best_week=rets.min(),
            ex_worst_week=rets.max(),
        )
        for base in ("F150", "F225", "F300"):
            other = periods[base]
            diff = rets - ((1 + other).prod() / (1 + other) - 1)
            row.update(
                {
                    base + "_wins": (one > other + 1e-10).sum(),
                    base + "_ties": (abs(one - other) <= 1e-10).sum(),
                    base + "_min_lead": diff.min(),
                    base + "_max_lead": diff.max(),
                }
            )
        table.append(row)
    save("stability", table)


def main():
    lock()
    lab = Lab(tape())
    assert len(GRID) == len(set(GRID)) == 151
    pool = {k: lab.run(k) for k in GRID + [INVERSE]}
    methods, choices = pick(lab, pool)
    print(pd.DataFrame(choices).to_string(index=False), flush=True)
    books = {name: pool[name] for name in BOOKS}
    for name, policy in methods.items():
        books[name] = lab.run(policy, lo=OCT if name.startswith("walk_") else JUL)
    for r in choices:
        prefix = "Q3_" if r["test"] == "Q4" else "walk_"
        result = performance(books[prefix + r["family"]], lab.m, r["test"])
        r.update(test_cum=result["cum"], n=result["n"], drawdown=result["mdd"])
    save("selection", choices)
    bias_rows = bias(lab, pool)
    print(bias_rows, flush=True)
    rows = [
        dict(method=key, period=p, **performance(xs, lab.m, p))
        for key, xs in pool.items()
        for p in SPANS
        if key != INVERSE
    ]
    grid = pd.DataFrame(rows)
    save("grid", grid)
    best4, val4 = train(lab.m, pool, DYN, OCT, END)
    print("Post hoc", best4, val4, flush=True)
    books[best4] = pool[best4]
    table = pd.DataFrame(
        [
            dict(method=name, period=p, **performance(book, lab.m, p))
            for name, book in books.items()
            for p in SPANS
            if not (name in methods and SPANS[p][0] < OCT)
        ]
    )
    print(table.pivot(index="method", columns="period", values="cum").round(4).to_string(), flush=True)
    save("summary", table)
    details(lab, books)
    matched(lab, books, methods)
    weeks(lab, books)
    stress(lab, {name: methods.get(name, name) for name in books})
    alerts = [s for s in lab.alerts[1] if lab.m.t[s.i] < END]
    print("signals / missing asks", len(alerts), sum(lab.m.t[s.i] not in lab.ask for s in alerts))
    print("visible", sum(s.t in lab.visible for s in alerts))


if __name__ == "__main__":
    main()
