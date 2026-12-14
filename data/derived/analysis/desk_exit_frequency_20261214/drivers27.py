"""Counterfactual checks only. Never use the known exits to choose the next rule."""

from __future__ import annotations
from itertools import product
import numpy as np
import pandas as pd
import source27 as f
from bid27 import bookset
from overlay23 import Environment, paths
from sweep23 import stats
from compare27 import portfolios, span, outcome, prefix


def leave_out(e, root):
    p = e.p
    books, rows = bookset(e)
    sales = f.read("calendar_sales")
    prior = f.read("bid_accounts")
    prior = prior[prior.policy.eq("reported")].set_index(["path", "mode"])
    observed = sales.groupby(["path", "mode"]).symbol.apply(set).to_dict()
    rows = rows[rows.pool.ne("fixed") | rows.every.isin(["K8", "V2", "hold", "R2", "V1"])].copy()
    queries = {}
    for m in f.MODELS:
        use = set(rows[rows.model.eq(m) & rows.pool.ne("fixed")].path)
        issuers = sorted(set(sales[sales.path.isin(use)].symbol))
        queries[m] = [(sym,) for sym in issuers]
        if m == "sector5":
            queries[m].extend([("LII", "MRVL", "FFIV"), ("NVDA", "FFIV")])
    replayed = 0
    points = []
    for mode in f.MODES:
        for path in rows.path.unique():
            model, seq = books[path]
            ref = prior.loc[(path, mode)]
            hit = observed.get((path, mode), set())
            for names in queries[model]:
                if hit.intersection(names):
                    omit = {(i, p.id[s]) for i, s in product(range(p.nov, p.t), names)}
                    book = paths(
                        e, model, "defense", "hold", mode, schedule=dict(seq), omit=omit, audit=True
                    )
                    assert not any(
                        p.tickers[a.j] in names and a.date >= p.nov for b in book for a in b.fills
                    )
                    v = stats(book, p.nov, p.t)
                    replayed += 1
                else:
                    v = ref
                points.append(
                    dict(
                        path=path,
                        mode=mode,
                        omit="+".join(names),
                        ret=v["ret"],
                        dd=v["dd"],
                        change=v["ret"] - ref.ret,
                        exits=v["exits"],
                    )
                )
        print("Replayed", mode, replayed, flush=True)
    phase = rows[["path", "code"]].merge(pd.DataFrame(points), on="path")
    grouped = (
        phase.groupby(["mode", "code", "omit"])[["ret", "dd", "change", "exits"]]
        .mean()
        .reset_index()
    )
    f.save(root, "without", grouped)
    for code in ["sector5.dual.cal.week", "sector5.dual.cal.month"]:
        test = grouped[grouped.code.eq(code) & grouped.omit.eq("NVDA+FFIV")].set_index("mode")
        old = f.read("sensitivity")
        assert (
            np.max(
                abs(
                    old[old.case.eq("omit") & old.period.eq("Nov+") & old.code.eq(code)]
                    .set_index("mode")
                    .ret
                    - test.ret
                )
            )
            < 1e-10
        )
    c = grouped.pivot(index=["mode", "omit"], columns="code", values="ret")
    deltas = []
    for m, g in f.KEYS:
        root_key = prefix(m, g)
        delta = c[root_key + "week"] - c[root_key + "month"]
        for (mode, symbol), value in delta.dropna().items():
            deltas.append(
                dict(
                    model=m,
                    pool=g,
                    mode=mode,
                    omit=symbol,
                    week=c.loc[(mode, symbol), root_key + "week"],
                    month=c.loc[(mode, symbol), root_key + "month"],
                    difference=value,
                )
            )
    out = f.save(root, "without_delta", deltas)
    z = out[
        out.model.eq("sector5") & out.omit.isin(["NVDA", "LII", "MRVL", "FFIV", "LII+MRVL+FFIV"])
    ]
    print(z.round(5).to_string(index=False))


def snapshots(root):
    out = []
    monthly = []
    z = f.read("phases")
    for mode in f.MODES:
        days, funds = portfolios(mode)
        h = span(days, "Nov+")
        for model, pool in f.KEYS:
            k = prefix(model, pool)
            a, b = funds[k + "week"][h], funds[k + "month"][h]
            diff = np.expm1(a.cumsum(axis=0)).mean(axis=1) - np.expm1(b.cumsum(axis=0)).mean(axis=1)
            s = z[z.code.eq(k + "month")].sort_values("phase")
            visits = s.visits.str.split().tolist()
            for i, day in enumerate(days[h]):
                every = b[: i + 1]
                v = np.expm1(every.sum(axis=0)).reshape(28, 3).mean(axis=1)
                seen = sum(any(day[:7] == d[:7] and d <= day for d in seq) for seq in visits)
                weekly = np.expm1(a[: i + 1].sum(axis=0)).reshape(5, 3).mean(axis=1)
                out.append(
                    dict(
                        model=model,
                        pool=pool,
                        mode=mode,
                        date=day,
                        in_month=seen,
                        week=weekly.mean(),
                        month=v.mean(),
                        diff=diff[i],
                        month_first=v[0],
                        week_first=weekly[0],
                    )
                )
            # Full month-start controls and all dates remain diagnostics. Do not choose dates here.
            for label, period in (("fromNov", "Nov+"), ("Q4", "Q4")):
                h2 = span(days, period)
                for t in ("week", "month", "fortnight"):
                    val, risk = outcome(funds[k + t], h2)
                    schedules = z[z.code.eq(k + t)].sort_values("phase")
                    for j, row in enumerate(schedules.itertuples()):
                        details = list(zip(row.visits.split(), row.rules.split(), strict=True))
                        changes = [
                            day + "_" + rule
                            for n, (day, rule) in enumerate(details)
                            if n and details[n - 1][1] != rule and day >= days[h2][0]
                        ]
                        monthly.append(
                            dict(
                                model=model,
                                pool=pool,
                                mode=mode,
                                period=label,
                                every=t,
                                phase=row.phase,
                                ret=val.reshape(-1, 3)[j].mean(),
                                dd=risk.reshape(-1, 3)[j].mean(),
                                changes=" ".join(changes),
                            )
                        )
    f.save(root, "to_date", out)
    f.save(root, "calendar_steps", monthly)


def build(root):
    """Recompute whole wallets with one symbol's profit sales suppressed. Keep ordinary list trades."""
    snapshots(root)
    leave_out(Environment(), root)


if __name__ == "__main__":
    f.run(build)
