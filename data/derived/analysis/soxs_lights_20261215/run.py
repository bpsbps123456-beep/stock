"""Compare a small set of locked traffic-light rules on original SOXS positions."""

from itertools import combinations, product
from math import comb
import json

import numpy as np
import pandas as pd

from base import prepare, save, stamp, kst, MIN, MON, CASE, END, RULES, HERE, AD, AST, read
from overlay import Study, WINS, OPTIONS, select

DEF = "grade"
# Diagnostics have no vote in either selection.
SCOPE = ("hold", "new", "first30", "late", "first")


def impact(out, ref):
    """Same portfolio path, removing the same calendar days or weeks from each side."""
    z = pd.DataFrame([out.daily, ref.daily]).T
    assert len(z) == 51 and z.notna().all().all()
    log = np.log1p(z)
    weeks = log.groupby(pd.to_datetime(log.index).to_period("W-SUN")).sum()
    assert len(weeks) == 11
    delta = out.metrics["cum"] - ref.metrics["cum"]
    result = dict(delta=delta, risk_gain=out.metrics["mdd"] - ref.metrics["mdd"])
    for name, p in [("day", log), ("week", weeks)]:
        a, b = p[0].to_numpy(), p[1].to_numpy()
        assert abs(np.exp(a.sum()) - np.exp(b.sum()) - delta) < 1e-9
        gaps = np.exp(a.sum() - a) - np.exp(b.sum() - b)
        result["worst_without_" + name] = gaps.min()
        result["dropped_" + name] = str(p.index[gaps.argmin()])
        result["better_" + name] = (a - b > 1e-10).sum()
        result["worse_" + name] = (b - a > 1e-10).sum()
    # Weeks are resampled jointly. Re-use the exact same draws across rules.
    draw = np.random.default_rng(20261215).integers(0, len(weeks), (10000, len(weeks)))
    spread = np.exp(a[draw].sum(axis=1)) - np.exp(b[draw].sum(axis=1))
    result["boot_low"], result["boot_high"] = np.quantile(spread, [0.025, 0.975])
    return result


def dates_info(s, xs, rule, lo, hi, win):
    rows = []
    for q in xs:
        if not lo <= q.entry < hi:
            continue
        for p in s.points(q):
            if p.at >= hi:
                continue
            done = q.exit <= hi
            price = q.sold if done else s.m.mark(hi)
            rows.append(
                dict(
                    rule=rule,
                    window=win,
                    date=p.date,
                    plan_kst=kst(q.plan),
                    entry_kst=kst(q.entry),
                    kind=p.kind,
                    color=p.color,
                    pre=p.pre,
                    check_kst=kst(p.check),
                    action_kst=kst(p.at),
                    price=p.price,
                    end_kst=kst(min(hi, q.exit)),
                    end_price=price,
                    known=p.price / q.paid - 1 if p.kind == "held" else 0.0,
                    reason=q.why if done else "mark",
                    remaining=price / p.price - 1,
                    stop30=p.stop30 and done,
                    target30=p.target30 and done,
                )
            )
    return rows


def exact_skip(events, summary):
    """Descriptive falsification for the two strategies with a fixed time every day."""
    rows = []
    table = pd.DataFrame(summary)
    for rule in ("day", "gap"):
        z = events.loc[(events.rule == rule) & (events.window == "Q4")].copy()
        assert z.date.is_unique and len(z) == (19 if rule == "gap" else 28)
        z["cost"] = -np.log1p(z.remaining)
        chosen = z.color == "red"
        score = z.cost[chosen].sum()
        k = int(chosen.sum())
        q = table.loc[
            (table.rule == rule) & (table.window == "Q4") & (table.test == "main")
        ].set_index("policy")
        assert abs((q.at["red", "cum"] + 1) / (q.at["base", "cum"] + 1) - np.exp(score)) < 1e-9
        for match in ("all", "same_month"):
            bags = []
            groups = [z] if match == "all" else [g for _, g in z.groupby(z.date.str[:7])]
            for group in groups:
                r = int((group.color == "red").sum())
                bags.append(
                    np.fromiter(
                        (sum(x) for x in combinations(group.cost, r)),
                        count=comb(len(group), r),
                        dtype=float,
                    )
                )
            null = np.fromiter((sum(v) for v in product(*bags)), dtype=float)
            rows.append(
                dict(
                    rule=rule,
                    match=match,
                    n=len(z),
                    red=k,
                    total=len(null),
                    at_least=int((null >= score - 1e-12).sum()),
                    share=(null >= score - 1e-12).mean(),
                )
            )
    return rows


def run():
    digest, m, reg, books, checked = prepare()
    s = Study(m, reg)
    results, selections, trace, log, observations, days, holdout = [], [], [], [], [], [], []
    priors = read(AST / "minute_summary.csv")
    prev = read(AD / "current.csv")
    save(reg, "lights")
    chart_low = []
    for rule in RULES:
        xs = books["lag1"][rule]
        fixed, moving = select(s, xs, rule, selections)
        for win, (lo, hi) in WINS.items():
            if win != "Dec":
                observations.extend(dates_info(s, xs, rule, lo, hi, win))
            base = s.run(xs, lo, hi, "base", detail=True)
            if win in ("Q3", "Q4"):
                if rule == "v3":
                    match = prev[
                        (prev.rule == "v3") & (prev.window == win) & (prev["case"] == "lag1")
                    ].iloc[0]
                else:
                    ref = "15m_70" if rule == "astra" else rule
                    match = priors[
                        (priors.sym == "SOXS")
                        & (priors["case"] == "lag1")
                        & (priors.rule == ref)
                        & (priors.window == win.lower())
                    ].iloc[0]
                for key in ("n", "cum", "mdd", "cost10", "cost25"):
                    assert abs(match[key] - base.metrics[key]) < 1e-8, (win, rule, key)
            choices = dict(zip(OPTIONS, OPTIONS))
            if win != "Q3":
                choices.update(fixed=fixed, moving=moving)
            for name, policy in choices.items():
                out = s.run(xs, lo, hi, policy, detail=True)
                extra = impact(out, base) if win == "Q4" else {}
                tag = dict(rule=rule, window=win, test="main", policy=name)
                results.append(dict(**tag, **out.metrics, **extra))
                if win != "Dec":
                    trace.extend(dict(**tag, **item) for item in out.changes)
                    log.extend(dict(**tag, **item) for item in out.ledger)
                    days.extend(dict(**tag, date=date, ret=r) for date, r in out.daily.items())
            if win != "Q4":
                continue
            for test in SCOPE:
                # Red-only timing and scope are a post-result sensitivity, never a training candidate.
                for spec in (DEF, "red"):
                    out = s.run(xs, lo, hi, spec, test, detail=True)
                    days.extend(
                        dict(rule=rule, window=win, test=test, policy=spec, date=d, ret=r)
                        for d, r in out.daily.items()
                    )
                    results.append(
                        dict(
                            rule=rule,
                            window=win,
                            test=test,
                            policy=spec,
                            **out.metrics,
                            **impact(out, base),
                        )
                    )
            for mode in ("lag5", "chart"):
                compare = books[mode][rule]
                ref = s.run(compare, lo, hi, "base", detail=True)
                for name in ("base", "red", DEF):
                    out = s.run(compare, lo, hi, name, detail=True)
                    days.extend(
                        dict(rule=rule, window=win, test=mode, policy=name, date=d, ret=r)
                        for d, r in out.daily.items()
                    )
                    if rule == "low" and mode == "chart" and name == "red":
                        chart_low = out.changes
                    results.append(
                        dict(
                            rule=rule,
                            window=win,
                            test=mode,
                            policy=name,
                            **out.metrics,
                            **impact(out, ref),
                        )
                    )
        for mode in ("lag1", "chart"):
            portion = books[mode][rule]
            assert not any(q.entry < END < q.exit for q in portion), (mode, rule)
            for name in ("base", "red", DEF):
                trial = s.run(portion, END, CASE, name, detail=True)
                holdout.append(
                    dict(
                        rule=rule,
                        mode=mode,
                        policy=name,
                        exposure_at_check=sum(q.entry < MON + 565 * MIN < q.exit for q in portion),
                        plans="|".join(kst(q.plan) for q in portion if END <= q.entry < CASE),
                        **trial.metrics,
                    )
                )

    ev = pd.DataFrame(observations)
    counts = (
        ev.groupby(["window", "rule", "color", "kind"])
        .agg(
            n=("remaining", "size"),
            winners=("remaining", lambda x: (x > 0).sum()),
            avg=("remaining", "mean"),
            median=("remaining", "median"),
            stops=("reason", lambda x: (x == "stop").sum()),
            targets=("reason", lambda x: (x == "target").sum()),
            stop30=("stop30", "sum"),
            target30=("target30", "sum"),
        )
        .reset_index()
    )
    save(exact_skip(ev, results), "same_count")
    for obj, name in [
        (ev, "opportunities"),
        (counts, "groups"),
        (trace, "changes"),
        (log, "ledger"),
        (days, "daily"),
        (selections, "training"),
        (results, "results"),
        (holdout, "dec14"),
        (chart_low, "low_chart_red"),
    ]:
        save(obj, name)
    check = dict(
        input_hash=digest,
        ledger_checks=checked,
        prior_windows=10,
        prior_R1_observations=55,
        dates=len(reg),
        locked="d3ec1b2e",
        baseline_trades=sum(checked["lag1_" + key] for key in RULES),
        available_until=stamp(END),
        separate_until=stamp(CASE),
    )
    (HERE / "checks.json").write_text(
        json.dumps(check, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    table = pd.DataFrame(results)
    print(
        table.query("window=='Q4' and test=='main'")[
            [
                "rule",
                "policy",
                "n",
                "cum",
                "mdd",
                "changed",
                "better",
                "worse",
                "worst_without_week",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
