"""Post-comparison check. Use the restricted plan's dates, sector slots and weights.

At each decision, substitute the highest prior-day relative volume in each
existing sector, using the broader list. The narrow list still drives all dates.
No subsequent performance determines the swaps. Regular-open simulation only.
"""

from collections import Counter
import numpy as np

import universe as u
from fund_quotes import periods
from replay_pool import results, metrics
from verify import close


def choose(s, i, rule, pool):
    """Daily equal weights to separate the ranking from incumbent decisions."""
    ids = s.basket("known", "sector", pool, rule).step(u.RULES["reset"], i, {})
    assert len(ids) == 5
    return {j: 0.2 for j in ids}


def copy_slots(s, i, row, signal):
    ranking = s.ranks["known", i, signal, "large"]
    inside = s.groups["known", i]["inside"]
    assert row.keys() <= inside and len(row) == 5
    targets = {}
    pairs = []
    used = set()
    for j in sorted(row, key=ranking.index):
        k = next(
            k for k in ranking if s.industries[k] == s.industries[j] and s.issuer[k] not in used
        )
        used.add(s.issuer[k])
        targets[k] = row[j]
        pairs.append((j, k))
    assert sorted((s.industries[j], w) for j, w in row.items()) == sorted(
        (s.industries[j], w) for j, w in targets.items()
    )
    assert len(used) == 5 and max(Counter(s.industries[j] for j in row).values()) <= 2
    return targets, pairs


def restarts(s):
    p = s.p
    check = (
        u.read("starts")
        .query("cap=='sector' and method=='open'")
        .set_index(["rule", "width", "first"])
    )
    rows = []
    for rule in u.PRIOR:
        for first in range(p.nov, p.t - 4):
            end = min(p.t, first + 20)
            narrow = s.plan(("known", "sector", "inside", rule), first, end)
            matched = {i: copy_slots(s, i, w, "rv")[0] for i, w in narrow.items()}
            sims = [results(s, orders, "open", audit=True) for orders in (narrow, matched)]
            for width in (5, 10, 20):
                if first + width > end:
                    continue
                base = check.loc[(rule, width, p.days[first])]
                left, right = (metrics(paths, first, first + width)["ret"] for paths in sims)
                close(left, base.narrow)
                rows.append(
                    dict(
                        rule=rule,
                        width=width,
                        first=p.days[first],
                        last=base["last"],
                        inside=left,
                        matched=right,
                        large=base.wide,
                        gap=right - left,
                    )
                )
    assert len(rows) == len(check)
    u.save("sector_starts", rows)


def two_swaps(p, swaps, runs):
    """Attribute the single-entry B comparison exactly, in initial KRW units."""
    ref = runs.query("period=='new11' and rule=='B'").set_index("portfolio")
    group = swaps[(swaps.rule == "B") & (swaps.start == p.days[p.nov])]
    assert len(group) == 5 and group.day.nunique() == 1 and group.can_fill.all()
    assert ref.loc["inside", "events"] == ref.loc["matched", "events"] == 1
    fx = np.prod(1 + p.fx_ret[p.nov :])
    details = []
    for row in group.itertuples():
        j, k = p.id[row.original], p.id[row.matched]
        small, big = p.cl[-1, [j, k]] / p.op[p.nov, [j, k]] - 1
        details.append(
            dict(
                original=row.original,
                replacement=row.matched,
                weight=row.weight,
                old_usd=small,
                new_usd=big,
                delta_krw=(big - small) * row.weight * fx,
            )
        )
    result = u.save("sector_B", details)
    for side, column in [("inside", "old_usd"), ("matched", "new_usd")]:
        close(fx * (1 + np.dot(result.weight, result[column])) - 1, ref.loc[side, "ret"])
    close(result.delta_krw.sum(), ref.loc["matched", "ret"] - ref.loc["inside", "ret"])


def main():
    s = u.Study(quotes=True)
    p = s.p
    base = (
        u.read("returns")
        .query("clock=='known' and cap=='sector' and method=='open'")
        .set_index(["pool", "rule", "period"])
    )
    daily = u.read("intraday").query("cap=='sector'").set_index(["pool", "signal", "day"])
    runs, swaps, sessions = [], [], []
    for rule in (*u.PRIOR, "reset", "down"):
        signal = "down" if rule == "down" else "rv"
        original = ("known", "sector", "inside", rule)
        for start, windows in periods(s, original).items():
            if rule in u.PRIOR:
                narrow = s.plan(original, start)
                free = s.plan(("known", "sector", "large", rule), start)
            else:
                narrow, free = [
                    {i: choose(s, i, rule, pool) for i in range(start, p.t)}
                    for pool in ("inside", "large")
                ]
            matched = {}
            for i, row in narrow.items():
                target, pairs = copy_slots(s, i, row, signal)
                matched[i] = target
                for j, k in pairs:
                    swaps.append(
                        dict(
                            rule=rule,
                            start=p.days[start],
                            day=p.days[i],
                            sector=p.sectors[s.industries[j]],
                            weight=row[j],
                            original=p.tickers[j],
                            matched=p.tickers[k],
                            outside=k not in s.groups["known", i]["inside"],
                            can_fill=bool(np.isfinite(p.op[i, k])),
                        )
                    )
                if rule not in u.PRIOR and start == p.july + 1:
                    day = p.days[i]
                    for name, picks in [("inside", row), ("matched", target), ("large", free[i])]:
                        ret = sum(
                            w * (p.cl[i, j] / p.op[i, j] - 1)
                            for j, w in picks.items()
                            if np.isfinite(p.op[i, j])
                        )
                        if name != "matched":
                            reference = daily.loc[
                                (name, "relative" if rule == "down" else "volume", day)
                            ]
                            close(ret, reference.usd)
                            assert set(reference.names.split()) == set(p.tickers[list(picks)])
                        sessions.append(dict(rule=rule, day=day, portfolio=name, usd=ret))
            for name, plan in [("inside", narrow), ("matched", matched), ("large", free)]:
                paths = results(s, plan, "open", audit=True)
                for period, (lo, hi) in windows.items():
                    stats = metrics(paths, lo, hi)
                    if rule in u.PRIOR and name != "matched":
                        prior = base.loc[(name, rule, period)]
                        close(stats["ret"], prior.ret)
                        close(stats["dd"], prior.dd)
                    runs.append(
                        dict(
                            rule=rule,
                            portfolio=name,
                            period=period,
                            start=p.days[start],
                            first=p.days[lo],
                            last=p.days[hi - 1],
                            events=sum(lo <= i < hi for i in plan),
                            **{
                                k: stats[k]
                                for k in (
                                    "ret",
                                    "dd",
                                    "usd",
                                    "trades",
                                    "turn",
                                    "missed",
                                    "fee10",
                                    "fee25",
                                )
                            },
                        )
                    )
    pairs = u.save("sector_swap", swaps)
    returns = u.save("sector_results", runs)
    u.save("sector_sessions", sessions)
    restarts(s)
    two_swaps(p, pairs, returns)
    print("sector checks", len(swaps), len(runs), len(sessions), u.lock())


if __name__ == "__main__":
    main()
