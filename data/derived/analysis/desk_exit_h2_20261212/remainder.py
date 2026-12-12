"""Generation 13. Does a profit target leave only the worst holdings in the book?"""

from __future__ import annotations
from itertools import product
import json
import pandas as pd
import numpy as np

from market import HERE, Market, manifest
from observations import modes, attach, LOCK
from limit_proof import AUDIT
from package import write_lock
from exits import HOLD, Rule, paths
from engine import stats, run
from robustness import quote_paths, cases
from run_study import Item, rank, choose, compact, result, combined, save
from gbrc import overfit

LEDGER = HERE / "study_manifest.json"


def seal():
    if not LEDGER.exists():
        write_lock(
            LEDGER,
            [LOCK, AUDIT, HERE / "REMAINDER.md"],
            "Final input chain including proof quotes and study designs.",
        )
    return manifest.sha12(manifest.verify(LEDGER))


def rules():
    out = [HOLD] + [Rule("W", k) for k in (1, 2, 3)]
    out.extend(Rule("L", k, tail=style) for k, style in product((1, 2, 3, 5), ("", "m", "s", "d", "a")))
    assert len({r.label for r in out}) == 24
    return out


def rolling(p, plans, table):
    choices = choose(p, table)
    schedule, orders = {}, {}
    last = None
    for m, key in choices.items():
        pick = table[key]
        lo, hi = p.months[m]
        source = plans[pick.name]
        if last is None or last.key != key:
            schedule[lo] = pick.rule
        if lo not in source and (last is None or last.name != pick.name):
            orders[lo] = run(p, source, detail=True).holdings[lo - 1]
        orders.update({i: w for i, w in source.items() if lo <= i < hi})
        last = pick
    sims = paths(p, orders, HOLD, schedule=schedule, start_exit=p.first[9], detail=True)
    rows = [dict(month=m, id=k, **result(sims, *p.months[m])) for m, k in choices.items()]
    for w in ("Sep+", "Q4", "Nov+", "Dec"):
        rows.append(dict(month=w, id="rolling", **result(sims, *p.windows[w])))
    save(rows, "remainder_rolling")
    return choices


def run_check(p):
    seal()
    plans = modes(p)
    table, results, side = {}, [], []
    for tag, plan in plans.items():
        for r in rules():
            key = tag + "|" + r.label
            xs = paths(p, plan, r, detail=True)
            table[key] = Item(key, tag, r, xs)
            for method, sims in (("open", xs), ("quote", quote_paths(p, plan, r, detail=True))):
                info = dict(model=tag, id=r.label, method=method)
                row = dict(**info, **compact(p, sims), missing=max(x.missing.sum() for x in sims))
                for w in ("H2", "Q4", "Nov+", "Dec"):
                    lo, hi = p.windows[w]
                    row[w + "_rest"] = np.mean(
                        [sum(np.isnan(e.raw_target) and lo <= e.date < hi for e in x.fills) for x in sims]
                    )
                    if method == "open":
                        for k in (10, 25):
                            row[w + "_fee" + str(k)] = np.mean(
                                [stats(x.net(k / 10000)[lo:hi])[0] for x in sims]
                            )
                results.append(row)
    ranking = rank(table, p.july, p.oct)
    for row in results:
        row["rank_q3"] = ranking.index(row["model"] + "|" + row["id"]) + 1
    save(results, "remainder")
    for tag, name, lo, plan in cases(p):
        if tag == "Q4":
            continue
        for r in rules():
            for method, sims in (
                ("open", paths(p, plan, r, detail=True)),
                ("quote", quote_paths(p, plan, r, detail=True)),
            ):
                row = dict(
                    start=p.days[lo],
                    tag=tag,
                    name=name,
                    rule=r.label,
                    method=method,
                    missing=max(x.missing.sum() for x in sims),
                    **result(sims, lo, p.t),
                )
                row["limits"] = np.mean([sum(np.isfinite(e.raw_target) for e in x.fills) for x in sims])
                row["remainder"] = np.mean([sum(np.isnan(e.raw_target) for e in x.fills) for x in sims])
                side.append(row)
    save(side, "remainder_fresh")
    print("remainder", ranking[0], flush=True)
    choices = rolling(p, plans, table)
    original = pd.read_csv(HERE / "grid_daily.csv", index_col=0)
    original = original.join(
        pd.read_csv(HERE / "challenge_daily.csv", index_col=0).drop(
            columns=list(set(pd.read_csv(HERE / "challenge_daily.csv", nrows=0)) & set(original.columns))
        )
    )
    extra = pd.DataFrame({k: combined(z.sims, p.july) for k, z in table.items()}, index=p.days[p.july :])
    overlap = sorted(set(original) & set(extra))
    assert np.max(np.abs(original[overlap].values - extra[overlap].values)) < 1e-9
    save(extra.reset_index(names="day"), "remainder_daily")
    merged = pd.concat([original, extra.drop(columns=overlap)], axis=1)
    info = dict(hash=seal(), pick=ranking[0], rolling=choices, shared=len(overlap), n=len(merged.columns))
    for k in dict.fromkeys([ranking[0], "old|L3m", "daily|hold"]):
        info[k] = overfit.report_line(merged.values, merged.columns.get_loc(k), 13)
    (HERE / "remainder.json").write_bytes((json.dumps(info, ensure_ascii=False, indent=2) + "\n").encode())
    print(info, flush=True)


if __name__ == "__main__":
    run_check(attach(Market()))
