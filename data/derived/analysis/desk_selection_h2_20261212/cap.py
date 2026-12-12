"""Generation 16. Bound all new allocations at one quarter and test fresh entries."""

from __future__ import annotations
from collections import defaultdict
from itertools import product
import json
import sys

import numpy as np
import pandas as pd

from selection import (
    HERE,
    WORK,
    POOLS,
    Features,
    Spec,
    cap_budget,
    setup,
    seal,
    manifest,
    table,
    save,
    load,
    dump,
)
from blend import FOLLOW, lock
from experiment import ROLL, spans, splice, summary, independent
from engine import run
from acquire import SAMPLE, TIMES, observe, discover, old
from restarts import EXTRA, HORIZONS
from evaluate import attach_quotes, realize, average, summarize, path_data
from gbrc import overfit
from exits import Rule

SOURCE = HERE / "cap_manifest.json"
ADDED = HERE / "cap_quotes_manifest.json"
LEAD = Spec("all", "large", "rv", "buffer", 5, "cap")
BROAD = Spec("all", "broad", "strong", "reset", 4)
BASE = Spec("all", "large", "rv", "buffer", 7)
GEN = 16


def verify(create=False):
    lock()
    for x in (SAMPLE, EXTRA):
        manifest.verify(x)
    if not create and not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    return seal(
        SOURCE,
        [
            FOLLOW,
            SAMPLE,
            EXTRA,
            HERE / "CAP.md",
            HERE / "blend_daily.csv",
            HERE / "blend.csv",
            HERE / "starts.csv",
            HERE / "evaluation.csv",
            HERE / "horizon.csv",
            HERE / "evaluate.py",
            HERE / "restarts.py",
            HERE / "effects.py",
            HERE / "challenge.py",
        ],
        "Gen16, after inspecting H2 results and 13 overlapping entry dates, no new holdout.",
    )


def configs():
    for z in product(POOLS, ("rv", "strong"), ("reset", "buffer"), range(4, 9), ("eq", "cap")):
        if z[3] == 4 and z[4] == "cap":
            continue
        yield Spec("all", *z)


def plan(x, a, start=None):
    src = x.plan(a, start=start)
    if a.style == "eq":
        return src
    assert a.style == "cap"
    return {i: cap_budget(tuple(w), 1 / x.risk[i - 1, list(w)], 0.25) for i, w in src.items()}


def neighbors(a):
    return [
        a.resize(n).name if n > 4 else Spec("all", a.pool, a.score, a.rule, 4).name
        for n in range(a.n - 1, a.n + 2)
    ]


def choose(frame, period):
    scores = frame[period + "_score"].to_dict()
    turn = frame[period + "_turn"].to_dict()
    groups = {a.name: neighbors(a) for a in configs() if a.n in (5, 6, 7)}

    def criterion(k):
        return -round(min(scores[t] for t in groups[k]), 12), round(turn[k], 12), k

    best = min(groups, key=criterion)
    return dict(
        chosen=best,
        neighbors=groups[best],
        values=[scores[t] for t in groups[best]],
        eligible=len(groups),
    )


def merged(data):
    sys.path.insert(0, str(HERE))
    from challenge import joint

    old = joint()
    duplicate = old.columns.intersection(data.columns)
    assert len(duplicate) == 40 and data.shape[1] == 72
    np.testing.assert_allclose(old[duplicate], data[duplicate], atol=1e-10, rtol=1e-9)
    new = data.drop(columns=duplicate)
    assert new.shape == (115, 32)
    result = pd.concat([old, new], axis=1)
    assert result.shape == (115, 4386)
    return result


def screen(x):
    p = x.p
    rows, series = [], {}
    for a in configs():
        r = run(p, plan(x, a))
        row = dict(name=a.name, pool=a.pool, score=a.score, rule=a.rule, n=a.n, style=a.style)
        series[a.name] = summary(row, [r], p, [])
        rows.append(row)
    frame = pd.DataFrame(rows).set_index("name")
    picks = {k: choose(frame, k) for k in spans(p) if k.startswith("fit") or k == "Q3"}
    daily = pd.DataFrame(series, index=p.days[p.july :])
    z = merged(daily)
    bias = {}
    for name in (LEAD.name, BROAD.name, BASE.name, picks["Q3"]["chosen"]):
        bias[name] = overfit.report_line(z.to_numpy(), z.columns.get_loc(name), GEN)
    if ADDED.exists():
        manifest.verify(ADDED)
        assert load("cap_picks") == picks
    else:
        dump("cap_picks", picks)
    dump("cap_bias", bias)
    save("cap", rows)
    save("cap_daily", daily.rename_axis("day").reset_index())
    print("3Q", picks["Q3"]["chosen"], "primary", bias[LEAD.name], flush=True)


def plans(x, short=False):
    p = x.p
    picks = load("cap_picks")
    carry = {a.name: plan(x, a) for a in configs()}
    scheduled = {}
    for m in ROLL:
        name = picks[f"fit{m}"]["chosen"]
        scheduled[m] = (name, carry[name])
    carry["compact_rolling"] = splice(p, scheduled)
    more = {}
    for start in range(p.july, p.t - min(HORIZONS) + 1):
        hi = (
            p.t if start in independent(p) else start + max(h for h in HORIZONS if start + h <= p.t)
        )
        for a in configs():
            if short and a.style == "cap":
                continue
            src = plan(x, a, start)
            more[a.name, start] = {k: w for k, w in src.items() if k < hi}
    return carry, more


def quote_sets(p, wanted):
    prior = set()
    for k in ("quotes", "restart_quotes"):
        z = table(k)
        prior.update(zip(z.day, z.symbol))
    missing = defaultdict(set)
    for d, names in wanted.items():
        for k in names:
            if (d, k) not in prior:
                missing[d].add(k)
    return missing


def acquire(x):
    if ADDED.exists():
        print("locked", manifest.sha12(manifest.verify(ADDED)))
        return
    p = x.p
    carry, more = plans(x, short=True)
    # A skipped rebalance can require prior names again at the next change.
    # Include the prior two underlying selections, not just names remaining today.
    wanted = observe(p, [*carry.values(), *more.values()])
    for src in (*carry.values(), *more.values()):
        earlier = set()
        prev = set()
        for i, w in sorted(src.items()):
            wanted[p.days[i]].update(p.tickers[j] for j in earlier if np.isfinite(p.op[i, j]))
            earlier, prev = prev, set(w)
    missing = quote_sets(p, wanted)
    print(len(missing), "days", sum(map(len, missing.values())), "extra name-days", flush=True)
    discover(p, missing)
    known = old()
    rows = []
    for day, names in sorted(missing.items()):
        for m in TIMES:
            cache = WORK / f"quotes-{day}-{m}.json"
            db = json.loads(cache.read_bytes()) if cache.exists() else {}
            for k in sorted(names):
                key = day, k, m
                v = known[key] if key in known else db[k] or [np.nan] * 3
                rows.append(
                    dict(
                        day=day,
                        symbol=k,
                        minute=m,
                        bid=v[0],
                        ask=v[1],
                        delay=v[2],
                        source="prior" if key in known else "sip",
                    )
                )
    save("cap_quotes", rows)
    print(
        "cap quote lock",
        seal(
            ADDED,
            [SOURCE, HERE / "cap_quotes.csv", HERE / "cap_picks.json"],
            "Additional SIP quote windows for every 4-8 stock size and entry date.",
        ),
        flush=True,
    )


def attach(p):
    print(manifest.sha12(manifest.verify(ADDED)))
    attach_quotes(p)
    for k in ("restart_quotes", "cap_quotes"):
        for r in table(k).itertuples():
            i, j = p.days.get_loc(r.day), p.id[r.symbol]
            assert j not in p.quotes[r.minute][i] and (i, j) not in p.blank[r.minute]
            if np.isnan(r.bid):
                p.blank[r.minute].add((i, j))
                continue
            assert 0 < r.bid <= r.ask and 0 <= r.delay < 240
            p.quotes[r.minute][i][j] = (r.bid * p.scale[i, j], r.ask * p.scale[i, j])


def horizons(p, f):
    rows = []
    for window in ("H2", "Q3", "Q4", "Nov+", "Nov20", "Dec"):
        lo, hi = p.windows[window]
        for (method, h), g in f[(f.lo >= lo) & (f.lo + f.h <= hi)].groupby(["method", "h"]):
            mat = g.pivot(index="lo", columns="name", values="ret")
            assert mat.shape == (hi - lo - h + 1, 72) and mat.notna().all().all()
            tmin = g.groupby("name").low.min()
            labels = (mat.index - lo) % h
            by = mat.groupby(labels).mean()
            relative = mat.sub(mat[BASE.name], axis=0)
            diff = relative.groupby(labels).mean()
            for k in mat:
                x = mat[k]
                rows.append(
                    dict(
                        window=window,
                        h=h,
                        method=method,
                        name=k,
                        mean=x.mean(),
                        median=x.median(),
                        worst=x.min(),
                        best=x.max(),
                        low=tmin[k],
                        n_pos=int((x > 0).sum()),
                        count=len(x),
                        win=int((relative[k] > 0).sum()),
                        mean_delta=relative[k].mean(),
                        offsets=len(by),
                        offset_mean=by[k].mean(),
                        offset_min=by[k].min(),
                        offset_delta=diff[k].mean(),
                        min_delta=diff[k].min(),
                    )
                )
    save("cap_horizon", rows)


def compare(x):
    p = x.p
    attach(p)
    carry, more = plans(x)
    main, entries, raw, curves = [], [], [], []
    for tag, src in carry.items():
        for method in ("open", "quote", "lag"):
            paths = realize(p, src, method, detail=True)
            block = summarize(p, tag, 0, [src], method, Rule(), [[a] for a in paths])
            for r in block:
                a, z = p.windows[r["window"]]
                r["peak_held"] = max(
                    max(w.values(), default=0)
                    for path in paths
                    for i, w in path.holdings.items()
                    if a <= i < z
                )
                r["peak_at_change"] = max(
                    (max(w.values(), default=0) for i, w in src.items() if a <= i < z), default=0
                )
            main += block
            if method != "lag":
                curves.extend(path_data(p, tag, method, paths))
    save("cap_evaluation", main)
    save("cap_paths", curves)
    print("measured carry", len(main), flush=True)
    special = set(independent(p))
    for idx, ((tag, lo), src) in enumerate(more.items()):
        for method in ("open", "quote"):
            paths = realize(p, src, method)
            if lo in special:
                entries.extend(summarize(p, tag, lo, [src], method, Rule(), [[a] for a in paths]))
            for h in HORIZONS:
                if lo + h > p.t:
                    continue
                d = average(paths, lo, lo + h)
                raw.append(
                    dict(
                        name=tag,
                        method=method,
                        lo=lo,
                        start=p.days[lo],
                        h=h,
                        ret=d["ret"],
                        dd=d["dd"],
                        low=d["low"],
                        worst=d["worst"],
                        missed=d["missed"],
                        cancelled=d["cancelled"],
                    )
                )
        if (idx + 1) % 1500 == 0:
            print("fresh", idx + 1, flush=True)
    result = pd.DataFrame(raw)
    for method, sub in result.groupby("method"):
        save("cap_restart_" + method, sub)
    save("cap_starts", entries)
    horizons(p, result)
    print("measured entries", len(entries), len(result), flush=True)


if __name__ == "__main__":
    print("Source", verify("--lock" in sys.argv), flush=True)
    x = Features(setup())
    screen(x)
    if "--lock" in sys.argv:
        acquire(x)
    else:
        compare(x)
