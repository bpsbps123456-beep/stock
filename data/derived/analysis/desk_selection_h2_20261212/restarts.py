"""Start from cash on every eligible date. Compare equal horizons and every offset."""

from __future__ import annotations
from collections import defaultdict
import json
import sys

import numpy as np
import pandas as pd

from selection import Features, setup, WORK, HERE, save, seal, manifest, table
from experiment import designs
from blend import Blended, strategies
from acquire import TIMES, SAMPLE, observe, discover
from evaluate import attach_quotes, realize, average
from effects import matched, decompose

EXTRA = HERE / "restart_manifest.json"
HORIZONS = (3, 5, 10, 20)
NAMES = (
    "all_05",
    "all_06",
    "all_07",
    "all_14",
    "all_risk7",
    "all_pairRisk5",
    "all_pairRisk6",
    "all_pairRisk7",
    "all_pairEq6",
    "all_alt7",
    "SPY",
    "USMV",
    "cash",
)


def portfolio(x):
    p = x.p
    b = Blended(x)
    one, two = designs(), strategies()
    plans = {}
    for start in range(p.july, p.t - min(HORIZONS) + 1):
        for k in NAMES:
            if k in one:
                raw = x.plan(one[k], start=start)
            elif k in two:
                raw = b.plan(two[k], start=start)
            else:
                raw = p.control(k, start=start)
            last = start + max(h for h in HORIZONS if start + h <= p.t)
            plans[k, start] = {i: w for i, w in raw.items() if i < last}
    return plans


def additional(p, plans):
    loaded = set(map(tuple, table("quotes")[["day", "symbol"]].drop_duplicates().to_numpy()))
    extra = defaultdict(set)
    for day, names in observe(p, plans.values()).items():
        for k in names:
            if (day, k) not in loaded:
                extra[day].add(k)
    return extra


def obtain(p, plans):
    if EXTRA.exists():
        return manifest.sha12(manifest.verify(EXTRA))
    extras = additional(p, plans)
    print("Extra sessions", len(extras), "stock days", sum(map(len, extras.values())), flush=True)
    discover(p, extras)
    from acquire import old

    past = old()
    data = []
    for day, names in sorted(extras.items()):
        for minute in TIMES:
            dest = WORK / f"quotes-{day}-{minute}.json"
            db = json.loads(dest.read_bytes()) if dest.exists() else {}
            for symbol in sorted(names):
                key = day, symbol, minute
                row = past[key] if key in past else db[symbol] or [np.nan] * 3
                data.append([day, symbol, minute, *row, "prior" if key in past else "sip"])
    save(
        "restart_quotes",
        pd.DataFrame(data, columns=["day", "symbol", "minute", "bid", "ask", "delay", "source"]),
    )
    return seal(
        EXTRA,
        [SAMPLE, HERE / "restart_quotes.csv"],
        "Additional SIP quotes for equal-horizon entry tests.",
    )


def attach(p, plans):
    print("Additional entries", manifest.sha12(manifest.verify(EXTRA)), flush=True)
    names = additional(p, plans)
    z = table("restart_quotes")
    assert {(d, n, m) for d in names for n in names[d] for m in TIMES} == set(
        map(tuple, z[["day", "symbol", "minute"]].to_numpy())
    )
    for r in z.itertuples():
        i, j = p.days.get_loc(r.day), p.id[r.symbol]
        if not np.isfinite(r.bid):
            assert np.isnan(r.ask)
            p.blank[r.minute].add((i, j))
            continue
        assert 0 < r.bid <= r.ask and 0 <= r.delay < 240
        assert j not in p.quotes[r.minute][i]
        p.quotes[r.minute][i][j] = (r.bid * p.scale[i, j], r.ask * p.scale[i, j])


def analyze(p, data):
    rows = []
    for window in ("H2", "Q3", "Q4", "Nov+", "Nov20", "Dec"):
        lo, hi = p.windows[window]
        for (method, h), group in data[(data.lo >= lo) & (data.hi <= hi)].groupby(["method", "h"]):
            frame = group.pivot(index="lo", columns="name", values="ret")
            assert len(frame) == hi - lo - h + 1
            for name in NAMES:
                r = frame[name]
                dif = r - frame["all_07"]
                offsets = (r.index - lo) % h
                avg = r.groupby(offsets).mean()
                diff = dif.groupby(offsets).mean()
                positive = (r > 0).groupby(offsets).mean()
                # No selection of an offset. Each offset is a sequence of disjoint entries.
                rows.append(
                    dict(
                        window=window,
                        method=method,
                        h=h,
                        name=name,
                        count=len(r),
                        n_pos=int((r > 0).sum()),
                        win=int((dif > 0).sum()),
                        mean=r.mean(),
                        median=r.median(),
                        worst=r.min(),
                        best=r.max(),
                        mean_delta=dif.mean(),
                        median_delta=dif.median(),
                        offsets=len(avg),
                        offset_mean=avg.mean(),
                        offset_min=avg.min(),
                        offset_delta=diff.mean(),
                        min_delta=diff.min(),
                        offset_pos=positive.mean(),
                        min_pos=positive.min(),
                        min_n=int(r.groupby(offsets).count().min()),
                    )
                )
    save("horizon", rows)


def measure(p, plans):
    rows = []
    for (name, start), plan in plans.items():
        for method in ("open", "quote"):
            sims = realize(p, plan, method)
            for h in HORIZONS:
                if start + h > p.t:
                    continue
                d = average(sims, start, start + h)
                rows.append(
                    dict(
                        name=name,
                        method=method,
                        start=p.days[start],
                        end=p.days[start + h - 1],
                        h=h,
                        lo=start,
                        hi=start + h,
                        **{k: d[k] for k in ("ret", "dd", "low", "worst", "turn", "usd", "missed")},
                    )
                )
    result = save("restarts", rows)
    analyze(p, result)
    print(len(rows), "start and horizon pairs", flush=True)


if __name__ == "__main__":
    p = setup()
    x = Features(p)
    plans = portfolio(x)
    controls = matched(x)
    wanted = {**plans, **controls}
    attach_quotes(p)
    if "--lock" in sys.argv:
        print(obtain(p, wanted), flush=True)
    attach(p, wanted)
    decompose(p, controls)
    measure(p, plans)
