"""Read-only SIP observations. Reuse prior locks, never store raw API responses in the repository."""

from __future__ import annotations
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import sys

import numpy as np
import pandas as pd
from selection import (
    EXIT,
    HERE,
    LOCK,
    PREV,
    WORK,
    Features,
    config,
    manifest,
    setup,
    volumes,
    save,
    seal,
)
from blend import FOLLOW, Blended, focused as blended
from engine import run
from observations import prior_quotes
from intraday_input import Get

TIMES = (5, 15, 25)
SAMPLE = HERE / "quotes_manifest.json"


def old():
    for path in [EXIT / "observations_manifest.json", EXIT / "start_manifest.json"]:
        manifest.verify(path)
    quotes = prior_quotes()
    for f in ("new_quotes", "start_quotes"):
        for r in pd.read_csv(EXIT / (f + ".csv")).itertuples():
            assert r.bid > 0 and r.ask >= r.bid and 0 <= r.delay < 240
            quotes[r.day, r.symbol, r.minute] = (r.bid, r.ask, r.delay)
    return quotes


def observe(p, plans):
    wanted = defaultdict(set)
    for plan in plans:
        held = set()
        for i, order in sorted(plan.items()):
            if i >= p.july:
                for j in held | set(order):
                    if np.isfinite(p.op[i, j]):
                        wanted[p.days[i]].add(p.tickers[j])
            held = set(order)
    return wanted


def anchors(x):
    p = x.p
    plans = [p.old, p.volplan, p.control("20s"), p.control("30l", True)]
    for n in (4, 5, 7, 10, 12, 14, 15, 20, 21, 28, 35, 40):
        for role in ("all", "switch"):
            plans.append(x.plan(volumes(n, role)))
    for n in (7, 14, 21, 35):
        for start in [p.oct, p.nov, p.dec, *range(p.windows["Nov20"][0], p.t - 2)]:
            plans.append(x.plan(volumes(n), start=start))
    return plans


def discover(p, wanted):
    existing = old()
    cal = config.market_calendar()
    jobs = []
    for day, names in sorted(wanted.items(), reverse=True):
        for m in TIMES:
            keys = sorted(n for n in names if (day, n, m) not in existing)
            if keys:
                jobs.append((day, m, keys))
    print(
        "additional jobs", len(jobs), "ticker minutes", sum(len(n) for _, _, n in jobs), flush=True
    )
    if not jobs:
        return
    WORK.mkdir(exist_ok=True)
    api = Get()

    def request(job):
        day, m, names = job
        cache = WORK / f"quotes-{day}-{m}.json"
        db = json.loads(cache.read_text(encoding="utf8")) if cache.exists() else {}
        missing = sorted(set(names) - set(db))
        if not missing:
            return
        i = p.days.get_loc(day)
        vendor = {p.symbol_at(p.id[k], i).replace("-", "."): k for k in missing}
        assert len(vendor) == len(missing)
        start = cal.session_open(day) + pd.Timedelta(minutes=m)
        assert 8 <= (start + pd.Timedelta(seconds=239)).tz_convert("Asia/Seoul").hour < 24
        left = set(vendor)
        for lo, hi in ((0, 2), (2, 10), (10, 30), (30, 60), (60, 120), (120, 240)):
            if not left:
                break
            tickers = sorted(left)
            for u in range(0, len(tickers), 80):
                q = api.fetch(
                    tickers[u : u + 80],
                    "quotes",
                    start + pd.Timedelta(seconds=lo),
                    start + pd.Timedelta(seconds=hi),
                )
                for sym, data in q.items():
                    for b in data:
                        age = (pd.Timestamp(b["t"]).value - start.value) / 1e9
                        if 0 <= age < 240 and min(b["bs"], b["as"]) > 0 and 0 < b["bp"] <= b["ap"]:
                            db[vendor[sym]] = [b["bp"], b["ap"], round(age, 7)]
                            left.remove(sym)
                            break
        for sym in left:
            db[vendor[sym]] = None
        if left:
            print("No quote", day, m, sorted(left), flush=True)
        data = json.dumps(db, sort_keys=True, allow_nan=False)
        partial = cache.with_suffix(".tmp")
        partial.write_text(data, encoding="utf8")
        partial.replace(cache)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, _ in enumerate(pool.map(request, jobs), 1):
            if n % 45 == 0:
                print("processed", n, "calls", api.count, flush=True)
    print("complete", api.count, flush=True)


def freeze(p, wanted):
    if SAMPLE.exists():
        return manifest.sha12(manifest.verify(SAMPLE))
    book = old()
    rows = []
    for day, names in sorted(wanted.items()):
        for m in TIMES:
            dest = WORK / f"quotes-{day}-{m}.json"
            db = json.loads(dest.read_text(encoding="utf8")) if dest.exists() else {}
            for name in sorted(names):
                if (day, name, m) in book:
                    bid, ask, age = book[day, name, m]
                    source = "prior"
                else:
                    bid, ask, age = db[name] or (np.nan, np.nan, np.nan)
                    source = "sip"
                rows.append(
                    dict(day=day, symbol=name, minute=m, bid=bid, ask=ask, delay=age, source=source)
                )
    save("quotes", rows)
    return seal(
        SAMPLE,
        [
            LOCK,
            FOLLOW,
            HERE / "blend_picks.json",
            HERE / "blend.py",
            HERE / "acquire.py",
            HERE / "quotes.csv",
            PREV / "intraday_manifest.json",
            PREV / "observations_manifest.json",
            EXIT / "observations_manifest.json",
            EXIT / "start_manifest.json",
            EXIT / "exits.py",
        ],
        "First eligible two-sided SIP bid and ask within 240 seconds after US open +5,+15,+25 minutes. Missing rows stay missing.",
    )


def cases(x, with_starts=True):
    from experiment import focused

    a = focused(x, with_starts=with_starts)
    b = blended(Blended(x), with_starts=with_starts)
    assert not a.keys() & b.keys()
    return {**a, **b}


def focus(x):
    # Add every possible next-open close signal to the required quote coverage.
    # Only existing positions could require an additional quote.
    extra = []
    models = cases(x)
    for plan in models.values():
        prev = run(x.p, plan, detail=True).holdings
        extra.append({i + 1: v for i, v in prev.items() if i + 1 < x.p.t})
    return [*anchors(x), *models.values(), *extra]


if __name__ == "__main__":
    if SAMPLE.exists():
        print("Quotes locked", manifest.sha12(manifest.verify(SAMPLE)))
    else:
        p = setup()
        x = Features(p)
        all_plans = focus(x) if "--final" in sys.argv else anchors(x)
        wanted = observe(p, all_plans)
        discover(p, wanted)
        if "--final" in sys.argv:
            print("quote lock", freeze(p, wanted))
