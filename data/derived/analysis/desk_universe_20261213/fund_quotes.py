"""Coverage and fixed walk-forward checks. Fetch only missing SIP observations once."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json
from tempfile import TemporaryDirectory

import numpy as np
import universe as u
import acquire
from engine import run, stats


def main_pairs():
    for tag, left, right, rules in [
        ("sector", "inside", "large", u.PRIOR),
        ("plain", "fund", "plus", u.RULES),
    ]:
        for rule in rules:
            yield ("known", tag, left, rule), ("known", tag, right, rule)


def periods(study, key):
    p = study.p
    first = study.first(key[0], key[2])
    carry = {k: p.windows[k] for k in ("Q4", "Nov+", "Dec", "Oct", "Nov")}
    if first < p.first[8]:
        carry.update({"Q3": (first, p.oct), "H2": (first, p.t)})
    return {
        first: carry,
        p.nov: {"new11": (p.nov, p.t), "first11": (p.nov, p.dec), "from11": (p.dec, p.t)},
        p.dec: {"new12": (p.dec, p.t)},
    }


def past(study):
    p = study.p
    for left, right in main_pairs():
        paths = {key: run(p, study.plan(key)).krw for key in (left, right)}
        start = study.first(left[0], left[2])

        def choose(lo, hi):
            levels = [stats(path[lo:hi])[0] for path in paths.values()]
            k = (left, right)[int(levels[1] > levels[0])]
            return k, dict(
                cap=left[1],
                rule=left[-1],
                first=p.days[lo],
                end=p.days[hi - 1],
                active=p.days[hi],
                narrow=levels[0],
                wide=levels[1],
                chosen=k[2],
            )

        fixed, info = choose(start, p.oct)
        yield "fixed", left, right, [info], study.plan(fixed, p.oct)
        records = []
        last = None
        orders = {}
        for m in range(9, 13):
            k, info = choose(max(start, p.first[m - 2]), p.first[m])
            records.append(info)
            if last != k:
                newer = study.plan(k, p.first[m])
                orders = {i: w for i, w in orders.items() if i < p.first[m]}
                orders.update(newer)
            last = k
        yield "rolling", left, right, records, orders


def universe_plans(s):
    p = s.p
    for key in u.designs():
        for t in periods(s, key):
            yield s.plan(key, t)
    for label, left, right, _, orders in past(s):
        yield orders
        for k in (left, right):
            yield s.plan(k, p.oct if label == "fixed" else p.first[9])
    for left, right in main_pairs():
        for k in (left, right):
            for start in range(p.nov, p.t - 4):
                yield s.plan(k, start, min(start + 20, p.t))


def missing(s):
    p = s.p
    wants = defaultdict(set)
    for plan in universe_plans(s):
        previous = set()
        for i, w in sorted(plan.items()):
            wants[i].update(previous | set(w))
            previous = set(w)
    out = defaultdict(set)
    for i, ids in sorted(wants.items()):
        for j in ids:
            if np.isfinite(p.op[i, j]) and any(
                j not in p.quotes[m][i] and (i, j) not in p.blank[m] for m in u.t.CLOCKS
            ):
                out[p.days[i]].add(p.tickers[j])
    return out


def capture(s, need):
    p = s.p
    base = acquire.old()
    out = []
    assert not (u.OUT / "supplement.csv").exists() and not u.LOCK.exists()
    with TemporaryDirectory(prefix="gbrc_funds_") as td:
        acquire.WORK = Path(td)
        acquire.discover(p, need)
        for day, names in sorted(need.items()):
            i = p.days.get_loc(day)
            for m in u.t.CLOCKS:
                f = Path(td) / f"quotes-{day}-{m}.json"
                quotes = json.loads(f.read_bytes()) if f.exists() else {}
                for symbol in sorted(names):
                    j = p.id[symbol]
                    if j in p.quotes[m][i] or (i, j) in p.blank[m]:
                        continue
                    k = day, symbol, m
                    bid, ask, delay = base[k] if k in base else quotes[symbol] or (None, None, None)
                    out.append(
                        dict(
                            day=day,
                            symbol=symbol,
                            minute=m,
                            bid=bid,
                            ask=ask,
                            delay=delay,
                            source="prior" if k in base else "sip",
                        )
                    )
    assert out
    print("added", len(u.save("supplement", out)), flush=True)


if __name__ == "__main__":
    if not u.LOCK.exists():
        print("Core", u.core(create=True), flush=True)
        study = u.Study()
        wanted = missing(study)
        print("additional symbol-sessions", len(wanted), sum(map(len, wanted.values())), flush=True)
        if not (u.OUT / "supplement.csv").exists():
            capture(study, wanted)
        u.attach(study.p)
        assert not missing(study)
        print(u.lock(create=True))
    else:
        print("locked", u.lock())
