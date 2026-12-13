"""Lock only the additional observations. The default command is offline."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json

import numpy as np

import turnover as t
import acquire


def missing(p, selector):
    """Union across phases, restart dates, the defense switch and rolling transitions."""
    wanted = defaultdict(set)

    def include(src):
        names = ()
        for i, ids in sorted(src.items()):
            if i >= p.july:
                wanted[i].update(names)
                wanted[i].update(ids)
            names = ids

    for spec in t.grid(("inv",)):
        for phase in range(spec.phases):
            include(selector.members(spec, phase))
            include({**p.attack, **selector.members(spec, phase, switch=True)})
            for start in [p.first[9], *range(p.oct, p.t - 4)]:
                end = p.t if start in (p.first[9], p.oct, p.nov, p.dec) else min(start + 20, p.t)
                src = selector.members(spec, phase, start, end)
                if start in (p.first[9], p.oct, p.nov, p.dec):
                    for m in range(p.month[start] + 1, 13):
                        k = p.first[m]
                        wanted[k].update(src[max(i for i in src if i < k)])
                include(src)
    for src in (p.old, t.pair.plans(selector.x)[t.pair.TIME]):
        include(src)
    result = defaultdict(set)
    for i, ids in sorted(wanted.items()):
        for j in ids:
            if not np.isfinite(p.op[i, j]):
                continue
            need = [m for m in t.CLOCKS if j not in p.quotes[m][i] and (i, j) not in p.blank[m]]
            if need:
                assert len(need) == len(t.CLOCKS)
                result[p.days[i]].add(p.tickers[j])
    return result


def capture(p, wanted, name_of_file="extra_quotes", times=t.CLOCKS):
    lock = t.OUT / "split_manifest.json" if name_of_file == "split_quotes" else t.LOCK
    assert not (t.OUT / f"{name_of_file}.csv").exists() and not lock.exists()
    old = acquire.old()
    rows = []
    with TemporaryDirectory(prefix="gbrc_vol_") as tmp:
        acquire.WORK = Path(tmp)
        acquire.discover(p, wanted)
        for day, names in sorted(wanted.items()):
            for m in times:
                f = Path(tmp) / f"quotes-{day}-{m}.json"
                raw = json.loads(f.read_bytes()) if f.exists() else {}
                for name in sorted(names):
                    key = day, name, m
                    prior = key in old
                    bid, ask, delay = old[key] if prior else raw[name] or (None, None, None)
                    rows.append(
                        dict(
                            day=day,
                            symbol=name,
                            minute=m,
                            bid=bid,
                            ask=ask,
                            delay=delay,
                            source="prior" if prior else "sip",
                        )
                    )
    t.save(name_of_file, rows)
    print("additional rows", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true")
    opts = parser.parse_args()
    if t.LOCK.exists():
        print("locked", t.lock())
    else:
        assert t.pair.lock() == "c270fe9e6176"
        p = t.pair.load_market()
        v = t.Selector(t.pair.Features(p))
        extra = missing(p, v)
        print("days", len(extra), "symbol sessions", sum(map(len, extra.values())), flush=True)
        if opts.capture:
            if not t.EXTRA.exists():
                capture(p, extra)
            rows = t.table("extra_quotes")
            assert set(zip(rows.day, rows.symbol, rows.minute)) == {
                (d, j, m) for d, a in extra.items() for j in a for m in t.CLOCKS
            }
            print(t.core_lock(create=True))
            # ERIE lacks a sellable +25 minute quote on July 23. Two weekly
            # schedules then still own positions due for sale on July 30.
            if not (t.OUT / "after_cancel.csv").exists():
                capture(p, {"2026-07-30": {"ERIE", "ELV"}}, "after_cancel", (25,))
            print(t.lock(create=True))
