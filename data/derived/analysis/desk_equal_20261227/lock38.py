"""Freeze only missing quotes for possible switches between equal-weight sizes."""

import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "desk_dec_five_20261226"
sys.path.insert(0, str(PRIOR))

from common37 import (  # noqa: E402
    BASE,
    CHOICE,
    TIMES,
    NOV,
    PREV,
    ROLL,
    manifest,
    pd,
    verify_all,
)
from carry37 import CarryBook  # noqa: E402

LOCK = HERE / "inputs_manifest.json"
MORE = HERE / "switch_quotes.csv"


def verify():
    assert verify_all() == "974434efd1a2"
    return manifest.sha12(manifest.verify(LOCK))


def inventory(m):
    # Allocation and fills cannot alter eligibility. Enumerate the distinct
    # reference lists reachable under either size, without looking at returns.
    old = {()}
    last = ()
    missing = defaultdict(set)
    for day in m.days:
        if not m.off[day]:
            if m.attack.get(day):
                last = tuple(m.attack[day])
            old = {()}
            continue
        if day >= NOV:
            old.add(())
        current = set()
        seen = set(last)
        for was in old:
            seen.update(was)
            for rule in (BASE, CHOICE["A"]):
                y = m.select(day, rule, was)
                current.add(y)
                seen.update(y)
        for k in seen:
            for j in TIMES:
                if (day, k, j) not in m.quotes:
                    missing[day, j].add(k)
        old = current
        last = ()
    return missing


def freeze():
    if LOCK.exists():
        return verify()
    from collect37 import bidask, Get

    assert verify_all() == "974434efd1a2"
    need = inventory(CarryBook())
    feed = Get()
    rows = []
    for (day, j), keys in sorted(need.items()):
        found = bidask(feed, day, keys, j)
        for k in sorted(keys):
            b, a, lag = found[k]
            assert 0 < b <= a and 0 <= lag < 540
            rows.append((day, k, j, b, a, lag))
    assert len(rows) == 12
    pd.DataFrame(rows, columns="day ticker minute bid ask lag".split()).to_csv(
        MORE, index=False, lineterminator="\n"
    )
    prior = (
        "common37.py",
        "carry37.py",
        "stress37.py",
        "audit37.py",
        "rolling.csv",
        "daily.csv",
        "paper_daily.csv",
        "paper.csv",
        "carry_grid.csv",
        "common_grid.csv",
        "late_bridge.csv",
    )
    old = ("review_check.py", "review_ranks.py", "quotes.py", "freeze.py", "source.py")
    manifest.write(
        LOCK,
        [HERE / "BRIEF.md", MORE, ROLL, *[PRIOR / q for q in prior], *[PREV / q for q in old]],
        provider="Frozen desk SIP/FX/rank inputs and weekly weights through 2026-12-24; 12 additional SIP bid/ask rows for size transitions.",
    )
    LOCK.write_bytes(LOCK.read_bytes().replace(b"\r\n", b"\n"))
    return verify()


if __name__ == "__main__":
    print(freeze())
