"""Read-only size checks alongside the locked 20-session primary paper comparison.

Same pre-open ranks and realized bars; no new data collection, orders or backfill.
The compact accounts are always descriptive and cannot change the primary pass/fail.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import sys

import numpy as np

import forward as primary
from selection import HERE, cap_budget, seal, manifest, volumes
from cap import ADDED, SOURCE, LEAD, verify
from engine import run, stats

LOCK = HERE / "secondary_manifest.json"
FIRST = "2026-12-14"
CASES = {"cap5": LEAD, "equal5": volumes(5, rule="buffer"), "equal6": volumes(6, rule="buffer")}


def check(create=False):
    verify()
    manifest.verify(ADDED)
    first = primary.DEST / FIRST
    if not LOCK.exists():
        if not create:
            raise FileNotFoundError(LOCK)
        prior, session = primary.paper.signal_window(datetime.now(timezone.utc))
        assert prior == "2026-12-11" and session == FIRST
    digest = seal(
        LOCK,
        [
            SOURCE,
            ADDED,
            HERE / "cap.py",
            HERE / "secondary.py",
            HERE / "cap_picks.json",
            first / "features.csv",
            first / "inputs_manifest.json",
            first / "observation.json",
        ],
        "Secondary fixed sizes. Same forward observations and first 20 sessions, descriptive only. No change to primary.",
    )
    row = manifest.verify(LOCK)
    assert primary.paper.signal_window(datetime.fromisoformat(row["created_at"])) == (
        "2026-12-11",
        FIRST,
    )
    return digest


def locked_plan(p, x, rows, a):
    """Only sessions with an on-time, verified record are admissible."""
    prev = ()
    orders = {}
    for row in rows:
        i = p.days.get_loc(row["signal"])
        j = p.days.get_loc(row["session"])
        assert j == i + 1
        ids = x.fill(i, a, prev)
        if ids != prev:
            orders[j] = (
                cap_budget(ids, 1 / x.risk[i, list(ids)], 0.25)
                if a.style == "cap"
                else x.allocation(i, ids, a)
            )
            assert max(orders[j].values()) <= 0.25 + 1e-10
        prev = ids
    return orders


def summary(p, x, records):
    rows = []
    for rec in records:
        if rec["session"] > p.days[-1] or len(rows) == 20:
            break
        if rows and rows[-1]["session"] != rec["signal"]:
            break
        rows.append(rec)
    if not rows:
        return {"observed": 0, "fixed": False}
    lo = p.days.get_loc(rows[0]["session"])
    hi = p.days.get_loc(rows[-1]["session"]) + 1
    assert hi - lo == len(rows)
    result = primary.settled(p, x, rows)["first"]
    assert result["count"] == len(rows)
    scores = {}
    for key, a in CASES.items():
        src = locked_plan(p, x, rows, a)
        path = run(p, src)
        ret, dd = stats(path.krw[lo:hi])
        scores[key] = dict(
            krw=ret,
            dd=dd,
            turn=float(path.turn[lo:hi].sum()),
            usd=stats(path.usd[lo:hi])[0],
            fee10=stats(path.net(0.001)[lo:hi])[0],
            fee25=stats(path.net(0.0025)[lo:hi])[0],
        )
        assert np.isfinite(list(scores[key].values())).all()
    return dict(
        begin=result["begin"],
        end=result["end"],
        observed=len(rows),
        fixed=len(rows) == 20,
        interrupted=len(rows) < 20
        and any(
            r["session"] > rows[-1]["session"] and r["signal"] != rows[-1]["session"]
            for r in records
        ),
        paired={k: result["results"][k] for k in ("rv7", "pair6", "fixed12")},
        comparisons=scores,
    )


def main():
    p, records = primary.validate()
    assert records[0]["session"] == FIRST
    print("비교 기준", check("--seal" in sys.argv))
    x, _ = primary.inputs(p)
    print(json.dumps(summary(p, x, records), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
