"""Read only first 20 consecutive on-time records. No quotes, orders or downloads."""

from __future__ import annotations

from copy import copy
from datetime import datetime, timezone
import argparse
import json

import numpy as np

import turnover as t
import split as h
from robust import A, B
from evidence import BATCH
import ledger as l
import forward as initial
import secondary

LOCK = t.OUT / "paper_manifest.json"
FIRST = secondary.FIRST
RULES = (t.BASE, t.MAIN, t.KEEP, BATCH, h.LEAD, h.REVERSE, A, B)


def seal(create=False):
    h.lock()
    secondary.check()
    prior = initial.DEST / FIRST
    if not LOCK.exists():
        if not create:
            raise FileNotFoundError(LOCK)
        assert initial.paper.signal_window(datetime.now(timezone.utc)) == ("2026-12-11", FIRST)
    inputs = [h.LOCK, t.LOCK, secondary.LOCK, t.PRIOR / "forward.py", t.PRIOR / "secondary.py"]
    inputs.extend(prior / k for k in ("features.csv", "inputs_manifest.json", "observation.json"))
    inputs.extend(
        t.OUT / k
        for k in (
            "BRIEF.md",
            "SPLIT.md",
            "turnover.py",
            "ledger.py",
            "sweep.py",
            "evidence.py",
            "split.py",
            "robust.py",
            "paper_check.py",
            "gate.csv",
            "split_gate.csv",
        )
    )
    digest = t.seal(
        LOCK,
        inputs,
        "Research only. First consecutive 20 sessions from Dec 14. Existing on-time features only. Original 5, limit 2, keep 2, batch 3, both split anchors and two post-screen cases. No replacements.",
    )
    created = datetime.fromisoformat(t.manifest.verify(LOCK)["created_at"])
    assert initial.paper.signal_window(created) == ("2026-12-11", FIRST)
    return digest


def window(p, history):
    rows = []
    stopped = False
    for r in history:
        if len(rows) == 20:
            break
        if rows and rows[-1]["session"] != r["signal"]:
            stopped = True
            break
        if r["session"] > p.days[-1]:
            break
        assert p.days.get_loc(r["session"]) == 1 + p.days.get_loc(r["signal"])
        rows.append(r)
    return rows, stopped


def summarize(p, x, history):
    rows, stopped = window(p, history)
    info = dict(observed=len(rows), complete=len(rows) == 20, interrupted=stopped)
    if not rows:
        return info
    lo = p.days.get_loc(rows[0]["session"])
    hi = lo + len(rows)
    assert rows[-1]["session"] == p.days[hi - 1]
    # The scoring engine iterates to p.t. Truncate even if later bars exist.
    local = copy(x)
    local.p = copy(x.p)
    local.p.t = hi
    local.p.fx_ret = x.p.fx_ret[:hi]
    local.p.terminal = {i: o for i, o in x.p.terminal.items() if i < hi}
    v = t.Selector(local)
    cases = {}
    for a in RULES:
        paths = l.paths(v, l.models(v, a, start=lo, stop=hi), "open")
        result = l.stat(paths, lo, hi)
        cases[a.name] = {
            k: result[k] for k in ("ret", "dd", "turn", "trades", "active", "fee10", "fee25", "usd")
        }
        assert np.isfinite(list(cases[a.name].values())).all()
    info.update(first=p.days[lo], end=p.days[hi - 1], scores=cases)
    # This descriptive paper checkpoint uses the same two burden dimensions;
    # it never changes the historical gate or the primary study.
    if len(rows) == 20:
        base = cases[t.BASE.name]
        for key, row in cases.items():
            if key != t.BASE.name:
                row["met"] = bool(
                    row["ret"] >= base["ret"]
                    and row["dd"] >= base["dd"]
                    and row["turn"] <= 0.7 * base["turn"]
                    and row["trades"] <= 0.7 * base["trades"]
                )
    return info


def check_replay():
    """Check prefix truncation and a gap on completed historical data only."""
    p = t.pair.setup()
    x = t.pair.Features(p)
    records = [dict(session=p.days[i], signal=p.days[i - 1]) for i in range(p.nov, p.t)]
    assert summarize(p, x, [])["observed"] == 0
    broken = summarize(p, x, records[:4] + records[5:])
    assert broken["interrupted"] and broken["observed"] == 4
    test = summarize(p, x, records)
    assert test["observed"] == 20 and test["complete"] and test == summarize(p, x, records[:20])
    for a in RULES:
        data = t.table("split_open" if isinstance(a, h.Dual) else "open")
        reference = data[(data.name == a.name) & (data.period == "first11")].iloc[0]
        for col in ("ret", "dd", "turn", "trades", "active"):
            t.pair.close(reference[col], test["scores"][a.name][col])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    parser.add_argument("--test", action="store_true")
    opts = parser.parse_args()
    if opts.test:
        check_replay()
        print("Historical prefix and interruption checks passed")
    if opts.seal or LOCK.exists():
        print("Protocol", seal(opts.seal))
        p, history = initial.validate()
        assert history[0]["session"] == FIRST
        x, _ = initial.inputs(p)
        print(json.dumps(summarize(p, x, history), indent=2, allow_nan=False))
    elif not opts.test:
        raise FileNotFoundError(LOCK)
