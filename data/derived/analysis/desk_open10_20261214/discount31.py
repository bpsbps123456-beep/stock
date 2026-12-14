"""Post hoc check of quick drawdowns that are also cheaper than an immediate purchase.

Follow up on speed31. Same six settings, also require the full discount from
both today's open and the immediate price. No re-ranking or changes to the desk.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys

import numpy as np
import pandas as pd

import speed31 as fast
from signals31 import TEMP, HERE, NS, END, s, seal, read, unpack, first_hit
from ledger31 import Tape
from checks31 import paths, BOTH, CASES
from study31 import portfolio, periods, stats, metric
import stress30 as previous

LOCK3 = HERE / "discount_manifest.json"


def prior():
    assert seal() == "df00bb1e5483" and fast.lock() == "8b9c01a44111"
    assert previous.seal() == "62cd922e532e"


def lock(write=False):
    if not write and not LOCK3.exists():
        raise FileNotFoundError(LOCK3)
    return s.src.h.seal(
        LOCK3,
        {
            fast.LOCK,
            fast.LOCK2,
            previous.LOCK,
            s.HERE / "stress30.py",
            HERE / "discount_hits.csv",
            HERE / "discount31.py",
        },
        "Post hoc two-reference opening discount and cumulative search comparison.",
    )


def ticks(root):
    results = []
    books = {(r.i, r.j, r.lag): r for r in read("books").itertuples()}
    previous_hits = {(h.i, h.j, h.lag, h.key): h for h in read("fast_hits").itertuples()}
    for day, group in read("coverage").query("buy == 1").groupby("day"):
        with np.load(TEMP / (day + ".npz")) as tape:
            for r in group.itertuples():
                t, bid, ask = unpack(tape[r.sym])
                regular = (t >= r.printed) & (t < END)
                t, bid, ask = t[regular], bid[regular], ask[regular]
                rolling = fast.previous_minute(t, bid)
                for key, ratio in zip(fast.BARS, (0.99, 1 - 0.5 * r.risk), strict=True):
                    for lag in (5, 15, 30, 60, 120, 180):
                        before = previous_hits.get((r.i, r.j, lag, key))
                        if before is None:
                            continue
                        book = books[r.i, r.j, lag]
                        cap = min(r.regular, book.ask)
                        levels = np.floor(np.minimum(cap, rolling) * (ratio * 100) + 1e-9).astype(np.int64)
                        hit = first_hit(t, ask, levels, book.start)
                        if hit:
                            assert before.ns <= hit["ns"] < END
                            # Direct check over a literal 60-second slice, no rolling function.
                            at = hit["ns"]
                            peak = max(bid[(t >= at - 60 * NS) & (t < at)]) / 1e4
                            target = np.floor(min(peak, cap) * (ratio * 100) + 1e-9) / 100
                            assert target == hit["limit"] < cap
                            results.append(dict(i=r.i, j=r.j, lag=lag, key=key, **hit))
    s.src.save(root, "discount_hits", results)


def cumulative(frame):
    """Reuse the complete previous runner; insert the new tests once into its final panel."""
    union = previous.bias27.union
    out = {}

    def append(data, generation, lead, others):
        assert data.shape == (115, 10434) and data.index.equals(frame.index)
        combined = pd.concat([data, frame.add_prefix("open31.")], axis=1)
        assert combined.shape == (115, 10599)
        out.update(
            union(combined, 31, "open31.Op100_50", ["open31.now", "open31.Hv50_25", "open31.cap_Hp100_25"])
        )
        # Keep the prior runner's own reference test intact.
        return union(data, generation, lead, others)

    with patch.object(previous.bias27, "union", append):
        before = previous.union()
    assert before["combined"]["line"] == s.src.load("stress", s.HERE)["union"]["combined"]["line"]
    print(out["combined"]["line"], flush=True)
    return out


def audit(root):
    tape = Tape(s.Environment())
    p = tape.p
    out = []
    reports = {}
    for mode in BOTH:
        daily = read("daily_" + mode).set_index("day")
        series = {}
        for prefix, source in (("fast_", "fast_hits"), ("cap_", "discount_hits")):
            quotes = read(source)
            tape.hits = {(r.lag, r.i, r.j, r.key): r for r in quotes.itertuples()}
            assert len(tape.hits) == len(quotes)
            for name in fast.REVIEW:
                for case in CASES if prefix == "cap_" else ("carry",):
                    z = paths(tape, name, mode, case, audit=True)
                    if case == "carry":
                        series[prefix + name] = portfolio(z, p.july, p.t)
                    if prefix == "cap_":
                        assert all(o.limit < o.px for w in z for o in w.orders if o.filled)
                        for label, (lo, hi) in periods(p).items():
                            if case == "carry" or lo >= p.nov:
                                out.append(
                                    dict(mode=mode, case=case, name=name, period=label, **stats(z, lo, hi))
                                )
        panel = pd.concat([daily, pd.DataFrame(series, index=daily.index)], axis=1)
        assert panel.shape == (115, 165)
        reports[mode] = dict(
            h2=metric(panel, "Op100_50"), recent=metric(panel.loc[p.days[p.nov] :], "Op100_50")
        )
        if mode == "open":
            reports["combined"] = cumulative(panel)
    s.src.save(root, "discount", out)
    s.src.dump(root, "combined_bias", reports)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    prior()
    collect, write = "--ticks" in sys.argv, "--write" in sys.argv
    if not collect or LOCK3.exists():
        print("inputs", lock())
    with TemporaryDirectory(prefix="gbrc_discount31_") as d:
        root = Path(d)
        (ticks if collect else audit)(root)
        for f in root.iterdir():
            dest = HERE / f.name
            if write and not (collect and LOCK3.exists()):
                dest.write_bytes(f.read_bytes())
            else:
                assert dest.read_bytes() == f.read_bytes()
    print("discount", lock(write))


if __name__ == "__main__":
    main()
