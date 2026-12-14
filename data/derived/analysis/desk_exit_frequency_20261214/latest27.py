"""Freeze end-of-sample model scores, with no holdings or orders for the next session."""

from __future__ import annotations
import numpy as np
import pandas as pd
import source27 as f
from sweep23 import choose, stats
from overlay23 import Environment, paths


def build(root):
    """Three preidentified comparisons, incorporating the final observed close."""
    e = Environment()
    p = e.p
    cal = f.src.h.config.market_calendar()
    last = p.days[-1]
    day = cal.next_session(last)
    cutoff = day - pd.DateOffset(months=2)
    assert str(day.date()) == "2026-12-14" and cutoff.month == 10
    lo = int(p.days.searchsorted(str(cutoff.date())))
    assert p.days[lo] == "2026-10-14" and p.t - lo == 42
    frames = []
    previous = f.read("shortlist")
    previous = previous[(previous.date == last) & previous.look.eq("cal")].set_index(
        ["model", "rule"]
    )
    for m, g in f.KEYS:
        vals = []
        for rule in f.POOLS[g]:
            book = paths(e, m, "defense", rule, "open")
            old = stats(book, p.days.get_loc("2026-10-12"), p.t - 1)
            assert abs(previous.loc[(m, rule), "score"] - old["score"]) < 1e-10
            info = stats(book, lo, p.t)
            # Recompute the score from the daily book for the full, currently observed 42 sessions.
            daily = np.stack([x.krw[lo:] for x in book], axis=1)
            nav = np.vstack([np.ones(3), (daily + 1).cumprod(axis=0)])
            marks = nav[-1] - 1 + (nav / np.maximum.accumulate(nav, axis=0) - 1).min(axis=0)
            assert abs(info["score"] - (marks.min() + marks.mean()) / 2) < 1e-10
            vals.append(
                dict(
                    model=m,
                    pool=g,
                    rule=rule,
                    asof=last,
                    next_review=str(day.date()),
                    start=p.days[lo],
                    days=p.t - lo,
                    **{k: info[k] for k in ("ret", "dd", "score", "turn", "exits")},
                )
            )
        t = pd.DataFrame(vals)
        t["leader"] = t.rule == choose(t, "score")
        frames.append(t)
    tab = f.save(root, "latest", pd.concat(frames, ignore_index=True))
    print(
        tab[["model", "pool", "rule", "ret", "dd", "score", "leader"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    f.run(build)
