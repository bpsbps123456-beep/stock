"""Challenge all daily exit multiples with contemporary US SIP bids at the crossing."""

from __future__ import annotations
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import tempfile
import sys
import numpy as np
import study30 as s
import proof23
import bid27
from overlay23 import Environment, paths
from sweep23 import stats

LOCK = s.HERE / "bid_manifest.json"


def seal(write=False):
    if not write and not LOCK.is_file():
        raise FileNotFoundError(LOCK)
    s.seal()
    return s.src.h.seal(
        LOCK,
        {
            s.LOCK,
            s.HERE / "touches.csv",
            s.HERE / "bids.csv",
            s.HERE / "study30.py",
            s.HERE / "grid.csv",
            s.HERE / "chosen.json",
        },
        "First breakthrough and best subsequent minute SIP bid verification. All 170 daily configurations, quotes for 2026-11-02 to 12-11.",
    )


def run(e, old, query, policy, collect=False):
    p = e.p

    def proof(i, j, m, raw):
        if i < p.nov:
            return True
        key = (p.days[i], str(p.tickers[j]), m, int(round(raw * 100)))
        if key in old:
            return old[key].get(policy, True)
        if collect:
            query.setdefault(key, {})
        return query[key].get(policy, True)

    for model in s.M:
        for r in s.GRID.values():
            book = paths(e, model, "defense", r, "qproof", proof=proof)
            yield model, r, book


def prepare():
    if LOCK.is_file():
        print(seal())
        return
    print("old", s.seal(), flush=True)
    e = Environment()
    s.register()
    old = bid27.read_data() | bid27.read_data("new_")

    def probe(env, q, policy):
        for _ in run(env, old, q, policy, True):
            pass

    dst = SimpleNamespace(HERE=s.HERE, Get=s.src.Get, h=s.src.h, save=s.src.save)
    work = Path(tempfile.gettempdir()) / "gbrc_verified_30"
    with patch.multiple(proof23, LOCK=LOCK, WORK=work, src=dst, seal=seal, trials=probe):
        proof23.fetch(e)


def build(root):
    print("verification", seal(), flush=True)
    old = bid27.read_data() | bid27.read_data("new_")
    local = SimpleNamespace(src=SimpleNamespace(read=lambda name: s.src.read(name, s.HERE)))
    with patch.object(bid27, "f", local):
        new = bid27.read_data()
    assert not old.keys() & new.keys()
    e = Environment()
    s.register()
    p = e.p
    grid = s.read("grid")
    z = grid[grid["mode"] == "quote"].set_index(["model", "rule", "period"])
    out = []
    for policy in ("reported", "first", "any"):
        for m, r, b in run(e, old, new, policy):
            for t in ("Nov+", "Nov", "Dec"):
                row = stats(b, *p.windows[t])
                if policy == "reported":
                    for k in ("ret", "dd", "exits", "fee25"):
                        np.testing.assert_allclose(row[k], z.at[(m, r, t), k], atol=1e-10, rtol=0)
                out.append(dict(model=m, rule=r, period=t, policy=policy, **row))
    result = s.src.save(root, "verified", out)
    ref = s.f.read("bid_results")
    for t in ref[(ref["mode"] == "quote") & ref.code.str.contains("fixed")].itertuples():
        m, _, _, r = t.code.split(".")
        x = result[
            (result.model == m)
            & (result.rule == r)
            & (result.period == "Nov+")
            & (result.policy == t.policy)
        ]
        assert len(x) == 1 and abs(x.ret.iloc[0] - t.ret) < 1e-10


if __name__ == "__main__":
    if "--fetch" in sys.argv:
        prepare()
    else:
        s.run(build)
