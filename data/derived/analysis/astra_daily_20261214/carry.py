"""Grade only the reference entry that was open when the separate session ended."""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from market import HERE, MIN, INF, extend, kst, read, save, seal, write_json, extra_bars
from rules import Engine, BASE
from stops import STOPS, pair
from holdout import LAST, get_tape
from carry_lock import TIMES, LABELS, START, FROZEN, register_carry, state
from audit import scan
from gbrc import manifest

OUT = HERE / "carry_results.json"


def source(i):
    label = LABELS[i]
    return HERE / ("carry_prices_" + label + ".csv"), HERE / ("carry_" + label + "_manifest.json")


def next_chunk(i):
    """Call only when the specified block has ended. Never fetch the same block twice."""
    a = TIMES[i - 1] if i else START
    b = TIMES[i]
    p, lock = source(i)
    if lock.exists():
        manifest.verify(lock)
        return
    if i:
        last = replay()
        assert last["stage"] == LABELS[i - 1] and not last["done"]
    if pd.Timestamp.now(tz="UTC").value < b:
        raise ValueError("Price block has not ended")
    if not p.exists():
        data = extra_bars(a, b)
        assert len(data) and data.t.max() >= b - 3 * MIN and data.t.min() <= a + 3 * MIN
        save(data, p.name)
    z = read(p.name)
    assert z.t.between(a, b - MIN).all() and z.t.is_monotonic_increasing and z.t.is_unique
    seal(
        lock,
        [source(i - 1)[1] if i else FROZEN, p],
        "SOXS SIP split-adjusted minutes in KST ["
        + kst(a)
        + ", "
        + kst(b)
        + ") for one position only.",
    )


def load_data():
    dfs, paths = [], []
    for i, until in enumerate(TIMES):
        p, lock = source(i)
        if not lock.is_file():
            assert not any(source(j)[1].is_file() for j in range(i + 1, len(TIMES)))
            break
        parent = source(i - 1)[1] if i else FROZEN
        doc = manifest.verify(lock)
        assert {r["path"].split("/")[-1] for r in doc["files"]} == {parent.name, p.name}
        assert pd.Timestamp(doc["created_at"]).value >= until
        z = read(p.name)
        a = TIMES[i - 1] if i else START
        assert z.t.between(a, until - MIN).all()
        paths.append(dict(name=lock.name, hash=manifest.sha12(doc), n=len(z), until=kst(until)))
        dfs.append(z)
    if not dfs:
        raise ValueError("No post-cut prices collected yet")
    data = pd.concat(dfs, ignore_index=True)
    assert data.t.is_monotonic_increasing and data.t.is_unique
    return data, paths


def augmented(m, data):
    # Exchange calendar already verified in the first study through Friday.
    z = extend(m, data)
    idx = z.opens.searchsorted(data.t, "right") - 1
    z.rth[m.n :] = (idx >= 0) & (data.t.to_numpy() < z.closes[idx])
    z.auction[m.n :] = np.isin(data.t, z.closes)
    return z


def recovery(m, start, end, original, at):
    """A touch and a close are distinct. Adverse-first for an ambiguous stop bar."""
    touch = close = ""
    for i in range(m.t.searchsorted(start), m.t.searchsorted(end)):
        if m.t[i] >= original.exit:
            break
        if not touch and m.o[i] >= at:
            touch = kst(m.t[i])
        if original.why == "stop" and m.ends[i] == original.exit:
            break
        if not touch and m.h[i] >= at:
            touch = kst(m.ends[i])
        if not close and m.c[i] >= at and (m.ends[i] < original.exit or original.why == "opposite"):
            close = kst(m.ends[i])
        if touch and close:
            break
    if not touch and original.exit <= end and original.sold >= at:
        touch = kst(original.exit)
    return touch, close


def grade(m, start, until, original, alert, before):
    """Use the same signal, price, ATR, target, clock and ordinary opposite-order rule."""
    z = Engine(m, peers=False, end=until)
    v = next(a for a in z.candidates(BASE) if a.t == original.plan)
    assert v.i == alert.i and v.risk == alert.risk
    assert m.t[v.i] == original.entry and m.o[v.i] == original.paid
    i = m.first_open(start)
    assert i >= 0 and m.t[i] < until
    data, trades = {}, {}
    for name, sl in STOPS.items():
        x = pair(z, v, sl)
        out, px, why = scan(z, v, sl)
        assert (out if out is not None else INF) == x.exit and x.why == why
        value = x.ret(m, until)
        assert abs((px / x.paid - 1) - value) < 1e-10
        if name in before:
            assert abs(value - before[name]) < 1e-10
        else:
            assert x.exit > start
        data[name] = dict(price=float(px), when=kst(x.exit), reason=why, ret=float(value))
        trades[name] = x
    idx = min(i, m.n - 1)
    data["early"] = dict(
        price=float(m.o[idx]),
        when=kst(m.t[idx]),
        reason="next_open",
        ret=float(m.o[idx] / original.paid - 1),
    )
    base = trades["base"]
    touch, close = recovery(m, start, until, base, original.paid)
    paths_complete = all(q.exit <= until for q in trades.values())
    return dict(
        when=kst(until),
        entry=kst(original.entry),
        paid=float(original.paid),
        earliest=kst(m.t[i]),
        first_touch=touch,
        first_close=close,
        variants=data,
        edge_vs_open=data["base"]["ret"] - data["early"]["ret"],
        edge_vs_tight=data["base"]["ret"] - data["tight"]["ret"],
        closed=bool(paths_complete),
    )


def replay():
    pred = register_carry()
    old = get_tape(True)
    x, v, packet = state(old)
    assert pred["packet"] == packet and pred["paid"] == x.paid and pred["entry"] == x.entry
    assert pred["atr"] == v.risk
    first = read("extra_pairs.csv").iloc[0]
    assert first.tight_exit < LAST
    data, paths = load_data()
    z = augmented(old, data)
    stage = len(paths) - 1
    limit = TIMES[stage]
    rec = grade(z, START, limit, x, v, {"tight": first.tight})
    if rec["variants"]["base"]["reason"] != "open":
        assert bool(rec["first_touch"]) or rec["variants"]["base"]["ret"] < 0
    return dict(
        **rec,
        stage=LABELS[stage],
        inputs=paths,
        done=bool(rec["closed"] or limit == TIMES[-1]),
        chat=pred["chat"]["action"],
        gemma=pred["gemma"]["action"],
    )


def verify_results():
    if not source(0)[1].exists():
        return {"recorded": True, "graded": False}
    y = replay()
    assert json.loads(OUT.read_bytes()) == y
    return dict(
        recorded=True,
        stage=y["stage"],
        graded=y["done"],
        closed=y["closed"],
        bars=sum(chunk["n"] for chunk in y["inputs"]),
    )


if __name__ == "__main__":
    register_carry()
    if len(sys.argv) == 2:
        next_chunk(LABELS.index(sys.argv[-1]))
    result = replay()
    write_json(result, OUT.name)
    print(json.dumps(result, ensure_ascii=False, indent=1))
