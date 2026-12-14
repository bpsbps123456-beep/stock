"""Compress the ordered quote stream into reproducible first-passage observations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from capture31 import NS, END, HERE, LOCK, PREV, ROOT, TEMP, s

LAGS = (5, 15, 30)
MANUAL = (60, 120, 180)
CUTS = {f"p{k}": k / 1e4 for k in range(50, 301, 50)}
VOL = {f"v{k}": k / 100 for k in (15, 25, 35, 50, 75, 100)}
ANCHORS = ("O", "C", "H")
BASIS = tuple(a + b for a in ANCHORS for b in (*CUTS, *VOL))
FEATURES = ("coverage", "books", "hits")
assert len(set(BASIS)) == 36


def pct(code, risk):
    return VOL[code] * risk if code in VOL else CUTS[code]


def read(label):
    return s.src.read(label, HERE)


def seal(create=False):
    if not create and not LOCK.exists():
        raise FileNotFoundError(LOCK)
    assert s.seal() == "abfdbf488087"
    items = {ROOT / x["path"] for x in s.src.manifest.verify(s.LOCK)["files"]}
    items.update([s.LOCK, PREV / "study30.py", PREV / "grid.csv", PREV / "daily_open.csv"])
    items.update(HERE / n for n in ("BRIEF.md", "capture31.py", "signals31.py"))
    items.update(HERE / (n + ".csv") for n in FEATURES)
    return s.src.h.seal(
        LOCK,
        items,
        "Generation 31. US SIP first trades, one-minute bars, "
        "first qualifying two-sided quotes and fixed daily model inputs.",
    )


def unpack(arr):
    # Prices are in ten-thousandths of a dollar, times in nanoseconds after 09:30 ET.
    assert arr.ndim == 2 and arr.shape[1] == 3 and (np.diff(arr[:, 0]) >= 0).all()
    ok = arr[(arr[:, 1] > 0) & (arr[:, 2] >= arr[:, 1])]
    return ok.T


def first_at(q, ns):
    when, bid, ask = q
    ix = int(when.searchsorted(ns))
    assert ix < len(when), ("no two-sided quote", ns)
    return int(when[ix]), bid[ix] / 1e4, ask[ix] / 1e4


def delayed_check(when, ask, index, seconds, limit):
    # Observe the *first* valid ask when the decision delay expires. No later retries.
    k = int(when.searchsorted(when[index] + seconds * NS))
    if k >= len(when) or when[k] >= END:
        return 0
    return int(ask[k] <= limit * 100)


def first_hit(when, ask, limit, start):
    """Require a full cent of penetration, even for subpenny quotes."""
    k = np.flatnonzero((ask <= (limit - 1) * 100) & (when >= start) & (when < END))
    if not len(k):
        return None
    m = int(k[0])
    cents = int(limit if np.isscalar(limit) else limit[m])
    assert 0 < ask[m] < cents * 100
    return dict(
        ns=int(when[m]),
        limit=cents / 100,
        ask=ask[m] / 1e4,
        slow5=delayed_check(when, ask, m, 5, cents),
        slow15=delayed_check(when, ask, m, 15, cents),
    )


def barriers(q, printed, opening, prior, risk):
    t, bid, ask = q
    a = int(t.searchsorted(printed))
    b = int(t.searchsorted(END))
    t, bid, ask = t[a:b], bid[a:b], ask[a:b]
    assert len(t) and 0 < opening and 0 < prior and 0 < risk < 1
    # Strictly earlier timestamps, not the same quote or another event with the same stamp.
    prev = np.r_[0, np.maximum.accumulate(bid)][np.searchsorted(t, t, "left")] / 1e4
    for key in BASIS:
        factor = 1 - pct(key[1:], risk)
        ref = {"O": opening, "C": prior, "H": prev}[key[0]]
        cents = np.floor(ref * (factor * 100) + 1e-9).astype(np.int64)
        yield key, t, ask, cents


def session(day, df, capture):
    trades = json.loads((TEMP / (day + ".json")).read_bytes())
    bars = json.loads(str(capture["_bars"]))
    # Conservative common wait across the union of the day's candidates. Know all
    # first minute bars and all immediate quotes before spending discretionary cash.
    first_close = int(df["first"].max() + 1) * 60 * NS
    valid = {sym: unpack(capture[sym]) for sym in df.sym}
    snapshots, activations = {}, {}
    for lag in MANUAL:
        cut = max(lag * NS, first_close)
        snapshots[lag] = {sym: first_at(q, cut) for sym, q in valid.items()}
        activations[lag] = max(v[0] for v in snapshots[lag].values()) + 1
        assert activations[lag] < END
    coverage, books, hits = [], [], []
    for r in df.itertuples(index=False):
        arr = capture[r.sym]
        ctx = dict(i=r.i, j=r.j)
        q = valid[r.sym]
        bar_ns, bar_cond, bar_px, printed, cond, seen = trades.get(r.sym, (-1, "seller", 0.0) * 2)
        mins = [z for z in bars.get(r.sym, []) if 0 <= z[0] < 10]
        lo = min((z[3] for z in mins), default=0.0)
        digest = hashlib.sha256(arr.astype("<i8").tobytes())
        digest.update(json.dumps([trades.get(r.sym), bars.get(r.sym)]).encode())
        coverage.append(
            dict(
                **r._asdict(),
                bar_ns=bar_ns,
                bar_cond=bar_cond,
                bar_px=bar_px,
                printed=printed,
                cond=cond,
                regular=seen,
                ticks=len(arr),
                valid=len(q[0]),
                mins=len(mins),
                low=lo,
                sha256=digest.hexdigest(),
            )
        )
        if r.buy:
            assert 0 <= bar_ns <= printed < END and seen > 0
            assert len(mins) and mins[0][0] == r.first and 0 < lo <= r.opening
            ten, _, ten_ask = first_at(q, END)
            assert END <= ten < END + 60 * NS
        else:
            ten = ten_ask = 0
        starts = {}
        for lag in (*LAGS, *MANUAL):
            if lag in MANUAL:
                tick, bid, ask = snapshots[lag][r.sym]
                start = max(activations[lag], printed + 1)
            elif r.buy:
                tick, bid, ask = 0, r.auction, r.auction
                start = printed + lag * NS
            else:
                continue
            starts[lag] = start
            books.append(
                dict(**ctx, lag=lag, tick=tick, bid=bid, ask=ask, start=start, ten=ten, ten_ask=ten_ask)
            )
        if r.buy:
            assert abs(bar_px - r.opening) < 1e-7 and bar_ns // (60 * NS) == r.first
            for key, t, ask, cents in barriers(q, printed, seen, r.prior, r.risk):
                for lag, start in starts.items():
                    row = first_hit(t, ask, cents, start)
                    if row is not None:
                        hits.append(dict(**ctx, lag=lag, key=key, **row))
            # Fixed diagnostic only. Use the first completed minute bar at the manual clocks.
            cents = int(np.floor(r.opening * 99 + 1e-9))
            for lag in MANUAL:
                row = first_hit(q[0], q[2], cents, starts[lag])
                if row is not None:
                    hits.append(dict(**ctx, lag=lag, key="Mp100", **row))
    return coverage, books, hits


def build(out):
    frame = pd.read_csv(TEMP / "watch.csv", float_precision="round_trip")
    data = ([], [], [])
    for day, df in frame.groupby("day"):
        with np.load(TEMP / (day + ".npz")) as batch:
            for store, vals in zip(data, session(day, df, batch), strict=True):
                store.extend(vals)
    for label, vals in zip(FEATURES, data, strict=True):
        s.src.save(out, label, vals)
        print(label, len(vals), flush=True)


def run(builder, *, inputs=False):
    if not __debug__:
        raise RuntimeError("Assertions required")
    write = "--write" in sys.argv
    if not inputs or LOCK.exists():
        print("inputs", seal(), flush=True)
    with TemporaryDirectory(prefix="gbrc_open31_") as d:
        root = Path(d)
        builder(root)
        files = sorted(root.iterdir())
        assert files
        for f in files:
            assert f.stat().st_size < 10_000_000
            path = HERE / f.name
            if write and (not inputs or not LOCK.exists()):
                path.write_bytes(f.read_bytes())
            else:
                assert path.read_bytes() == f.read_bytes(), path.name
    print("Saved" if write else "Identical", len(files), flush=True)
    if inputs:
        print("inputs", seal(write))


if __name__ == "__main__":
    run(build, inputs=True)
