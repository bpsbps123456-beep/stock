"""Align each trading date with its own overnight session. No price carry across days."""

from dataclasses import dataclass
import json
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from capture import D, SRC, DAY, PRE, REG, TIMES, LOCK, feed_for, minute, manifest
from context_data import PATH
from fill_data import ADDED, SUMMER, STAMP
from desk.accel_early import early_share, early_cut

NY = ZoneInfo("America/New_York")
KST = ZoneInfo("Asia/Seoul")
CLOCKS = DAY + PRE + ("OPEN",) + REG[1:]
ZONES = {
    "D1": DAY[:4],
    "D2": DAY[4:],
    "P1": PRE[:5],
    "P2": PRE[5:8],
    "P3": PRE[8:12],
    "P4": PRE[12:],
    "R1": REG[1:5],
    "R2": REG[5:],
}
assert sum(ZONES.values(), ()) == tuple(c for c in CLOCKS if c != "OPEN")


def kst(day, clock):
    open_at = pd.Timestamp(day + " 09:30", tz=NY)
    stamp = open_at + pd.Timedelta(minutes=minute("0930" if clock == "OPEN" else clock))
    return stamp.tz_convert(KST)


def split_factor(day, name):
    # Corporate action published 2026-11-19, 8:1 on 11/20. Use only for unit conversion.
    return np.where((np.asarray(name) == "SNDK") & (np.asarray(day) < "2026-11-20"), 8.0, 1.0)


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def output(df, name, index=False):
    data = df.to_csv(index=index, lineterminator="\n", float_format="%.11g").encode()
    assert len(data) < 10_000_000
    (D / (name + ".csv")).write_bytes(data)


def index(a, old=False):
    return pd.MultiIndex.from_arrays([a.exit if old else a.e, a.ticker], names=["e", "ticker"])


def aligned(t, a, old=False):
    return t.reindex(index(a, old)).set_axis(a.index)


def read_inputs(books=True):
    manifest.verify(SRC / "flow23/inputs_manifest.json")
    manifest.verify(SRC / "flow23/feed/inputs_manifest.json")
    manifest.verify(PATH)
    if books:
        manifest.verify(LOCK)
    a = read(SRC / "input.csv")
    a = a[a["rank"] <= 3].copy().reset_index(drop=True)
    a = a.merge(read(D / "context.csv"), on=["e", "ticker"], validate="one_to_one")
    a = a.merge(
        read(SRC / "flow23/feed/checked.csv")[["e", "ticker", "score_pp", "issue", "forecast"]],
        on=["e", "ticker"],
        how="left",
        validate="one_to_one",
    )
    assert (a.t < a.e).all() and (a.e < a.exit).all() and len(a) == 369
    assert (a["rank"].to_numpy().reshape(-1, 3) == [1, 2, 3]).all()
    assert a.e.is_monotonic_increasing and a.groupby("e").size().eq(3).all()
    assert a.forecast.notna().sum() == 246
    a["t1"] = np.expm1(a.ret1).map(early_share)
    a["cut"] = np.where(a.e.map(lambda s: early_cut(s).minute) == 55, a.c25, a.c30)
    t = read(D / "trades.csv")
    t["factor"] = split_factor(t.e, t.ticker)
    for col in ("open", "close"):
        t[col] /= t.factor
    assert not t.duplicated(["e", "ticker", "m"]).any() and t.volume.gt(0).all()
    op, cl = (t.pivot(index=["e", "ticker"], columns="m", values=c) for c in ("open", "close"))
    for old, col in [(False, "open"), (True, "next")]:
        raw = aligned(op, a, old).loc[:, 0:1].bfill(axis=1)[0]
        assert np.isfinite(raw).all()
        np.testing.assert_allclose(raw, a[col], atol=0.00501, rtol=0)
    for m in (5, 15, 23, 25, 30):
        actual = aligned(cl, a).loc[:, 0 : m - 1].ffill(axis=1)[m - 1]
        np.testing.assert_allclose(actual, a[f"c{m}"], atol=0.00501, rtol=0)
    return a, op, cl


def quotes(path=D / "quotes.csv", clocks=TIMES):
    q = pd.read_csv(path, dtype={"clock": str}, float_precision="round_trip")
    assert set(q.clock) == set(clocks)
    assert not q.duplicated(["e", "ticker", "clock"]).any()
    assert q.feed.eq([feed_for(d, t) for d, t in zip(q.e, q.clock)]).all()
    off = q.clock.map(minute)
    start = pd.to_datetime(q.e + " 09:30").dt.tz_localize(NY).dt.tz_convert("UTC") + pd.to_timedelta(
        off, unit="m"
    )
    for i in ("1", "2"):
        stamp = pd.to_datetime(q["time" + i], utc=True, format="ISO8601")
        delta = (stamp - start).dt.total_seconds()
        assert (delta.isna() | ((delta >= 0) & (delta < int(i) * np.where(off >= 0, 2, 10)))).all()
        bid, ask = "bid" + i, "ask" + i
        q[[bid, ask]] = q[[bid, ask]].div(split_factor(q.e, q.ticker), axis=0)
        valid = (q[ask] >= q[bid]) & (q[bid] > 0) & (q["bs" + i] > 0) & (q["as" + i] > 0) & stamp.notna()
        q["mid" + i] = (0.5 * (q[ask] + q[bid])).where(valid)
        q["gap" + i] = (q[ask] - q[bid]) / q["mid" + i]
        q["age" + i] = int(i) * np.where(off >= 0, 2, 10) - delta
    return q.set_index(["e", "ticker", "clock"]).sort_index()


@dataclass
class Book:
    """A row of independent observations per trade and time. x is entry day, y exit day."""

    a: pd.DataFrame
    x: dict
    y: dict
    ready: dict
    ready_next: dict
    op: pd.DataFrame
    old_op: pd.DataFrame
    close: pd.DataFrame


def book(a, op, cl, q):
    manifest.verify(STAMP)
    delayed = quotes(D / "additional.csv", ADDED + (SUMMER,))
    q = pd.concat([q, delayed]).sort_index()
    last = json.loads((D / "last_lock.json").read_text(encoding="utf8"))
    a = a[a["rank"] == 1].reset_index(drop=True)
    assert a.exit.iloc[:-1].tolist() == a.e.iloc[1:].tolist()
    assert last["entry_date"] == a.exit.iloc[-1] and last["decision_date"] == a.e.iloc[-1]
    x, y, ready, ready_next = {}, {}, {}, {}
    for c in TIMES + ADDED + (SUMMER,):
        frame = q.xs(c, level="clock")
        x[c] = aligned(frame, a)
        if c == SUMMER:
            assert x[c].feed.notna().equals(a.e.lt("2026-11-02"))
            continue
        assert x[c].feed.notna().all()
        if minute(c) <= 0:
            y[c] = aligned(frame, a, True)
            assert y[c].feed.notna().all()
        at = pd.DatetimeIndex([kst(day, c) for day in a.e])
        assert (at.hour >= 8).all() and (at.hour <= 23).all()
        ready[c] = np.array(
            [
                s >= pd.Timestamp(stamp) if pd.notna(stamp) else s > pd.Timestamp(t + " 20:16", tz=NY)
                for s, stamp, t in zip(at, a.locked, a.t)
            ]
        )
        ready_next[c] = np.r_[ready[c][1:], kst(last["entry_date"], c) >= pd.Timestamp(last["locked_at"])]
    return Book(a, x, y, ready, ready_next, aligned(op, a), aligned(op, a, True), aligned(cl, a))
