"""Recreate the frozen F23 and vary only the time at which a decision is possible."""

from dataclasses import dataclass

import numpy as np

from prices import SRC, aligned, read
from desk.accel_flow import features, ridge

START = 41
WINDOWS = (5, 10, 15, 20, 23, 25, 27)
STRIKE = (5, 10, 15, 20, 24, 25, 27, 29)


def at_open(ops, n):
    """At most one minute late, never backdate an intended fill."""
    return ops.loc[:, n : min(29, n + 1)].bfill(axis=1)[n].to_numpy()


def label(a, ops, n):
    p = at_open(ops, n + 1)
    if n == 23:
        np.testing.assert_allclose(p, a.o24, atol=0.00501, rtol=0)
        p = a.o24.to_numpy()
    return (p - a["next"].to_numpy()) / a.open.to_numpy()


def feature_pair(a, closes, n):
    # The daily inputs all precede this session. No 09:25 value in a 09:35 signal.
    fixed = features(a)
    saved = read(SRC / "flow23/feed/prepared.csv").set_index(["e", "ticker"])
    replay = aligned(saved, a).copy()
    replay["c15"] = a.iex15
    replay["c23"] = a[f"iex{n}"]
    actual = features(replay)
    actual.loc[replay.issue.notna(), :] = np.nan
    if n <= 20:
        cols = ["rank", "acc", "day", "prev", "vol", "volume", "clv", "jump"]
        marks = (1, (n + 1) // 2, n)
        delayed = [closes[k - 1] for k in marks]
        now = [a[f"iex{k}"] for k in marks]

        def vector(source, x, y, z):
            return source[cols].assign(first=x / a.prev - 1, middle=y / x - 1, last=z / y - 1).to_numpy()

        return vector(fixed, *delayed), vector(actual, *now)
    if n != 23:
        fixed = fixed.assign(last=closes[n - 1] / a.c15 - 1)
    # Actual desk input replay uses the strictly checked daily/pre-open set.
    return fixed.to_numpy(), actual.to_numpy()


def predict(a, op, cl, windows=WINDOWS):
    ops, closes = aligned(op, a), aligned(cl, a)
    rows = a[["t", "e", "ticker", "rank", "exit"]].copy()
    for n in windows:
        x, z = feature_pair(a, closes, n)
        y = label(a, ops, n)
        raw = np.full(len(a), np.nan)
        actual = raw.copy()
        for j in range(START, len(a) // 3):
            cut = (j - 1) * 3
            train = slice(0, cut)
            new = slice(j * 3, (j + 1) * 3)
            assert a.exit.iloc[cut - 1] <= a.t.iloc[j * 3] < a.exit.iloc[cut]
            use = np.isfinite(x[train]).all(axis=1) & np.isfinite(y[train])
            model = ridge(x[train][use], y[train][use])
            raw[new] = model.predict(x[new])
            actual[new] = model.predict(z[new])
        if n == 23:
            np.testing.assert_allclose(raw, a.forecast, atol=5.2e-11, rtol=0, equal_nan=True)
            np.testing.assert_allclose(actual, a.score_pp / 100, atol=1e-8, rtol=0, equal_nan=True)
        rows[f"F{n}"] = raw
        rows[f"J{n}"] = actual
    return rows


@dataclass
class Sale:
    fraction: np.ndarray
    price: np.ndarray
    earliest: int
    fallback: np.ndarray


def exits(a, ops, signals, live=False, auction=None):
    """When there is no signal do not impute trades based on a future bar."""
    zero = np.zeros(len(a))
    one = np.ones(len(a))
    none = np.zeros(len(a), dtype=bool)
    part = a.t1.to_numpy()
    tp = a.cut.to_numpy()
    if auction:
        # The T1 instant is 09:55 in winter and 10:00 in summer.
        winter = a.e.ge("2026-11-02").to_numpy()
        tp = np.where(winter, auction(25, tp), auction(30, tp))
        part = np.where(np.isfinite(tp), part, 0.0)
        tp = np.where(np.isfinite(tp), tp, a.cut)
    out = {"T1": Sale(part, tp, 25, none), "HOLD": Sale(zero, tp, 1440, none)}

    def at(k):
        raw = at_open(ops, k)
        if k == 24:
            raw = a.o24.to_numpy()
        return auction(k, raw) if auction else raw

    for k in STRIKE:
        px = at(k)
        ok = np.isfinite(px)
        out[f"X{k}"] = Sale(np.where(ok, one, zero), np.where(ok, px, tp), k, ~ok)
    for n, k in [(m, m + 1) for m in WINDOWS] + [(23, 25), (23, 27), (23, 29)]:
        p = signals[("J" if live else "F") + str(n)].to_numpy()
        px = at(k)
        unready = ~np.isfinite(p)
        missed = (p > 0) & ~np.isfinite(px)
        warm = signals.e.lt("2026-08-28").to_numpy()
        fallback = unready & ((n <= 23) | warm)
        # An unavailable price at the intended execution instant cannot trigger a retroactive order.
        early = np.where(fallback, part, np.where((p > 0) & ~missed, one, zero))
        key = f"F{n}" if k == n + 1 else f"F{n}at{k}"
        out[key] = Sale(
            early,
            np.where(fallback | missed | ~np.isfinite(px), tp, px),
            min(k, 25),
            (unready | missed) & ~warm,
        )
    return out
