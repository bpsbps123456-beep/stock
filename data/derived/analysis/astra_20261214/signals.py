"""Long-only port of the scoring part of roan-maverick's Pine (see LICENSE.astra)."""

import numpy as np
import pandas as pd


def rma(s, n):
    z = s.dropna()
    if len(z) < n:
        return s * np.nan
    seed = z.iloc[n - 1 :].copy()
    seed.iloc[0] = z.iloc[:n].mean()
    return seed.ewm(alpha=1 / n, adjust=False).mean().reindex(s.index)


def features(b, scale=1, warm=None, *, details=False):
    """Index by completed bar. bias refers to the preceding completed HTF candle."""
    o, h, low, c, v = [b[k] for k in "ohlcv"]

    def length(n):
        return max(2, int(n * scale + 0.5))

    def ema(s, n):
        return s.ewm(span=length(n), adjust=False).mean()

    ext = c if warm is None else pd.concat([warm.dropna(), c], ignore_index=True)
    f, m, s = [pd.Series(ema(ext, n).values[-len(c) :], index=c.index) for n in (20, 50, 200)]
    macd = ema(ext, 12) - ema(ext, 26)
    hist = pd.Series((macd - ema(macd, 9)).values[-len(c) :], index=c.index)
    n = length(14)
    tr = pd.concat([h - low, (h - c.shift()).abs(), (low - c.shift()).abs()], axis=1).max(axis=1)
    atr = rma(tr, n)
    up, dn = h.diff(), -low.diff()
    plus = rma(up.where((up > dn) & (up > 0), 0).where(up.notna()), n)
    minus = rma(dn.where((dn > up) & (dn > 0), 0).where(dn.notna()), n)
    adx = rma(100 * (plus - minus).abs() / (plus + minus).replace(0, 1), n)
    gain, loss = rma(c.diff().clip(lower=0), n), rma((-c.diff()).clip(lower=0), n)
    rsi = 100 * gain / (gain + loss)
    rv = v / v.rolling(length(20)).mean()
    look = length(100)
    rank = (atr.rolling(look + 1).rank(method="max") - 1) * 100 / look
    res = pd.DataFrame(
        dict(
            close=c,
            atr=atr,
            rv=rv,
            bias=b.bias,
            rank=rank,
            cross=(c > f) & (c.shift() <= f.shift()),
            below=c < f,
            breakout=c > h.shift(),
        ),
        index=c.index,
    )
    if details:
        res = res.assign(fast=f, mid=m, slow=s, rsi=rsi, adx=adx, hist=hist)
    for direction, key in [(1, "long"), (-1, "short")]:
        trend = (
            7 * ((f - m) * direction > 0)
            + 7 * ((m - s) * direction > 0)
            + 6 * ((c - f) * direction > 0)
        )
        momentum = 10 * ((rsi - 50) * direction > 0) - 6 * ((rsi - 50) * direction >= 25)
        momentum += 5 * (hist * direction > 0) + 5 * (hist.diff() * direction > 0)
        strength = (10 + 10 * (adx >= 20)) * ((plus - minus) * direction > 0)
        volume = (6 + 6 * (rv >= 1) + 8 * (rv >= 1.5)) * ((c - o) * direction > 0)
        htf = 10 + 10 * b.bias * direction
        parts = [trend, momentum, strength, volume, htf]
        res[key] = sum(parts)
        if details:
            for label, part in zip(("trend", "momentum", "strength", "volume", "htf"), parts):
                res[key + "_" + label] = part
        contrary = ((c - s) * direction < 0) & (s.diff(length(5)) * direction < 0) & (adx >= 20)
        res[key + "_ok"] = ~contrary & (rank < 90)
    return res


def signals(z, rule):
    if rule == "ema":
        return z.cross, z.below
    threshold = int(rule[:2])

    def crossed(side):
        return (z[side] >= threshold) & (z[side].shift() < threshold) & z[side + "_ok"]

    buy, sell = crossed("long"), crossed("short")
    if rule.endswith("up"):
        buy &= z.bias > 0
    if rule.endswith("high"):
        buy &= z.breakout
    return buy & ~sell, sell & ~buy


def protection(open_price, high, low, stop, goal, buffer=0):
    """Stop takes priority for unresolved same-bar touches. A gap is not filled at a stale stop."""
    if open_price <= stop:
        return open_price, "stop"
    if open_price >= goal * (1 + buffer):
        return open_price, "target"
    if low <= stop:
        return stop, "stop"
    if high >= goal * (1 + buffer):
        return goal, "target"
    return None
