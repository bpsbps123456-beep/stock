"""Default daily state, prior-session warning, and time-available chart inputs."""
import numpy as np
import pandas as pd

from sources import BARS, ET, RAW, START, END, members


def calendar():
    cal = pd.read_csv(RAW / "xnys.csv", index_col=0, parse_dates=True)
    for k in ["open", "close"]:
        t = pd.to_datetime(cal[k], utc=True).dt.tz_convert(ET)
        cal[k] = t.dt.hour * 60 + t.dt.minute
    assert (cal.open == 570).all() and set(cal.close) == {780, 960}
    return cal


def after(c, first=10, second=20):
    """Daily close decides tomorrow. Either side of the band switches state, equality preserves it."""
    a = c.ewm(span=first, adjust=False).mean()
    b = c.ewm(span=second, adjust=False).mean()
    lower, upper = np.minimum(a, b), np.maximum(a, b)
    events = pd.Series(np.where(c < lower, 0., np.where(c > upper, 1., np.nan)), index=c.index)
    return events.ffill().fillna(1).astype(int), lower, upper


def rma(x, n):
    # TradingView's Wilder average starts with the arithmetic mean of the first n changes.
    seed = x.copy()
    seed.iloc[:n] = np.nan
    seed.iloc[n] = x.iloc[1:n + 1].mean()
    return seed.ewm(alpha=1/n, adjust=False).mean()


def zone(c):
    n = 20
    lc = np.log(c)
    k = np.sqrt((n-1) * (2*n-1) / (6*n))
    z = (lc - lc.rolling(n).mean()) / (lc.diff().rolling(n).std(ddof=1) * k)
    up = rma(c.diff().clip(lower=0), 14)
    down = rma(-c.diff().clip(upper=0), 14)
    rs = 100 * up / (up + down)
    v = np.select([rs >= 70, rs <= 30, z >= .5, z <= -.5], [2, -2, 1, -1], default=0)
    return pd.Series(v, index=c.index).where((np.arange(len(c)) >= 129) & z.notna() & rs.notna())


def day_frame(sym, group, x, cal):
    z = x.set_index("date").sort_index().copy()
    assert not z.index.has_duplicates and z.index.is_monotonic_increasing
    assert z.loc[START:].index.equals(cal.loc[START:END].index), sym
    assert z.loc[:'2025-12-31'].shape[0] >= 130, sym
    assert (z.l > 0).all() and (z.l <= z[["o", "c"]].min(axis=1) + 1e-7).all(), sym
    assert (z.h >= z[["o", "c"]].max(axis=1) - 1e-7).all(), sym
    z["sym"], z["group"] = sym, group
    z["after"], lower, upper = after(z.c)
    z["pos"] = z.after.shift(fill_value=1)
    z["first_prev"] = z.pos.shift(fill_value=1)
    z["red"], z["green"] = lower.shift(), upper.shift()
    z["single"] = after(z.c, 20, 20)[0].shift(fill_value=1)
    z["zone"] = zone(z.c).shift()
    # Today vs yesterday EMA thresholds agree for the unpadded band only.
    event = np.where(z.c < z.red, 0, np.where(z.c > z.green, 1, z.pos))
    assert (event[1:] == z.after.to_numpy()[1:]).all(), sym
    return z


def regular(raw, cal):
    b = raw.sort_index().copy()
    assert not b.index.has_duplicates and b.index.tz is not None
    clock = b.index.tz_convert(ET)
    b["date"] = clock.tz_localize(None).normalize()
    b["minute"] = clock.hour * 60 + clock.minute
    b["end"] = b.date.map(cal.close)
    b = b.loc[(b.minute >= 570) & (b.minute < b.end)]
    assert (b.minute % 5 == 0).all()
    assert (b.Low > 0).all() and (b.Open > 0).all()
    return b


def cash_intraday(z, b):
    """Rebuild the 09:30 anchored 40m EMA. The last normal slot is 30m, half days end at 13:00."""
    slot = (b.minute - 570) // 40
    closes = b.groupby(["date", slot], sort=True).Close.last()
    line = closes.ewm(span=100, adjust=False).mean().groupby(level=0).last()
    # A missing final print does not justify using a later day's price.
    z["orange"] = line.reindex(z.index).ffill().shift()
    d = b.groupby("date")
    z["first5"] = d.Open.first()
    z["end5"] = d.Close.last()
    z["bars5"] = d.size()
    z["end_ok"] = (d.minute.last() + 5 == d.end.last()).reindex(z.index, fill_value=False)
    z["start_ok"] = d.minute.first().eq(570).reindex(z.index, fill_value=False)
    z["prev_end_ok"] = z.end_ok.shift(fill_value=False)
    for minute in (575, 595):
        z[f"p{minute}"] = b.loc[b.minute == minute].set_index("date").Open
    for key in ("orange", "red"):
        touch = b.Low <= b.date.map(z[key])
        at = b.loc[touch].groupby("date").minute.first()
        z["hit_" + key] = at
    z["hit_daily"] = z.l.le(z.orange)
    z["enabled"] = z.pos.eq(1) & (z.orange > z.red)
    z["warn"] = z.enabled & z.hit_orange.notna()
    z["red_hit"] = z.hit_red.notna()
    z["before_red"] = z.warn & (~z.red_hit | (z.hit_orange < z.hit_red))
    # A one-session pause assessed only as an incremental control. Consecutive warnings extend the pause.
    z["pause"] = z.pos * (~z.warn.shift(fill_value=False)).astype(int)
    return z


def future(z):
    """Labels only. They never enter trading decisions. Five-day windows stop at the sample end."""
    z["out"] = (z.pos == 1) & (z.after == 0)
    z["back"] = (z.pos == 0) & (z.after == 1)
    z["out0to4"] = z.out.rolling(5).max().shift(-4)
    z["out1to5"] = z.out.rolling(5).max().shift(-5)
    z["next5"] = z.c.shift(-5) / z.o.shift(-1) - 1
    z["low5"] = z.l.rolling(5).min().shift(-5) / z.o.shift(-1) - 1
    z["next1"] = z.o.shift(-2) / z.o.shift(-1) - 1
    return z


def build(use_intraday=True):
    cal = calendar()
    daily = pd.read_parquet(RAW / "daily.parquet")
    groups = members()
    rows = []
    for sym, x in daily.groupby("sym"):
        z = day_frame(sym, groups.loc[sym], x, cal)
        if use_intraday:
            z = cash_intraday(z, regular(pd.read_parquet(BARS / (sym + ".parquet")), cal))
            assert z.loc[START:, ["orange", "bars5"]].notna().all().all(), sym
        rows.append(future(z).loc[START:END].reset_index())
    d = pd.concat(rows, ignore_index=True)
    assert set(d.sym) == set(groups.index)
    return d
