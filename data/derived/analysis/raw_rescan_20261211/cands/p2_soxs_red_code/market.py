"""원 연구 5분봉을 보존하고 캐시의 1분봉으로 끝 구간을 잇는다."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parents[2]
ROOT = ANALYSIS.parents[2]
SOURCE = ANALYSIS / "red_run_short_20261207"
BASE = SOURCE / "cache"
MINUTE = ANALYSIS / "soxs_minute_run_20261211" / "cache"
DELTA = ANALYSIS / "soxs_early_low_hold_20261211" / "cache" / "m1_SOXS_delta.parquet"
sys.path.insert(0, str(SOURCE / "code"))
import engine as original  # noqa: E402

ET = original.ET
MIN = original.NS_MIN
P5 = 5 * MIN
HOUR = 60 * MIN
DAY = 24 * HOUR
DAYS, OPENS, CLOSES, ENDS = original.calendar()


def ns(value):
    return pd.Timestamp(value, tz=ET).value


ORIG_END = ns("2026-12-04 20:00")
R1_END = ns("2026-12-07 20:00")
SIGNAL_END = ns("2026-12-09 20:00")
EXEC_END = ns("2026-12-10 20:00")


def day_index(day):
    return int(np.searchsorted(DAYS, np.datetime64(day, "D")))


def kst_open(t):
    return ((t % DAY) >= 23 * HOUR) | ((t % DAY) < 15 * HOUR)


def inputs(candidate):
    paths = [BASE / f"{feed}_5Min.parquet" for feed in ("sip", "boats")]
    src = "SOXX" if candidate == "j1" else "SOXL"
    symbols = {src, "SOXS"}
    if candidate == "r1":
        paths += [BASE / f"{feed}_5Min_live.parquet" for feed in ("sip", "boats")]
        paths.append(BASE / "daily_yf.parquet")
        symbols.add("SOXX")
        paths.append(SOURCE / "results" / "verify5_reimpl.json")
    elif candidate in ("u4", "j1"):
        paths.append(SOURCE / "h2" / "verify3_repro_trades.csv")
    else:
        name = "E60flip4_C0" if candidate == "flip" else "Dead4b_C0"
        paths.append(SOURCE / "results" / f"report_trades_{name}.csv")
    if candidate != "r1":
        paths.append(SOURCE / "results" / "costs.json")
    return paths + [MINUTE / f"m1_{s}.parquet" for s in sorted(symbols)] + [DELTA]


@lru_cache(None)
def raw_native(live):
    suffixes = ("", "_live") if live else ("",)
    frames = [pd.read_parquet(BASE / f"{feed}_5Min{suffix}.parquet")
              for suffix in suffixes for feed in ("sip", "boats")]
    return pd.concat(frames, ignore_index=True).drop_duplicates(["symbol", "start"], keep="last")


@lru_cache(None)
def read_minutes(symbol):
    raw = pd.read_parquet(MINUTE / f"m1_{symbol}.parquet")
    if symbol == "SOXS":
        raw = pd.concat([raw, pd.read_parquet(DELTA)], ignore_index=True)
    if raw["start"].duplicated().any():
        raise ValueError(f"{symbol}: 중복 1분봉")
    return raw.sort_values("start")


@lru_cache(None)
def raw_five(symbol, pine, extended):
    end = R1_END if pine else ORIG_END
    raw = raw_native(pine)
    before = raw[(raw.symbol == symbol) & (raw.start < pd.Timestamp(end, tz="UTC"))]
    parts = [before.drop(columns="symbol")]
    if extended:
        minute = read_minutes(symbol)
        latest = EXEC_END if symbol == "SOXS" else SIGNAL_END
        t = pd.DatetimeIndex(minute.start).as_unit("ns").asi8
        tail = minute[(t >= end) & (t < latest)]
        five = (tail.groupby(tail.start.dt.floor("5min"))
                .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                     volume=("volume", "sum"), trades=("trades", "sum")).reset_index())
        parts.append(five)
    return pd.concat(parts, ignore_index=True).sort_values("start")


@lru_cache(None)
def base_five(symbol, pine, extended):
    raw = raw_five(symbol, pine, extended)
    t = pd.DatetimeIndex(raw.start).as_unit("ns")
    local = t.tz_convert(ET)
    day = (local + pd.Timedelta(hours=4)).normalize().tz_localize(None).values.astype("datetime64[D]")
    session = np.searchsorted(DAYS, day)
    valid = DAYS[session] == day
    t, local, session, raw = t.asi8[valid], local[valid], session[valid], raw[valid]
    wall = (local.hour * 60 + local.minute).to_numpy(np.int64)
    o, h, lo, c = (raw[key].to_numpy(float).copy() for key in ("open", "high", "low", "close"))
    fix = np.flatnonzero(wall == 240)
    fix = fix[fix > 0]
    o[fix] = c[fix - 1]
    if pine:
        stale = fix[t[fix] - t[fix - 1] > 8 * HOUR]
        o[stale] = c[stale]
    h[fix], lo[fix] = np.maximum(o[fix], c[fix]), np.minimum(o[fix], c[fix])
    phase = np.full(len(t), original.OVERNIGHT)
    phase[(wall >= 240) & (wall < 1200) & (t < OPENS[session])] = original.PRE
    phase[(t >= OPENS[session]) & (t < CLOSES[session])] = original.REGULAR
    phase[(wall >= 240) & (wall < 1200) & (t >= CLOSES[session])] = original.AFTER
    return dict(t=t, o=o, h=h, l=lo, c=c, sd=session, wall=wall, ph=phase)


@lru_cache(None)
def daily_premise(length, extended):
    daily = pd.read_parquet(BASE / "daily_yf.parquet")["SOXX"].dropna()
    native_days = np.array(daily.index, dtype="datetime64[D]")
    known = []
    for day in native_days:
        s = day_index(day)
        known.append(int(CLOSES[s]) if DAYS[s] == day else ns(f"{day} 16:00"))
    values = daily.to_numpy(float)
    if extended:
        soxx = read_minutes("SOXX")
        t = pd.DatetimeIndex(soxx.start).as_unit("ns").asi8
        adds = CLOSES[(CLOSES > known[-1]) & (CLOSES <= SIGNAL_END)]
        rows = np.searchsorted(t, adds, side="left") - 1
        if np.any(t[rows] < adds - 5 * MIN):
            raise ValueError("SOXX 확장 일봉 종가 자료 누락")
        values = np.r_[values, soxx.close.to_numpy()[rows]]
        known.extend(int(x) for x in adds)
    return np.asarray(known, np.int64), values < original.ema(values, length)


@lru_cache(None)
def buckets(symbol, size, pine, extended):
    b = base_five(symbol, pine, extended)
    if pine:
        starts = b["t"] - (b["wall"] % size) * MIN
        first = np.flatnonzero(np.r_[True, starts[1:] != starts[:-1]])
        end = starts[first] + size * MIN
    else:
        elapsed = (b["wall"] - 1200) % 1440
        key = b["sd"] * 100000 + elapsed // size
        first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        end = np.minimum(b["t"][first] + (size - elapsed[first] % size) * MIN, ENDS[b["sd"][first]])
    last = np.r_[first[1:] - 1, len(b["t"]) - 1]
    close = b["c"][last]
    run = original.run_length(close < b["o"][first])
    return dict(first=first, last=last, end=end, close=close, low=np.minimum.reduceat(b["l"], first), run=run)


@lru_cache(None)
def signal_times(candidate, size, count, window, extended):
    pine = candidate == "r1"
    symbol = "SOXX" if candidate == "j1" else "SOXL"
    b = buckets(symbol, size, pine, extended)
    close = b["close"]
    if candidate in ("j1", "dead"):
        source = base_five(symbol, pine, extended)
        feature_rows = np.flatnonzero(b["run"][:-1] == count - 1)
        features, times = [], []
        for i in feature_rows:
            j, k = b["first"][i + 1], b["last"][i + 1] + 1
            hit = np.flatnonzero(source["c"][j:k] < b["low"][i])
            if len(hit):
                features.append(i)
                times.append(source["t"][j + hit[0]] + P5)
        feature = np.asarray(features, dtype=int)
        t = np.asarray(times, dtype=np.int64)
    else:
        feature = np.flatnonzero(b["run"] == count)
        t = b["end"][feature]

    ok = np.ones(len(t), bool)
    if pine:
        known, premise = daily_premise(window, extended)
        i = np.searchsorted(known, t, side="right") - 1
        ok &= (i >= 0) & premise[np.maximum(i, 0)]
    elif candidate in ("j1", "flip"):
        ema60 = original.ema(close, 60)
        slope = pd.Series(ema60).diff(3)
        prev_max = slope.shift().rolling(window, min_periods=1).max().to_numpy()
        ok &= (slope.to_numpy()[feature] < 0) & (prev_max[feature] > 0)
    elif candidate == "dead":
        diff = original.ema(close, 20) - original.ema(close, 60)
        cross = (diff < 0) & np.r_[False, diff[:-1] >= 0]
        recent = pd.Series(cross).rolling(window, min_periods=1).max().to_numpy()
        ok &= recent[feature] > 0

    cut = SIGNAL_END if extended else R1_END if pine else ORIG_END
    start = ns("2026-01-01 20:00") if pine else ns("2025-09-01 20:00")
    return np.sort(t[ok & (t >= start) & (t < cut)], kind="stable")
