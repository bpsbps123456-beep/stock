"""하반기 고정 신호와 검증된 입력. 원시 자료는 항상 공유 폴더 밖에서 처리한다."""

from pathlib import Path
import os
import sys
import tempfile

import exchange_calendars as xc
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "soxs_five_20261212"
ROOT = HERE.parents[3]
sys.path[:0] = [str(PREV), str(ROOT)]
import inputs as src  # noqa: E402
from gbrc import manifest  # noqa: E402

ET, KST = "America/New_York", "Asia/Seoul"
MIN, DAY, INF = 60_000_000_000, 86_400_000_000_000, 2**63 - 1
RULES = ("b50", "r1", "day", "gap", "low")
RESULTS = HERE / "results"


def stamp(s):
    return pd.Timestamp("2026-" + s, tz=ET).value


JUL, OCT, END = map(stamp, ("07-01", "10-01", "12-11 20:00"))
NEW_FEED = stamp("12-06 20:00")
MONTHS = [stamp(f"{m:02}-01") for m in range(7, 13)] + [END]
WINDOWS = dict(
    h2=(JUL, END),
    q3=(JUL, OCT),
    q4=(OCT, END),
    nov=(stamp("11-01"), END),
    recent=(stamp("11-20 16:00"), END),
    roll=(stamp("09-01"), END),
)
WINDOWS.update({f"m{k + 7:02}": (a, b) for k, (a, b) in enumerate(zip(MONTHS, MONTHS[1:]))})


def kst(t):
    return pd.Timestamp(int(t), tz="UTC").tz_convert(KST).strftime("%Y-%m-%d %H:%M") if t != INF else ""


def tradable(t):
    return ((t // MIN + 540) % 1440) >= 480


def scratch():
    return Path(os.environ.get("SOXS_STUDY_TEMP", Path(tempfile.gettempdir()) / "soxs_execution_20261212"))


def protect(temp, paths, name, provider):
    out = HERE / name
    for p in paths:
        p.resolve().relative_to(temp.resolve())
    if out.exists():
        data = manifest.verify(out, temp)
        assert {f["path"] for f in data["files"]} == {p.relative_to(temp).as_posix() for p in paths}
        import hashlib

        raw = "\n".join(f"{f['path']} {f['sha256']}" for f in data["files"])
        assert hashlib.sha256(raw.encode()).hexdigest() == data["combined_sha256"]
    else:
        old = manifest.ROOT
        try:
            manifest.ROOT = temp
            data = manifest.write(out, paths, provider=provider)
        finally:
            manifest.ROOT = old
    print(name, manifest.sha12(data), flush=True)
    return data


def inputs(temp):
    temp.mkdir(parents=True, exist_ok=True)
    if temp.resolve().is_relative_to(ROOT):
        raise ValueError("임시 폴더는 작업 트리 밖으로 지정한다")
    src.prepare(temp)
    original = manifest.verify(PREV / "inputs_manifest.json", temp)
    paths = [temp / x["path"] for x in original["files"]]
    for fname in ("ledger.csv", "metrics.csv"):
        p = PREV / "results" / fname
        tmp = temp / p.relative_to(ROOT)
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
        paths.append(tmp)
    sched = xc.get_calendar("XNYS").schedule.loc["2025-01-02":"2026-12-18", ["open", "close"]]
    cal = temp / "xnys.csv"
    sched.to_csv(cal, index=True, lineterminator="\n")
    paths.append(cal)
    protect(
        temp,
        paths,
        "inputs_manifest.json",
        "Alpaca SIP·BOATS, 기존 SOXS 5종 검증 자료·원장(줄끝 LF), XNYS 거래일",
    )
    df = pd.read_csv(paths[-3], float_precision="round_trip")
    df = df[(df.variant == "base") & (df.entry >= JUL) & (df.entry < END)].copy()
    df = df.sort_values(["entry", "rule"]).reset_index(drop=True)
    df["id"] = df.index
    assert set(df.rule) == set(RULES) and df.entry.lt(df.exit).all()
    assert not df.duplicated(["rule", "entry"]).any() and (df.ret.isna() == df.exit.eq(INF)).all()
    for _, g in df.groupby("rule"):
        assert (g.exit.values[:-1] <= g.entry.values[1:]).all()
    stats = pd.read_csv(paths[-2], float_precision="round_trip")
    stats = stats[(stats.variant == "base") & stats.window.isin(WINDOWS)]
    return df, stats, sched


def read_minutes(sym, temp):
    files = [HERE.parent / f"soxs_minute_run_20261211/cache/m1_{sym}.parquet"]
    if sym == "SOXS":
        files.append(HERE.parent / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet")
    files = [temp / p.relative_to(ROOT) for p in files] + [temp / f"{sym}.parquet"]
    df = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True).sort_values("start")
    return df.reset_index(drop=True)


class Tape:
    def __init__(self, sym, temp, schedule):
        self.sym = sym
        d = read_minutes(sym, temp)
        self.t = d.start.dt.as_unit("ns").astype("int64").to_numpy()
        assert self.t[-1] == END - MIN and np.all(np.diff(self.t) > 0) and np.all(self.t % MIN == 0)
        self.o, self.h, self.l, self.c = [
            d[k].to_numpy(float, copy=True) for k in ("open", "high", "low", "close")
        ]
        assert np.all(
            (self.l > 0) & (self.l <= np.minimum(self.o, self.c)) & (self.h >= np.maximum(self.o, self.c))
        )
        loc = d.start.dt.tz_convert(ET)
        wall = (loc.dt.hour * 60 + loc.dt.minute).to_numpy()
        fix = (wall == 240) & (d.feed.to_numpy() == "sip") & (self.t < NEW_FEED)
        fix[0] = False
        ii = np.where(fix)[0]
        use = ii[self.t[ii] - self.t[ii - 1] <= 30 * MIN]
        self.o[use] = self.c[use - 1]
        self.l[ii], self.h[ii] = np.minimum(self.o[ii], self.c[ii]), np.maximum(self.o[ii], self.c[ii])
        self.ok = ~fix
        self.opens, self.closes = [pd.DatetimeIndex(schedule[k]).as_unit("ns").asi8 for k in ("open", "close")]
        session = np.searchsorted(self.opens, self.t, "right") - 1
        self.rth = (session >= 0) & (self.t < self.closes[session])
        self.auction = np.isin(self.t, self.closes)
        self.ends = self.t + MIN
        self.n = len(self.t)
        self.feed = d.feed.to_numpy()
        self.wall = wall
        use_closes = self.closes[(self.closes > self.t[0]) & (self.closes < END)]
        self.dates = use_closes
        self.daily = np.array([self.auction_px(t) for t in use_closes])
        self.ema = pd.Series(self.daily).ewm(span=20, adjust=False).mean().to_numpy()

    def mark(self, t):
        i = self.ends.searchsorted(t, "right") - 1
        assert np.all(i >= 0)
        return self.c[i]

    def rth_at(self, t):
        i = self.opens.searchsorted(t, "right") - 1
        return i >= 0 and t < self.closes[i]

    def auction_px(self, t):
        i = self.t.searchsorted(t)
        if i < self.n and self.t[i] == t:
            return self.o[i]
        assert i and self.t[i - 1] >= t - 30 * MIN, (self.sym, t)
        return self.c[i - 1]

    def first_open(self, t, wait=5):
        i = int(self.t.searchsorted(t))
        while i < self.n and not self.ok[i]:
            i += 1
        return i if i < self.n and self.t[i] < t + wait * MIN else -1


def arrivals(df, m, delay):
    out = {}
    for x in df.itertuples():
        if not tradable(x.entry):
            out[x.id] = "outside"
            continue
        i = m.first_open(x.entry + delay * MIN)
        if i < 0:
            out[x.id] = "no_bar"
        elif not tradable(m.t[i]):
            out[x.id] = "too_late"
        elif m.t[i] >= x.exit:
            out[x.id] = "expired"
        else:
            out[x.id] = i
    return out
