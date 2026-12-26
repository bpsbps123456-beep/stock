"""Freeze dated quotes and 1m observations. No trades or broker account access."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import json
import sys
import tempfile
import threading
import time

import pandas as pd
import requests

D = Path(__file__).resolve().parent
SRC = D.parent / "nasdaq13"
sys.path.insert(0, str(D.parents[4]))
from desk import semi_accel as sa  # noqa: E402
from gbrc import manifest  # noqa: E402

# ET, in order of the trading session. Late regular samples also price exit checks.
DAY = ("2100", "2130", "2200", "2300", "0000", "0100", "0200", "0300", "0330", "0355")
PRE = (
    "0400",
    "0405",
    "0430",
    "0500",
    "0600",
    "0700",
    "0800",
    "0830",
    "0900",
    "0910",
    "0915",
    "0920",
    "0925",
    "0928",
    "0929",
)
REG = ("0930", "0931", "0932", "0933", "0935", "0940", "0945", "0950", "0953")
LATE = ("0954", "0955", "0957", "0959")
TIMES = DAY + PRE + REG + LATE
FILES = [
    SRC / "input.csv",
    SRC / "model_trades.csv",
    SRC / "comparison.csv",
    SRC / "flow23/rank1_daily.csv",
    SRC / "flow23/feed/checked.csv",
    D / "BRIEF.md",
    D / "quotes.csv",
    D / "trades.csv",
]
LOCK = D / "inputs_manifest.json"
TMP = Path(tempfile.gettempdir()) / "gbrc_nasdaq_time14_20261227"
LOCAL = threading.local()
MUTEX = threading.Lock()
NEXT = 0.0


def minute(clock):
    h, m = int(clock[:2]), int(clock[2:])
    return (h - 24 * (h >= 20)) * 60 + m - 570


def feed_for(day, clock):
    return "boats" if clock in DAY and day < "2026-12-07" else "sip"


def get_data(kind, params):
    """Leave headroom for other local processes under the vendor's shared rate limit."""
    global NEXT
    if not hasattr(LOCAL, "client"):
        LOCAL.client = requests.Session()
        LOCAL.client.headers.update(sa._headers())
    token = None
    while True:
        if token:
            params["page_token"] = token
        for attempt in range(7):
            with MUTEX:
                delay = max(0.0, NEXT - time.monotonic())
                NEXT = time.monotonic() + delay + 0.385
            time.sleep(delay)
            try:
                resp = LOCAL.client.get(
                    "https://data.alpaca.markets/v2/stocks/" + kind, params=params, timeout=(8, 30)
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if kind in data:
                        break
                if 400 <= resp.status_code < 500 and resp.status_code != 429:
                    raise RuntimeError((kind, resp.status_code, params["start"], params["symbols"]))
            except (requests.RequestException, ValueError):
                pass
            time.sleep(min(45, 2**attempt))
        else:
            raise RuntimeError(("retry limit", kind, params["start"], params["symbols"]))
        yield data.get(kind) or {}
        token = data.get("next_page_token")
        if not token:
            return


def params(names, start, end, feed):
    return dict(
        symbols=",".join(sorted(set(names))),
        start=sa._utc(start),
        end=sa._utc(end),
        sort="asc",
        feed=feed,
        limit=10000,
    )


def book(day, clock, names):
    """Sell old at +10s and buy at +20s. For regular hours, sample at +2s/+4s.
    Keep the latest update at or before each snapshot, even if one-sided or crossed.
    """
    start = sa._session_open(day) + pd.Timedelta(minutes=minute(clock))
    regular = minute(clock) >= 0
    cut1, cut2 = (2, 4) if regular else (10, 20)
    feed = feed_for(day, clock)
    kwargs = params(names, start, start + pd.Timedelta(seconds=cut2), feed)
    # Subseconds in the API have variable precision. Compare whole UTC seconds.
    stop = sa._utc(start + pd.Timedelta(seconds=cut1))[:19]
    end = sa._utc(start + pd.Timedelta(seconds=cut2))[:19]
    shots = {}
    for page in get_data("quotes", kwargs):
        for sym, quotes in page.items():
            assert sym in names
            if quotes:
                # Pagination in one symbol can update either stored observation.
                for k, bound in ((1, stop), (2, end)):
                    latest = next((q for q in reversed(quotes) if q["t"][:19] < bound), None)
                    if latest:
                        shots[sym, k] = latest
    rows = []
    for sym in sorted(set(names)):
        pair = []
        for k in (1, 2):
            q = shots.get((sym, k), {})
            pair += [q.get(f) for f in ("t", "bp", "ap", "bs", "as")]
        rows.append([day, clock, sym, feed] + pair)
    return rows


def bars(day, names):
    """Trade observations for delayed features and independent timing checks."""
    at = sa._session_open(day)
    windows = [(-750, -331, feed_for(day, DAY[0])), (-330, 29, "sip")]
    rows = []
    for lo, hi, feed in windows:
        pr = params(names, at + pd.Timedelta(minutes=lo), at + pd.Timedelta(minutes=hi), feed)
        for page in get_data("bars", dict(pr, timeframe="1Min", adjustment="raw")):
            for sym, candles in page.items():
                assert sym in names
                for bar in candles:
                    m = int((pd.Timestamp(bar["t"]) - at).total_seconds() // 60)
                    assert lo <= m <= hi
                    if bar["v"] > 0 and min(bar["o"], bar["c"]) > 0:
                        rows.append([day, sym, m, bar["o"], bar["c"], bar["v"]])
    return rows


def cache(job):
    day, clock, names = job
    p = TMP / (day + "_" + clock + ".json")
    if p.exists():
        memo = json.loads(p.read_text(encoding="utf8"))
        if memo["names"] != names:
            raise ValueError("cached instruments differ")
        return memo["rows"]
    data = bars(day, names) if clock == "bars" else book(day, clock, names)
    p.with_suffix(".new").write_text(json.dumps(dict(names=names, rows=data)), encoding="utf8")
    p.with_suffix(".new").replace(p)
    return data


def tasks():
    a = pd.read_csv(SRC / "input.csv")
    a = a[a["rank"] <= 3].sort_values(["e", "rank"])
    assert a.groupby("e").size().eq(3).all()
    dates = list(a.e.unique()) + [a.exit.iloc[-1]]
    assert dates[1:] == list(a.exit.unique())
    picks = [list(g.ticker) for _, g in a.groupby("e")] + [[]]
    minute_jobs, quote_jobs = [], []
    for j, day in enumerate(dates):
        todays, previous = picks[j], (picks[j - 1] if j else [])
        all_names = sorted(set(todays + previous))
        minute_jobs.append((day, "bars", all_names))
        for clock in TIMES:
            # Concentration is the subject of the fill study. Extra quotes on the
            # opening print also anchor the last exit and on subsequent days.
            names = todays[:1] + (previous[:1] if minute(clock) <= 0 else [])
            if names:
                quote_jobs.append((day, clock, sorted(set(names))))
    return minute_jobs, quote_jobs


def save(path, rows, cols):
    out = pd.DataFrame(rows, columns=cols)
    if path == "trades.csv":
        out = out.sort_values(["e", "ticker", "m"])
        assert not out.duplicated(["e", "ticker", "m"]).any()
    raw = out.to_csv(index=False, lineterminator="\n", float_format="%.12g").encode()
    assert len(raw) < 10_000_000, len(raw)
    (D / path).write_bytes(raw)
    print(path, len(rows), len(raw), flush=True)


def main():
    if LOCK.is_file():
        print(manifest.sha12(manifest.verify(LOCK)))
        return
    manifest.verify(SRC / "inputs_manifest.json")
    manifest.verify(SRC / "flow23/inputs_manifest.json")
    manifest.verify(SRC / "flow23/feed/inputs_manifest.json")
    TMP.mkdir(exist_ok=True)
    ms, qs = tasks()
    print("jobs", len(ms), len(qs), flush=True)
    key = ["e", "clock", "ticker", "feed"]
    cols = [k + n for n in ("1", "2") for k in ("time", "bid", "ask", "bs", "as")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [r for result in pool.map(cache, ms) for r in result]
        # Persist only the bars needed for session/clock and signal audits.
        use = set(range(-45, 30))
        for clock in DAY + PRE:
            m = minute(clock)
            use.update([m, m + 1])
            use.update(range(m - 20, m - 15))
        rows = [r for r in rows if r[2] in use]
        save("trades.csv", rows, ["e", "ticker", "m", "open", "close", "volume"])
        result = []
        for i, block in enumerate(pool.map(cache, qs[::-1]), 1):
            result.extend(block)
            if i % 150 == 0:
                print("quote tasks", i, "of", len(qs), flush=True)
        save("quotes.csv", sorted(result), key + cols)
    meta = manifest.write(
        LOCK,
        FILES,
        provider="13세대 + Alpaca SIP / BOATS, raw quotes and 1m bars",
        fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    print(manifest.sha12(meta))


if __name__ == "__main__":
    main()
