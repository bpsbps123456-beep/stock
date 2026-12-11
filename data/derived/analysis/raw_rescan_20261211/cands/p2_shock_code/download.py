
"""Acquire missing SIP panels via the repository's Alpaca fetcher."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import time

import exchange_calendars as xcals
import pandas as pd
import requests

CANDS = Path(__file__).resolve().parents[1]
ANALYSIS = CANDS.parents[1]
ROOT = ANALYSIS.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ANALYSIS / "alpaca_sip"))
import fetch_alpaca as alp

SHOCK = CANDS / "opening-shock-0940-tp2" / "cache"
AI = CANDS / "ema60-equity-3pct-deviation" / "cache"
SIP = ANALYSIS / "alpaca_sip" / "cache"
TREND = ANALYSIS / "trend_zones" / "cache" / "dip_raw_1010"
UNIVERSE = ANALYSIS / "premarket_shock" / "bars" / "universe.json"
ET = alp.ET
CAL = xcals.get_calendar("XNYS")
START, END = "2026-07-01", "2026-12-10"
COLS = ["Open", "High", "Low", "Close", "Volume"]
BAR_FIELDS = dict(o="Open", h="High", l="Low", c="Close", v="Volume")
ETF = {"ARKG", "IGV", "IWM", "QQQ", "SMH", "SOXX", "SPY", "XBI"}


def trend_symbols():
    return sorted({p.stem[3:] for p in TREND.glob("1m_*.parquet")} - ETF)


def hybrid_symbols():
    # The 2026-10-07 watchlist predates the October 10 watchlist expansion.
    path = CANDS / "p2_shock_code" / "historical_137.json"
    return json.loads(path.read_text(encoding="utf-8"))


def utc(stamp):
    return pd.Timestamp(stamp, tz=ET).tz_convert("UTC").isoformat()


def bulk(symbols, timeframe, begin, end, head, pace):
    params = dict(symbols=",".join(symbols), timeframe=timeframe, start=begin,
                  end=end, limit=10000, adjustment="split", feed="sip", sort="asc")
    rows = []
    while True:
        for i in range(8):
            pace.wait()
            try:
                response = requests.get(alp.URL, headers=head, params=params, timeout=60)
                if response.status_code not in (429, 500, 502, 503, 504):
                    response.raise_for_status()
                    break
            except (requests.Timeout, requests.ConnectionError):
                pass
            time.sleep(2 + 2 * i)
        else:
            raise RuntimeError(f"Alpaca request exceeded retries for {timeframe} at {begin}")
        page = response.json()
        for sym, bars in (page.get("bars") or {}).items():
            rows.extend((sym, b["t"], *(b[c] for c in BAR_FIELDS)) for b in bars)
        token = page.get("next_page_token")
        if not token:
            break
        params["page_token"] = token
    frame = pd.DataFrame(rows, columns=["symbol", "stamp", *COLS])
    frame["stamp"] = pd.to_datetime(frame["stamp"], utc=True).dt.tz_convert(ET)
    return frame


def save(frame, path):
    tmp = path.with_suffix(".part")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def opening():
    univ = json.loads(UNIVERSE.read_text(encoding="utf-8"))
    shares = {s: v["cap"] / v["price"] for s, v in univ.items()
              if v.get("price", 0) and v.get("cap", 0) and s not in {"SPY", "QQQ"}}
    SHOCK.mkdir(parents=True, exist_ok=True)
    daily_root = SHOCK / "daily"
    daily_root.mkdir(exist_ok=True)
    sessions = CAL.sessions_in_range("2026-06-26", END)
    before = dict(zip(sessions[1:].date, sessions[:-1].date))
    after = dict(zip(sessions[:-1].date, sessions[1:].date))
    head, pace = alp.keys(), alp.Pace()
    syms = sorted(shares)
    blocks = [syms[i:i+60] for i in range(0, len(syms), 60)]

    def days(item):
        i, group = item
        path = daily_root / f"{i:03d}.parquet"
        if not path.exists():
            save(bulk(group, "1Day", utc("2026-06-26"), utc("2026-12-11"), head, pace), path)
        return path

    with ThreadPoolExecutor(12) as pool:
        paths = list(pool.map(days, enumerate(blocks)))
    d = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    d["day"] = d.stamp.dt.date
    d = d.drop_duplicates(["symbol", "day"]).set_index(["symbol", "day"])
    tasks, events = {}, []
    for (s, day), row in d.iterrows():
        prev = before.get(day)
        if not prev or day.isoformat() < START or (s, prev) not in d.index:
            continue
        c0 = d.at[(s, prev), "Close"]
        if c0 <= 0 or c0 * shares[s] < 1e9 or row.Open / c0 - 1 <= -0.60:
            continue
        # Daily screen is wider than the shallowest (6%) close trigger.
        if row.Low / c0 - 1 > -0.055:
            continue
        nxt = after.get(day)
        nxt_open = d.at[(s, nxt), "Open"] if nxt and (s, nxt) in d.index else None
        events.append((s, day, prev, nxt, c0, nxt_open))
        for dt in (day, prev):
            tasks.setdefault(dt, set()).add(s)
    print(f"daily symbols={d.index.get_level_values(0).nunique()} events={len(events)}", flush=True)
    save(pd.DataFrame(events, columns=["symbol", "day", "prev", "next", "c0", "next_open"]), SHOCK / "events.parquet")
    bars = SHOCK / "m1"
    bars.mkdir(exist_ok=True)

    def minutes(item):
        day, group = item
        path = bars / f"{day}.parquet"
        if not path.exists():
            symbols = sorted(group)
            parts = [bulk(symbols[i:i+80], "1Min", utc(f"{day} 09:30"), utc(f"{day} 15:59:59"), head, pace)
                     for i in range(0, len(symbols), 80)]
            save(pd.concat(parts, ignore_index=True), path)
        return day

    with ThreadPoolExecutor(12) as pool:
        for i, day in enumerate(pool.map(minutes, sorted(tasks.items())), 1):
            if i % 20 == 0 or i == len(tasks):
                print(f"minute days {i}/{len(tasks)} through {day}", flush=True)


def ema():
    AI.mkdir(parents=True, exist_ok=True)
    head, pace = alp.keys(), alp.Pace()
    chunks = [
        (SIP / "alp1m", "2026-06-15", "2026-10-29", "summer"),
        (SIP / "alp1m_2026q4", "2026-10-29", "2026-12-08", "fall"),
        (None, "2026-12-08", "2026-12-11", "tail"),
    ]
    jobs = []
    for existing, first, stop, label in chunks:
        out = AI / label
        out.mkdir(exist_ok=True)
        for sym in sorted(set(trend_symbols()) | set(hybrid_symbols())):
            if existing and (existing / f"{sym}.parquet").exists():
                continue
            if not (out / f"{sym}.parquet").exists() and not (out / f"{sym}.empty").exists():
                jobs.append((sym, first, stop, out))

    def fetch(job):
        sym, first, stop, out = job
        _, n = alp.one(sym, utc(first), utc(stop), head, pace, out)
        if not n:
            (out / f"{sym}.empty").write_text("Alpaca SIP: no bars\n", encoding="utf-8")
        return sym, n

    print(f"EMA fetch jobs={len(jobs)}", flush=True)
    with ThreadPoolExecutor(12) as pool:
        for i, (sym, n) in enumerate(pool.map(fetch, jobs), 1):
            if i % 25 == 0 or not n or i == len(jobs):
                print(f"EMA {i}/{len(jobs)} {sym} {n}", flush=True)


if __name__ == "__main__":
    {"opening": opening, "ema": ema}[sys.argv[1]]()
