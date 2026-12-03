"""Compare US equity dip recovery by trading session using completed five-minute bars."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import json
from pathlib import Path
import sys
from time import sleep

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "alpaca_sip"))
from fetch_alpaca import ET, URL, Pace, keys  # noqa: E402

CUTOFF = pd.Timestamp("2026-12-03T16:20:00Z")
START = "2026-09-01"
STEP = pd.Timedelta(minutes=5)
THRESHOLDS = {
    "SPY": 0.0035, "RSP": 0.0035, "IWM": 0.006,
    "QQQ": 0.005, "SOXX": 0.01, "SMH": 0.01, "SOXL": 0.03,
}
CORE = ("SPY", "QQQ", "SOXX")
AI = tuple("NVDA AMD AVGO MU TSM AMAT LRCX ASML MRVL ARM ANET VRT ORCL MSFT GOOGL META AMZN SNDK STX WDC".split())
SYMBOLS = (*THRESHOLDS, *AI)
PHASES = ("overnight", "pre", "regular", "after")
VIEWS = {
    "regular": ("regular",),
    "extended": ("pre", "regular"),
    "full": ("overnight", "pre", "regular"),
}
PERIODS = {
    "quarter": (START, "2026-12-02"),
    "october": ("2026-10-01", "2026-10-30"),
    "november": ("2026-11-02", "2026-11-30"),
    "nov_early": ("2026-11-02", "2026-11-20"),
    "nov_late": ("2026-11-23", "2026-11-30"),
    "recent": ("2026-11-23", "2026-12-02"),
    "recent_after_first": ("2026-11-24", "2026-12-02"),
    "recent_last_five": ("2026-11-25", "2026-12-02"),
    "december": ("2026-12-01", "2026-12-02"),
}


def download(feed, timeframe, headers, pace, *, symbols=SYMBOLS, start="2026-08-28T04:00:00Z",
             cutoff=CUTOFF, destination=HERE / "cache"):
    params = {
        "symbols": ",".join(symbols), "timeframe": timeframe,
        "start": start, "end": (cutoff - pd.Timedelta(seconds=1)).isoformat(),
        "limit": 10000, "adjustment": "split", "feed": feed,
    }
    if timeframe == "5Min":
        params["end"] = (cutoff - STEP).isoformat()
    rows = []
    with requests.Session() as session:
        while True:
            for attempt in range(4):
                pace.wait()
                try:
                    response = session.get(URL, params=params, headers=headers, timeout=30)
                except requests.exceptions.RequestException:
                    if attempt == 3:
                        raise
                else:
                    if (response.status_code < 500 and response.status_code != 429) or attempt == 3:
                        response.raise_for_status()
                        break
                sleep(attempt + 1)
            page = response.json()
            for symbol, bars in (page["bars"] or {}).items():
                rows.extend({"symbol": symbol, **bar} for bar in bars)
            token = page.get("next_page_token")
            if not token:
                break
            if token == params.get("page_token"):
                raise ValueError(f"Repeated pagination token for {feed}/{timeframe}")
            params["page_token"] = token
    data = pd.DataFrame(rows).rename(columns={"t": "start", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "n": "trades"})
    data["start"] = pd.to_datetime(data["start"], utc=True)
    data = data.drop(columns="vw").sort_values(["symbol", "start"])
    if set(data.symbol) != set(symbols) or data.duplicated(["symbol", "start"]).any():
        raise ValueError(f"Missing symbols or duplicate bars in {feed}/{timeframe}")
    if not ((data.low > 0) & (data.low <= data[["open", "close"]].min(axis=1))
            & (data.high >= data[["open", "close"]].max(axis=1)) & (data.trades > 0)).all():
        raise ValueError(f"Invalid OHLC or trade counts in {feed}/{timeframe}")
    path = destination / f"{feed}_{timeframe}.parquet"
    data.to_parquet(path)
    print(f"{feed}/{timeframe}: {len(data):,} bars", flush=True)


def fetch():
    if pd.Timestamp.now(tz="UTC") < CUTOFF + pd.Timedelta(minutes=15):
        raise ValueError("The snapshot is still within the data feed delay")
    (HERE / "cache").mkdir(exist_ok=True)
    headers, pace = keys(), Pace()
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(download, feed, frame, headers, pace)
                for feed, frame in (("sip", "1Day"), ("sip", "5Min"), ("boats", "5Min"))]
        for job in jobs:
            job.result()


def session_windows(calendar, day):
    date = day.date()
    eve = date - timedelta(days=1)
    market_open, market_close = calendar.session_open(day), calendar.session_close(day)
    end = "17:00" if market_close.tz_convert(ET).hour == 13 else "20:00"
    boundaries = [pd.Timestamp(f"{eve} 20:00", tz=ET).tz_convert("UTC"),
                  pd.Timestamp(f"{date} 04:00", tz=ET).tz_convert("UTC"),
                  market_open, market_close,
                  pd.Timestamp(f"{date} {end}", tz=ET).tz_convert("UTC")]
    return dict(zip(PHASES, zip(boundaries, boundaries[1:])))


def bars_for_day(sip, boats, windows):
    pieces = []
    for phase, (start, stop) in windows.items():
        source = boats if phase == "overnight" else sip
        piece = source.loc[start:min(stop, CUTOFF) - STEP].copy()
        piece.index += STEP  # the value is known at bar end
        piece["phase"] = phase
        pieces.append(piece)
    result = pd.concat(pieces)
    if not result.index.is_monotonic_increasing or result.index.has_duplicates:
        raise ValueError("Session windows overlap or are out of order")
    return result


def pct(price, base):
    return 100 * (float(price) / float(base) - 1)


def stamp(ts):
    return ts.tz_convert(ET).isoformat(timespec="minutes")


def reaction(frame, at, anchor, direction):
    """Observe 60 wall-clock minutes after a threshold is known on a completed bar."""
    trigger = frame.loc[at]
    price = float(trigger.close)
    future = frame.loc[at + STEP:at + 12 * STEP]
    event = {"time": stamp(at), "phase": trigger.phase, "depth_pct": abs(pct(price, anchor))}
    if len(future) >= 10 and future.index[-1] == at + 12 * STEP:
        recovery = -direction * (future.close - price) / abs(price - anchor)
        halfway = recovery[recovery >= 0.5 - 1e-10]
        event.update({"half_60": bool(len(halfway)), "full_60": bool((recovery >= 1 - 1e-10).any()),
                      "capture_60_pct": float(recovery.iloc[-1] * 100),
                      "half_time": stamp(halfway.index[0]) if len(halfway) else None,
                      "half_phase": future.loc[halfway.index[0], "phase"] if len(halfway) else None})
    reclaimed = frame.loc[at + STEP:]
    reclaimed = reclaimed[-direction * (reclaimed.close - anchor) >= 0]
    if len(reclaimed):
        event["reclaim_time"] = stamp(reclaimed.index[0])
        event["reclaim_phase"] = reclaimed.phase.iloc[0]
    return event


def local_event(frame, threshold, direction):
    # Exact preceding 30 minutes, not the last six prints in a sparse session.
    if frame.empty:
        return None
    close = frame.close.asfreq(STEP)
    window = close.shift(1).rolling(6, min_periods=6)
    anchor = window.max() if direction == -1 else window.min()
    hits = anchor.index[direction * (close / anchor - 1) >= threshold - 1e-10]
    if hits.empty:
        return None
    at = hits[0]
    return reaction(frame, at, anchor.loc[at], direction)


def hourly_recovery(frame, start, stop, threshold):
    """Measure each full hour from its first open, using five-minute closes for lows."""
    recovered, bars = [], 0
    for end in pd.date_range(start + 12 * STEP, min(stop, CUTOFF), freq=12 * STEP):
        hour = frame.loc[end - 11 * STEP:end]
        if len(hour) < 10 or hour.index[0] != end - 11 * STEP or hour.index[-1] != end:
            continue
        bars += 1
        opening, low = float(hour.open.iloc[0]), float(hour.close.min())
        if low <= opening * (1 - threshold + 1e-10):
            recovered.append(100 * (float(hour.close.iloc[-1]) - low) / (opening - low))
    return {"bars": bars, "capture_pct": recovered}


def day_metrics(frame, windows, previous, bar, threshold):
    market_close = windows["regular"][1]
    complete = CUTOFF >= market_close
    regular = frame[frame.phase == "regular"]
    close = float(bar.close) if complete else None
    phases = {}
    for name, (start, stop) in windows.items():
        slice_ = frame[frame.phase == name]
        if not len(slice_):
            continue
        close_phase = close if name == "regular" and complete else float(slice_.close.iloc[-1])
        phases[name] = {
            "bars": len(slice_), "expected_bars": max(0, (min(stop, CUTOFF) - start) // STEP),
            "first": stamp(slice_.index[0]), "last": stamp(slice_.index[-1]),
            "return_pct": pct(close_phase, slice_.open.iloc[0]),
            "end_vs_previous_pct": pct(close_phase, previous),
            "min_close_vs_previous_pct": pct(slice_.close.min(), previous),
            "hourly": hourly_recovery(slice_, start, stop, threshold / 2),
        }
    results = {"complete": complete, "early_close": market_close.tz_convert(ET).hour == 13,
               "close_pct": pct(close, previous) if complete else None,
               "regular_open_pct": pct(regular.open.iloc[0], previous),
               "phase": phases, "view": {}, "local": {}}
    if complete:
        results["close"] = close
        results["regular_low"] = float(regular.low.min())
        results["regular_high"] = float(regular.high.max())
        results["after_vs_close_pct"] = pct(frame.close.iloc[-1], close) if "after" in phases else None
    for view, phases_before_close in VIEWS.items():
        before_close = frame[frame.phase.isin(phases_before_close)]
        whole = frame[frame.phase.isin(phases_before_close + (("after",) if view != "regular" else ()))]
        bottom = before_close.close.idxmin()
        low = float(before_close.loc[bottom, "close"])
        whole_low = float(whole.close.min())
        whole_end = close if complete and view == "regular" else float(whole.close.iloc[-1])
        wick = before_close.low.idxmin()
        hits = before_close.index[before_close.close <= previous * (1 - threshold + 1e-10)]
        first = reaction(before_close, hits[0], previous, -1) if len(hits) else None
        results["view"][view] = {
            "low_pct": pct(low, previous), "low_time": stamp(bottom),
            "low_phase": before_close.loc[bottom, "phase"],
            "wick_pct": pct(before_close.low.min(), previous), "wick_end": stamp(wick),
            "capture_pct": 100 * (close - low) / (previous - low) if complete and low < previous else None,
            "event": first, "whole_low_pct": pct(whole_low, previous),
            "whole_end_pct": pct(whole_end, previous),
            "whole_capture_pct": 100 * (whole_end - whole_low) / (previous - whole_low) if whole_low < previous else None,
        }
    for phase in PHASES:
        slice_ = frame[frame.phase == phase]
        results["local"][phase] = {side: local_event(slice_, threshold / 2, direction)
                                    for side, direction in (("dip", -1), ("rally", 1))}
    return results


def coverage_is_complete(bars, windows):
    opened, closed = windows["regular"]
    expected = pd.date_range(opened + STEP, min(closed, CUTOFF), freq=STEP)
    return bars[bars.phase == "regular"].index.equals(expected)


def read_bars(feed, timeframe):
    data = pd.read_parquet(HERE / "cache" / f"{feed}_{timeframe}.parquet")
    return {symbol: group.set_index("start").drop(columns="symbol")
            for symbol, group in data.groupby("symbol", sort=False)}


def get_rows():
    calendar = xcals.get_calendar("XNYS")
    partial = str(CUTOFF.tz_convert(ET).date())
    sessions = calendar.sessions_in_range(START, partial)
    feeds = (read_bars("sip", "5Min"), read_bars("boats", "5Min"), read_bars("sip", "1Day"))
    by_symbol, breadth = {}, {}
    for symbol in SYMBOLS:
        sip, boats, daily = (feed[symbol] for feed in feeds)
        daily.index = daily.index.tz_convert(ET).date
        by_symbol[symbol] = {}
        for day in sessions:
            windows = session_windows(calendar, day)
            bars = bars_for_day(sip, boats, windows)
            date = str(day.date())
            if not coverage_is_complete(bars, windows):
                raise ValueError(f"Incomplete regular-session bars: {symbol}/{date}")
            previous = daily.loc[calendar.previous_session(day).date(), "close"]
            complete = windows["regular"][1] <= CUTOFF
            if symbol in THRESHOLDS:
                day_bar = daily.loc[day.date()] if complete else None
                by_symbol[symbol][date] = day_metrics(bars, windows, previous, day_bar, THRESHOLDS[symbol])
            else:
                regular = bars[bars.phase == "regular"]
                last = daily.loc[day.date(), "close"] if complete else regular.close.iloc[-1]
                breadth.setdefault(date, {})[symbol] = {"last_pct": pct(last, previous),
                                                        "dip_pct": pct(regular.close.min(), previous)}
    return by_symbol, breadth


def median(values):
    return float(np.median(values)) if len(values) else None


def event_summary(events):
    timed = [event for event in events if "half_60" in event]
    return {"all": len(events), "timed": len(timed),
            "half_60": sum(event["half_60"] for event in timed),
            "full_60": sum(event["full_60"] for event in timed),
            "capture_60_med": median([event["capture_60_pct"] for event in timed])}


def dip_summary(rows, view, threshold, maximum=None, *, include_events=True):
    selected = [(day, row, row["view"][view]) for day, row in rows.items()
                if row["view"][view]["low_pct"] <= -100 * threshold + 1e-8
                and (maximum is None or row["view"][view]["low_pct"] >= -100 * maximum - 1e-8)]
    whole = [row["view"][view] for row in rows.values()
             if row["view"][view]["whole_low_pct"] <= -100 * threshold + 1e-8
             and (maximum is None or row["view"][view]["whole_low_pct"] >= -100 * maximum - 1e-8)]
    result = {"n": len(selected), "dates": [day for day, _, _ in selected],
              "depth_med_pct": median([part["low_pct"] for _, _, part in selected]),
              "capture_med_pct": median([part["capture_pct"] for _, _, part in selected]),
              "green_close": sum(row["close_pct"] >= 0 for _, row, _ in selected),
              "green_end": sum(part["whole_end_pct"] >= 0 for _, _, part in selected),
              "whole_dips": len(whole), "whole_capture_med_pct": median([part["whole_capture_pct"] for part in whole]),
              "whole_green": sum(part["whole_end_pct"] >= 0 for part in whole)}
    if include_events:
        events = [part["event"] for _, _, part in selected]
        result["first_dip_by_phase"] = {p: sum(event["phase"] == p for event in events) for p in VIEWS[view]}
        result["event"] = event_summary(events)
    return result


def window_stats(rows, threshold):
    closing = [row["close_pct"] for row in rows.values()]
    whole_results = {}
    for view in VIEWS:
        required = VIEWS[view] + (("after",) if view != "regular" else ())
        observed = {day: row for day, row in rows.items() if all(phase in row["phase"] for phase in required)}
        whole_results[view] = dip_summary(observed, view, threshold)
        whole_results[view]["sessions"] = len(observed)
        whole_results[view]["matched_depth"] = dip_summary(observed, view, threshold, 2 * threshold)
        whole_results[view]["sensitivity"] = {str(scale): dip_summary(observed, view, threshold * scale, include_events=False)
                                               for scale in (0.75, 1.25)}
    phase_stats = {}
    for phase in PHASES:
        obs = [row["phase"][phase] for row in rows.values() if phase in row["phase"]]
        hour_capture = [value for part in obs for value in part["hourly"]["capture_pct"]]
        local = {}
        for side in ("dip", "rally"):
            events = [row["local"][phase][side] for row in rows.values() if row["local"][phase][side]]
            local[side] = event_summary(events)
            local[side]["matched_depth"] = event_summary([event for event in events if event["depth_pct"] <= threshold * 100])
        phase_stats[phase] = {
            "sessions": len(obs),
            "coverage_pct": 100 * sum(part["bars"] for part in obs) / sum(part["expected_bars"] for part in obs) if obs else None,
            "median_pct": median([part["return_pct"] for part in obs]),
            "local": local,
            "hourly": {"n": sum(part["hourly"]["bars"] for part in obs), "dips": len(hour_capture),
                       "capture_med_pct": median(hour_capture)},
        }
    adjacent = list(zip(list(rows.values())[:-1], list(rows.values())[1:]))
    return {"n": len(rows), "cum_pct": 100 * (float(np.prod(1 + np.array(closing) / 100)) - 1),
            "higher_regular_lows": sum(b["regular_low"] > a["regular_low"] for a, b in adjacent),
            "up_closes": sum(val > 0 for val in closing), "phase": phase_stats, "views": whole_results}


def forward_check(rows, threshold):
    """Compare the previous ten days' rebound state with the next day's occurrence."""
    data = list(rows.items())
    scores = {"prior_median_ge_half": {"n": 0, "half_by_close": 0},
              "prior_median_lt_half": {"n": 0, "half_by_close": 0}}
    for i in range(10, len(data)):
        day, next_row = data[i]
        if day < "2026-10-01" or not next_row["complete"]:
            continue
        next_dip = next_row["view"]["regular"]
        if next_dip["low_pct"] > -100 * threshold + 1e-8:
            continue
        previous = [row["view"]["regular"] for _, row in data[i - 10:i]]
        captures = [part["capture_pct"] for part in previous if part["low_pct"] <= -100 * threshold + 1e-8]
        if len(captures) < 3:
            continue
        key = "prior_median_ge_half" if median(captures) >= 50 else "prior_median_lt_half"
        scores[key]["n"] += 1
        scores[key]["half_by_close"] += int(next_dip["capture_pct"] >= 50)
    return scores


def analyze():
    by_symbol, breadth = get_rows()
    summary = {"cutoff_et": stamp(CUTOFF), "thresholds": THRESHOLDS, "periods": {}, "breadth": breadth,
               "daily": {symbol: {day: row for day, row in rows.items() if day >= "2026-11-02"}
                         for symbol, rows in by_symbol.items()},
               "forward": {symbol: forward_check(by_symbol[symbol], THRESHOLDS[symbol]) for symbol in CORE}}
    for window, (start, end) in PERIODS.items():
        summary["periods"][window] = {
            symbol: window_stats({day: row for day, row in by_symbol[symbol].items() if start <= day <= end}, threshold)
            for symbol, threshold in THRESHOLDS.items()
        }
    path = HERE / "results.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(breadth)} sessions, {len(SYMBOLS)} symbols, {path.stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fetch", action="store_true", help="refresh the input snapshot and analyze it")
    mode.add_argument("--fetch-only", action="store_true", help="refresh the input snapshot")
    args = parser.parse_args()
    if args.fetch or args.fetch_only:
        fetch()
    if not args.fetch_only:
        analyze()
