"""Replay same-session overnight/premarket selloffs using only completed five-minute bars."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import exchange_calendars as xcals
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from market_recovery_20261204.study import (  # noqa: E402
    CORE, ET, STEP, THRESHOLDS, Pace, download, keys, session_windows,
)

CACHE = HERE / "cache"
FIRST = pd.Timestamp("2026-06-01T04:00:00Z")
CUTOFF = pd.Timestamp("2026-12-03T17:35:00Z")
LAST_COMPLETE = "2026-12-02"
SEOUL = "Asia/Seoul"
MODES = ("full", "pre")


def fetch():
    if pd.Timestamp.now(tz="UTC") < CUTOFF + pd.Timedelta(minutes=15):
        raise ValueError("The fixed snapshot is still within the feed delay")
    CACHE.mkdir(exist_ok=True)
    headers, pace = keys(), Pace()
    with ThreadPoolExecutor(max_workers=2) as pool:
        downloads = [pool.submit(download, feed, "5Min", headers, pace, symbols=CORE,
                                 start=FIRST.isoformat(), cutoff=CUTOFF, destination=CACHE)
                     for feed in ("sip", "boats")]
        for job in downloads:
            job.result()


def read_feed(feed):
    data = pd.read_parquet(CACHE / f"{feed}_5Min.parquet")
    assert data.start.min() >= FIRST and data.start.max() + STEP <= CUTOFF
    return {sym: group.set_index("start").sort_index() for sym, group in data.groupby("symbol")}


def day_bars(feeds, symbol, windows):
    pieces = []
    for phase in ("overnight", "pre", "regular"):
        start, end = windows[phase]
        source = feeds["boats" if phase == "overnight" else "sip"][symbol]
        piece = source.loc[start:min(end, CUTOFF) - STEP, ["open", "high", "low", "close"]].copy()
        piece["phase"] = phase
        pieces.append(piece)
    frame = pd.concat(pieces)
    assert frame.index.is_monotonic_increasing and not frame.index.has_duplicates
    return frame


def first_dip(frame, threshold):
    peak = None
    previous = previous_phase = None
    for bar in frame.itertuples():
        if bar.phase == "regular":
            break
        if bar.phase != previous_phase or bar.Index - previous > 3 * STEP:
            peak = bar.close
        else:
            peak = max(peak, bar.close)
            if bar.close <= peak * (1 - threshold) + 1e-10:
                return bar.Index + STEP, bar.phase, peak, bar.close
        previous, previous_phase = bar.Index, bar.phase
    return None


def recovery(frame, dip_at, peak, low):
    previous_above = None
    confirmed = regained = confirm_low = confirm_close = None
    for bar in frame.loc[dip_at:].itertuples():
        end = bar.Index + STEP
        low = min(low, bar.close)
        if confirmed is None:
            above = bar.close >= (peak + low) / 2 - 1e-10
            if above and previous_above == bar.Index:
                confirmed, confirm_low, confirm_close = end, low, bar.close
            previous_above = end if above else None
        if regained is None and bar.close >= peak - 1e-10:
            regained = end
        if confirmed is not None and regained is not None:
            break
    return confirmed, confirm_low, confirm_close, regained


def simulate_fill(frame, signal_at, manual_exit):
    if signal_at is None or not (manual_exit - pd.Timedelta(hours=15, minutes=55)
                                 <= signal_at <= manual_exit - 2 * STEP):
        return "cash", None, None
    entry_at = signal_at + STEP
    if entry_at not in frame.index or manual_exit not in frame.index:
        return "missing", None, None
    entry = frame.at[entry_at, "open"]
    gross = 100 * (frame.at[manual_exit, "open"] / entry - 1)
    return "filled", entry, gross


def regime(history):
    wins = sum(result == 1 for result in history)
    dips = sum(result in (0, 1) for result in history)
    if len(history) < 10 or dips < 3:
        return "waiting", wins, dips
    return ("strong" if 2 * wins > dips else "weak"), wins, dips


def observe(day, symbol, mode, frame, windows, history):
    if mode == "pre":
        frame = frame.loc[frame.phase != "overnight"]
    required = "overnight" if mode == "full" else "pre"
    available = bool(frame.phase.eq(required).any())
    close_at = windows["regular"][1]
    market_close = frame.close.get(close_at - STEP)
    complete = close_at <= CUTOFF
    key = day.date().isoformat()
    exit_at = pd.Timestamp(key + " 23:55", tz=SEOUL).tz_convert("UTC")
    label, wins, past_dips = regime(history)
    row = dict(date=key, symbol=symbol, mode=mode, regime=label, past_wins=wins,
               past_dips=past_dips, history_days=len(history), available=available, complete=complete,
               night_bars=int(frame.phase.eq("overnight").sum()), pre_bars=int(frame.phase.eq("pre").sum()),
               regular_bars=int(frame.phase.eq("regular").sum()), regular_close=market_close,
               exit_open=frame.open.get(exit_at))
    dip = first_dip(frame, THRESHOLDS[symbol]) if available else None
    dip_at = confirmed = outcome = None
    if dip is not None:
        dip_at, phase, peak, low = dip
        confirmed, confirm_low, confirm_close, regained = recovery(frame, dip_at, peak, low)
        row.update(phase=phase, dip_at=dip_at, peak=peak, dip_close=low, confirmed_at=confirmed,
                   confirm_low=confirm_low, confirm_close=confirm_close, regained_at=regained,
                   regained_manual=regained is not None and regained <= exit_at,
                   minutes_to_confirm=(confirmed - dip_at).total_seconds() / 60 if confirmed else None)
        if market_close is not None:
            outcome = int(market_close >= peak - 1e-10)
            row["held_close"] = bool(outcome)
    for label, signal in (("blind", dip_at), ("confirmed", confirmed)):
        status, entry, gross = simulate_fill(frame, signal, exit_at)
        row[label + "_status"] = status if available else "missing"
        row[label + "_entry"] = entry
        row[label + "_gross_pct"] = gross
    if complete:
        history.append(outcome)
    return row


def replay():
    feeds = {feed: read_feed(feed) for feed in ("boats", "sip")}
    calendar = xcals.get_calendar("XNYS")
    days = calendar.sessions_in_range("2026-06-02", "2026-12-03")
    histories = {(symbol, mode): deque(maxlen=10) for symbol in CORE for mode in MODES}
    rows = []
    for day in days:
        windows = session_windows(calendar, day)
        for symbol in CORE:
            frame = day_bars(feeds, symbol, windows)
            for mode in MODES:
                rows.append(observe(day, symbol, mode, frame, windows, histories[symbol, mode]))
    ledger = pd.DataFrame(rows)
    for name in ("dip_at", "confirmed_at", "regained_at"):
        ledger[name] = pd.to_datetime(ledger[name], utc=True).dt.tz_convert(ET)
    assert not ledger.duplicated(["date", "symbol", "mode"]).any()
    return ledger


def stats(group):
    data = group[group.available]
    dips = data[data.dip_at.notna()]
    on = dips[dips.regime == "strong"]
    compare = on[(on.blind_status != "missing") & (on.confirmed_status != "missing")]
    def net_per_day(which):
        gross = compare[which + "_gross_pct"]
        return (gross - .10).where(compare[which + "_status"] == "filled", 0.)

    paired = net_per_day("confirmed") - net_per_day("blind")
    def trades(sample, which):
        gross = sample.loc[sample[which + "_status"] == "filled", which + "_gross_pct"]
        if gross.empty:
            return {"n": 0, "missing": int(sample[which + "_status"].eq("missing").sum())}
        net = gross - .10
        path = np.r_[1., (1 + net / 100).cumprod().values]
        drawdown = np.min(path / np.maximum.accumulate(path) - 1) * 100
        return dict(n=len(gross), missing=int(sample[which + "_status"].eq("missing").sum()),
                    mean_gross=float(gross.mean()), mean_10bp=float(net.mean()), mean_30bp=float(gross.mean() - .30),
                    median_10bp=float(net.median()), wins_10bp=int((net > 0).sum()), worst_10bp=float(net.min()),
                    close_to_close_mdd_10bp=float(drawdown))

    def outcomes(sample):
        closed = sample[sample.held_close.notna()]
        return dict(n=len(sample), confirmed=int(sample.confirmed_at.notna().sum()),
                    confirmed_by_manual=int((sample.confirmed_status != "cash").sum()),
                    regained_manual=int(sample.regained_manual.eq(True).sum()),
                    regained_rth=int(sample.regained_at.notna().sum()), close_observed=len(closed),
                    held_close=int(closed.held_close.eq(True).sum()),
                    median_minutes_to_confirm=float(sample.minutes_to_confirm.median())
                    if sample.minutes_to_confirm.notna().any() else None)

    return dict(days=len(group), available=len(data), missing_dates=group.loc[~group.available, "date"].tolist(),
                outcomes=outcomes(dips), origins={p: outcomes(dips[dips.phase == p]) for p in ("overnight", "pre")},
                regimes={label: outcomes(dips[dips.regime == label]) for label in ("strong", "weak", "waiting")},
                all_confirmed=trades(dips, "confirmed"), all_blind=trades(dips, "blind"),
                strong_confirmed=trades(on, "confirmed"), strong_blind=trades(on, "blind"),
                weak_confirmed=trades(dips[dips.regime == "weak"], "confirmed"),
                paired_strong_dips=len(compare), paired_delta_10bp=float(paired.mean()) if len(compare) else None,
                paired_confirmed_10bp=float(net_per_day("confirmed").mean()) if len(compare) else None,
                paired_blind_10bp=float(net_per_day("blind").mean()) if len(compare) else None)


def summarize(ledger):
    settled = ledger[ledger.complete]
    dates = sorted(set(settled.date))
    assert dates[-1] == LAST_COMPLETE
    periods = {"all": (dates[0], dates[-1]), "design": (dates[0], "2026-08-31"),
               "forward": ("2026-09-01", dates[-1]), "recent63": (dates[-63], dates[-1]),
               "nov_early": ("2026-11-02", "2026-11-20"), "recent7": ("2026-11-23", dates[-1])}
    for month in sorted({d[:7] for d in dates if d >= "2026-09-01"}):
        subset = [d for d in dates if d.startswith(month)]
        periods[month] = (subset[0], subset[-1])
    results = {}
    for title, (start, end) in periods.items():
        selected = settled[settled.date.between(start, end)]
        results[title] = {mode: {sym: stats(selected[(selected["mode"] == mode) & (selected.symbol == sym)])
                                 for sym in CORE} for mode in MODES}
    checks = {}
    for sym in ("QQQ", "SOXX"):
        forward = results["forward"]["full"][sym]
        trade = forward["strong_confirmed"]
        upcoming = results["recent63"]["full"][sym]["strong_confirmed"]
        delta = forward["paired_delta_10bp"]
        checks[sym] = dict(at_least_ten=trade["n"] >= 10,
                           positive_at_10bp=trade["mean_10bp"] > 0 if trade["n"] else None,
                           beats_blind=delta > 0 if delta is not None else None,
                           recent_positive_at_30bp=upcoming["mean_30bp"] > 0 if upcoming["n"] else None)
    return dict(cutoff=CUTOFF.isoformat(), periods=periods, checks=checks,
                passed=all(all(s.values()) for s in checks.values()), results=results)


def pine_fixtures():
    """Supply real bars, independent exchange flags and Python's expected events to PineTS."""
    feeds = {feed: read_feed(feed) for feed in ("boats", "sip")}
    calendar = xcals.get_calendar("XNYS")
    days = calendar.sessions_in_range("2026-06-01", "2026-12-03")
    ledger = pd.read_csv(HERE / "sessions.csv")
    for symbol in CORE:
        candles = []
        for day in days:
            windows = session_windows(calendar, day)
            frame = day_bars(feeds, symbol, windows)
            for bar in frame.itertuples():
                flag = 2 if bar.Index + STEP == windows["regular"][1] else int(bar.phase == "regular")
                candles.append([int(bar.Index.timestamp() * 1000), bar.open, bar.high, bar.low, bar.close, flag])
        expected = {}
        for mode in MODES:
            part = ledger[(ledger.symbol == symbol) & (ledger["mode"] == mode)]
            events = {}
            for field, bit in (("dip_at", 1), ("confirmed_at", 2), ("regained_at", 4)):
                for value in part[field].dropna():
                    start = str(int((pd.Timestamp(value) - STEP).timestamp() * 1000))
                    events[start] = events.get(start, 0) | bit
            states = {}
            for row in part.itertuples():
                market_open = calendar.session_open(row.date)
                states[str(int(market_open.timestamp() * 1000))] = [
                    {"strong": 1, "weak": -1, "waiting": 0}[row.regime], row.past_wins, row.past_dips]
            expected[mode] = dict(events=events, states=states)
        (CACHE / f"pine_{symbol}.json").write_text(json.dumps(dict(bars=candles, expected=expected)),
                                                   encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "run", "pine-fixtures"])
    args = parser.parse_args()
    if args.action == "fetch":
        fetch()
    elif args.action == "pine-fixtures":
        pine_fixtures()
    else:
        ledger = replay()
        ledger.to_csv(HERE / "sessions.csv", index=False, float_format="%.8f")
        summary = summarize(ledger)
        (HERE / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{len(ledger)} session/mode/symbol records; checks: {summary['checks']}")
