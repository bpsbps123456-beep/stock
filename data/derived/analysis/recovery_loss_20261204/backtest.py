"""Backtest deterioration in dip recovery, close confirmation, and two-session persistence."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import exchange_calendars as xcals
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from premarket_recovery_20261204 import backtest as base  # noqa: E402

STEP = base.STEP
EPS = 1e-10
ACTIONS = ("intraday", "day1", "day2")


def prior_context(history):
    past = history.iloc[-10:]
    qualifying = past[past.available & past.regular_close.notna() & past.dip_at.notna()]
    half = int(qualifying.confirmed_at.notna().sum())
    closes = past.regular_close.iloc[-6:]
    up = len(closes) == 6 and closes.notna().all() and closes.iloc[-1] > closes.iloc[0] + EPS
    floor = closes.iloc[-5:].min() if len(closes) >= 5 and closes.iloc[-5:].notna().all() else None
    ready = bool(len(past) == 10 and len(qualifying) >= 3 and half * 2 > len(qualifying) and up)
    return dict(up=bool(up), past_dips=len(qualifying), past_halves=half, context=ready, floor=floor)


def loss_warning(frame, dip_at, peak, low):
    previous_below_end = None
    for bar in frame.loc[dip_at:].itertuples():
        end = bar.Index + STEP
        low = min(low, bar.close)
        midpoint = (peak + low) / 2
        below = bar.close < midpoint - EPS
        if end >= dip_at + 12 * STEP and below and previous_below_end == bar.Index:
            return end, midpoint, bar.close
        previous_below_end = end if below else None
    return None


def manual_tape(frames):
    opens = pd.concat([frame.open for frame in frames.values()])
    mins = opens.index.tz_convert(base.SEOUL)
    minutes = mins.hour * 60 + mins.minute
    assert opens.index.is_monotonic_increasing and not opens.index.has_duplicates
    return opens[(minutes >= 480) & (minutes <= 1435)]


def sale(tape, decision, terminal):
    idx = tape.index.searchsorted(decision + STEP)
    if idx == len(tape) or tape.index[idx] >= terminal:
        return None, None
    return tape.index[idx], float(tape.iloc[idx])


def score_actions(row, tape, close0, close1, terminal):
    terminal_price = tape.get(terminal)
    row["terminal_price"] = terminal_price
    for action, failed, decision in (("intraday", True, row["warn_at"]),
                                     ("day1", row["day1_failed"], close0),
                                     ("day2", row["day2_failed"], close1)):
        if failed is None:
            continue
        row[action + "_sell"] = failed
        if failed:
            sold_at, price = sale(tape, decision, terminal)
            row[action + "_at"] = sold_at
            row[action + "_price"] = price
            if price is not None and pd.notna(terminal_price):
                row[action + "_edge"] = 100 * (price - terminal_price) / row["warning_close"]
        elif pd.notna(terminal_price):
            row[action + "_edge"] = 0.


def replay():
    calendar = xcals.get_calendar("XNYS")
    days = calendar.sessions_in_range("2026-06-02", "2026-12-08")
    dates = [day.date().isoformat() for day in days]
    tested = [d for d in dates if d <= base.CUTOFF.tz_convert(base.ET).date().isoformat()]
    closes = {day.date().isoformat(): calendar.session_close(day) for day in days}
    feeds = {feed: base.read_feed(feed) for feed in ("boats", "sip")}
    original = base.replay()
    rows = []
    for symbol in base.CORE:
        frames = {d: base.day_bars(feeds, symbol, base.session_windows(calendar, pd.Timestamp(d))) for d in tested}
        tape = manual_tape(frames)
        for mode in base.MODES:
            sample = original[(original.symbol == symbol) & (original["mode"] == mode)].set_index("date").sort_index()
            skip_through = -1
            for i, (date, day) in enumerate(sample.iterrows()):
                assert date == tested[i]
                d1, d2 = dates[i+1:i+3]
                context = prior_context(sample.iloc[max(0, i-10):i])
                eligible = context["context"] and day.available and pd.notna(day.dip_at)
                close0 = day.regular_close
                close1 = sample.regular_close.get(d1)
                both = pd.notna(close0) and pd.notna(close1)
                observed = frames[date]
                row = dict(date=date, next_date=d1, terminal_date=d2, symbol=symbol, mode=mode,
                           available=day.available, complete=day.complete, eligible=bool(eligible),
                           dip_at=day.dip_at, dip_phase=day.phase, peak=day.peak, close0=close0, close1=close1,
                           last_seen_at=observed.index[-1] + STEP if len(observed) else None,
                           last_seen_close=observed.close.iloc[-1] if len(observed) else None,
                           selected=False, **context)
                if eligible and both:
                    floor = context["floor"] - EPS
                    row["break_when"] = "D0" if close0 < floor else "D1" if close1 < floor else "none"
                if eligible:
                    event = loss_warning(frames[date], day.dip_at, day.peak, day.dip_close)
                    if event:
                        at, line, warning_close = event
                        day1 = bool(close0 < line - EPS) if pd.notna(close0) else None
                        day2 = None
                        if day1 is False:
                            day2 = False
                        elif day1 and pd.notna(close1):
                            day2 = bool(close1 < line - EPS)
                        row.update(warn_at=at, line=line, warning_close=warning_close,
                                   lost_after_half=bool(pd.notna(day.confirmed_at) and day.confirmed_at < at),
                                   day1_failed=day1, day2_failed=day2, selected=i > skip_through)
                        if row["selected"]:
                            skip_through = i + 2
                        terminal = pd.Timestamp(d2 + " 23:55", tz=base.SEOUL).tz_convert("UTC")
                        score_actions(row, tape, closes[date], closes[d1], terminal)
                rows.append(row)
    ledger = pd.DataFrame(rows)
    for key in ("dip_at", "warn_at", "last_seen_at", "intraday_at", "day1_at", "day2_at"):
        ledger[key] = pd.to_datetime(ledger[key], utc=True).dt.tz_convert(base.ET)
    assert not ledger.duplicated(["date", "symbol", "mode"]).any()
    return ledger, closes


def diagnostics(data):
    alarms = data[data.warn_at.notna()]
    quiet = data[data.warn_at.isna()]
    breaks = alarms.break_when.ne("none")
    day1 = alarms.day1_failed.eq(True)
    day2 = alarms.day2_failed.eq(True)
    return dict(dip_days=len(data), warnings=len(alarms), quiet=len(quiet),
                breaks_warn=int(breaks.sum()), breaks_quiet=int(quiet.break_when.ne("none").sum()),
                break_same_day=int(alarms.break_when.eq("D0").sum()),
                rebroke_after_half=int(alarms.lost_after_half.eq(True).sum()),
                repaired_day0=int((~day1).sum()), failed_day0=int(day1.sum()),
                repaired_day1=int((day1 & ~day2).sum()), failed_both=int(day2.sum()),
                break_by_second_close_among_both=int((day2 & breaks).sum()))


def execution(data):
    usable = data.dropna(subset=[a + "_edge" for a in ACTIONS])
    result = dict(opportunities=len(data), comparable=len(usable), missing=len(data) - len(usable))
    for a in ACTIONS:
        gross, sold = usable[a + "_edge"], usable[a + "_sell"].eq(True)
        net = gross - .10 * sold
        stress = gross - .30 * sold
        actual = net[sold]
        result[a] = dict(sold=int(sold.sum()), mean_0=float(gross.mean()) if len(net) else None,
                         mean_10=float(net.mean()) if len(net) else None,
                         mean_30=float(stress.mean()) if len(net) else None,
                         median_10=float(net.median()) if len(net) else None,
                         mean_per_sale_10=float(actual.mean()) if len(actual) else None,
                         helped=int((actual > 0).sum()), hurt=int((actual < 0).sum()),
                         best=float(actual.max()) if len(actual) else None,
                         worst=float(actual.min()) if len(actual) else None)
    return result


def summarize(ledger):
    dates = sorted(set(ledger[ledger.complete].date))
    periods = {"all": (dates[0], dates[-1]), "design": (dates[0], "2026-08-31"),
               "forward": ("2026-09-01", dates[-1]), "recent63": (dates[-63], dates[-1])}
    for month in sorted({d[:7] for d in dates if d >= "2026-09-01"}):
        ds = [d for d in dates if d.startswith(month)]
        periods[month] = (ds[0], ds[-1])
    results = {}
    for name, (first, last) in periods.items():
        period = ledger[ledger.date.between(first, last)]
        results[name] = {}
        for (mode, sym), data in period.groupby(["mode", "symbol"]):
            diagnostics_rows = data[data.eligible & data.break_when.notna() & (data.next_date <= last)]
            actions = data[data.selected & (data.terminal_date <= last)]
            results[name].setdefault(mode, {})[sym] = dict(days=len(data), regime_days=int(data.context.sum()),
                eligible_days=int(data.eligible.sum()), warning_days=int(data.warn_at.notna().sum()),
                diagnosis=diagnostics(diagnostics_rows), execution=execution(actions))
    checks = {}
    for a in ACTIONS:
        checks[a] = {}
        for sym in ("QQQ", "SOXX"):
            f = results["forward"]["pre"][sym]["execution"]
            q = results["recent63"]["pre"][sym]["execution"]
            checks[a][sym] = f["comparable"] >= 10 and (f[a]["mean_10"] or 0) > 0 and (q[a]["mean_30"] or 0) > 0
    return dict(periods=periods, cutoff=base.CUTOFF.isoformat(), results=results, checks=checks)


def pine_expected(ledger, closes):
    """Bits refer to individual chart alerts, with timestamps at the bar opening."""
    result = {}
    for (symbol, mode), rows in ledger.groupby(["symbol", "mode"]):
        marks = defaultdict(int)
        for r in rows[rows.warn_at.notna()].itertuples():
            def mark(at, bit):
                marks[str(int((at - STEP).timestamp() * 1000))] |= bit
            mark(r.warn_at, 1)
            if pd.notna(r.day1_failed):
                mark(closes[r.date], 2 if r.day1_failed else 4)
            if pd.notna(r.day1_failed) and r.day1_failed and pd.notna(r.day2_failed):
                mark(closes[r.next_date], 8 if r.day2_failed else 16)
        result.setdefault(symbol, {})[mode] = dict(marks)
    return result


if __name__ == "__main__":
    ledger, closes = replay()
    ledger.to_csv(HERE / "sessions.csv", index=False, float_format="%.8f")
    summary = summarize(ledger)
    (HERE / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (HERE / "cache").mkdir(exist_ok=True)
    (HERE / "cache" / "pine_expected.json").write_text(json.dumps(pine_expected(ledger, closes)), encoding="utf-8")
    print("Daily records:", len(ledger), "system checks:", summary["checks"])
