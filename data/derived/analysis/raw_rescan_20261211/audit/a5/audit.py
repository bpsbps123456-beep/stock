"""Independent replay. Run from any directory with Python, pandas, numpy and pyarrow."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import file_digest, sha256
from itertools import product
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CANDIDATES = HERE.parent.parent / "cands"
SHOCK = "opening-shock-six-supports"
EMA = "ema60-equity-3pct-deviation"
ET = ZoneInfo("America/New_York")
KST = ZoneInfo("Asia/Seoul")
BEGIN = pd.Timestamp("2026-07-01", tz=ET)
END = pd.Timestamp("2026-12-11", tz=ET)
OHLC = ["Open", "High", "Low", "Close"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def input_manifest(candidate, verified):
    manifest = read_json(CANDIDATES / candidate / "inputs_manifest.json")
    inventory = []
    for item in manifest["files"]:
        path = ROOT / item["path"]
        if path not in verified:
            with path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            rows = pq.ParquetFile(path).metadata.num_rows if path.suffix == ".parquet" else None
            verified[path] = (digest, rows, path.stat().st_size)
        expected = item["sha256"], item["rows"], item["bytes"]
        actual = verified[path]
        if path.suffix != ".parquet":
            actual = (actual[0], expected[1], actual[2])
        if actual != expected:
            raise ValueError(f"Changed source: {item['path']}")
        inventory.append(f"{item['path']} {item['sha256']}")
    digest = sha256("\n".join(inventory).encode()).hexdigest()
    if digest != manifest["combined_sha256"]:
        raise ValueError("Changed manifest")
    return manifest


def paths(manifest, parent):
    return [ROOT / entry["path"] for entry in manifest["files"] if Path(entry["path"]).parent.name == parent]


def bars(raw, width):
    o, h, l, c = raw[OHLC].to_numpy().T
    if not len(raw):
        return raw[OHLC]
    step = 60 * width * 1_000_000
    stamp = raw.index.as_unit("us").asi8 // step * step
    start = np.r_[0, np.flatnonzero(stamp[1:] != stamp[:-1]) + 1]
    end = np.r_[start[1:] - 1, len(raw) - 1]
    values = np.column_stack((o[start], np.maximum.reduceat(h, start), np.minimum.reduceat(l, start), c[end]))
    index = pd.to_datetime(stamp[start], unit="us", utc=True).tz_convert(ET)
    return pd.DataFrame(values, index=index, columns=OHLC).dropna()


def minute_of_day(index):
    return np.asarray(index.hour * 60 + index.minute)


def awake(index):
    if isinstance(index, pd.DatetimeIndex):
        return index.tz_convert(KST).hour >= 8
    return index.astimezone(KST).hour >= 8


def session(ts):
    minute = ts.hour * 60 + ts.minute
    if 240 <= minute < 570:
        return "pre"
    if 570 <= minute < (780 if str(ts.date()) == "2026-11-27" else 960):
        return "regular"
    if minute < 1200 and minute >= 570:
        return "after"
    return "overnight"


@dataclass
class Trade:
    symbol: str
    signal: pd.Timestamp
    entry: pd.Timestamp
    buy: float
    exit: pd.Timestamp | None
    sell: float | None
    reason: str
    marks: tuple = ()
    eligible: int = 1
    first_touch: pd.Timestamp | None = None

    @property
    def change(self):
        return self.sell / self.buy - 1

    def detail(self):
        return {
            "symbol": self.symbol, "signal_et": self.signal.isoformat(),
            "entry_et": self.entry.isoformat(), "buy": self.buy, "exit_et": self.exit.isoformat(),
            "sell": self.sell, "return": self.change, "reason": self.reason,
            "entry_session": session(self.entry),
            "exit_session": "regular" if self.reason in ("loc", "limit", "stop", "next_open") else session(self.exit),
            "same_bar_candidates": self.eligible,
            "first_minute_touch_et": self.first_touch.isoformat() if self.first_touch is not None else None,
        }


def account(ideas, accept_same_time=False):
    rows = []
    last_exit = BEGIN - pd.Timedelta(days=1)
    for idea in sorted(ideas, key=lambda row: (row.signal, row.symbol)):
        if idea.signal < last_exit or (idea.signal == last_exit and not accept_same_time):
            continue
        if idea.exit is None:
            return rows, idea
        rows.append(idea)
        last_exit = idea.exit
    return rows, None


def drawdown(nav):
    return float(np.min(nav / np.maximum.accumulate(nav) - 1))


def stats(rows):
    ret = np.array([t.change for t in rows])
    nav = np.r_[1, np.cumprod(1 + ret)]
    marked = [1.]
    for i, row in enumerate(rows):
        marked.extend(nav[i] * mark / row.buy for mark in row.marks)
        marked.append(nav[i + 1])
    return {
        "trades": len(rows), "cum": float(nav[-1] - 1), "mdd": drawdown(nav),
        "mdd_marked_rth_close_and_exits": drawdown(np.array(marked)),
        "win": float(np.mean(ret > 0)) if rows else None,
        "mean": float(np.mean(ret)) if rows else None,
        "std": float(np.std(ret)) if rows else None,
        "cum_without_top_3": float(np.prod(1 + np.sort(ret)[:-3]) - 1),
        "cost_sensitivity": {
            str(cost): float(np.prod((1 + ret) * (1 - cost) / (1 + cost)) - 1)
            for cost in (0.001, 0.0025)
        },
        "worst_trade": min(rows, key=lambda t: t.change).detail() if rows else None,
    }


def periods(rows):
    months = defaultdict(list)
    days = defaultdict(list)
    for row in rows:
        days[str(row.exit.date())].append(row)
        months[str(row.exit.date())[:7]].append(row)
    return {
        "jul_sep": stats([r for r in rows if r.exit.month <= 9]),
        "oct_dec": stats([r for r in rows if r.exit.month >= 10]),
        "monthly": {k: stats(v) for k, v in months.items()},
        "daily": {k: {"trades": len(v), "cum": float(np.prod([1 + t.change for t in v]) - 1)}
                  for k, v in days.items()},
    }


def summarize(rows, unfinished, include_details=True):
    details = [row.detail() for row in rows]
    report = {
        "metrics": stats(rows), "periods": periods(rows),
        "unclosed": None if unfinished is None else {
            "symbol": unfinished.symbol, "entry": str(unfinished.entry), "buy": unfinished.buy,
        },
        "sessions": {
            side: {name: counts.get(name, 0) for name in ("regular", "pre", "after", "overnight")}
            for side in ("entry", "exit")
            for counts in [Counter(row[f"{side}_session"] for row in details)]
        },
        "entry_00_to_08_kst": sum(not awake(row.entry) for row in rows),
        "exit_00_to_08_kst": sum(not awake(row.exit) for row in rows),
        "exits_by_type": dict(Counter(row.reason for row in rows)),
        "multi_symbol_fill_bars_taken": sum(row.eligible > 1 for row in rows),
    }
    if include_details:
        report["ledger"] = details
    return report


def screen_shocks(manifest):
    universe = read_json(paths(manifest, "bars")[0])
    daily = pd.concat([pd.read_parquet(path) for path in paths(manifest, "daily")])
    daily["day"] = daily["stamp"].dt.date
    daily = daily.sort_values(["symbol", "day"]).set_index(["symbol", "day"])
    groups = daily.groupby(level="symbol")
    daily["c0"] = groups.Close.shift()
    daily["next_open"] = groups.Open.shift(-1)
    shares = pd.Series({symbol: info["cap"] / info["price"] for symbol, info in universe.items()
                        if info.get("price") and info.get("cap")}, name="shares")
    daily = daily.join(shares, on="symbol")
    good = (
        (daily.index.get_level_values("day") >= BEGIN.date())
        & (daily.index.get_level_values("day") < END.date())
        & (daily.Low / daily.c0 <= 0.945)
        & (daily.Open / daily.c0 > 0.40)
        & (daily.c0 * daily.shares >= 1e9)
    )
    saved = pd.read_parquet(paths(manifest, "cache")[0]).set_index(["symbol", "day"])
    actual = daily.index[good]
    return daily, actual, saved


def pivot_prices(ohlc, span, edges=True):
    lower = np.pad(ohlc[:, 2], span, constant_values=np.inf) if edges else ohlc[:, 2]
    upper = np.pad(ohlc[:, 1], span, constant_values=-np.inf) if edges else ohlc[:, 1]
    lows = np.lib.stride_tricks.sliding_window_view(lower, 2 * span + 1)
    highs = np.lib.stride_tricks.sliding_window_view(upper, 2 * span + 1)
    low = np.where(lows[:, span] == lows.min(axis=1), lows[:, span], np.nan)
    high = np.where(highs[:, span] == highs.max(axis=1), highs[:, span], np.nan)
    return np.column_stack((low, high))


def support_centers(values):
    levels = []
    for value in sorted(v for v in values if np.isfinite(v)):
        if not levels or value > levels[-1] * 1.005:
            levels.append(value)
    return levels


def shock_signals(today, yesterday, close, grouping="cropped_edges", width=5):
    span = 15 // width
    edges = grouping == "cropped_edges"
    if not len(today) or not len(yesterday) or (not edges and min(len(today), len(yesterday)) < 2 * span + 1):
        return []
    ohlc = today.to_numpy()
    previous = pivot_prices(yesterday.to_numpy(), span, edges).ravel()
    confirmed = pivot_prices(ohlc, span, edges)
    minutes = minute_of_day(today.index) + width
    high = np.maximum.accumulate(ohlc[:, 1])
    low = np.minimum.accumulate(ohlc[:, 2])
    output = []
    for i in np.flatnonzero((minutes >= 585) & (minutes < 660) & (ohlc[:, 3] <= close * 0.93)):
        through = max(0, i - (span if edges else 2 * span) + 1)
        available = np.r_[previous, confirmed[:through].ravel()]
        broken = support_centers(available[(available <= high[i]) & (available > ohlc[i, 3] * 1.002)])
        output.append((i, len(broken), float(low[i])))
    return output


def shock_order(symbol, today, signal, target, next_session, width=5, delayed=False, kst=False, loc=False):
    i, _, low = signal
    data = today.to_numpy()
    closes = today.index + pd.Timedelta(minutes=width)
    signal_time = closes[i]
    if delayed and i + 1 == len(today):
        return None
    entry_time = today.index[i + 1] if delayed else signal_time
    if kst and (not awake(signal_time) or not awake(entry_time)):
        return None
    buy = data[i + 1, 0] if delayed else data[i, 3]
    stop = low * 0.99
    limit = buy * (1 + target)
    for j in range(i + 1, len(data)):
        open_, high, low, _ = data[j]
        if low <= stop:
            return Trade(symbol, signal_time, entry_time, buy, closes[j], min(stop, open_), "stop")
        if high >= limit:
            return Trade(symbol, signal_time, entry_time, buy, closes[j], limit, "limit")
    if loc and data[-1, 3] >= stop:
        # Sell LOC at the existing stop price, checked against the closing print.
        return Trade(symbol, signal_time, entry_time, buy, closes[-1], data[-1, 3], "loc")
    exit_time, sell = next_session
    return Trade(symbol, signal_time, entry_time, buy, exit_time, sell, "next_open", (data[-1, 3],))


def shock_replay(manifest):
    daily, selected, saved = screen_shocks(manifest)
    configs = list(product((5, 6, 7), (630, 660), (0.02, 0.03, 0.04)))
    ideas = defaultdict(list)
    diagnostics = Counter()
    diagnostic_cases = defaultdict(list)
    diagnostics["screened_events"] = len(selected)
    for name, diff in (("new_only", selected.difference(saved.index)),
                       ("saved_only", saved.index.difference(selected))):
        diagnostics[f"screen_{name}"] = len(diff)
    audit_days = defaultdict(Counter)
    previous = {}
    previous_day = None
    next_dates = sorted(set(daily.index.get_level_values("day")))
    by_day = defaultdict(list)
    for symbol, day in selected:
        by_day[day].append(symbol)
    minute_files = [(pd.Timestamp(path.stem).date(), path) for path in sorted(paths(manifest, "m1"))]
    for i, (day, path) in enumerate(minute_files):
        tomorrow = minute_files[i + 1][0] if i + 1 < len(minute_files) else None
        needed = set(by_day[day]) | set(by_day[tomorrow])
        raw = pd.read_parquet(path, filters=[("symbol", "in", list(needed))]).set_index("stamp").sort_index()
        current = {symbol: group[OHLC] for symbol, group in raw.groupby("symbol", sort=False)}
        if previous_day is None or day not in by_day:
            previous = current
            previous_day = day
            continue
        pos = next_dates.index(day)
        next_day = next_dates[pos + 1] if pos + 1 < len(next_dates) else None
        for symbol in sorted(by_day[day]):
            audit_days[str(day)]["selected"] += 1
            if symbol not in current or symbol not in previous:
                diagnostics["missing_minute_pair"] += 1
                continue
            record = daily.loc[(symbol, day)]
            close = float(previous[symbol].Close.iloc[-1])
            if abs(close / record.c0 - 1) > 0.01:
                diagnostics["official_vs_minute_prevclose_above_1pct"] += 1
                audit_days[str(day)]["prevclose_above_1pct"] += 1
            if current[symbol].Low.min() > max(close, record.c0) * 0.93:
                continue
            next_open = (pd.Timestamp(next_day, tz=ET) + pd.Timedelta(hours=9, minutes=30),
                         float(record.next_open)) if next_day and pd.notna(record.next_open) else (None, None)
            for width in (5, 3):
                today = bars(current[symbol], width)
                yesterday = bars(previous[symbol], width)
                for grouping in ("cropped_edges", "full_edges") if width == 5 else ("cropped_edges",):
                    for close_mode, ref_close in (("minute", close), ("daily", float(record.c0))) if width == 5 else (("minute", close),):
                        signals = shock_signals(today, yesterday, ref_close, grouping, width)
                        settings = configs if width == 5 else [(6, 660, 0.03)]
                        for count, end_minute, target in settings:
                            hits = [s for s in signals if s[1] >= count
                                    and minute_of_day(today.index[s[0]:s[0] + 1])[0] + width < end_minute]
                            if not hits:
                                continue
                            signal = hits[0]
                            key = (grouping, close_mode, width, count, end_minute, target)
                            for mode in ("raw", "delayed", "kst", "kst_loc") if key[-3:] == (6, 660, 0.03) else ("raw",):
                                row = shock_order(symbol, today, signal, target, next_open, width,
                                                  delayed=mode != "raw", kst=mode.startswith("kst"), loc=mode == "kst_loc")
                                if row:
                                    ideas[key + (mode,)].append(row)
                            if key == ("cropped_edges", "minute", 5, 6, 660, 0.03):
                                causal_signal = next((hit for hit in hits if hit[2] / record.c0 <= 0.945), None)
                                if causal_signal is not None:
                                    ideas[key + ("causal_screen",)].append(
                                        shock_order(symbol, today, causal_signal, target, next_open, width)
                                    )
                            if key == ("cropped_edges", "minute", 5, 6, 660, 0.03):
                                audit_days[str(day)]["signals"] += 1
                                i = signal[0]
                                cutoff = today.index[i] + pd.Timedelta(minutes=width)
                                cropped = bars(current[symbol].loc[current[symbol].index < cutoff], width)
                                prefix = shock_signals(cropped, yesterday, ref_close, grouping, width)
                                diagnostics["prefix_signals_checked"] += 1
                                if [s for s in prefix if s[1] >= 6][:1] != [signal]:
                                    diagnostics["prefix_signal_mismatches"] += 1
                                if cropped.Low.min() / record.c0 > 0.945:
                                    diagnostics["full_day_screen_not_yet_true"] += 1
                                    diagnostic_cases["full_day_screen_not_yet_true"].append({
                                        "date": str(day), "symbol": symbol, "signal_et": cutoff.isoformat(),
                                        "prefix_low": float(cropped.Low.min()), "full_low": float(record.Low),
                                        "official_previous_close": float(record.c0), "minute_previous_close": close,
                                    })
            previous_day = day
        previous = current
    return ideas, {**diagnostics, "cases": dict(diagnostic_cases)}, audit_days


def ema_features(panel, hot_definition="previous_close"):
    clock = minute_of_day(panel.index)
    dates = panel.index.date
    half_day = dates == pd.Timestamp("2026-11-27").date()
    regular = (clock >= 570) & (clock < np.where(half_day, 780, 960))
    sessions = panel[regular].groupby(dates[regular])
    close = sessions.Close.last()
    ret = close.pct_change() if hot_definition == "previous_close" else close / sessions.Open.first() - 1
    hot = pd.Series(dates).map(ret.shift().ge(0.07)).fillna(False).to_numpy(dtype=bool)
    ema = panel.Close.ewm(span=60, adjust=False).mean().shift(1).to_numpy()
    delta = panel.Close.diff()
    ups = delta.clip(lower=0)
    downs = -delta.clip(upper=0)
    gain = ups.ewm(alpha=1 / 14, adjust=False).mean()
    loss = downs.ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    return ema, rsi.to_numpy(), hot & regular, regular


def ema_orders(symbol, raw, ideas, diagnostics):
    raw = raw.sort_index(kind="stable")
    raw = raw.loc[~raw.index.duplicated(keep="last")]
    clock = minute_of_day(raw.index)
    raw = raw[(clock >= 240) & (clock < 1200) & (raw.index < END)]
    panel = bars(raw, 3)
    index = panel.index
    stamps = index.to_pydatetime()
    dates = index.date
    o, _, l, c = panel.to_numpy().T
    allowed = awake(index)
    is_date = (index >= BEGIN) & (index < END)
    kst_index = index.tz_convert(KST)
    awake_at = kst_index.normalize() + pd.Timedelta(hours=8)
    awake_at += pd.to_timedelta(np.asarray(kst_index >= awake_at, dtype=int), unit="D")
    awake_pos = index.searchsorted(awake_at)
    allowed_positions = np.flatnonzero(allowed)
    # Map each 3-minute bar to the slice of raw minute observations it summarizes.
    raw_time = raw.index
    raw_stamps = raw_time.to_pydatetime()
    first_minute = raw_time.searchsorted(index)
    after_last_minute = raw_time.searchsorted(index + pd.Timedelta(minutes=3))
    raw_low = raw.Low.to_numpy()
    audited_fills = []
    for hot_definition in ("previous_close", "session_open"):
        ema, rsi, blocked, regular = ema_features(panel, hot_definition)
        rth_marks = np.flatnonzero(regular & ~np.r_[regular[1:] & (dates[1:] == dates[:-1]), False])
        for gap in (0.025, 0.03, 0.035):
            limit = ema * (1 - gap)
            for mode in ("raw", "kst", "kst_standing"):
                buy_limits = limit
                accept = is_date & ~blocked
                if mode == "kst":
                    accept &= allowed
                elif mode == "kst_standing":
                    buy_limits = np.where(allowed, limit, pd.Series(np.where(allowed & regular, limit, np.nan)).ffill().to_numpy())
                    days_with_order = set(dates[allowed & regular & ~blocked])
                    accept &= allowed | (regular & pd.Index(dates).isin(days_with_order))
                fills = np.flatnonzero(accept & (l <= buy_limits))
                if mode == "raw" and gap == 0.03 and hot_definition == "previous_close":
                    audited_fills.extend(fills)
                touches = [
                    raw_stamps[lo + np.flatnonzero(raw_low[lo:hi] <= buy_limits[i])[0]]
                    for i, lo, hi in zip(fills, first_minute[fills], after_last_minute[fills])
                ]
                mark_starts = rth_marks.searchsorted(fills)
                buy = np.minimum(o[fills], buy_limits[fills])
                for rsi_limit in (65, 70, 75):
                    rsi_signal = np.flatnonzero(rsi > rsi_limit)
                    rsi_pos = np.searchsorted(rsi_signal, fills, side="right")
                    after_rsi = np.r_[rsi_signal + 1, len(index)][rsi_pos]
                    exit_positions = np.minimum(after_rsi, awake_pos[fills])
                    reasons = np.where(after_rsi < awake_pos[fills], "rsi", "08_kst")
                    if mode != "raw":
                        exit_positions = np.r_[allowed_positions, len(index)][allowed_positions.searchsorted(exit_positions)]
                    mark_stops = rth_marks.searchsorted(exit_positions)
                    for i, end_i, price, reason, m0, m1, touch in zip(
                        fills, exit_positions, buy, reasons, mark_starts, mark_stops, touches
                    ):
                        out, sell = (stamps[end_i], o[end_i]) if end_i < len(index) else (None, None)
                        trade = Trade(symbol, stamps[i], stamps[i], price, out, sell, str(reason),
                                      tuple(c[rth_marks[m0:m1]]), first_touch=touch)
                        ideas[(hot_definition, gap, rsi_limit, mode)].append(trade)

    # A limit is available before the fill bucket. Check selection and touches on raw prefixes.
    full_ema, _, full_hot, _ = ema_features(panel)
    fills = audited_fills
    sample = np.asarray(fills)[np.linspace(0, len(fills) - 1, min(12, len(fills)), dtype=int)] if fills else []
    for i in sample:
        cutoff = index[i]
        prefix = bars(raw.loc[raw.index < cutoff + pd.Timedelta(minutes=3)], 3)
        ema, _, blocked, _ = ema_features(prefix)
        cap = ema[-1] * 0.97
        before_bucket = prefix.loc[prefix.index < cutoff, "Close"]
        resting_price = before_bucket.ewm(span=60, adjust=False).mean().iloc[-1] * 0.97
        diagnostics["prefix_signal_samples_checked"] += 1
        if resting_price != cap or cap != full_ema[i] * 0.97 or blocked[-1] != full_hot[i] or prefix.Low.iloc[-1] > cap:
            diagnostics["prefix_signal_mismatches"] += 1
        touch = raw.loc[(raw.index >= cutoff) & (raw.index < cutoff + pd.Timedelta(minutes=3))]
        if touch.index[touch.Low <= cap][0] > cutoff:
            diagnostics["sample_touches_after_bucket_start"] += 1


def ema_replay(manifest):
    ideas = defaultdict(list)
    diagnostics = Counter()
    members = defaultdict(list)
    for source in ("alp1m_2026h1", "alp1m", "summer", "alp1m_2026q4", "fall", "tail"):
        for path in paths(manifest, source):
            members[path.stem].append(path)
    diagnostics["universe_symbols"] = len(members)
    original = {path.stem.split("_", 1)[1] for path in paths(manifest, "dip_raw_1010")}
    universe_check = {
        "original_cached_count": len(original),
        "missing_from_original": sorted(members.keys() - original),
        "missing_from_sip": sorted(original - members.keys()),
    }
    for symbol, files in sorted(members.items()):
        try:
            raw = pd.concat([pd.read_parquet(path, columns=OHLC) for path in files])
            ema_orders(symbol, raw, ideas, diagnostics)
        except Exception as exc:
            exc.add_note(f"Symbol: {symbol}")
            raise
    return ideas, {**diagnostics, "universe_check": universe_check}


def compare(actual, expected):
    keys = ("trades", "cum", "mdd", "mdd_marked_rth_close_and_exits", "win", "mean",
            "std", "cum_without_top_3")
    return {
        key: {"expected": expected[key], "actual": actual[key], "delta": actual[key] - expected[key]}
        for key in keys if expected.get(key) is not None and actual.get(key) is not None
    }


def reference(candidate):
    return read_json(CANDIDATES / candidate / "results" / "result.json")


def evaluate(rows, unfinished, expected=None, details=True):
    value = summarize(rows, unfinished, details)
    if expected:
        value["stage2_comparison"] = compare(value["metrics"], expected)
    return value


def diff_by_entry_date(one, other):
    result = []
    for trades in (one, other):
        by_date = defaultdict(list)
        for trade in trades:
            day = str(trade.entry.date())
            by_date[day].append((trade.symbol, trade.change))
        result.append(by_date)
    left, right = result
    return {
        day: {"base": left[day], "changed": right[day]}
        for day in sorted(left.keys() | right.keys())
        if left[day] != right[day]
    }


def shock_config(config):
    hours, minutes = map(int, config["entry_end_et_exclusive"].split(":"))
    return config["lines"], hours * 60 + minutes, config["tp"]


def ema_config(config):
    return config["gap"], config["rsi"]


def yahoo_shock_check(manifest):
    saved_path = next(path for path in paths(manifest, "results") if path.name == "supports_trades.csv")
    saved = pd.read_csv(saved_path)
    saved = saved[(saved.w == 15) & (saved.n == 6) & (saved.tp == 0.03) & (saved.stop == "all")
                  & (saved["at"] < "11:00")].drop_duplicates(["ticker", "day", "bar"])
    sources = {path.stem: path for group in ("lowfind", "hatta") for path in paths(manifest, group)}
    comparisons = Counter()
    differences = []
    for row in saved.to_dict("records"):
        width = row["bar"]
        path = sources.get(f"{5 if width == 5 else 1}m_{row['ticker']}_{row['day']}")
        if not path:
            continue
        raw = pd.read_parquet(path, columns=OHLC).sort_index()
        dates = raw.index.date
        day = pd.Timestamp(row["day"]).date()
        previous = max((d for d in dates if d < day), default=None)
        if previous is None:
            continue
        today, prior = raw[dates == day], raw[dates == previous]
        if width == 3:
            today, prior = bars(today, width), bars(prior, width)
        first = next((s for s in shock_signals(today, prior, prior.Close.iloc[-1], width=width)
                      if s[1] >= 6), None)
        computed = (today.index[first[0]] + pd.Timedelta(minutes=width)).strftime("%H:%M") if first else None
        comparisons[f"{width}m_checked"] += 1
        if computed == row["at"]:
            comparisons[f"{width}m_same_signal"] += 1
        else:
            differences.append({"symbol": row["ticker"], "date": row["day"], "width": width,
                                "original_et": row["at"], "independent_et": computed})
    return {"counts": dict(comparisons), "signal_differences": differences}


def forward_check(configured, use_same_time, stage2_forward):
    def window(start, end):
        start, end = pd.Timestamp(start, tz=ET), pd.Timestamp(end, tz=ET)
        tested = []
        for config, candidates in configured:
            rows, _ = account((t for t in candidates if start <= t.signal < end), use_same_time)
            result = stats([t for t in rows if t.exit < end])
            score = result["cum"] / abs(result["mdd"]) if result["mdd"] and result["trades"] >= 15 else None
            tested.append((config, result, score))
        return tested

    checks = []
    for entry in (stage2_forward, *stage2_forward["rolling_two_month"]):
        train = window(*entry["train"])
        test = {tuple(config.values()): result for config, result, _ in window(*entry["test"])}
        result = {"train": entry["train"], "test": entry["test"]}
        for kind, choose, eligible in (("raw", lambda t: t[1]["cum"], train),
                                       ("vol", lambda t: t[2], [t for t in train if t[2] is not None])):
            if not eligible:
                continue
            config, metric, _ = max(eligible, key=choose)
            checked = test[tuple(config.values())]
            match = next((s["metrics"] for s in entry[f"test_{kind}_winners"]["settings"]
                          if s["config"] == config), None)
            result[kind] = {"config": config, "train": metric, "test": checked,
                            "stage2_test_comparison": compare(checked, match) if match else None}
        checks.append(result)
    return checks


def full_replay(candidate, manifest):
    ref = reference(candidate)
    if candidate == SHOCK:
        ideas, diagnostics, days = shock_replay(manifest)
        diagnostics["original_yahoo"] = yahoo_shock_check(manifest)
        config_key = shock_config
        families = [(group, close, 5) for group, close in product(("cropped_edges", "full_edges"), ("minute", "daily"))]
    else:
        ideas, diagnostics = ema_replay(manifest)
        days = {}
        config_key = ema_config
        families = [("previous_close",), ("session_open",)]
    baseline_config = config_key(ref["baseline_config"])
    profiles = {}
    for family, same_time in product(families, (False, True)):
        rows, unclosed = account(ideas[family + baseline_config + ("raw",)], same_time)
        value = evaluate(rows, unclosed, ref["baseline_rule_metrics"], details=False)
        profiles["|".join(map(str, (*family, same_time)))] = value
    family, same_time = families[0], False
    results = {}
    settings = [
        ("baseline", baseline_config, "raw", ref["baseline_rule_metrics"]),
        ("kst", baseline_config, "kst", ref["implementable_kst"]["restricted_metrics"]),
    ]
    if candidate == SHOCK:
        settings.extend([
            ("kst_loc", baseline_config, "kst_loc", None),
            ("causal_screen", baseline_config, "causal_screen", None),
            ("delayed_unrestricted", baseline_config, "delayed", ref["confirmation"]["support_delayed"]),
        ])
    else:
        settings.append(("kst_standing", baseline_config, "kst_standing", None))
    for stage_key in ("max_point", "vol_adjusted_best"):
        for i, setting in enumerate(ref[stage_key]["settings"], 1):
            settings.append((f"{stage_key}_{i}", config_key(setting["config"]), "raw", setting["metrics"]))
    for label, config, mode, expected in settings:
        candidates = ideas[family + config + (mode,)]
        counts = Counter(t.signal for t in candidates)
        for t in candidates:
            t.eligible = counts[t.signal]
        rows, unclosed = account(candidates, same_time)
        results[label] = evaluate(rows, unclosed, expected)
        results[label]["config"] = config
        if label == "baseline":
            for period in ("jul_sep", "oct_dec"):
                results[label]["periods"][period]["stage2_comparison"] = compare(
                    results[label]["periods"][period], ref["period_metrics"][period]
                )
            results[label]["monthly_stage2_comparison"] = {
                month: compare(metric, ref["monthly"][month])
                for month, metric in results[label]["periods"]["monthly"].items()
                if isinstance(ref["monthly"], dict) and month in ref["monthly"]
            }
        if candidate == EMA and label in ("baseline", "kst"):
            minute_rows, minute_unclosed = account(
                (replace(t, signal=t.first_touch, entry=t.first_touch) for t in candidates), same_time
            )
            minute_report = evaluate(minute_rows, minute_unclosed, details=False)
            minute_report["changed_entry_dates"] = diff_by_entry_date(rows, minute_rows)
            results[label]["first_minute_priority_sensitivity"] = minute_report
        if label == "baseline":
            results[label]["ablation_changed_entry_dates"] = {
                "|".join(map(str, (*other_family, other_time))): diff_by_entry_date(
                    rows, account(ideas[other_family + config + (mode,)], other_time)[0]
                )
                for other_family, other_time in product(families, (False, True))
                if (other_family, other_time) != (family, same_time)
            }
    grid = []
    configured = []
    for spec in ref["grid_results"]:
        config = config_key(spec["config"])
        candidates = ideas[family + config + ("raw",)]
        configured.append((spec["config"], candidates))
        rows, unclosed = account(candidates, same_time)
        metric = stats(rows)
        grid.append({
            "config": spec["config"], "metrics": metric,
            "stage2_comparison": compare(metric, spec["metrics"]),
            "score": (metric["cum"] / abs(metric["mdd"]) if metric["mdd"] and len(rows) >= 15 else None),
        })
    forward = forward_check(configured, same_time, ref["forward"])
    return {
        "input_sha256": manifest["combined_sha256"], "verified_manifest_files": len(manifest["files"]),
        "family": family, "accept_signals_at_exit_timestamp": same_time,
        "diagnostics": diagnostics, "screen_by_date": days, "results": results, "grid": grid,
        "forward": forward,
        "stage2_half_year_reference": ref["half_year_reference"],
        "grid_winners": {
            "cum": max(grid, key=lambda g: g["metrics"]["cum"])["config"],
            "vol_adjusted": max((g for g in grid if g["score"] is not None), key=lambda g: g["score"])["config"],
        },
        "document_ambiguity_profiles": profiles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", nargs="*", choices=[SHOCK, EMA])
    args = parser.parse_args()
    report_path = HERE / "audit.json"
    report = {}
    verified = {}
    for candidate in args.candidates or (SHOCK, EMA):
        manifest = input_manifest(candidate, verified)
        print(f"{candidate}: {len(manifest['files'])} inputs verified", flush=True)
        result = full_replay(candidate, manifest)
        print(candidate, {k: (v["metrics"]["trades"], v["metrics"]["cum"])
                          for k, v in result["results"].items()}, result["diagnostics"], flush=True)
        report[candidate] = result
    if args.candidates and report_path.exists():
        report = {**read_json(report_path), **report}
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
