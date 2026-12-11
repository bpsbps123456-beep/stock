"""독립 감사. 저장소 루트에서 py -B data/derived/analysis/raw_rescan_20261211/audit/a3/audit.py."""
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path
import sys

import exchange_calendars as xcals
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SCAN = HERE.parents[1]
RESEARCH = SCAN.parent
ROOT = RESEARCH.parents[2]
sys.path.insert(0, str(ROOT))
from gbrc import manifest

ORIGINAL = RESEARCH / "red_run_short_20261207"
MINUTE = RESEARCH / "soxs_minute_run_20261211" / "cache"
DELTA = RESEARCH / "soxs_early_low_hold_20261211" / "cache" / "m1_SOXS_delta.parquet"
NY = "America/New_York"
SEOUL = "Asia/Seoul"
FIVE = pd.Timedelta(minutes=5)
SIGNAL_END = pd.Timestamp("2026-12-09 20:00", tz=NY).tz_convert("UTC")
EXIT_END = SIGNAL_END + pd.Timedelta(days=1)
OLD_END = pd.Timestamp("2026-12-04 20:00", tz=NY).tz_convert("UTC")
CAL = xcals.get_calendar("XNYS", start="2023-06-01", end="2027-12-31")
SCHEDULE = CAL.schedule
DAYS = SCHEDULE.index
OPENS = pd.DatetimeIndex(SCHEDULE["open"])
CLOSES = pd.DatetimeIndex(SCHEDULE["close"])
JULY = np.datetime64("2026-07-01")
OCT = np.datetime64("2026-10-01")
AGG = {"open": "first", "high": "max", "low": "min", "close": "last",
       "volume": "sum", "trades": "sum"}
IDS = {"r1": "soxs-r1-red-run", "u4": "soxs-u4-red-run", "j1": "soxs-j1-ema-flip",
       "dead": "soxs-ema-deadcross-four", "flip": "soxs-ema60flip-four-red"}


@dataclass(frozen=True)
class Setting:
    size: int
    count: int
    window: int
    cap: str
    target: float = 0.0
    stop: float = 0.0
    kst: bool = True


BASE = {
    "r1": Setting(40, 2, 20, "C1", .05, .05),
    "u4": Setting(40, 4, 0, "C0"),
    "j1": Setting(30, 2, 6, "C2", .08),
    "dead": Setting(40, 4, 20, "C0", kst=False),
    "flip": Setting(40, 4, 6, "C0", kst=False),
}


def grid(kind):
    caps = ["C0", "C1", "K2355"]
    if kind == "r1":
        return [Setting(40, n, span, "C1", limit, limit)
                for n, span, limit in product([1, 2, 3], [15, 20, 25], [.04, .05, .06])]
    if kind == "u4":
        return [Setting(m, n, 0, cap)
                for m, n, cap in product([35, 40, 45], [3, 4, 5], caps)]
    if kind == "j1":
        return [Setting(30, n, span, cap, target)
                for n, span, cap, target in product([2, 3], [3, 6, 9], ["C1", "C2"], [.06, .08, .10])]
    windows = [10, 20, 30] if kind == "dead" else [3, 6, 9]
    return [Setting(40, n, span, cap)
            for n, span, cap in product([3, 4, 5], windows, caps)]


def input_paths():
    paths = [ORIGINAL / "cache" / (feed + suffix + ".parquet")
             for feed, suffix in product(["boats", "sip"], ["_5Min", "_5Min_live"])]
    paths += [ORIGINAL / "cache" / "daily_yf.parquet", DELTA,
              ORIGINAL / "protocol.md", ORIGINAL / "report.md",
              ORIGINAL / "h2" / "protocol.md", ORIGINAL / "h2" / "report.md",
              ORIGINAL / "results" / "report_trades_U4_C0_kst.csv",
              MINUTE.parent / "BRIEF.md"]
    paths += [MINUTE / f"m1_{ticker}.parquet" for ticker in ("SOXS", "SOXL", "SOXX")]
    paths += [SCAN / "cands" / name / part for name, part in product(
        IDS.values(), ["card.md", "results/result.json"])]
    return paths


def read_inputs():
    historic, live = [], []
    for feed in ("sip", "boats"):
        for batch, suffix in ((historic, ""), (live, "_live")):
            path = ORIGINAL / "cache" / f"{feed}_5Min{suffix}.parquet"
            batch.append(pd.read_parquet(path).assign(feed=feed))
    old = pd.concat(historic, ignore_index=True)
    newer = pd.concat(live, ignore_index=True)
    minute = {s: pd.read_parquet(MINUTE / f"m1_{s}.parquet")
              for s in ("SOXS", "SOXL", "SOXX")}
    minute["SOXS"] = pd.concat([minute["SOXS"], pd.read_parquet(DELTA)], ignore_index=True)
    minute = {s: m.set_index("start").sort_index() for s, m in minute.items()}
    daily = pd.read_parquet(ORIGINAL / "cache" / "daily_yf.parquet")["SOXX"].dropna()
    return old, newer, minute, daily


def clean_open(frame):
    """04:00 봉의 뒤늦은 체결 정리. 바로 앞 야간 봉이 있는 날에 적용."""
    frame = frame.copy()
    idx = frame.index
    local = idx.tz_convert(NY)
    at_four = (local.hour == 4) & (local.minute == 0) & (frame["feed"] == "sip")
    previous = frame["close"].shift()
    one_bar = idx.to_series().diff().eq(FIVE)
    curated = at_four & one_bar
    frame.loc[curated, "open"] = previous[curated]
    frame.loc[curated, "high"] = frame.loc[curated, ["open", "close"]].max(axis=1)
    frame.loc[curated, "low"] = frame.loc[curated, ["open", "close"]].min(axis=1)
    return frame


def five_minutes(old, live, minute, ticker, r1, sip_only):
    original = old[old["symbol"] == ticker].set_index("start")
    if r1:
        supplement = live[live["symbol"] == ticker].set_index("start")
        original = pd.concat([original, supplement])
    original = original[~original.index.duplicated(keep="first")].sort_index()
    m1 = minute[ticker].loc[OLD_END:]
    if sip_only:
        m1 = m1[m1["feed"] == "sip"]
        original = original[original["feed"] == "sip"]
    boundary = m1.index.floor("5min")
    merged = m1.groupby(boundary).agg({**AGG, "feed": "first"})
    original = original.drop(columns="symbol")
    frame = pd.concat([original, merged])
    frame = frame[~frame.index.duplicated(keep="first")].sort_index()
    # Normalize the UTC index to ns for comparison with numeric ledgers.
    frame.index = frame.index.as_unit("ns")
    return clean_open(frame.loc[frame.index < EXIT_END])


def segment(index):
    local = index.tz_convert(NY)
    return local.hour * 60 + local.minute


def order_time(index):
    return (index.tz_convert(SEOUL).hour >= 8)


def daily_tape(old_daily, minutes, cutoff):
    completion = pd.Series(CLOSES, index=DAYS)
    old_daily = old_daily.copy()
    old_daily.index = pd.DatetimeIndex(old_daily.index).tz_localize(None)
    retained = old_daily[old_daily.index.isin(DAYS)]
    first_new = retained.index.max()
    # Use the final recorded SIP minute inside each newly completed RTH session.
    new = []
    for day, start, end in zip(DAYS, OPENS, CLOSES):
        if day <= first_new or end > cutoff:
            continue
        eligible = minutes.loc[(minutes.index >= start) & (minutes.index < end)]
        if not eligible.empty:
            new.append((day, eligible["close"].iat[-1]))
    extended = pd.concat([retained, pd.Series(dict(new), dtype=float)])
    extended.index = pd.DatetimeIndex(extended.index)
    extended.index = pd.DatetimeIndex(completion.loc[extended.index])
    return extended.loc[:cutoff]


def event_tape(kind, cfg, source, daily, cutoff=SIGNAL_END, gap_policy="interrupted"):
    # Do not finalize the trailing window merely because the raw tape ends.
    source = source.loc[source.index + FIVE <= cutoff]
    anchor = 0 if kind == "r1" else 20 * 60
    ny = source.index.tz_convert(NY).tz_localize(None)
    minutes_since_anchor = (ny.hour * 60 + ny.minute - anchor) % 1440
    start = source.index - pd.to_timedelta(minutes_since_anchor % cfg.size, unit="min")
    width = np.minimum(cfg.size, 1440 - minutes_since_anchor // cfg.size * cfg.size)
    end = start + pd.to_timedelta(width, unit="min")
    # Group every observed five-minute bar. Empty windows have no OHLC.
    labeled = source.assign(window_end=end)
    grouped = labeled.groupby("window_end", sort=True)
    candles = grouped.agg({"open": "first", "close": "last", "low": "min"})
    red = candles["close"] < candles["open"]
    elapsed = candles.index.to_series().diff()
    # A missing intraday part interrupts consecutive bars. Carry the observed
    # candle sequence through the ordinary weekend or holiday closure.
    gap = (elapsed > pd.Timedelta(hours=2)) & (elapsed < pd.Timedelta(days=1))
    if gap_policy == "observed_only":
        gap[:] = False
    elif gap_policy == "one_hour":
        gap = elapsed > pd.Timedelta(hours=1)
    runs = red.groupby((~red | gap).cumsum()).cumsum()

    fast = candles["close"].ewm(span=20, adjust=False).mean()
    slow = candles["close"].ewm(span=60, adjust=False).mean()
    slope = slow.diff(3)
    if kind in ("flip", "j1"):
        filtered = slope.lt(0) & slope.shift().rolling(cfg.window, min_periods=1).max().gt(0)
    elif kind == "dead":
        cross = fast.lt(slow) & fast.shift().ge(slow.shift())
        filtered = cross.rolling(cfg.window, min_periods=1).max().astype(bool)
    else:
        filtered = pd.Series(True, index=candles.index)

    if kind in ("j1", "dead"):
        armed = runs.shift().eq(cfg.count - 1) & filtered.shift(fill_value=False) & ~gap
        previous_low = candles["low"].shift().reindex(end).to_numpy()
        candidates = labeled.loc[armed.reindex(end).to_numpy() &
                                 (labeled["close"].to_numpy() < previous_low)]
        first = candidates[~candidates["window_end"].duplicated(keep="first")]
        times = first.index + FIVE
        feature_times = candles.index.to_series().shift().reindex(first["window_end"]).array
    else:
        times = candles.index[runs.eq(cfg.count) & filtered]
        feature_times = times.array

    events = pd.Series(feature_times, index=times, name="feature_close")
    events = events.loc[:cutoff]
    if kind == "r1":
        allowed = daily.lt(daily.ewm(span=cfg.window, adjust=False).mean())
        eligible = allowed.reindex(events.index, method="ffill").fillna(False)
        events = events[eligible]
    return events


def market_phase(when):
    calendar_day = when.tz_convert(NY).tz_localize(None).normalize()
    i = DAYS.searchsorted(calendar_day)
    if i < len(DAYS) and DAYS[i] == calendar_day and OPENS[i] <= when < CLOSES[i]:
        return "regular"
    h = when.tz_convert(NY).hour
    if h < 4 or h >= 20:
        return "overnight"
    return "pre" if h < 9 or (h == 9 and when.minute < 30) else "after"


@dataclass(frozen=True)
class Trade:
    signal: pd.Timestamp
    entry: pd.Timestamp
    exit: pd.Timestamp
    fill_bar_start: pd.Timestamp
    session: pd.Timestamp
    entry_px: float
    exit_px: float
    how: str

    @property
    def ret(self):
        return self.exit_px / self.entry_px - 1


class Execution:
    def __init__(self, frame, regular_only=False):
        self.frame = frame
        self.ts = frame.index
        self.o = frame["open"].to_numpy()
        self.h = frame["high"].to_numpy()
        self.l = frame["low"].to_numpy()
        self.c = frame["close"].to_numpy()
        self.kst = order_time(self.ts)
        self.first_pre = segment(self.ts) == 240
        wall = self.ts.tz_convert(NY).tz_localize(None)
        self.sessions = DAYS.searchsorted(wall.normalize() +
                                          pd.to_timedelta((wall.hour >= 20).astype(int), unit="D"))
        # The opening auction is included. The closing auction is a dedicated LOC fill.
        self.regular = ((self.ts >= OPENS[self.sessions]) & (self.ts < CLOSES[self.sessions]))
        self.regular_only = regular_only
        self.entries = np.flatnonzero(~self.first_pre &
                                      (self.regular if regular_only else True))
        self.entry_times = self.ts[self.entries]
        k = self.ts.tz_convert(SEOUL)
        self.k2355 = self.ts[(k.hour == 23) & (k.minute == 55)]

    def run(self, events, cfg, *, entry_bar_exits=False):
        trades = []
        unclosed = []
        available = pd.Timestamp.min.tz_localize("UTC")
        for signal in events.index:
            if signal < available or (cfg.kst and not order_time(pd.DatetimeIndex([signal]))[0]):
                continue
            slot = self.entry_times.searchsorted(signal)
            if slot == len(self.entries):
                continue
            j = self.entries[slot]
            entry = self.ts[j]
            if entry - signal > 3 * FIVE or (cfg.kst and not self.kst[j]):
                continue
            session = DAYS[self.sessions[j]]
            if session.to_datetime64() < JULY:
                continue
            if cfg.cap == "K2355":
                close_i = self.k2355.searchsorted(entry + 12 * FIVE)
                cap = self.k2355[close_i] if close_i < len(self.k2355) else None
            else:
                first_close = CLOSES.searchsorted(entry, side="right")
                cap = CLOSES[first_close + int(cfg.cap[1])]

            n = self.ts.searchsorted(cap) if cap is not None else len(self.ts)
            price = self.o[j]
            take = price * (1 + cfg.target)
            stop = price * (1 - cfg.stop)
            # The nominated results activate exits from the next bar.
            # The opening bar can be included as a separate sensitivity.
            possible = np.arange(j if entry_bar_exits else j + 1, n)
            if self.regular_only:
                possible = possible[self.regular[possible]]
            stop_hits = cfg.stop > 0 and (self.l[possible] <= stop)
            take_hits = cfg.target > 0 and (self.h[possible] >= take * 1.0002)
            hits = np.flatnonzero(stop_hits | take_hits)
            if len(hits):
                hit = possible[hits[0]]
                if cfg.stop and self.l[hit] <= stop:
                    fill, how = min(stop, self.o[hit]), "SL"
                else:
                    fill, how = max(take, self.o[hit]), "TP"
                bar, exit_at = self.ts[hit], self.ts[hit] + FIVE
            elif cap is not None and cap < EXIT_END and n < len(self.ts) and self.ts[n] == cap:
                bar = exit_at = cap
                fill, how = self.o[n], "K2355" if cfg.cap == "K2355" else "LOC"
            elif cap is not None and cap < EXIT_END and 0 < n and self.ts[n - 1] == cap - FIVE:
                bar, exit_at = self.ts[n - 1], cap
                fill, how = self.c[n - 1], "LOC_fallback"
            else:
                unclosed.append({"signal": signal.isoformat(), "entry": entry.isoformat()})
                break
            trades.append(Trade(signal, entry, exit_at, bar, session, price, fill, how))
            available = exit_at
        return trades, unclosed


def score(trades):
    r = np.array([t.ret for t in trades])
    nav = np.r_[1, np.cumprod(1 + r)]
    dd = float((nav / np.maximum.accumulate(nav) - 1).min())
    cum = float(nav[-1] - 1)
    return {"trades": len(r), "cum": cum, "mdd": dd,
            "win": float((r > 0).mean()) if len(r) else None,
            "mean": float(r.mean()) if len(r) else None,
            "std": float(r.std(ddof=1)) if len(r) > 1 else None,
            "worst": float(r.min()) if len(r) else None,
            "cum_ex_top3": float(np.prod(1 + np.sort(r)[:-3]) - 1),
            "vol_score": cum / abs(dd) if len(r) >= 15 and dd < 0 else None}


def quarter_scores(trades):
    before = [t for t in trades if t.session.to_datetime64() < OCT]
    after = [t for t in trades if t.session.to_datetime64() >= OCT]
    return {"jul_sep": score(before), "oct_dec": score(after)}


def details(trades, unclosed, engine):
    opening_nav = [1.0]
    capital = 1.0
    for t in trades:
        opens = OPENS[(OPENS > t.entry) & (OPENS < t.exit)]
        marks = engine.frame["open"].reindex(opens).dropna().to_numpy()
        opening_nav.extend(capital * marks / t.entry_px)
        capital *= 1 + t.ret
        opening_nav.append(capital)
    curve = np.array(opening_nav)
    r = np.array([1 + t.ret for t in trades])
    return {**score(trades), **quarter_scores(trades),
            "monthly": {f"2026-{m:02d}": score([t for t in trades if t.session.month == m])
                        for m in range(7, 13)},
            "mdd_marked_at_regular_opens": float(
                (curve / np.maximum.accumulate(curve) - 1).min()),
            "one_way_cost_sensitivity": {str(cost): float(
                np.prod(r * (1 - cost) / (1 + cost)) - 1) for cost in (.001, .0025)},
            "unclosed": unclosed}


def ledger(trades):
    return [{"signal": t.signal.value, "entry": t.entry.value, "exit": t.exit.value,
             "fill_bar_start": t.fill_bar_start.value, "session": t.session.date().isoformat(),
             "entry_px": t.entry_px, "exit_px": t.exit_px, "ret": t.ret, "how": t.how}
            for t in trades]


def stamp(n):
    return pd.Timestamp(n, unit="ns", tz="UTC").tz_convert(NY).isoformat()


def differences(actual, stated):
    left = {t["signal"]: t for t in actual}
    right = {t["signal"]: t for t in stated}
    dates = {"auditor_only": [stamp(t) for t in sorted(set(left) - set(right))],
             "stage2_only": [stamp(t) for t in sorted(set(right) - set(left))]}
    fields = ("entry", "exit", "fill_bar_start", "entry_px", "exit_px", "ret", "how")
    dates["both_but_different"] = []
    for t in sorted(set(left) & set(right)):
        changes = {key: {"independent": left[t][key], "stage2": right[t][key]}
                   for key in fields if left[t][key] != right[t][key] and
                   (key not in ("entry_px", "exit_px", "ret") or
                    abs(left[t][key] - right[t][key]) > 1e-10)}
        if changes:
            dates["both_but_different"].append({"signal_et": stamp(t), "changes": changes})
    dates["matched"] = len(set(left) & set(right)) - len(dates["both_but_different"])
    return dates


def compare_metrics(actual, expected):
    values = {}
    for key in ("trades", "cum", "mdd"):
        a, b = actual[key], expected[key]
        values[key] = {"audit": a, "stage2": b, "delta": a - b}
    return {"values": values, "match": all(abs(v["delta"]) < 1e-10 for v in values.values())}


def fill_fact(when, frame, how):
    bar = frame.loc[when]
    phase = "regular" if how.startswith("LOC") else market_phase(when)
    return {"et": when.tz_convert(NY).isoformat(), "kst": when.tz_convert(SEOUL).isoformat(),
            "phase": phase, "feed": bar["feed"], "volume_shares": int(bar["volume"]),
            "bar_trade_count": int(bar["trades"]), "outside_08_24_kst": when.tz_convert(SEOUL).hour < 8}


def distribution(facts):
    summary = {}
    for key in ("volume_shares", "bar_trade_count"):
        if facts:
            x = [f[key] for f in facts]
            summary[key] = {"min": min(x), "p10": float(np.quantile(x, .1)),
                            "median": float(np.median(x)), "max": max(x)}
        else:
            summary[key] = None
    return summary


def execution_audit(trades, frame):
    rows = [{"signal_et": t.signal.tz_convert(NY).isoformat(), "type": t.how,
             "entry": fill_fact(t.entry, frame, "entry"),
             "exit": fill_fact(t.fill_bar_start, frame, t.how)} for t in trades]
    counts = {}
    for side in ("entry", "exit"):
        facts = [r[side] for r in rows]
        counts[side] = {"phase": dict(Counter(f["phase"] for f in facts)),
                        "feed": dict(Counter(f["feed"] for f in facts)),
                        "phase_feed": dict(Counter(f"{f['phase']}:{f['feed']}" for f in facts)),
                        "outside_kst": sum(f["outside_08_24_kst"] for f in facts),
                        "bar_liquidity": distribution(facts)}
    targets = [r["exit"] for r in rows if r["type"] == "TP"]
    return {"counts": counts, "trades_with_either_end_outside_kst": sum(
                r["entry"]["outside_08_24_kst"] or r["exit"]["outside_08_24_kst"] for r in rows),
            "exit_outside_kst_by_type": dict(Counter(
                r["type"] for r in rows if r["exit"]["outside_08_24_kst"])),
            "targets": {"count": len(targets), "phase_feed": dict(Counter(
                f"{f['phase']}:{f['feed']}" for f in targets)),
                "all_target_bars": distribution(targets),
                "target_bars_by_feed": {f: distribution([x for x in targets if x["feed"] == f])
                                        for f in ("boats", "sip")},
                "target_bars_under_100_shares": sum(f["volume_shares"] < 100 for f in targets),
                "target_bars_under_10_trades": sum(f["bar_trade_count"] < 10 for f in targets)},
            "fills": rows}


def causal_check(kind, cfg, source, daily, events, trades):
    """Peel away the future feed at each executed signal, and one minute before it."""
    missing = []
    premature = []
    later_feature = []
    for t in trades:
        cut = t.signal
        prior = cut - pd.Timedelta(minutes=1)
        cut_source = source.loc[source.index + FIVE <= cut]
        cut_daily = daily.loc[:cut]
        rebuilt = event_tape(kind, cfg, cut_source, cut_daily, cutoff=cut)
        expected = events.loc[:cut]
        if not rebuilt.equals(expected):
            missing.append(cut.tz_convert(NY).isoformat())
        prior_source = cut_source.loc[cut_source.index + FIVE <= prior]
        before = event_tape(kind, cfg, prior_source, cut_daily.loc[:prior], cutoff=prior)
        if not before.equals(expected.loc[:prior]):
            premature.append(cut.tz_convert(NY).isoformat())
        if events.loc[cut] > cut:
            later_feature.append(cut.tz_convert(NY).isoformat())
    return {"checkpoints": len(trades), "confirmed_signal_prefixes": len(trades) - len(missing),
            "prefix_mismatch_et": missing, "one_minute_before_mismatch_et": premature,
            "feature_closes_after_signal_et": later_feature,
            "unclosed_candle_used_as_feature": bool(later_feature),
            "signal_candle_minutes": cfg.size, "break_input_minutes": 5 if kind in ("j1", "dead") else None}


def setting_key(kind, cfg):
    return kind, cfg.size, cfg.count, cfg.window


def config_run(kind, cfg, source, daily, engine, cache):
    key = setting_key(kind, cfg)
    if key not in cache:
        cache[key] = event_tape(kind, cfg, source, daily)
    events = cache[key]
    return events, engine.run(events, cfg)


def measure_u4_gap(source, daily, engine, corrected_trades):
    cfg = BASE["u4"]
    carried = event_tape("u4", cfg, source, daily, gap_policy="observed_only")
    strict = event_tape("u4", cfg, source, daily, gap_policy="one_hour")
    original_csv = pd.read_csv(ORIGINAL / "results" / "report_trades_U4_C0_kst.csv")
    calendar_cut = pd.Timestamp("2026-09-09 06:00", tz=NY).tz_convert("UTC")
    return {"without_intraday_break": score(engine.run(carried, cfg)[0]),
            "restart_at_every_gap_over_60_minutes": score(engine.run(strict, cfg)[0]),
            "uninterrupted_vs_reproduced": differences(
                ledger(engine.run(carried, cfg)[0]), ledger(corrected_trades)),
            "original_csv_has_2026_09_09_0600_et": bool((original_csv["t_sig"] == calendar_cut.value).any()),
            "explanation_ko": "9/8 20:00~9/9 04:00 ET SOXL 야간 봉이 통째로 없다. 직전 거래일 "
                              "19:20 봉의 음봉을 이어 세면 9/9 06:00 진입이 한 건 더 생긴다. "
                              "2시간 초과·24시간 미만 공백에서 연속을 끊으면 원 장부와 단계 2가 재현된다. "
                              "주말을 포함해 60분마다 끊으면 다른 날짜의 거래도 바뀐다."}


def measure_r1_entry_bar(source, daily, engine, stage2):
    cfg = Setting(40, 1, 20, "C1", .04, .04)
    events = event_tape("r1", cfg, source, daily)
    from_next = engine.run(events, cfg)[0]
    from_entry = engine.run(events, cfg, entry_bar_exits=True)[0]
    expected = next(row["metrics"] for row in stage2["grid"] if row["config"] == asdict(cfg))
    return {"config": asdict(cfg), "from_next_bar": score(from_next),
            "from_entry_bar": {**score(from_entry), **quarter_scores(from_entry)},
            "from_next_bar_matches_stage2": compare_metrics(score(from_next), expected),
            "ledger_changes_if_entry_bar_is_included": differences(
                ledger(from_entry), ledger(from_next)),
            "explanation_ko": "진입 5분봉부터 TP·SL을 켜면 7/29와 8/4 04:05 ET의 진입봉 TP가 잡힌다. "
                              "다음 봉부터 켜면 두 거래가 SL로 바뀌고 8/4 05:20 ET 재진입이 생긴다. "
                              "후자는 단계 2 격자 행의 거래 수·누적·낙폭과 일치한다."}


def audit_candidate(kind, source, daily, execution, sip_source, sip_daily, sip_ex, stage2):
    baseline = BASE[kind]
    cache = {}
    events, (trades, pending) = config_run(kind, baseline, source, daily, execution, cache)
    base = details(trades, pending, execution)
    expected = stage2["baseline_rule_metrics"]
    baseline_cmp = {"total": compare_metrics(base, expected),
                    **{q: compare_metrics(base[q], expected[q]) for q in ("jul_sep", "oct_dec")}}
    compare_ledger = differences(ledger(trades), stage2["baseline_trades"])
    rth_engine = Execution(execution.frame, regular_only=True)
    rth, rth_pending = rth_engine.run(events, baseline)
    sip_events = event_tape(kind, baseline, sip_source, sip_daily)
    sip, sip_pending = sip_ex.run(sip_events, baseline)
    fill_sip, fill_sip_pending = sip_ex.run(events, baseline)

    report = {"baseline": base, "baseline_comparison": baseline_cmp,
              "baseline_ledger_comparison": compare_ledger, "baseline_daily_ledger": ledger(trades),
              "execution": execution_audit(trades, execution.frame),
              "regular_execution_only": details(rth, rth_pending, rth_engine),
              "no_blue_ocean_signals_or_execution": details(sip, sip_pending, sip_ex),
              "no_blue_ocean_execution_only": details(fill_sip, fill_sip_pending, sip_ex)}

    # Independently rank the complete card grids, then verify the nominated configurations.
    ranks = []
    for cfg in grid(kind):
        _, (rows, _) = config_run(kind, cfg, source, daily, execution, cache)
        ranks.append((cfg, score(rows)))
    report["independent_grid_configs"] = len(ranks)
    expected_grid = {Setting(**row["config"]): row["metrics"] for row in stage2["grid"]}
    grid_comparison = [(cfg, compare_metrics(metrics, expected_grid[cfg])) for cfg, metrics in ranks]
    report["grid_comparison"] = {
        "matching_core_metrics": sum(comparison["match"] for _, comparison in grid_comparison),
        "differences": [{"config": asdict(cfg), **comparison} for cfg, comparison in grid_comparison
                        if not comparison["match"]],
        "limits_ko": "단계 2는 원형의 거래 원장만 공개하여 비우승 격자 행의 날짜별 원장은 대조할 수 없다."}
    causal = {baseline: causal_check(kind, baseline, source, daily, events, trades)}
    for key, metric in (("max_point", "cum"), ("vol_adjusted_best", "vol_score")):
        nominated = []
        for row in stage2[key]["settings"]:
            cfg = Setting(**row["config"])
            other_events, (rows, unclosed) = config_run(kind, cfg, source, daily, execution, cache)
            own = details(rows, unclosed, execution)
            if cfg not in causal:
                causal[cfg] = causal_check(kind, cfg, source, daily, other_events, rows)
            nominated.append({"config": asdict(cfg), "metrics": own,
                              "compared": compare_metrics(own, row["metrics"])})
        best = max(item[metric] for _, item in ranks if item[metric] is not None)
        report[key] = {"stage2_nominated": nominated,
                       "independent_winners": [{"config": asdict(cfg), "metrics": metrics}
                           for cfg, metrics in ranks if metrics[metric] is not None and
                           abs(metrics[metric] - best) < 1e-10]}
        report[key]["winner_configs_match"] = (
            [row["config"] for row in nominated] ==
            [row["config"] for row in report[key]["independent_winners"]])
    report["causality"] = [{"config": asdict(cfg), **check} for cfg, check in causal.items()]
    if kind == "u4":
        report["gap_diagnosis"] = measure_u4_gap(source, daily, execution, trades)
    if kind == "r1":
        report["entry_bar_diagnosis"] = measure_r1_entry_bar(source, daily, execution, stage2)
    return report


def main():
    receipt = HERE / "inputs_manifest.json"
    if receipt.exists():
        provenance = manifest.verify(receipt)
    else:
        provenance = manifest.write(receipt, input_paths(),
                                    provider="Alpaca SIP/Blue Ocean, Yahoo 일봉, 연구 문서 및 결과")
    old, live, minute, yahoo = read_inputs()
    daily = daily_tape(yahoo, minute["SOXX"], SIGNAL_END)
    sip_daily = daily_tape(yahoo, minute["SOXX"][minute["SOXX"]["feed"] == "sip"], SIGNAL_END)
    result = {"input_sha12": manifest.sha12(provenance), "from_session": "2026-07-01",
              "signal_cutoff_et": SIGNAL_END.tz_convert(NY).isoformat(),
              "execution_cutoff_et": EXIT_END.tz_convert(NY).isoformat(),
              "cost": 0.0, "calendar": "XNYS exchange_calendars",
              "definitions_ko": {
                  "regular": "확장·야간 봉으로 원형 신호를 계산한다. 첫 15분 안의 정규장 시가에서만 진입하고 "
                             "손절·목표는 정규장 5분봉에서만 판정한다. 거래소 조기 폐장을 포함한 종가 경매는 정규 청산이다.",
                  "no_boats": "Blue Ocean 원자료를 신호와 체결에서 먼저 제거하고 재계산한다. "
                              "2026-12-06 이후 SIP 밤 봉은 남긴다. 체결 쪽만 제거한 값도 담았다.",
                  "bar": "5분 시가·고가·저가·종가와 거래량·체결 건수다. 목표 가격에서 거래된 수량과 "
                         "대기 순서, 개인 계좌의 예약 주문 지원 여부는 확인할 수 없다. "
                         "익절·손절은 진입 다음 5분봉부터 적용한다.",
                  "kst": "08:00 포함, 24:00 제외. 청산 시간은 체결 판정 5분봉 시작 또는 LOC 시각을 썼다. "
                         "시간 밖 진입은 직접 주문 곤란, 시간 밖 청산은 지정가·스탑·LOC 지원 여부가 조건이다.",
                  "causality": "선정 설정의 각 체결 신호마다 그 시각 뒤의 5분봉과 미확정 일봉을 물리적으로 "
                               "잘라 다시 계산하고 전체 신호 접두 구간을 대조했다. 1분 전에도 같은 절단을 시행했다. "
                               "대상은 30·35·40·45분 중 선정된 30·40분과 진행봉 내부의 5분봉이다."
              }, "candidates": {}}
    for kind, name in IDS.items():
        r1 = kind == "r1"
        ticker = "SOXX" if kind == "j1" else "SOXL"
        source = five_minutes(old, live, minute, ticker, r1, False)
        sip = five_minutes(old, live, minute, ticker, r1, True)
        ex = Execution(five_minutes(old, live, minute, "SOXS", r1, False))
        sip_ex = Execution(five_minutes(old, live, minute, "SOXS", r1, True))
        stage2 = json.loads((SCAN / "cands" / name / "results/result.json").read_text(encoding="utf-8"))
        result["candidates"][name] = audit_candidate(kind, source, daily, ex, sip, sip_daily, sip_ex, stage2)
        print(name, result["candidates"][name]["baseline_comparison"]["total"], flush=True)
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    (HERE / "audit.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
