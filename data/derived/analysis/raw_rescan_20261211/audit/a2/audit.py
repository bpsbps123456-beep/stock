"""Independent SOXS replay from documented rules and raw bars."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import sys

import exchange_calendars as xc
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ANALYSIS = PROJECT.parent
ROOT = ANALYSIS.parents[2]
MINUTE_STUDY = ANALYSIS / "soxs_minute_run_20261211"
RAW = MINUTE_STUDY / "cache"
DELTA = ANALYSIS / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet"
INPUTS = [RAW / "m1_SOXS.parquet", DELTA, RAW / "m1_SOXX.parquet"]
ET = "America/New_York"
KST = "Asia/Seoul"
B50 = "soxs-minute-pullback-b50"
B2 = "soxs-minute-b2"
OPEN = "soxs-open-reclaim"
REBOUND = "soxs-drop5-rebound4-bracket"
START = pd.Timestamp("2026-07-01", tz=ET)
Q4 = pd.Timestamp("2026-10-01", tz=ET)
ORIGINAL_END = pd.Timestamp("2026-12-09 20:00", tz=ET)
END = pd.Timestamp("2026-12-10 20:00", tz=ET)
BASE = {
    B50: dict(green=5, tp=.02, deadline="C1"),
    B2: dict(drop=.01, tp=.05, deadline="C1"),
    OPEN: dict(drop=.05, shift=0., deadline="close"),
    REBOUND: dict(drop=.05, rebound=.04, tp=.05, sl=.03, deadline="close"),
}


def minute(ts):
    return ts.value // 60_000_000_000


def timestamp(value, zone=ET):
    return pd.Timestamp(int(value) * 60, unit="s", tz="UTC").tz_convert(zone)


def market_bars(paths):
    data = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    data = data.sort_values("start").drop_duplicates("start", keep="last")
    data = data.set_index(pd.DatetimeIndex(data.pop("start")).as_unit("ns").asi8 // 60_000_000_000)
    data.index.name = "minute"
    return data


def regular_schedule():
    cal = xc.get_calendar("XNYS")
    schedule = cal.schedule.loc["2025-01-01":"2026-12-15", ["open", "close"]]
    return [(minute(o), minute(c)) for o, c in schedule.itertuples(index=False)]


class Tape:
    def __init__(self, raw, schedule):
        self.raw = raw
        self.t = raw.index.to_numpy()
        self.schedule = schedule
        self.opens = np.array([o for o, c in schedule])
        self.closes = np.array([c for o, c in schedule])
        utc = pd.to_datetime(self.t * 60, unit="s", utc=True)
        et = utc.tz_convert(ET)
        local = et.hour.to_numpy() * 60 + et.minute.to_numpy()
        self.session = np.select(
            [local < 240, local < 570, local < 960, local < 1200],
            ["overnight", "premarket", "regular", "aftermarket"],
            default="overnight",
        )
        offset = np.searchsorted(self.opens, self.t, side="right") - 1
        self.regular = (offset >= 0) & (self.t < self.closes[offset])
        self.session[(self.session == "regular") & ~self.regular] = "aftermarket"
        self.kst = utc.tz_convert(KST).hour.to_numpy() >= 8
        self.at_four = local == 240
        # The preceding observed minute must belong to the overnight session.
        self.corrected = self.at_four & (np.diff(self.t, prepend=self.t[0]) <= 30)
        self.corrected[0] = False
        self.bars = raw[["open", "high", "low", "close"]].copy()
        prev = raw.close.shift(1).to_numpy()[self.corrected]
        ends = raw.close.to_numpy()[self.corrected]
        self.bars.loc[self.corrected, ["open", "high", "low"]] = np.column_stack(
            (prev, np.maximum(prev, ends), np.minimum(prev, ends))
        )
        self.o, self.h, self.l, self.c = self.bars.to_numpy().T
        self.feed, self.volume, self.prints = (raw[key].to_numpy() for key in ("feed", "volume", "trades"))

    def close_price(self, closing):
        row = self.t.searchsorted(closing)
        if row < len(self.t) and self.t[row] == closing:
            return row, self.o[row]
        return row - 1, self.c[row - 1]


def features(source, width, end):
    """Build only bins whose right edge has passed. Empty bins stay absent."""
    start = source.index.to_numpy() // width * width
    candles = source.groupby(start, sort=True).agg({"open": "first", "close": "last"})
    candles = candles.loc[candles.index + width <= end]
    segment = candles.index.to_series().diff().gt(30).cumsum()
    up = candles.close > candles.open
    down = candles.close < candles.open
    f = pd.DataFrame(index=candles.index + width)
    for name, flag in [("green", up), ("red", down)]:
        f[name] = flag.groupby((~flag | segment.ne(segment.shift())).cumsum()).cumsum().to_numpy()
    f["rise5"] = (candles.close / candles.close.groupby(segment).shift(5) - 1).to_numpy()
    f["rise20"] = (candles.close / candles.close.groupby(segment).shift(20) - 1).to_numpy()
    f["greens5"] = up.groupby(segment).transform(lambda values: values.rolling(5).sum()).to_numpy()
    f["segment"] = segment.to_numpy()
    return f


def soxx_regime(tape, end, *, prefix=False):
    """Timestamp the EMA at each completed regular close."""
    closes = []
    for opening, closing in tape.schedule:
        if opening < tape.t[0] or closing > end or closing > tape.t[-1]:
            continue
        if prefix and closing == end:
            px = tape.c[tape.t.searchsorted(closing) - 1]
        else:
            _, px = tape.close_price(closing)
        closes.append((closing, px))
    data = pd.DataFrame(closes, columns=["known", "price"]).set_index("known").price
    return data < data.ewm(span=20, adjust=False).mean()


def asof(values, at, max_age=None):
    index = values.index.to_numpy()
    if not len(index):
        return np.full(len(at), np.nan)
    selected = index.searchsorted(at, side="right") - 1
    valid = selected >= 0
    if max_age is not None:
        valid &= at - index[selected] <= max_age
    return np.where(valid, values.to_numpy()[selected], np.nan)


def minute_signals(kind, setting, candles, regime, context_end):
    one, two, three = (candles[width] for width in (1, 2, 3))
    if kind == B50:
        t = one.index[one.red == 2].to_numpy()
        return t[(asof(two.rise5, t, 30) >= .005) & (asof(three.green, t, 30) >= setting["green"])]
    drop = three.rise20 <= -setting["drop"]
    t = three.index[drop & (~drop.shift(fill_value=False) | three.segment.ne(three.segment.shift()))].to_numpy()
    t = t[t < context_end]
    return t[(asof(one.greens5, t, 30) >= 3) & (asof(two.rise20, t, 30) <= -.01) & (asof(regime, t) == 1)]


def regular_signals(kind, setting, tape, end):
    signals = []
    for opening, closing in tape.schedule:
        # The source studies use full XNYS sessions and exclude half-days.
        if closing - opening != 390 or opening >= end or opening < tape.t[0]:
            continue
        a, b = tape.t.searchsorted([opening, min(closing, end)])
        if a == b or tape.t[a] != opening:
            continue
        high, low, close = tape.h[a:b], tape.l[a:b], tape.c[a:b]
        drop = low <= np.maximum.accumulate(high) * (1 - setting["drop"])
        hits = np.flatnonzero(drop)
        if not len(hits):
            continue
        k = hits[0]
        if kind == OPEN:
            line = tape.o[a] * (1 + setting["shift"])
            below = close[k:] <= line
            hit = np.flatnonzero(below[:-1] & (close[k + 1:] > line)) + 1
        else:
            hit = np.flatnonzero(close[k:] >= np.minimum.accumulate(low[k:]) * (1 + setting["rebound"]))
        if len(hit):
            signals.append(tape.t[a + k + hit[0]] + 1)
    return np.asarray(signals, dtype=np.int64)


@dataclass(frozen=True)
class Trade:
    signal: int
    buy: int
    sell: int
    exit_price: float
    ret: float
    reason: str
    exit_time: int


def replay(kind, setting, tape, signals, *, regular=False, kst_only=False, start=START, end=END):
    """Fill one position in time order. A data-end open position stays pending."""
    intraday = kind in (OPEN, REBOUND)
    eligible = tape.regular.copy() if intraday or regular else np.ones(len(tape.t), dtype=bool)
    if not intraday:
        eligible &= ~tape.at_four
    opportunities = np.flatnonzero(eligible)
    trades, pending = [], []
    free_at = minute(start)
    limit = minute(end)
    for t in signals:
        if t < free_at or t >= limit:
            continue
        i = opportunities.searchsorted(tape.t.searchsorted(t))
        if i == len(opportunities):
            break
        buy = opportunities[i]
        when = tape.t[buy]
        if when >= min(t + 5, limit):
            continue
        if (not intraday or kst_only) and not tape.kst[buy]:
            continue
        session = tape.closes.searchsorted(when, side="right")
        if intraday and (session >= len(tape.closes) or t <= tape.opens[session] or t >= tape.closes[session]):
            continue
        if setting["deadline"] == "C1":
            session += 1
        deadline = tape.closes[session]
        price = tape.o[buy]
        upper = price * (1 + setting.get("tp", np.inf))
        lower = price * (1 - setting.get("sl", np.inf))
        finish = tape.t.searchsorted(min(deadline, limit))
        scan = np.arange(buy, finish)
        if intraday or regular:
            scan = scan[tape.regular[scan]]
        high_needed = upper * (1.0002 if not intraday else 1)
        crossed = scan[(tape.l[scan] <= lower) | (tape.h[scan] >= high_needed)]
        if len(crossed):
            sell = crossed[0]
            exit_time, free_at = tape.t[sell], tape.t[sell] + 1
            if tape.l[sell] <= lower:
                px, reason = min(tape.o[sell], lower), "stop"
            else:
                px, reason = upper, "target"
        elif deadline < limit:
            sell, px = tape.close_price(deadline)
            exit_time, free_at, reason = deadline, deadline + 1, "close"
        else:
            pending.append(timestamp(when).isoformat())
            break
        trades.append(Trade(int(t), int(buy), int(sell), float(px), float(px / price - 1), reason, int(exit_time)))
    return trades, pending


def basic(trades):
    returns = np.array([trade.ret for trade in trades])
    nav = np.r_[1, np.cumprod(1 + returns)]
    return {"n": len(trades), "cum": float(nav[-1] - 1), "mdd": float((nav / np.maximum.accumulate(nav) - 1).min())}


def metrics(tape, trades, pending=()):
    mid = minute(Q4)
    return {
        **basic(trades),
        "q3": basic([trade for trade in trades if tape.t[trade.buy] < mid]),
        "q4": basic([trade for trade in trades if tape.t[trade.buy] >= mid]),
        "pending": list(pending),
    }


def baseline_details(kind, setting, tape, signal, trades):
    half_start = pd.Timestamp("2026-01-01", tz=ET)
    h1, pending = replay(kind, setting, tape, signal, start=half_start, end=START)
    values = np.array([t.ret for t in trades])
    month = [timestamp(tape.t[t.buy]).strftime("%Y-%m") for t in trades]
    worst = min(trades, key=lambda t: t.ret)
    return {
        "h1": {**basic(h1), "pending": pending},
        "monthly": {m: basic([t for t, entry_month in zip(trades, month) if entry_month == m])
                    for m in sorted(set(month))},
        "win_rate": float((values > 0).mean()),
        "mean": float(values.mean()),
        "sample_std": float(values.std(ddof=1)),
        "worst_trade": {"entry_et": timestamp(tape.t[worst.buy]).isoformat(),
                        "exit_et": timestamp(worst.exit_time).isoformat(), "return": worst.ret},
        "cum_without_top_3": float(np.prod(1 + np.sort(values)[:-3]) - 1),
        "cost_sensitivity_per_side": {str(cost): float(np.prod(1 + values - 2 * cost) - 1)
                                      for cost in (.001, .0025)},
    }


def candidates(kind):
    if kind == B50:
        keys, values = ("green", "tp", "deadline"), ((4, 5, 6), (.015, .02), ("C0", "C1"))
    elif kind == B2:
        keys, values = ("drop", "tp", "deadline"), ((.0075, .01, .0125), (.04, .05), ("C0", "C1"))
    elif kind == OPEN:
        keys, values = ("drop", "shift"), ((.04, .05, .06), (-.005, 0., .005))
    else:
        keys, values = ("drop", "rebound", "tp"), ((.04, .05, .06), (.03, .04), (.04, .05))
    return [{**BASE[kind], **dict(zip(keys, v))} for v in product(*values)]


def read_report(kind):
    return json.loads((PROJECT / "cands" / kind / "results/result.json").read_text(encoding="utf-8"))


def difference(actual, reference):
    keys = ("n", "cum", "mdd")
    delta = {k: actual[k] - reference[k] for k in keys}
    for quarter in ("q3", "q4"):
        if quarter in reference:
            delta[quarter] = {k: actual[quarter][k] - reference[quarter][k] for k in keys}
    values = [delta[k] for k in keys] + [x for q in ("q3", "q4") for x in delta.get(q, {}).values()]
    return {
        "delta": delta, "matches": bool(np.allclose(values, 0., atol=1e-8, rtol=0)),
        "unpublished": [q for q in ("q3", "q4") if q not in reference],
    }


def result_summary(values):
    scores = np.percentile(values, [0, 10, 50, 90, 100])
    return dict(zip(("min", "p10", "median", "p90", "max"), map(float, scores)))


def liquidity(rows):
    if not rows:
        return {"n": 0}
    return {
        "n": len(rows), "shares": result_summary([r["shares"] for r in rows]),
        "prints": result_summary([r["prints"] for r in rows]),
        "bars_at_most_100_shares": sum(r["shares"] <= 100 for r in rows),
        "bars_at_most_5_prints": sum(r["prints"] <= 5 for r in rows),
    }


def trade_rows(tape, trades):
    rows = []
    for trade in trades:
        sides = {}
        for side, row, when, price in (
            ("entry", trade.buy, tape.t[trade.buy], tape.o[trade.buy]),
            ("exit", trade.sell, trade.exit_time, trade.exit_price),
        ):
            auction = side == "exit" and trade.reason == "close"
            sides[side] = {
                "et": timestamp(when).isoformat(), "kst": timestamp(when, KST).isoformat(),
                "bar_et": timestamp(tape.t[row]).isoformat(),
                "session": "regular" if auction else str(tape.session[row]),
                "feed": str(tape.feed[row]), "shares": int(tape.volume[row]), "prints": int(tape.prints[row]),
                "auction": bool(auction and tape.t[row] == when), "price": float(price),
                "kst_order_window": timestamp(when, KST).hour >= 8,
            }
        rows.append({"signal_et": timestamp(trade.signal).isoformat(), "return": trade.ret,
                     "exit_reason": trade.reason, **sides})
    return rows


def execution_breakdown(rows):
    buckets = {}
    for label in ("entry", "exit", "target_exit"):
        side = "entry" if label == "entry" else "exit"
        selected = [r[side] for r in rows if label != "target_exit" or r["exit_reason"] == "target"]
        buckets[label] = {
            "all": liquidity(selected),
            "by_session": {s: liquidity([x for x in selected if x["session"] == s])
                           for s in ("regular", "premarket", "aftermarket", "overnight")},
            "by_feed": {f: liquidity([x for x in selected if x["feed"] == f]) for f in ("sip", "boats")},
            "by_session_feed": {
                f"{s}/{f}": liquidity([x for x in selected if x["session"] == s and x["feed"] == f])
                for s in ("regular", "premarket", "aftermarket", "overnight") for f in ("sip", "boats")
            },
        }
    outside_entry = [r for r in rows if not r["entry"]["kst_order_window"]]
    outside_exit = [r for r in rows if not r["exit"]["kst_order_window"]]
    outside_close = [r for r in outside_exit if r["exit_reason"] == "close"]
    buckets["kst"] = {
        "outside_entry": len(outside_entry),
        "outside_exit": len(outside_exit),
        "outside_close": len(outside_close),
        "outside_target": sum(r["exit_reason"] == "target" for r in outside_exit),
        "outside_stop": sum(r["exit_reason"] == "stop" for r in outside_exit),
        "trades_with_entry_or_exit_print_outside": sum(
            not (r["entry"]["kst_order_window"] and r["exit"]["kst_order_window"]) for r in rows
        ),
        "trades_requiring_outside_order_without_loc": sum(
            not r["entry"]["kst_order_window"] or
            (r["exit_reason"] == "close" and not r["exit"]["kst_order_window"]) for r in rows
        ),
    }
    buckets["exit_reasons"] = {name: sum(r["exit_reason"] == name for r in rows)
                              for name in ("target", "stop", "close")}
    buckets["closing_auction_bars"] = sum(r["exit"]["auction"] for r in rows)
    buckets["targets_in_entry_minute"] = sum(
        r["exit_reason"] == "target" and r["entry"]["et"] == r["exit"]["et"] for r in rows
    )
    return buckets


def reference_dates(kind, tape, trades, folder):
    source = ROOT / folder
    observed = {int(tape.t[t.buy]): t for t in trades if t.exit_time < minute(ORIGINAL_END)}
    expected = {}
    if kind == B50:
        path = source / "verify/verify2_fills_trades.csv"
        table = pd.read_csv(path)
        table = table.loc[table.cfg.eq("B50#3")]
        for row in table.itertuples(index=False):
            at = minute(pd.Timestamp(row.entry_utc, tz="UTC"))
            assert tape.t[row.j] == at, "원 연구 봉 순번과 시각 불일치"
            expected[at] = (row.open_adj, row.ret_print, int(tape.t[row.exit_bar_print]))
        coverage = "원 연구 호가 감사 표본 7~9월 20건 및 10~12월 65건"
    elif kind == B2:
        path = source / "verify/reimpl_trades_B2.csv"
        table = pd.read_csv(path)
        for row in table.itertuples(index=False):
            at = minute(pd.Timestamp(row.entry_utc, tz="UTC"))
            if at >= minute(START) and not row.data_end:
                expected[at] = (row.entry_px, row.ret, minute(pd.Timestamp(row.exit_utc, tz="UTC")))
        coverage = "원 연구 하반기 체결 전수"
    else:
        if kind == OPEN:
            path = source / "results/events.csv"
            table = pd.read_csv(path).query("cell == 'OPEN_D5'")
        else:
            path = source / "results/events_main.csv"
            table = pd.read_csv(path).query("D == .05 and R == .04")
        for row in table.itertuples(index=False):
            opening = minute(pd.Timestamp(row.date + " 09:30", tz=ET))
            expected[opening + int(row.j)] = (row.p0, row.RC if kind == OPEN else None, None)
        coverage = "원 연구 12/9까지 정규장 사건 전수" + (" 및 종가 수익" if kind == OPEN else " 및 진입가")
    diffs = []
    for at, (price, ret, exit_at) in expected.items():
        trade = observed.get(at)
        if trade is None:
            diffs.append({"entry_et": timestamp(at).isoformat(), "missing": True})
            continue
        price_diff, ret_diff = float(tape.o[trade.buy] - price), float(trade.ret - ret) if ret is not None else 0.
        exit_delta = int(trade.exit_time - exit_at) if exit_at is not None else 0
        if abs(price_diff) > 1e-7 or abs(ret_diff) > 1e-6 or exit_delta:
            diffs.append({"entry_et": timestamp(at).isoformat(), "price_delta": price_diff,
                          "return_delta": ret_diff, "exit_minutes_delta": exit_delta})
    extras = sorted(observed.keys() - expected.keys())
    return {
        "source": path.relative_to(ROOT).as_posix(), "coverage": coverage,
        "expected": len(expected), "matched": len(expected) - len(diffs), "differences": diffs,
        "extra_audit_entries": [timestamp(t).isoformat() for t in extras] if kind != B50 else None,
    }


def all_candles(bars, end):
    return {width: features(bars, width, end) for width in (1, 2, 3)}


def find_signals(kind, setting, tape, candles, regime, context_end, end):
    if kind in (B50, B2):
        return minute_signals(kind, setting, candles, regime, context_end)
    return regular_signals(kind, setting, tape, end)


def prefix_checks(tape, xx, context_end, regimes, checks):
    rng = np.random.default_rng(20261211)
    within = tape.t[(tape.t >= minute(START)) & (tape.t < minute(END))]
    sample = rng.choice(within, size=32, replace=False)
    boundary = [
        minute(pd.Timestamp(f"{day} {hhmm}", tz=ET))
        for day in ("2026-07-06", "2026-10-30", "2026-11-02", "2026-11-27", "2026-12-07", "2026-12-10")
        for hhmm in ("04:00", "09:30", "13:00", "16:00", "20:00", "21:00")
    ]
    cuts = set(map(int, sample)) | set(boundary)
    for kind, rows in checks.items():
        for _, _, trades in rows:
            cuts.update(t.signal for t in trades)

    comparison = {kind: {"cuts": 0, "signals_compared": 0, "differences": [],
                         "executed_signal_times_tested": len({t.signal for _, _, ts in checks[kind] for t in ts})}
                  for kind in checks}
    unfinished = []
    for cut in sorted(cuts):
        # Over 20 bars of warm-up even when all within-segment gaps are 30 min.
        # Each prefix physically excludes source rows starting at or after cut.
        a, b = tape.raw.index.searchsorted([cut - 1441, cut])
        if a == b:
            continue
        prefix = Tape(tape.raw.iloc[a:b], tape.schedule)
        candles = all_candles(prefix.bars, cut)
        unfinished.extend((cut, w, int(frame.index.max())) for w, frame in candles.items()
                          if len(frame) and frame.index.max() > cut)
        # Earlier SOXX closing prices remain identical. At a close boundary
        # force a last-completed-minute fallback rather than read the 16:00 row.
        regime = soxx_regime(xx, cut, prefix=True) if cut in xx.closes else regimes.loc[:cut]
        for kind, entries in checks.items():
            stat = comparison[kind]
            stat["cuts"] += 1
            for setting, signals, _ in entries:
                rebuilt = find_signals(kind, setting, prefix, candles, regime, context_end, cut)
                # Recent full signals must also exist on the truncated tape.
                expected = signals[(signals > cut - 30) & (signals <= cut)]
                seen = rebuilt[(rebuilt > cut - 30) & (rebuilt <= cut)]
                stat["signals_compared"] += len(expected)
                if not np.array_equal(expected, seen):
                    stat["differences"].append({
                        "cut_et": timestamp(cut).isoformat(), "setting": setting,
                        "removed": [timestamp(t).isoformat() for t in set(expected) - set(seen)],
                        "added": [timestamp(t).isoformat() for t in set(seen) - set(expected)],
                    })
    return comparison, unfinished


def grid_winners(rows):
    raw = max(r["metrics"]["cum"] for r in rows)
    adjusted = max(r["vol_score"] for r in rows if r["vol_score"] is not None)
    return {
        "max_point": [r["config"] for r in rows if np.isclose(r["metrics"]["cum"], raw, rtol=0, atol=1e-12)],
        "vol_adjusted_best": [r["config"] for r in rows if r["vol_score"] is not None and
                              np.isclose(r["vol_score"], adjusted, rtol=0, atol=1e-12)],
    }


def forward_check(kind, tape, grid, replays):
    selection_end = minute(pd.Timestamp("2026-09-30", tz=ET))
    trials = []
    for row in grid:
        setting = row["config"]
        signal, trades, _ = replays[tuple(sorted(setting.items()))]
        first = basic([t for t in trades if t.exit_time < selection_end])
        second, pending = replay(kind, setting, tape, signal, start=Q4)
        trials.append({"config": setting, "selection": first, "validation": {**basic(second), "pending": pending}})
    best = max(t["selection"]["cum"] for t in trials)
    return [t for t in trials if np.isclose(t["selection"]["cum"], best, rtol=0, atol=1e-12)]


def input_manifest(references):
    sys.path.insert(0, str(ROOT))
    from gbrc import manifest

    built = manifest.build(INPUTS, provider="Alpaca SIP and Blue Ocean")
    hashes = {r["path"]: r["sha256"] for r in built["files"]}
    for result in references.values():
        for item in result["data_inputs"]["files"]:
            if hashes[item["path"]] != item["sha256"]:
                raise manifest.ManifestMismatch(item["path"])
    previous = HERE / "audit.json"
    if previous.exists():
        old = json.loads(previous.read_text(encoding="utf-8"))["inputs"]
        if old["combined_sha256"] != built["combined_sha256"]:
            raise manifest.ManifestMismatch("audit.json")
        built["created_at"] = old["created_at"]
    return built


def evaluate():
    references = {kind: read_report(kind) for kind in BASE}
    inputs = input_manifest(references)
    schedule = regular_schedule()
    raw = market_bars(INPUTS[:2])
    xx_raw = market_bars(INPUTS[2:])
    tape, xx = Tape(raw, schedule), Tape(xx_raw, schedule)
    sip = Tape(raw.loc[raw.feed.eq("sip")], schedule)
    xx_sip = Tape(xx_raw.loc[xx_raw.feed.eq("sip")], schedule)
    end = minute(END)
    context_end = tape.closes[tape.closes.searchsorted(xx.t[-1], side="right")]
    regimes, sip_regimes = soxx_regime(xx, end), soxx_regime(xx_sip, end)
    candles = all_candles(tape.bars, end)
    sip_candles = all_candles(sip.bars, end)
    regular_candles = all_candles(tape.bars.loc[tape.regular], end)
    output, checks = {}, {}

    for kind, setting in BASE.items():
        ref = references[kind]
        grid, replays = [], {}
        for cfg in candidates(kind):
            signal = find_signals(kind, cfg, tape, candles, regimes, context_end, end)
            trades, pending = replay(kind, cfg, tape, signal)
            numbers = metrics(tape, trades, pending)
            score = numbers["cum"] / abs(numbers["mdd"]) if numbers["mdd"] and numbers["n"] >= 15 else None
            grid.append({"config": cfg, "metrics": numbers, "vol_score": score})
            replays[tuple(sorted(cfg.items()))] = (signal, trades, numbers)
        signal, trades, numbers = replays[tuple(sorted(setting.items()))]
        rows = trade_rows(tape, trades)
        rankings = grid_winners(grid)
        baseline_ref = ref["baseline_rule_metrics"]
        comparison = {"baseline": {"config": setting, "actual": numbers,
                                    "comparison": difference(numbers, baseline_ref)}}
        checks[kind] = [(setting, signal, trades)]
        for rank in ("max_point", "vol_adjusted_best"):
            published = ref[rank]["ties"]
            comparison[rank] = {"independent_winners": rankings[rank], "rank_matches":
                                [t["config"] for t in published] == rankings[rank], "published_winners": []}
            for tie in published:
                cfg = tie["config"]
                candidate_signal, candidate_trades, candidate_metrics = replays[tuple(sorted(cfg.items()))]
                comparison[rank]["published_winners"].append({
                    "config": cfg, "actual": candidate_metrics, "comparison": difference(candidate_metrics, tie["metrics"])
                })
                if all(existing[0] != cfg for existing in checks[kind]):
                    checks[kind].append((cfg, candidate_signal, candidate_trades))
        regular_trades, regular_pending = replay(kind, setting, tape, signal, regular=True)
        sip_signals = find_signals(kind, setting, sip, sip_candles, sip_regimes, context_end, end)
        sip_trades, sip_pending = replay(kind, setting, sip, sip_signals)
        strict_signals = find_signals(kind, setting, tape, regular_candles, regimes, context_end, end)
        strict_trades, strict_pending = replay(kind, setting, tape, strict_signals, regular=True)
        kst_trades, kst_pending = replay(kind, setting, tape, signal, kst_only=True)
        output[kind] = {
            "comparisons": comparison, "tested_grid": grid,
            "baseline_details": baseline_details(kind, setting, tape, signal, trades),
            "july_september_selection_october_december_validation": forward_check(kind, tape, grid, replays),
            "original_trade_comparison": reference_dates(kind, tape, trades, ref["source_folder"]),
            "execution": execution_breakdown(rows), "baseline_trades": rows,
            "variants": {
                "regular_fills_only": metrics(tape, regular_trades, regular_pending),
                "sip_no_blue_ocean": metrics(sip, sip_trades, sip_pending),
                "regular_signals_and_fills_only": metrics(tape, strict_trades, strict_pending),
                "kst_entry_with_model_exits": metrics(tape, kst_trades, kst_pending),
            },
        }
    future, unfinished = prefix_checks(tape, xx, context_end, regimes, checks)
    for kind, detail in output.items():
        detail["prefix_check"] = future[kind]
    return {
        "inputs": inputs, "window_et": [START.isoformat(), END.isoformat()], "fee": 0.,
        "rules": {
            "regular_fills_only": "원 신호를 유지하고 다음 최대 5분 창에서 정규장 진입·청산만 허용. 종가 경매는 정규장.",
            "sip_no_blue_ocean": "SOXS·SOXX의 BOATS 입력 봉을 먼저 삭제하여 신호 및 한 자리 회계를 다시 계산. SIP 야간 유지.",
            "regular_signals_and_fills_only": "SOXS의 정규장 봉만으로 신호를 다시 계산하고 정규장 체결만 허용.",
            "kst_entry_with_model_exits": "한국 주문창 안에서만 진입하며 목표·손절·종가 청산은 원래 가정 유지.",
            "liquidity": "체결로 표시된 1분봉 전체의 volume/trades. 목표가의 실제 호가 잔량이나 체결량과는 별개.",
            "kst": "목표·손절 사전 설정을 가정. LOC 없이 한국 주문창 밖 신규 진입이나 기한 청산이 필요한 거래를 세며, 같은 거래는 한 건.",
            "prefix": "고유 기본/공개 1위 설정마다 진입 신호 시각·무작위·세션 경계에서 원자료를 자르고 마지막 30분 신호를 대조.",
        },
        "unfinished_aggregated_bars": unfinished, "candidates": output,
    }


def main():
    report = evaluate()
    (HERE / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    evaluate()
