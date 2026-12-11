"""단계 3 독립 감사. 저장소 루트에서 py -B <이 파일의 상대경로>."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from itertools import product
import json
from math import isclose, prod
from pathlib import Path
import sys

import exchange_calendars as xc
import pandas as pd

HERE = Path(__file__).resolve().parent
RESCAN = HERE.parents[1]
ANALYSIS = RESCAN.parent
ROOT = next(parent for parent in HERE.parents if (parent / "gbrc" / "manifest.py").is_file())
sys.path.insert(0, str(ROOT))
from gbrc import manifest

ET, KST = "America/New_York", "Asia/Seoul"
FIRST, LAST = "2026-07-01", "2026-12-10"
ONE = pd.Timedelta(minutes=1)
BASE = ANALYSIS / "soxs_minute_run_20261211/cache"
DELTA_XS = ANALYSIS / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet"
DELTA_XL = RESCAN / "cands/soxs-premarket-gap-fade/cache/SOXL.parquet"
ORIGINAL = ANALYSIS / "sox_open_switch"
BREAKOUT = ANALYSIS / "soxs_breakout_accel_20261211"
FAMILIES = {
    "soxs-prev-sma5-open": "sma",
    "soxs-prev3-intraday-up": "sum",
    "soxs-premarket-negative-gap": "negative",
    "soxl-pre-gap3-soxs-0945": "positive",
    "soxl-pre-gap3-soxs-0959": "positive",
    "sox-premarket-gap-sign-fade": "fade",
}
DAILY = {"sma", "sum", "negative"}
BASIC = {
    "soxs-prev-sma5-open": (5, 0, "close"),
    "soxs-prev3-intraday-up": (3, 0, "close"),
    "soxs-premarket-negative-gap": (0, 0, "close"),
    "soxl-pre-gap3-soxs-0945": (0.03, "09:00", "09:45"),
    "soxl-pre-gap3-soxs-0959": (0.03, "09:00", "09:59"),
    "sox-premarket-gap-sign-fade": (0, "09:00", "09:45"),
}
Q3 = ("2026-07-01", "2026-09-30")
Q4 = ("2026-10-01", LAST)


def stamp(day, minute):
    return pd.Timestamp(f"{day} {minute}", tz=ET)


def minute_rows(path):
    rows = pd.read_parquet(path)
    rows.columns = rows.columns.str.lower()
    if "start" in rows:
        rows = rows.set_index("start")
    rows.index = rows.index.tz_convert(ET)
    if "feed" not in rows:
        rows["feed"] = "sip"
    return rows.loc["2025-12-15":LAST, ["open", "close", "feed", "volume", "trades"]]


def combine(*frames, no_boats=False):
    bars = pd.concat(frames)
    if no_boats:
        bars = bars.loc[bars.feed.ne("boats")]
    # SIP precedes BOATS. Later cache arguments are preferred within a feed.
    bars = bars.sort_values("feed", kind="stable")
    bars = bars.loc[~bars.index.duplicated(keep="last")].sort_index()
    return {str(day): frame for day, frame in bars.groupby(bars.index.date)}


@dataclass
class Session:
    day: str
    opened: pd.Timestamp
    closed: pd.Timestamp

    @property
    def full(self):
        return self.closed - self.opened == 390 * ONE


def calendar():
    cal = xc.get_calendar("XNYS")
    return [
        Session(t.date().isoformat(), cal.session_open(t).tz_convert(ET),
                cal.session_close(t).tz_convert(ET))
        for t in cal.sessions_in_range("2025-12-16", LAST)
    ]


def latest(rows, before, start=None):
    left = 0 if start is None else rows.index.searchsorted(start)
    right = rows.index.searchsorted(before)
    return None if left >= right else rows.iloc[right - 1]


def exact(rows, time):
    return rows.loc[time] if time in rows.index else None


def label(time, session):
    minute = time.hour * 60 + time.minute
    if session.opened <= time < session.closed:
        return "regular"
    if 240 <= minute < 570:
        return "pre"
    if session.closed <= time < stamp(session.day, "20:00"):
        return "after"
    return "overnight"


@dataclass
class Fill:
    time_et: str
    time_kst: str
    session: str
    bar_start_et: str
    bar_session: str
    feed: str
    volume_shares: int | None
    trade_count: int | None
    price: float
    price_kind: str
    synthetic: bool
    outside_kst: bool


def fill(row, when, session, price_kind, auction=False, synthetic=False):
    kst = when.tz_convert(KST)
    return Fill(
        when.isoformat(), kst.isoformat(), "regular" if auction else label(when, session),
        row.name.isoformat(), label(row.name, session), str(row.feed),
        None if synthetic else int(row.volume), None if synthetic else int(row.trades),
        float(row["open" if price_kind.endswith("open") else "close"]), price_kind,
        synthetic, not 8 <= kst.hour < 24,
    )


@dataclass
class Signal:
    value: float
    symbol: str
    decided: str
    last_bar: str
    observed_close: float | None = None
    reference_close: float | None = None


@dataclass
class Trade:
    day: str
    symbol: str
    signal: Signal
    entry: Fill
    exit: Fill

    @property
    def ret(self):
        return self.exit.price / self.entry.price - 1


class Study:
    def __init__(self, group, sessions, bars):
        self.group, self.bars = group, bars
        self.sessions = {s.day: s for s in sessions}
        self.days = tuple(self.sessions)
        self.closes, self.opens = {}, {}
        self.signal_cache = {}
        symbol = "SOXS" if group in DAILY else "SOXL"
        for s in sessions:
            rows = bars[symbol].get(s.day)
            if rows is None:
                continue
            self.opens[s.day] = exact(rows, s.opened)
            # Daily SOXS study models the auction with the opening print of the
            # official close-time minute. The switch studies use a pre-close minute.
            self.closes[s.day] = self.close_row(rows, s)

    def close_row(self, rows, session):
        if self.group in DAILY:
            auction = exact(rows, session.closed)
            if auction is not None:
                return auction, float(auction.open), "auction_proxy_open"
        row = latest(rows, session.closed, session.opened)
        return None if row is None else (row, float(row.close), "regular_close")

    def signal(self, day, setting, *, truncated=False):
        # Truncate the actual minute inputs and recompute the state using those bars.
        # Historical session inputs already come from days ending before this decision.
        if not truncated:
            key = (day, setting[:2])
            if key not in self.signal_cache:
                self.signal_cache[key] = self.calculate_signal(day, setting, False)
            return self.signal_cache[key]
        return self.calculate_signal(day, setting, True)

    def calculate_signal(self, day, setting, truncated):
        session = self.sessions[day]
        number = self.days.index(day)
        previous_days = self.days[:number]
        if not previous_days or (self.group in DAILY and not session.full):
            return None
        if self.group in {"sma", "sum"}:
            lookback, threshold, _ = setting
            decided = session.opened
            history = [d for d in previous_days if self.sessions[d].full][-lookback:]
            if len(history) != lookback:
                return None
            closes = []
            for d in history:
                close = self.close_for_signal("SOXS", d, decided, truncated)
                if close is None or self.opens.get(d) is None:
                    return None
                closes.append(close)
            if self.group == "sma":
                prices = [item[1] for item in closes]
                value = prices[-1] / (sum(prices) / lookback) - 1
            else:
                value = sum(c[1] / self.opens[d].open - 1 for d, c in zip(history, closes))
            return Signal(float(value), "SOXS" if value > threshold else "",
                          decided.isoformat(), closes[-1][0].name.isoformat())

        if self.group == "negative":
            _, threshold, _ = setting
            symbol, decided = "SOXS", session.opened
        else:
            threshold, decide_at, _ = setting
            symbol, decided = "SOXL", stamp(day, decide_at)
        rows = self.bars[symbol].get(day)
        prior = self.close_for_signal(symbol, previous_days[-1], decided, truncated)
        if rows is None or prior is None:
            return None
        if truncated:
            rows = rows.loc[(rows.index + ONE) <= decided]
        if self.group == "positive":
            observed = exact(rows, decided - ONE)
        else:
            observed = latest(rows, decided, stamp(day, "04:00"))
        if observed is None:
            return None
        value = float(observed.close / prior[1] - 1)
        traded = ""
        if self.group == "negative" and value < threshold:
            traded = "SOXS"
        if self.group == "positive" and value >= threshold:
            traded = "SOXS"
        if self.group == "fade" and value != 0 and abs(value) >= threshold:
            traded = "SOXS" if value > 0 else "SOXL"
        return Signal(value, traded, decided.isoformat(), observed.name.isoformat(),
                      float(observed.close), prior[1])

    def close_for_signal(self, symbol, day, cutoff, truncated):
        if not truncated:
            return self.closes.get(day)
        rows = self.bars[symbol].get(day)
        if rows is None:
            return None
        return self.close_row(rows.loc[(rows.index + ONE) <= cutoff], self.sessions[day])

    def execution(self, day, setting, mode="original"):
        signal = self.signal(day, setting)
        if signal is None or not signal.symbol:
            return None
        session = self.sessions[day]
        rows = self.bars[signal.symbol].get(day)
        if rows is None:
            return None
        _, decision, exit_at = setting
        if self.group in DAILY:
            start = exact(rows, session.opened)
            if start is None:
                return None
            entry = fill(start, session.opened, session, "open")
            if exit_at == "close":
                closing = self.closes.get(day)
                if closing is None:
                    return None
                row, _, price_kind = closing
                if mode == "regular_bar":
                    row = latest(rows, session.closed, session.opened)
                    price_kind = "regular_close"
                if row is None:
                    return None
                close = fill(row, session.closed, session, price_kind, auction=True)
            else:
                point = rows.index.searchsorted(stamp(day, exit_at))
                if point >= len(rows) or rows.index[point] >= session.closed:
                    return None
                row = rows.iloc[point]
                close = fill(row, row.name, session, "open")
        else:
            if mode == "regular_delayed":
                row = exact(rows, session.opened)
                if row is None:
                    return None
                entry = fill(row, session.opened, session, "open")
            else:
                entry = self.close_fill(rows, stamp(day, decision) + ONE, session)
            close = self.close_fill(rows, stamp(day, exit_at), session)
            if entry is None or close is None:
                return None
        if mode == "regular_only" and (entry.session != "regular" or close.session != "regular"):
            return None
        return Trade(day, signal.symbol, signal, entry, close)

    def close_fill(self, rows, when, session):
        bar_start = when - ONE
        row = exact(rows, bar_start)
        if row is not None:
            return fill(row, when, session, "minute_close")
        if self.group != "fade":
            return None
        row = latest(rows, when, stamp(session.day, "04:00"))
        return None if row is None else fill(row, when, session, "forward_filled_close", synthetic=True)

    def ledger(self, setting, mode="original"):
        result = []
        for day in self.days:
            if not FIRST <= day <= LAST:
                continue
            trade = self.execution(day, setting, mode)
            if trade and (not result or trade.entry.time_et > result[-1].exit.time_et):
                result.append(trade)
        return result


def configured_grid(group):
    exits = ("09:55", "15:00", "close")
    if group == "sma":
        return product((3, 5, 7), (-0.005, 0, 0.005), exits)
    if group == "sum":
        return product((2, 3, 4), (-0.01, 0, 0.01), exits)
    if group == "negative":
        return product((0,), (0, -0.005, -0.01, -0.02, -0.03), exits)
    exits = ("09:45", "09:52", "09:59")
    if group == "positive":
        return product((0.03, 0.04, 0.05, 0.06, 0.08), ("09:00",), exits)
    return product((0, 0.01, 0.02), ("09:00", "09:15", "09:25"), exits)


def totals(trades):
    peak, equity, worst = 1.0, 1.0, 0.0
    for trade in trades:
        equity *= 1 + trade.ret
        peak = max(peak, equity)
        worst = min(worst, equity / peak - 1)
    return {"trades": len(trades), "cum": equity - 1, "mdd": worst}


def baseline_statistics(trades):
    returns = pd.Series([t.ret for t in trades], dtype=float)
    losers = sorted(trades, key=lambda t: t.ret)
    top = sorted((t for t in trades if t.ret > 0), key=lambda t: t.ret, reverse=True)[:3]
    return {
        "win": float((returns > 0).mean()), "mean": float(returns.mean()),
        "sample_std": float(returns.std()), "worst_trade": {"day": losers[0].day, "return": losers[0].ret},
        "monthly": {month: totals([t for t in trades if t.day.startswith(month)])
                    for month in dict.fromkeys(t.day[:7] for t in trades)},
        "without_top_three": totals([t for t in trades if t not in top]),
        "cost_sensitivity": {
            str(cost): prod((1 + ret) * (1 - cost) / (1 + cost) for ret in returns) - 1
            for cost in (0.001, 0.0025)
        },
    }


def with_quarters(trades):
    return {
        **totals(trades),
        "q3": totals([t for t in trades if Q3[0] <= t.day <= Q3[1]]),
        "q4": totals([t for t in trades if Q4[0] <= t.day <= Q4[1]]),
    }


def liquidity(values):
    if not values:
        return None
    q = pd.Series(values).quantile([0, 0.1, 0.5, 0.9, 1]).tolist()
    return dict(zip(("min", "p10", "median", "p90", "max"), q))


def fill_profiles(trades, leg):
    fills = [getattr(t, leg) for t in trades]
    groups = {}
    for f in fills:
        key = (f.session, f.bar_session, f.feed, f.price_kind)
        groups.setdefault(key, []).append(f)
    return [
        {"execution_session": session, "bar_session": bar_session, "feed": feed,
         "price_kind": price_kind, "count": len(items),
         "outside_kst_count": sum(f.outside_kst for f in items),
         "synthetic_count": sum(f.synthetic for f in items),
         "volume_shares": liquidity([f.volume_shares for f in items if f.volume_shares is not None]),
         "trade_count": liquidity([f.trade_count for f in items if f.trade_count is not None])}
        for (session, bar_session, feed, price_kind), items in sorted(groups.items())
    ]


def config_in_report(raw, group):
    if group in DAILY:
        return (raw.get("lookback", 0) or 0, raw["threshold"], raw["exit_et"])
    return (raw["gap_pct"] / 100, raw["decide"], raw["exit"])


def diff_metrics(expected, actual):
    return {
        key: {"expected": expected[key], "actual": actual[key], "delta": actual[key] - expected[key]}
        for key in ("trades", "cum", "mdd")
        if key in expected and not isclose(actual[key], expected[key], abs_tol=1e-12, rel_tol=0)
    }


def compare_ledger(trades, expected):
    by_day = {t.day: t for t in trades}
    mismatches = []
    max_error = 0.0
    for day, target in expected.items():
        trade = by_day.get(day)
        actual = trade.ret if trade else None
        if target is not None and actual is not None:
            max_error = max(max_error, abs(actual - target))
            if isclose(actual, target, abs_tol=1e-12, rel_tol=0):
                continue
        elif target is None and actual is None:
            continue
        mismatches.append({"date": day, "expected_return": target, "audit_return": actual})
    return {"days_compared": len(expected), "max_abs_paired_error": max_error,
            "mismatches": mismatches}


def original_compare(group, setting, trades):
    if group in DAILY:
        path = BREAKOUT / "verify/reimpl_part2_days.csv"
        original = pd.read_csv(path)
        # The independent original ledger publishes SMA5 and negative-gap selection.
        # Previous-three selection lacks flags. Compare prices on audit-selected dates.
        if group == "sum":
            original = original[original.date.isin({t.day for t in trades})]
        flag = {"sma": "sma5_above", "negative": "gap_dn0"}.get(group)
        expected = {r.date: (r.r if flag is None or getattr(r, flag) else None)
                    for r in original.itertuples()}
    elif group == "positive":
        path = ORIGINAL / "results/premarket_fade_trades.csv"
        frame = pd.read_csv(path)
        orig = frame[(frame.year == 2026) & (frame.day >= FIRST) &
                     (frame.threshold_pct == 3) & (frame.exit_actual_et == setting[2])]
        expected = dict.fromkeys((d for d in calendar_days() if FIRST <= d <= "2026-11-03"))
        expected.update({r.day: r.exit_bar_close / r.entry_bar_close - 1 for r in orig.itertuples()})
    else:
        path = ORIGINAL / "results/confirm_daily_F3C_decide-09_00_exit-09_45_mode-fade_sig-gap_std.csv"
        frame = pd.read_csv(path)
        cost = json.loads((ORIGINAL / "cost_table.json").read_text(encoding="utf-8"))
        expected = {}
        known = {t.day: t for t in trades}
        for row in frame[frame.day.between(FIRST, "2026-10-28")].itertuples():
            if not row.n:
                expected[row.day] = None
            elif row.day in known:
                symbol = known[row.day].symbol
                expected[row.day] = ((1 + row.ret_pct/100) *
                                     (1 + cost[symbol]["pre"]) / (1 - cost[symbol]["early"]) - 1)
            else:
                expected[row.day] = row.ret_pct / 100
    return {"file": path.relative_to(ROOT).as_posix(), **compare_ledger(trades, expected)}


def calendar_days():
    return [s.day for s in calendar()]


def inspect_signal(study, settings):
    checks = 0
    mismatches = []
    max_value_error = 0.0
    for setting in dict.fromkeys(s[:2] for s in settings):
        for day in study.days:
            if not FIRST <= day <= LAST:
                continue
            before = study.signal(day, (*setting, "unused"))
            after = study.signal(day, (*setting, "unused"), truncated=True)
            checks += 1
            if before is not None and after is not None:
                max_value_error = max(max_value_error, abs(before.value - after.value))
            if before != after:
                mismatches.append({"day": day, "setting": setting, "full": before, "cut": after})
    return {"cases": checks, "mismatches": mismatches, "max_signal_value_delta": max_value_error,
            "aggregation": "1분봉과 종료된 이전 세션만 사용. 2·3·40분 합성봉 사용 없음.",
            "execution_bars_excluded_from_signal": True}


def setting_row(setting, trades):
    return {"setting": setting, "metrics": with_quarters(trades)}


def audit_candidate(candidate, study, sip_only):
    group, base = study.group, BASIC[candidate]
    expected = json.loads((RESCAN / "cands" / candidate / "results/result.json").read_text(encoding="utf-8"))
    grid = {setting: study.ledger(setting) for setting in configured_grid(group)}
    ranked = {k: totals(v) for k, v in grid.items()}
    baseline = grid[base]
    metrics = with_quarters(baseline)
    differences = diff_metrics(expected["baseline_rule_metrics"], metrics)
    for quarter in ("q3", "q4"):
        differences.update({
            f"{quarter}.{key}": val for key, val in
            diff_metrics(expected["baseline_rule_metrics"][quarter], metrics[quarter]).items()
        })
    comparison = {"baseline": {"setting": base, "metrics": metrics,
                               "expected": {k: expected["baseline_rule_metrics"][k] for k in metrics},
                               "differences": differences}}
    for report_key in ("max_point", "vol_adjusted_best"):
        declared = expected[report_key]
        picks = declared.get("picks", declared.get("winners"))
        report_settings = {config_in_report(p.get("config", p.get("setting")), group): p for p in picks}
        if report_key == "max_point":
            scores = {k: v["cum"] for k, v in ranked.items()}
        else:
            scores = {k: v["cum"] / abs(v["mdd"]) for k, v in ranked.items()
                      if v["trades"] >= 15 and v["mdd"] < 0}
        maximum = max(scores.values())
        winners = {k for k, v in scores.items() if isclose(v, maximum, abs_tol=1e-12, rel_tol=0)}
        checked = []
        for key, pick in report_settings.items():
            row = setting_row(key, grid[key])
            # Some worker JSONs publish quarters only for the baseline.
            row["expected"] = pick["metrics"]
            row["differences"] = diff_metrics(pick["metrics"], row["metrics"])
            for quarter in ("q3", "q4"):
                row["differences"].update({
                    f"{quarter}.{metric}": value for metric, value in
                    diff_metrics(pick["metrics"].get(quarter, {}), row["metrics"][quarter]).items()
                })
            checked.append(row)
        comparison[report_key] = {
            "winner_set_matches": winners == set(report_settings),
            "audit_winners": [setting_row(k, grid[k]) for k in sorted(winners)],
            "declared_checked": checked,
        }

    variants = {
        "regular_only": with_quarters(study.ledger(base, "regular_only")),
        "without_blue_ocean": with_quarters(sip_only.ledger(base)),
    }
    if group in DAILY:
        variants["regular_bar_only_last_pre_close"] = with_quarters(study.ledger(base, "regular_bar"))
    else:
        variants["regular_delayed_0930_open"] = with_quarters(study.ledger(base, "regular_delayed"))
    original = original_compare(group, base, baseline)
    omitted_dates = {row["date"] for row in original["mismatches"]
                     if row["expected_return"] is None and row["audit_return"] is not None}
    omission_test = None
    if omitted_dates:
        retained = [t for t in baseline if t.day not in omitted_dates]
        omitted_metrics = with_quarters(retained)
        omission_test = {
            "dates": sorted(omitted_dates), "metrics": omitted_metrics,
            "stage_2_full_and_quarters_match": all(not diff_metrics(expected["baseline_rule_metrics"][q],
                                                                     omitted_metrics[q])
                                                   for q in ("q3", "q4"))
            and not diff_metrics(expected["baseline_rule_metrics"], omitted_metrics),
            "fills": {"entry": fill_profiles(retained, "entry"), "exit": fill_profiles(retained, "exit")},
            "regular_delayed_0930_open": with_quarters(
                [t for t in study.ledger(base, "regular_delayed") if t.day not in omitted_dates]),
            "eligible_in_audit": [
                dict(asdict(t), ret=t.ret, exchange_open=study.sessions[t.day].opened.isoformat(),
                     exchange_close=study.sessions[t.day].closed.isoformat())
                for t in baseline if t.day in omitted_dates
            ],
        }
    grid_comparison = []
    for row in expected.get("grid", expected.get("grid_results", [])):
        setting = config_in_report(row.get("config", row.get("setting")), group)
        expected_metrics = row.get("metrics", row)
        mismatch = diff_metrics(expected_metrics, ranked[setting])
        if mismatch:
            retained = [t for t in grid[setting] if t.day not in omitted_dates]
            grid_comparison.append({"setting": setting, "differences": mismatch,
                                    "after_original_omissions_differences": diff_metrics(expected_metrics, totals(retained))})
    return {
        "id": candidate, "comparisons": comparison, "configs_tested": len(grid),
        "grid_mismatches": grid_comparison, "baseline_statistics": baseline_statistics(baseline),
        "fills": {"entry": fill_profiles(baseline, "entry"), "exit": fill_profiles(baseline, "exit")},
        "outside_kst_trades": sum(t.entry.outside_kst or t.exit.outside_kst for t in baseline),
        "variants": variants, "future_bar_test": inspect_signal(study, grid),
        "original_daily_ledger": original, "original_omission_reconciliation": omission_test,
        "baseline_ledger": [dict(asdict(t), ret=t.ret) for t in baseline],
    }


def input_paths():
    return [
        *(BASE / f"m1_{s}.parquet" for s in ("SOXS", "SOXL")), DELTA_XS, DELTA_XL,
        *(ORIGINAL / "cache" / folder / f"{s}.parquet"
          for folder in ("alp1m_premarket_fade", "alp1m") for s in ("SOXS", "SOXL")),
        BREAKOUT / "verify/reimpl_part2_days.csv", ORIGINAL / "results/premarket_fade_trades.csv",
        ORIGINAL / "results/confirm_daily_F3C_decide-09_00_exit-09_45_mode-fade_sig-gap_std.csv",
        ORIGINAL / "cost_table.json",
        *(RESCAN / "cands" / c / "results/result.json" for c in FAMILIES),
    ]


def pct(x):
    return f"{x:+.2%}"


def matched(candidate):
    result = candidate["comparisons"]
    return not result["baseline"]["differences"] and all(
        result[key]["winner_set_matches"] and all(not r["differences"] for r in result[key]["declared_checked"])
        for key in ("max_point", "vol_adjusted_best")
    )


def write_card(report):
    lines = [
        "# a1 독립 감사 — SOXS 날 고르기·SOXL 프리장 갭",
        "",
        f"평가 2026-07-01~12-10, 비용 0%, 한 자리 복리. 입력 해시 `{report['input_sha12']}`.",
        "",
        "| 후보 | 단계 2 대조 | 기본 거래·누적·낙폭 | 정규장만 | BOATS 제거 | KST 시간 밖 |",
        "|---|---|---|---|---|---|",
    ]
    for row in report["candidates"]:
        base = row["comparisons"]["baseline"]["metrics"]
        regular = row["variants"]["regular_only"]
        sip = row["variants"]["without_blue_ocean"]
        lines.append(
            f"| `{row['id']}` | {'일치' if matched(row) else '차이'} | "
            f"{base['trades']}건 {pct(base['cum'])} / {pct(base['mdd'])} | "
            f"{regular['trades']}건 {pct(regular['cum'])} | {sip['trades']}건 {pct(sip['cum'])} | "
            f"{row['outside_kst_trades']}건 |"
        )
    lines.extend(["", "## 체결 분해", "",
                  "| 후보 | 진입 구간 · 주/건 중앙값 | 청산 구간 · 주/건 중앙값 | 09:30 이동 또는 15:59 종가 |",
                  "|---|---|---|---|"])
    labels = {"regular": "정규장", "pre": "프리", "after": "애프터", "overnight": "야간"}
    for row in report["candidates"]:
        summaries = []
        for leg in ("entry", "exit"):
            entries = []
            for item in row["fills"][leg]:
                auctions = " 경매 근사" if item["price_kind"] == "auction_proxy_open" else ""
                shares = item["volume_shares"]["median"] if item["volume_shares"] else 0
                trades = item["trade_count"]["median"] if item["trade_count"] else 0
                entries.append(f"{labels[item['execution_session']]}{auctions} {item['count']}건 "
                               f"{item['feed'].upper()} · {shares:,.0f}주/{trades:,.0f}건")
            summaries.append(", ".join(entries))
        extra = row["variants"].get("regular_delayed_0930_open",
                                    row["variants"].get("regular_bar_only_last_pre_close"))
        lines.append(f"| `{row['id']}` | {summaries[0]} | {summaries[1]} | {extra['trades']}건 {pct(extra['cum'])} |")
    lines.extend([
        "", "## 검증 조건", "",
        "- 정규장만은 원래 체결 시각을 유지한다. 종가 경매를 정규장 체결로 분류했다. "
        "16:00 SIP 봉은 애프터 거래도 포함할 수 있어 거래량 전체에서 경매 체결분을 분리할 수 없다. "
        "정규장 봉으로만 가격을 잡는 민감도는 15:59 종가를 썼다.",
        "- 프리장 진입의 09:30 이동은 같은 신호를 남기고 진입가를 시가로 바꾼 별도 민감도다. "
        "원규칙의 정규장 거래 0건은 수익 추정치가 없는 경우다.",
        "- 16:00 경매 시간은 KST 05:00 또는 06:00이다. KST 시간 밖 건수는 해당 시각의 수동 체결을 가정한다. "
        "미리 낸 종가 경매 주문의 지원과 체결은 별도 확인 사항이다.",
        "- 프리장 하락 갭 신호의 09:29 봉은 09:30에 완성된다. 09:30 시가 경매에서 체결할 때 주문 반응 시간은 0이다.",
        "- 프리장과 장초 분봉 거래량은 그 분에 보고된 거래량이다. 해당 종가에 접근 가능한 잔량이나 주문 가격을 나타내지는 않는다.",
        "- 원 연구 대조 원장과 단계 2의 집계 차이는 JSON에 남겼다. 최대점의 분기 수치는 단계 2에 같은 항목이 없으면 감사에서 처음 계산한 값이다.",
    ])
    for row in report["candidates"]:
        check = row["future_bar_test"]
        orig = row["original_daily_ledger"]
        lines.append(f"- `{row['id']}` 미래 봉 절단 {check['cases']}회 차이 {len(check['mismatches'])}건, "
                     f"원 연구 일별 대조 {orig['days_compared']}일 차이 {len(orig['mismatches'])}일.")
    if report.get("notes"):
        lines.extend(["", "## 원 연구 원장과의 차이", "", *[f"- {note}" for note in report["notes"]]])
    lines.extend(["", "재현은 저장소 루트에서 아래 명령으로 한다.", "",
                  f"`py -B {Path(__file__).resolve().relative_to(ROOT).as_posix()}`", ""])
    (HERE / "audit_card.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    manifest_path = HERE / "inputs_manifest.json"
    sources = input_paths()
    tracked = (manifest.verify(manifest_path) if manifest_path.exists()
               else manifest.write(manifest_path, sources, provider="Alpaca SIP/BOATS and comparison ledgers"))
    assert {r["path"] for r in tracked["files"]} == {p.relative_to(ROOT).as_posix() for p in sources}
    sessions = calendar()
    new = {"SOXS": (minute_rows(BASE / "m1_SOXS.parquet"), minute_rows(DELTA_XS)),
           "SOXL": (minute_rows(BASE / "m1_SOXL.parquet"), minute_rows(DELTA_XL))}
    report = {
        "window": [FIRST, LAST], "input_sha12": manifest.sha12(tracked), "calendar": "XNYS",
        "cost": 0, "settings_units": {
            "daily": ["lookback_sessions", "threshold_ratio", "exit_time_et"],
            "premarket": ["threshold_ratio", "decision_time_et", "exit_time_et"],
        }, "candidates": [], "notes": [
            "양방향 갭의 2026-07-15는 XNYS 정규 거래일이다. SOXL 08:59 종가 184.66과 "
            "전일 15:59 종가 176.659에서 갭 +4.529%가 나온다. 같은 날 SOXS 09:00·09:44 봉에 "
            "각각 15,155주·109,223주와 188건·742건이 기록됐다. 두 종가 41.11→43.35의 수익은 +5.449%다.",
            "원 연구 일별 원장은 이 날짜를 거래 0건으로 기록했다. 제외 사유는 읽은 문서에서 확인되지 않았다. "
            "감사 표에는 명시 규칙을 충족한 이 거래를 포함했다. 이 날을 제외하면 기본 설정과 "
            "09:00을 쓰는 격자 9개의 거래 수·누적·낙폭이 전부 단계 2와 같아진다. "
            "09:25의 누적·낙폭비 1위는 감사에서도 같다.",
            "양방향 갭의 09:30 이동 누적은 독립 규칙 기준 +52.71%, 원 원장과 같은 113일 기준 +45.24%다. "
            "이 감사의 여섯 규칙은 SOXL·SOXS 가격을 사용한다.",
        ],
    }
    studies = {}
    for c, group in FAMILIES.items():
        if group not in studies:
            if group in DAILY:
                historical = {"SOXS": new["SOXS"]}
            else:
                cache = "alp1m" if group == "fade" else "alp1m_premarket_fade"
                historical = {
                    s: (*frames, minute_rows(ORIGINAL / "cache" / cache / f"{s}.parquet"))
                    for s, frames in new.items()
                }
            variants = []
            for remove in (False, True):
                data = {s: combine(*frames, no_boats=remove) for s, frames in historical.items()}
                if group in DAILY:
                    # The original daily study explicitly uses SIP only, even in its baseline.
                    data = {s: {d: r[r.feed.eq("sip")] for d, r in bucket.items()} for s, bucket in data.items()}
                variants.append(Study(group, sessions, data))
            studies[group] = variants
        report["candidates"].append(audit_candidate(c, *studies[group]))
    (HERE / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=asdict) + "\n",
                                    encoding="utf-8")
    write_card(report)


if __name__ == "__main__":
    main()

