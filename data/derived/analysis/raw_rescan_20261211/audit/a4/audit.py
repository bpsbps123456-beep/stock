"""Independent reconstruction of the three a4 candidates from frozen inputs."""

import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path

import exchange_calendars as calendars
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
ANALYSIS = HERE.parents[2]
CANDIDATES = HERE.parents[1] / "cands"
sys.path.insert(0, str(ROOT))
from gbrc.manifest import verify

KST = "Asia/Seoul"
ET = "America/New_York"
H1 = "2026-01-01"
H2 = "2026-07-01"
Q4 = "2026-10-01"
KOSPI_END = "2026-12-10"
SOXL_END = "2026-12-09"
SWITCH = "kospi-foreign-switch"
DD8 = "kospi-dd8-foreign-switch"
SOXL = "soxl-day-rsi80-rebound"
MINUTE = pd.Timedelta(minutes=1)
TOLERANCE = 1e-10
BASE = {
    SWITCH: dict(flow_days=1, enter_krw=0, exit_krw=0),
    DD8: dict(flow_days=1, peak_days=20, drawdown=.08),
    SOXL: dict(rsi=80, dip=.03, exit_kst="23:55"),
}


def product(returns):
    return float(math.prod(1 + value for value in returns) - 1)


def drawdown(equity):
    values = np.array([1.0, *equity])
    return float((values / np.maximum.accumulate(values) - 1).min())


def metrics(trades):
    returns = [trade["return"] for trade in trades]
    top = sorted(trades, key=lambda trade: trade["return"], reverse=True)[:3]
    removed = {trade["entry"] for trade in top}
    return dict(
        trades=len(trades), cum=product(returns),
        mdd=drawdown(np.cumprod(np.array(returns) + 1)),
        win=float(np.mean(np.array(returns) > 0)) if returns else None,
        mean=float(np.mean(returns)) if returns else None,
        std=float(np.std(returns, ddof=1)) if len(returns) > 1 else None,
        worst_trade=min(trades, key=lambda trade: trade["return"]) if trades else None,
        cum_without_top_3=product(t["return"] for t in trades if t["entry"] not in removed),
        removed_top_3=[dict(entry=t["entry"], exit=t["exit"], ret=t["return"]) for t in top],
    )


def kospi_inputs():
    history = ANALYSIS / "kospi_investor_flow_20261204/results/daily.csv"
    extension = CANDIDATES / SWITCH / "cache/daily_delta.csv"
    rows = pd.concat([pd.read_csv(p, dtype={"date": str}) for p in (history, extension)])
    rows = rows.set_index("date").sort_index()
    assert rows.index.is_unique
    assert rows[["etf_open", "etf_close", "close", "foreign_krw",
                 "institution_krw", "etf_distribution"]].notna().all().all()
    return rows


def kospi_signals(rows, config):
    flow = rows.foreign_krw.rolling(config["flow_days"]).sum()
    entry = flow > config.get("enter_krw", 0)
    if "peak_days" in config:
        peak = rows.close.rolling(config["peak_days"]).max()
        entry &= rows.close / peak - 1 <= -config["drawdown"]
    return pd.DataFrame({"enter": entry, "exit": flow < -config.get("exit_krw", 0)})


def kospi_account(rows, config, begin, end):
    rows = rows.loc[:end]
    signals = kospi_signals(rows, config)
    held = False
    quantity = 0.0
    cash = 1.0
    trades, orders, equity = [], [], []
    previous_day = None
    requested = None
    for day, row in rows.iterrows():
        price = row.etf_open
        enter, leave = signals.loc[previous_day] if previous_day else (False, False)
        if day < begin:
            held = (held and not leave) or (not held and enter)
        else:
            if not equity and held and not leave:
                quantity = 1 / price
                cash = 0.0
                requested = dict(entry=day, entry_price=price, basis=1.0, carried=True, distributions=[])
            elif held and requested and row.etf_distribution:
                quantity *= 1 + row.etf_distribution / price
                requested["distributions"].append(dict(date=day, won_per_share=row.etf_distribution))
            open_nav = cash + quantity * price
            if held and leave:
                if requested:
                    cash = quantity * price
                    trades.append(dict(requested, exit=day, exit_price=price, closed=True,
                                       **{"return": cash / requested["basis"] - 1}))
                    orders.append(dict(side="exit", signal=previous_day, fill=day))
                held, quantity, requested = False, 0.0, None
            elif not held and enter:
                requested = dict(entry=day, entry_price=price, basis=cash, carried=False, distributions=[])
                held, quantity, cash = True, cash / price, 0.0
                orders.append(dict(side="entry", signal=previous_day, fill=day))
            equity.append((day, open_nav, cash + quantity * row.etf_close))
        previous_day = day
    if requested:
        trades.append(dict(requested, exit=day, exit_price=row.etf_close, closed=False,
                           **{"return": equity[-1][2] / requested["basis"] - 1}))
    return trades, orders, pd.DataFrame(equity, columns=["date", "open", "close"]).set_index("date")


def kospi_metrics(trades, equity):
    result = metrics(trades)
    assert math.isclose(1 + result["cum"], equity.close.iloc[-1], abs_tol=TOLERANCE)
    june = equity.close.loc[:H2].drop(H2, errors="ignore")
    q3 = equity.close.loc[H2:"2026-09-30"]
    month_end = equity.close.groupby(equity.index.str[:7]).last()
    result.update(
        q3=float(q3.iloc[-1] / (june.iloc[-1] if len(june) else 1.0) - 1),
        q4=float(equity.close.iloc[-1] / q3.iloc[-1] - 1),
        mdd_close=drawdown(equity.close),
        mdd_open_close=drawdown(equity.to_numpy().ravel()),
        monthly=(month_end / month_end.shift(fill_value=1) - 1).to_dict(),
        cost_sensitivity={str(cost): product(
            (1 + t["return"]) * (1 - cost) ** (2 if t["closed"] else 1) - 1
            for t in trades) for cost in (.001, .0025)},
    )
    return result


def kospi_prefix(rows, config, begin):
    full = kospi_signals(rows, config)
    days = rows.loc["2026-06-30" if begin == H2 else "2025-12-30":KOSPI_END].index
    differences = []
    for day in days:
        prefix = kospi_signals(rows.loc[:day], config).iloc[-1]
        if not prefix.equals(full.loc[day]):
            differences.append(day)
    return dict(daily_signals_checked=len(days), differences=differences)


def kospi_timing(orders, opens, closes):
    events = []
    for order in orders:
        signal = pd.Timestamp(order["signal"], tz=KST) + pd.Timedelta(hours=20, minutes=10)
        auction = opens.loc[order["fill"]]
        assert closes.loc[order["signal"]] < signal < auction
        events.append(dict(order, check_kst=signal.isoformat(), open_kst=auction.isoformat(),
                           lead_minutes=int((auction - signal) / MINUTE)))
    return dict(events=events, outside_order_hours=sum(not order_hours(pd.Timestamp(e["open_kst"]))
                                                       for e in events),
                min_lead_minutes=min(e["lead_minutes"] for e in events),
                max_lead_minutes=max(e["lead_minutes"] for e in events))


def order_hours(timestamp):
    return timestamp.tz_convert(KST).hour >= 8


def soxl_inputs():
    path = ANALYSIS / "soxs_minute_run_20261211/cache/m1_SOXL.parquet"
    bars = pd.read_parquet(path).set_index("start").sort_index()
    assert bars.index.is_unique
    bars.index = bars.index.tz_convert(ET)
    return bars


def wilder(close):
    delta = np.diff(close)
    streams = []
    for changes in (np.maximum(delta, 0), np.maximum(-delta, 0)):
        seeded = np.r_[changes[:14].mean(), changes[14:]]
        streams.append(pd.Series(seeded).ewm(alpha=1 / 14, adjust=False).mean().to_numpy())
    gain, loss = streams
    divisor = gain + loss
    ratio = np.divide(gain * 100, divisor, out=np.full_like(gain, 50), where=divisor > 0)
    return np.r_[np.full(14, np.nan), ratio]


def crossing_counts(rsi, threshold):
    crosses = np.r_[False, (rsi[:-1] < threshold) & (rsi[1:] >= threshold)]
    return np.r_[0, np.cumsum(crosses)]


def soxl_sessions(index):
    schedule = calendars.get_calendar("XNYS").schedule.loc["2025-01-02":SOXL_END]
    sessions = []
    for date, row in schedule.iterrows():
        day = date.date().isoformat()
        midnight = date.tz_localize(ET)
        start = (date - pd.Timedelta(days=1)).tz_localize(ET) + pd.Timedelta(hours=20)
        gate = midnight + pd.Timedelta(hours=4)
        cutoff = pd.Timestamp(f"{day} 23:45", tz=KST).tz_convert(ET)
        sessions.append(dict(day=day, start=start, gate=gate, cutoff=cutoff,
                             overnight=int(index.searchsorted(start)), pre=int(index.searchsorted(gate)),
                             dip_end=int(index.searchsorted(cutoff)),
                             market_close=row["close"].tz_convert(ET)))
    return sessions


def regime(cumulative, sessions, number):
    night = sessions[number]
    if number < 20:
        return None, None
    past = sessions[number - 20:number]
    median = float(np.median([cumulative[s["pre"]] - cumulative[s["overnight"]] for s in past]))
    count = int(cumulative[night["pre"]] - cumulative[night["overnight"]])
    return count, median


def first_dip(close, first, stop, dip):
    prices = close[first:stop]
    if not len(prices):
        return None
    touches = np.flatnonzero(prices / np.maximum.accumulate(prices) - 1 <= -dip)
    return first + int(touches[0]) if len(touches) else None


def fill(bars, index, session):
    stamp = bars.index[index]
    clock = stamp.hour * 60 + stamp.minute
    if clock < 240 or clock >= 1200:
        segment = "overnight"
    elif clock < 570:
        segment = "premarket"
    elif stamp < session["market_close"]:
        segment = "regular"
    else:
        segment = "afterhours"
    row = bars.iloc[index]
    return dict(et=stamp.isoformat(), kst=stamp.tz_convert(KST).isoformat(),
                session=segment, feed=row.feed, price=float(row.open),
                volume=int(row.volume), prints=int(row.trades), outside_kst=not order_hours(stamp))


def soxl_account(bars, sessions, cumulative, config, begin=H2, delayed=False):
    stamps = bars.index
    close = bars.close.to_numpy()
    trades, decisions, skipped = [], {}, []
    last_exit = None
    for number, s in enumerate(sessions):
        day = s["day"]
        if day < begin:
            continue
        count, median = regime(cumulative, sessions, number)
        dip_index = first_dip(close, s["pre"], s["dip_end"], config["dip"]) if count > median else None
        decisions[day] = (count, median, dip_index)
        if dip_index is None:
            continue
        known = stamps[dip_index] + MINUTE
        if last_exit is not None and known <= last_exit:
            continue
        entry_idx = stamps.searchsorted(known, side="right" if delayed else "left")
        if entry_idx == len(stamps) or stamps[entry_idx] >= known + MINUTE * (2 if delayed else 1):
            skipped.append(dict(day=day, reason="entry_missing", signal=known.isoformat()))
            continue
        deadline = pd.Timestamp(f'{day} {config["exit_kst"]}', tz=KST).tz_convert(ET)
        exit_idx = stamps.searchsorted(deadline)
        if exit_idx == len(stamps) or stamps[exit_idx] >= deadline + 2 * MINUTE:
            skipped.append(dict(day=day, reason="exit_missing_after_valid_entry", signal=known.isoformat()))
            continue
        assert entry_idx < exit_idx
        entered, exited = fill(bars, entry_idx, s), fill(bars, exit_idx, s)
        last_exit = stamps[exit_idx]
        night_feeds = Counter(bars.feed.iloc[s["overnight"]:s["pre"]])
        trades.append(dict(entry=entered["et"], exit=exited["et"], day=day, signal=known.isoformat(),
                           dip_bar=stamps[dip_index].isoformat(), overnight_count=count, median=median,
                           overnight_bars_by_feed=dict(night_feeds), buy=entered, sell=exited,
                           decision_to_entry_seconds=int((stamps[entry_idx] - known).total_seconds()),
                           **{"return": exited["price"] / entered["price"] - 1}))
    return trades, decisions, skipped


def soxl_prefix(bars, sessions, config, decisions):
    close, times = bars.close.to_numpy(), bars.index
    differences = []
    for number, s in enumerate(sessions):
        day = s["day"]
        if day not in decisions:
            continue
        count, median, dip = decisions[day]
        gate_prefix = close[:s["pre"]]
        cumulative = crossing_counts(wilder(gate_prefix), config["rsi"])
        found_count, found_median = regime(cumulative, sessions, number)
        cutoff = s["cutoff"] if dip is None else times[dip] + MINUTE
        visible_close = close[:times.searchsorted(cutoff)]
        found_dip = (first_dip(visible_close, s["pre"], len(visible_close), config["dip"])
                     if found_count > found_median else None)
        if (count, median, dip) != (found_count, found_median, found_dip):
            differences.append(dict(day=day, full=[count, median, dip],
                                    truncated=[found_count, found_median, found_dip]))
    return dict(daily_regimes_and_dips_checked=len(decisions), differences=differences)


def soxl_summary(trades):
    scores = metrics(trades)
    scores["q3"] = product(t["return"] for t in trades if t["day"] < Q4)
    scores["q4"] = product(t["return"] for t in trades if t["day"] >= Q4)
    scores["monthly"] = {month: product(t["return"] for t in rows) for month, rows
                         in itertools.groupby(trades, key=lambda t: t["day"][:7])}
    scores["cost_sensitivity"] = {str(cost): product(
        (1 + t["return"]) * (1 - cost) / (1 + cost) - 1
        for t in trades) for cost in (.001, .0025)}
    return scores


def soxl_timing(trades):
    result = {"decision_to_entry_seconds": dict(Counter(t["decision_to_entry_seconds"] for t in trades)),
              "overnight_input_feed_by_day": dict(Counter(
                  "+".join(sorted(t["overnight_bars_by_feed"])) for t in trades))}
    for side in ("buy", "sell"):
        fills = [t[side] for t in trades]
        volumes = [f["volume"] for f in fills]
        result[side] = dict(
            sessions={segment: sum(f["session"] == segment for f in fills)
                      for segment in ("regular", "premarket", "afterhours", "overnight")},
            feeds={feed: sum(f["feed"] == feed for f in fills) for feed in ("sip", "boats")},
            volume_min=min(volumes), volume_median=float(np.median(volumes)),
            volume_max=max(volumes), min_volume_fills=[f for f in fills if f["volume"] == min(volumes)],
            outside_kst=sum(f["outside_kst"] for f in fills),
            kst_first=min(f["kst"][11:16] for f in fills), kst_last=max(f["kst"][11:16] for f in fills),
        )
    return result


def configs(candidate):
    dimensions = {
        SWITCH: dict(flow_days=(1, 3, 5), enter_krw=(0, 100_000_000_000, 250_000_000_000),
                     exit_krw=(0, 100_000_000_000, 250_000_000_000)),
        DD8: dict(flow_days=(1, 3, 5), peak_days=(15, 20, 25), drawdown=(.05, .08, .12)),
        SOXL: dict(rsi=(78, 80, 82), dip=(.02, .03, .05), exit_kst=("23:50", "23:55", "23:58")),
    }[candidate]
    return [dict(zip(dimensions, values)) for values in itertools.product(*dimensions.values())]


def read_stage2(candidate):
    path = CANDIDATES / candidate
    manifest = verify(path / "inputs_manifest.json")
    stage = json.loads((path / "results/result.json").read_text(encoding="utf-8"))
    if candidate == SOXL:
        rows = pd.read_csv(path / "results/baseline_trades.csv").to_dict("records")
        stage["baseline_trade_log"] = [
            dict(entry=t["entry_et"], exit_or_mark=t["exit_et"], closed=True, entry_price=t["entry_price"],
                 exit_price=t["exit_price"], **{"return": t["ret"]}) for t in rows
        ]
    return stage, manifest


def compare_trades(trades, references, candidate):
    def timestamp(value):
        return value[:19] if candidate == SOXL else value

    actual = {timestamp(t["entry"]): t for t in trades}
    expected = {t["entry"]: t for t in references}
    differences = []
    for entry in sorted(actual.keys() | expected.keys()):
        got, want = actual.get(entry), expected.get(entry)
        if (got is None or want is None or timestamp(got["exit"]) != want["exit_or_mark"]
                or abs(got["return"] - want["return"]) > TOLERANCE
                or got.get("closed", True) != want["closed"]
                or any(abs(got[side]["price"] - want[f"{label}_price"]) > TOLERANCE
                       for side, label in (("buy", "entry"), ("sell", "exit"))
                       if candidate == SOXL)):
            differences.append(dict(entry=entry, independent=got, stage2=want))
    return differences


def compare_metrics(current, stage):
    compared = {}
    for name in ("trades", "cum", "mdd", "q3", "q4", "cum_without_top_3",
                 "mdd_close", "mdd_open_close"):
        reference = stage.get(name, stage.get("cum_wo_top3") if name == "cum_without_top_3" else None)
        if isinstance(reference, dict):
            reference = reference["cum"]
        if reference is not None and name in current:
            difference = current[name] - reference
            compared[name] = dict(stage2=reference, delta=difference, match=abs(difference) <= TOLERANCE)
    return compared


def score_key(config):
    return tuple(sorted(config.items()))


def audit_candidate(candidate, daily, opens, closes, bars, sessions, cumulatives, reference):
    stage, manifest = reference
    begin = H1 if candidate == DD8 else H2
    is_soxl = candidate == SOXL
    windows = {}
    for config in configs(candidate):
        if is_soxl:
            cum = cumulatives[config["rsi"]]
            trades, decisions, skipped = soxl_account(bars, sessions, cum, config)
            score = soxl_summary(trades)
            meta = (decisions, skipped)
        else:
            trades, orders, equity = kospi_account(daily, config, begin, KOSPI_END)
            score = kospi_metrics(trades, equity)
            meta = orders
        windows[score_key(config)] = (config, score, trades, meta)
    stage_grid = {score_key(row["config"]): row.get("metrics", row)
                  for row in stage["grid" if is_soxl else "grid_results"]}
    different = []
    for key, (config, score, _, _) in windows.items():
        check = compare_metrics(score, stage_grid.get(key, {}))
        if not check or not all(value["match"] for value in check.values()):
            different.append(dict(config=config, metrics=check))
    assert set(windows) == set(stage_grid)

    best = max(entry[1]["cum"] for entry in windows.values())
    profitable_ratio = {key: score["cum"] / abs(score["mdd"])
                        for key, (_, score, _, _) in windows.items()
                        if score["trades"] >= 15 and score["mdd"] < 0}
    best_ratio = max(profitable_ratio.values())
    own_ranks = {
        "max_point": {key for key, (_, score, _, _) in windows.items() if abs(score["cum"] - best) <= 1e-12},
        "vol_adjusted_best": {key for key, ratio in profitable_ratio.items() if abs(ratio - best_ratio) <= 1e-12},
    }
    stages = {}
    for name in own_ranks:
        rows = stage[name]["members" if is_soxl else "rows"]
        stages[name] = {score_key(row["config"]): row for row in rows}
    baseline_key = score_key(BASE[candidate])
    selected = {baseline_key, *(key for ranks in stages.values() for key in ranks),
                *(key for ranks in own_ranks.values() for key in ranks)}
    details = []
    for key in sorted(selected):
        config, score, trades, meta = windows[key]
        roles = [name for name, entries in stages.items() if key in entries]
        baseline = key == baseline_key
        stage_checks = {}
        if baseline:
            roles.insert(0, "baseline")
            stage_checks["baseline"] = compare_metrics(score, stage["baseline_rule_metrics"])
        for name in (name for name in roles if name != "baseline"):
            reference = stages[name][key]
            stage_checks[name] = compare_metrics(score, reference.get("metrics", reference))
            if is_soxl:
                q3 = (1 + reference["metrics"]["cum"]) / (1 + reference["q4"]["cum"]) - 1
                stage_checks[name].update(compare_metrics(score, {"q3": q3, "q4": reference["q4"]}))
        row = dict(config=config, roles=roles, metrics=score, comparisons=stage_checks, trades=trades)
        if baseline:
            row["baseline_trade_differences"] = compare_trades(trades, stage["baseline_trade_log"], candidate)
        if is_soxl:
            decisions, skipped = meta
            row["prefix"] = soxl_prefix(bars, sessions, config, decisions)
            row["timing"] = soxl_timing(trades)
            row["skipped"] = skipped
            row["sip_overnight_transition"] = [
                dict(day=s["day"], bars_by_feed=dict(Counter(bars.feed.iloc[s["overnight"]:s["pre"]])),
                     crosses=decisions[s["day"]][0], prior_median=decisions[s["day"]][1])
                for s in sessions if "2026-12-07" <= s["day"] <= SOXL_END
            ]
            trades_delayed, _, delayed_skips = soxl_account(bars, sessions, cumulatives[config["rsi"]],
                                                           config, delayed=True)
            row["one_bar_execution_delay"] = dict(metrics=soxl_summary(trades_delayed),
                                                   skipped=delayed_skips)
        else:
            row["prefix"] = kospi_prefix(daily, config, begin)
            row["timing"] = kospi_timing(meta, opens, closes)
        details.append(row)
    return dict(window=[begin, SOXL_END if is_soxl else KOSPI_END],
                input_manifest_sha256=manifest["combined_sha256"], grid_checked=len(windows),
                grid_discrepancies=different,
                rankings_match={name: own_ranks[name] == stages[name].keys() for name in own_ranks},
                selections=details)


def main():
    references = {candidate: read_stage2(candidate) for candidate in BASE}
    daily = kospi_inputs()
    schedule = calendars.get_calendar("XKRX").schedule.loc["2025-01-02":KOSPI_END].copy()
    # KRX notices designate the local election and Constitution Day as exchange holidays.
    holiday_overrides = ["2026-06-03", "2026-07-17"]
    schedule = schedule.drop(pd.to_datetime(holiday_overrides), errors="ignore")
    # KRX market notice 20261105000216 moves the ETF session one hour later.
    schedule.loc["2026-11-19", "open"] = pd.Timestamp("2026-11-19 01:00", tz="UTC")
    schedule.loc["2026-11-19", "close"] = pd.Timestamp("2026-11-19 07:30", tz="UTC")
    result = {"cost_per_side": 0, "candidates": {}}
    result["krx_calendar"] = {
        "holiday_overrides": holiday_overrides,
        "missing_daily_rows": sorted(set(schedule.index.strftime("%Y-%m-%d")) - set(daily.index)),
        "extra_daily_rows": sorted(set(daily.index) - set(schedule.index.strftime("%Y-%m-%d"))),
        "nonstandard_opens_kst": [
            t.isoformat() for t in schedule.loc[H1:, "open"].dt.tz_convert(KST) if t.hour != 9],
    }
    schedule.index = schedule.index.strftime("%Y-%m-%d")
    bars = soxl_inputs()
    sessions = soxl_sessions(bars.index)
    rsi = wilder(bars.close.to_numpy())
    cumulative = {threshold: crossing_counts(rsi, threshold) for threshold in (78, 80, 82)}
    for candidate in BASE:
        result["candidates"][candidate] = audit_candidate(
            candidate, daily, schedule.open.dt.tz_convert(KST), schedule.close.dt.tz_convert(KST),
            bars, sessions, cumulative, references[candidate],
        )
    (HERE / "audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, default=numpy_scalar) + "\n",
        encoding="utf-8",
    )


def numpy_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot encode {type(value)}")


if __name__ == "__main__":
    main()
