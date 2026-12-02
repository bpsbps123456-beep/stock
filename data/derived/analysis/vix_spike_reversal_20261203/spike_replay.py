"""VIX 급등일 SOXX 진입의 일봉 및 정규장 5분봉 재생."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yfinance as yf

import replay as base
from desk import bottom, config
from desk.common import clean, write_atomic

HERE = Path(__file__).resolve().parent
LEVELS, RISES = (25, 30, 35), (10, 20)
RULES = {f"{level}_{rise}": (level, rise / 100) for level in LEVELS for rise in RISES}
PRIMARY, INTRA_START = "30_20", "2026-10-06"
FIVE = pd.Timedelta(minutes=5)
HORIZONS = (1, 5, 10, 20)


def download_bars(path: Path) -> None:
    tickers = ("^VIX", "SOXX")
    next_date = (pd.Timestamp(base.END) + pd.Timedelta(days=1)).date().isoformat()

    def load(ticker):
        raw = yf.Ticker(ticker).history(start=INTRA_START, end=next_date,
                                       interval="5m", prepost=False, auto_adjust=False)
        if raw.empty:
            raise ValueError(f"{ticker}의 당시 5분봉을 다시 받을 수 없습니다. 저장된 입력으로 재생하세요.")
        return raw.tz_convert("UTC")

    with ThreadPoolExecutor(max_workers=2) as pool:
        vix, soxx = pool.map(load, tickers)
    cal = config.market_calendar()
    days = cal.sessions_in_range(INTRA_START, base.END)
    parts = [pd.date_range(cal.session_open(day), cal.session_close(day), freq=FIVE, inclusive="left") for day in days]
    times = parts[0].append(parts[1:])
    bars = soxx[["Open", "Low", "Close"]].add_prefix("SOXX_").join(vix[["Close"]].add_prefix("VIX_")).reindex(times)
    bars.to_csv(path, index_label="time", lineterminator="\n", float_format="%.12g")


def daily_test(daily: pd.DataFrame, panel: pd.DataFrame) -> dict:
    move = panel["vix_move"]
    eligible = panel["in_dd"]
    masks = {name: panel["vix_close"].ge(level) & move.ge(rise) for name, (level, rise) in RULES.items()}
    phases = {"all": eligible, "leading": eligible & panel["leading"], "at_least_7": eligible & ~panel["early"]}
    events = {stage: {name: base.spaced(panel, mask & phase) for name, mask in masks.items()}
              for stage, phase in phases.items()}
    leading_events = events["leading"]
    split = pd.Timestamp(base.MID)
    periods = {"h1": panel.index < split, "h2": panel.index >= split,
               "q4": panel.index >= "2026-10-01", "recent63": panel.index >= panel.index[-base.RECENT]}
    by_period = {}
    for period, selected in periods.items():
        by_period[period] = {}
        for stage, phase in phases.items():
            sample = panel.loc[selected & phase]
            group = {"baseline": base.measure(sample), "rules": {}, "raw": {}, "matched": {}}
            by_period[period][stage] = group
            for name, rows in events[stage].items():
                included = rows.loc[rows.index.intersection(sample.index)]
                group["rules"][name] = base.measure(included)
                group["raw"][name] = base.measure(sample.loc[masks[name]])
                group["matched"][name] = base.match_prices(included, sample.loc[~masks[name]])

    def select(start, cutoff):
        scores, counts = {}, {}
        for name, rows in leading_events.items():
            known = rows.loc[rows["hold_known"].ge(start) & rows["hold_known"].lt(cutoff)]
            counts[name] = len(known)
            if len(known) >= base.MIN_TRAIN:
                scores[name] = (known["hold"].mean(), known["r5"].median())
        return max(scores, key=scores.get, default=None), counts

    windows = {"h1_h2": (panel.index[0], split, panel.index >= split)}
    for month in pd.period_range(base.MID, base.END, freq="M"):
        pos = panel.index.searchsorted(month.start_time)
        windows[str(month)] = (panel.index[max(0, pos - base.RECENT)], month.start_time, panel.index.to_period("M") == month)
    forward = {}
    for label, (start, cutoff, evaluation) in windows.items():
        pick, counts = select(start, cutoff)
        sample = panel.loc[evaluation & panel["leading"]]
        chosen = leading_events[pick] if pick else sample.iloc[:0]
        events_chosen = chosen.loc[chosen.index.intersection(sample.index)]
        forward[label] = {"rule": pick, "train": counts, "test": base.measure(events_chosen)}

    case_fields = ["vix_prev", "vix_close", "vix_move", "close", "up", "soxx_move", "low", "low_date", "leading",
                   "hold", "hold_known", "r5", "r10", "r20", "min5"]
    cases = {stage: {name: base.case_records(rows[case_fields]) for name, rows in selected.items()}
             for stage, selected in events.items()}
    hard_spikes = panel.loc[masks[PRIMARY] & eligible]
    common_exit_cases = {day.date().isoformat(): wait_comparison(day, daily, panel) for day in hard_spikes.index}
    return {"as_of": base.END, "sessions": len(panel), "rule_thresholds": RULES, "periods": by_period, "forward": forward,
            "cases": cases, "primary_common_exit": common_exit_cases}


def wait_comparison(day: pd.Timestamp, daily: pd.DataFrame, panel: pd.DataFrame) -> dict:
    pos = daily.index.get_loc(day)
    horizon = daily.index[pos + 1:pos + 7]
    if len(horizon) < 6:
        return {}
    post = panel.reindex(horizon[:-1])
    reversal = post.index[post["daily"].eq(True)]
    price_7 = post.index[post["in_dd"].eq(True) & ~post["early"].eq(True)]

    def trade(signal):
        entry_day = daily.index[daily.index.get_loc(signal) + 1]
        if entry_day >= horizon[-1]:
            return None
        entry = daily.at[entry_day, "SOXX_Open"]
        low = daily.loc[entry_day:horizon[-2], "SOXX_Low"].min()
        exit_price = daily.at[horizon[-1], "SOXX_Open"]
        return {"signal": str(signal.date()), "entry_day": str(entry_day.date()), "entry_open": entry,
                "return": exit_price / entry - 1, "worst": low / entry - 1}

    return {"exit_day": str(horizon[-1].date()), "spike": trade(day),
            "wait_reversal": trade(reversal[0]) if len(reversal) else None,
            "wait_7": trade(price_7[0]) if len(price_7) else None}


def intraday_phase(daily, panel, day, price):
    previous = daily.loc[daily.index < day, "SOXX_Close"].tail(bottom.HIGH_WIN + bottom.DD_WIN)
    current = bottom.frame(pd.concat([previous, pd.Series({day: price})])).iloc[-1]
    same_low = panel.loc[(panel.index < day) & panel["low_date"].eq(current["low_date"])]
    reached_7 = (same_low["in_dd"] & same_low["up"].ge(bottom.CONFIRM)).any()
    if not current["in_dd"]:
        phase = "calm"
    elif current["up"] >= bottom.CONFIRM:
        phase = "at_least_7"
    else:
        phase = "back_below_7" if reached_7 else "leading"
    return phase, float(current["up"]), float(current["low"])


def intraday_entry(daily, bars, day, entry):
    price = bars.at[entry, "SOXX_Open"]
    pos = daily.index.get_loc(day)
    after = daily.iloc[pos + 1:]
    changes = {str(n): (after["SOXX_Open"].iloc[n - 1] / price - 1 if len(after) >= n else None) for n in HORIZONS}
    today_low = bars.loc[entry:, "SOXX_Low"].min()
    observed_low = min(today_low, after["SOXX_Low"].iloc[:4].min()) if len(after) else today_low
    mark = daily["SOXX_Close"].iloc[min(len(daily) - 1, pos + 4)]
    return {"entry_open": price, "returns": changes, "intraday_low": today_low / price - 1,
            "five_day_low_as_of": observed_low / price - 1, "mark_to_close": mark / price - 1,
            "mark_date": str(daily.index[min(len(daily) - 1, pos + 4)].date())}


def complete_sessions(daily: pd.DataFrame, bars: pd.DataFrame) -> tuple[dict, dict]:
    date = bars.index.tz_convert(config.NY).normalize().tz_localize(None)
    complete, missing = {}, {}
    for day, rows in bars.groupby(date):
        absent = int(rows.isna().any(axis=1).sum())
        if absent:
            missing[str(day.date())] = absent
            continue
        if abs(rows["SOXX_Open"].iloc[0] / daily.at[day, "SOXX_Open"] - 1) > 0.02:
            raise ValueError(f"SOXX 일봉과 5분봉 분할 단위가 다릅니다: {day}")
        complete[day] = rows
    return complete, missing


def intraday_test(daily: pd.DataFrame, panel: pd.DataFrame, bars: pd.DataFrame) -> dict:
    complete, missing = complete_sessions(daily, bars)
    previous_vix = daily["VIX_CLOSE"].shift()
    results = {}
    for name, (level, rise) in RULES.items():
        cases = []
        for day, rows in complete.items():
            prev = previous_vix.at[day]
            triggered = rows.loc[rows["VIX_Close"].ge(level) & rows["VIX_Close"].ge(prev * (1 + rise))]
            if triggered.empty:
                continue
            timestamp, head = triggered.index[0], triggered.iloc[0]
            seen, entry = timestamp + FIVE, timestamp + 2 * FIVE
            entry_kst = entry.tz_convert(config.KST)
            within_hours = 8 <= entry_kst.hour < 24 and entry in rows.index
            phase, up, low = intraday_phase(daily, panel, day, head["SOXX_Close"])
            row = {"date": str(day.date()), "seen_kst": seen.tz_convert(config.KST).isoformat(timespec="minutes"),
                   "vix": head["VIX_Close"], "vix_rise": head["VIX_Close"] / prev - 1, "phase": phase,
                   "soxx_at_trigger": head["SOXX_Close"], "rebound_at_trigger": up, "low_at_trigger": low,
                   "entry_kst": entry_kst.isoformat(timespec="minutes") if within_hours else None}
            if within_hours:
                row.update(intraday_entry(daily, rows, day, entry))
            cases.append(row)
        results[name] = {"shocks": len(cases), "entries": sum(bool(row["entry_kst"]) for row in cases), "cases": cases}
    return {"from": INTRA_START, "as_of": base.END, "sessions": len(complete),
            "missing_5m_bars": missing, "rules": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-intraday", action="store_true", help="당시 5분봉 제공 구간 안에서 입력을 다시 받는다")
    path = HERE / "spike_intraday_5m.csv"
    if parser.parse_args().download_intraday:
        download_bars(path)
    daily = pd.read_csv(HERE / "inputs.csv", index_col="date", parse_dates=True)
    bars = pd.read_csv(path, index_col="time", parse_dates=True)
    panel = base.make_panel(daily)
    result = {"daily": daily_test(daily, panel), "intraday": intraday_test(daily, panel, bars)}
    write_atomic(HERE / "spike_entry_results.json", clean(result))


if __name__ == "__main__":
    main()
