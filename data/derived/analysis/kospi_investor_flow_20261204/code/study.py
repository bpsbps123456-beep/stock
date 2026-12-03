"""KOSPI cash-market flow event study. Run with --refresh to rebuild the input snapshot."""

from __future__ import annotations

import argparse
import ast
from itertools import product
from pathlib import Path

import pandas as pd
import requests

RESULTS = Path(__file__).resolve().parents[1] / "results"
START = "2025-01-02"
END = "2026-12-03"
NAVER_FLOW = "https://stock.naver.com/api/domestic/market/trend/daily"
NAVER_PRICE = "https://fchart.stock.naver.com/siseJson.nhn"
ETF_PRICE = "https://query1.finance.yahoo.com/v8/finance/chart/226490.KS"
REFERER = "https://stock.naver.com/market/stock/kr/trend/trader"
INSTITUTIONS = ("1000", "2000", "3000", "3100", "4000", "5000", "6000")
BUY_RULES = ("foreign_buy", "dual_buy")
WINDOWS = (1, 3, 5)


def fetch_prices(session: requests.Session) -> pd.DataFrame:
    response = session.get(
        NAVER_PRICE,
        params={
            "symbol": "KOSPI", "requestType": 1, "timeframe": "day",
            "startTime": START.replace("-", ""), "endTime": END.replace("-", ""),
        },
        timeout=30,
    )
    response.raise_for_status()
    rows = ast.literal_eval(response.text.strip())[1:]
    prices = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume", "frgn"])
    prices["date"] = pd.to_datetime(prices["date"], format="%Y%m%d")
    return prices.drop(columns=["volume", "frgn"]).set_index("date").sort_index()


def fetch_etf(session: requests.Session) -> pd.DataFrame:
    timezone = "Asia/Seoul"
    start = pd.Timestamp(START, tz=timezone)
    stop = pd.Timestamp(END, tz=timezone) + pd.Timedelta(days=1)
    response = session.get(
        ETF_PRICE,
        params={
            "period1": int(start.timestamp()), "period2": int(stop.timestamp()),
            "interval": "1d", "events": "div,splits",
        },
        timeout=30,
    )
    response.raise_for_status()
    result = response.json()["chart"]["result"][0]
    dates = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    dates = dates.tz_convert(timezone).tz_localize(None).normalize().rename("date")
    quotes = result["indicators"]["quote"][0]
    etf = pd.DataFrame({"etf_open": quotes["open"], "etf_close": quotes["close"]}, index=dates)
    events = result.get("events", {})
    if events.get("splits"):
        raise ValueError("The ETF split convention needs checking")
    distributions = {
        pd.Timestamp(row["date"], unit="s", tz="UTC").tz_convert(timezone).tz_localize(None).normalize():
        row["amount"]
        for row in events.get("dividends", {}).values()
    }
    if not set(distributions).issubset(dates):
        raise ValueError("ETF distribution dates are outside its trading calendar")
    etf["etf_distribution"] = pd.Series(distributions, dtype=float).reindex(dates, fill_value=0)
    return etf


def fetch_flows(session: requests.Session, first: pd.Timestamp) -> pd.DataFrame:
    rows = []
    page = 0
    while True:
        response = session.get(
            NAVER_FLOW,
            params={
                "tradeType": "KRX", "marketType": "KOSPI", "bizdate": END.replace("-", ""),
                "startIdx": page, "pageSize": 200,
            },
            timeout=30,
        )
        response.raise_for_status()
        batch = response.json()["content"]
        if not batch:
            break
        for item in batch:
            day = pd.to_datetime(item["bizdate"], format="%Y%m%d")
            if day < first or day > pd.Timestamp(END):
                continue
            flows = {row["investorGubun"]: int(row["diffValue"]) for row in item["netAmounts"]}
            if len(flows) != len(item["netAmounts"]):
                raise ValueError(f"Unexpected investor records on {day.date()}")
            institution = sum(flows[group] for group in INSTITUTIONS)
            other = flows["7100"] + flows["9001"]
            if flows.get("7000", 0):
                raise ValueError(f"Government investor group must be classified for {day.date()}")
            # The feed publishes each group rounded to the nearest million won.
            if abs(flows["9000"] + institution + flows["8000"] + other) > 6_000_000:
                raise ValueError(f"Investor net values do not balance on {day.date()}")
            rows.append({
                "date": day,
                "foreign_krw": flows["9000"],
                "institution_krw": institution,
                "individual_krw": flows["8000"],
                "other_krw": other,
                "broker_krw": flows["1000"],
                "pension_krw": flows["6000"],
            })
        if batch[-1]["bizdate"] <= first.strftime("%Y%m%d"):
            break
        page += 1
    return pd.DataFrame(rows).set_index("date").sort_index()


def check_daily(daily: pd.DataFrame) -> None:
    if daily.index.has_duplicates or not daily.index.is_monotonic_increasing:
        raise ValueError("Expected unique trading dates in ascending order")
    if daily.index[0] != pd.Timestamp(START) or daily.index[-1] != pd.Timestamp(END):
        raise ValueError("Unexpected sample dates")
    if daily.isna().any(axis=None):
        raise ValueError("Missing prices or flows")
    o, h, l, c = (daily[name] for name in ("open", "high", "low", "close"))
    if ((l <= 0) | (l > o) | (l > c) | (h < o) | (h < c)).any():
        raise ValueError("Invalid KOSPI OHLC")
    if (daily[["etf_open", "etf_close"]] <= 0).any(axis=None):
        raise ValueError("Invalid KOSPI ETF prices")


def refresh_snapshot(path: Path) -> pd.DataFrame:
    with requests.Session() as session:
        session.headers.update({"User-Agent": "Mozilla/5.0", "Referer": REFERER})
        prices = fetch_prices(session)
        flows = fetch_flows(session, prices.index[0])
        etf = fetch_etf(session)
    if not prices.index.equals(flows.index):
        raise ValueError(
            f"Different trading calendars: prices only {list(prices.index.difference(flows.index))}, "
            f"flows only {list(flows.index.difference(prices.index))}"
        )
    if not prices.index.equals(etf.index):
        raise ValueError("KOSPI and KOSPI ETF trading calendars differ")
    daily = prices.join(flows, validate="one_to_one").join(etf, validate="one_to_one")
    check_daily(daily)
    daily.to_csv(path)
    return daily


def features(daily: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    data = daily.copy()
    data["drawdown20"] = data["close"] / data["close"].rolling(20).max() - 1
    data["from_low20"] = data["close"] / data["close"].rolling(20).min() - 1
    data["same_day"] = data["close"].pct_change()
    entry = data["open"].shift(-1)
    data["next_open_gap"] = entry / data["close"] - 1
    dates = data.index.to_series()
    for horizon in (1, 5, 10):
        data[f"return{horizon}"] = data["close"].shift(-horizon) / entry - 1
        data[f"exit{horizon}"] = dates.shift(-horizon)
    for horizon in (5, 10):
        low = data["low"].rolling(horizon).min().shift(-horizon)
        data[f"low_return{horizon}"] = low / entry - 1

    drawdown = data["drawdown20"] <= -0.08
    zones = {
        "all": dates.notna(),
        "drawdown_5": data["drawdown20"] <= -0.05,
        "drawdown_8": drawdown,
        "drawdown_12": data["drawdown20"] <= -0.12,
        "near_low": drawdown & (data["from_low20"] <= 0.03),
        "up_in_drawdown": drawdown & (data["same_day"] > 0),
        "down_in_drawdown": drawdown & (data["same_day"] <= 0),
    }
    rules = {(0, "price_only"): dates.notna()}
    for window in WINDOWS:
        f = data["foreign_krw"].rolling(window).sum()
        i = data["institution_krw"].rolling(window).sum()
        rules.update({
            (window, "foreign_buy"): f > 0,
            (window, "foreign_only_buy"): (f > 0) & (i <= 0),
            (window, "dual_buy"): (f > 0) & (i > 0),
            (window, "foreign_sell"): f < 0,
            (window, "dual_sell"): (f < 0) & (i < 0),
        })
    rules[(1, "foreign_turn")] = (data["foreign_krw"] > 0) & (
        data["foreign_krw"].shift(1).rolling(3).max() < 0
    )
    return data, zones, rules


def summarize(sample: pd.DataFrame, end: pd.Timestamp) -> dict:
    scored = {h: sample.loc[sample[f"exit{h}"] <= end] for h in (1, 5, 10)}
    r5 = scored[5]["return5"]
    worst5 = scored[5]["low_return5"]
    low10 = scored[10]["low_return10"]
    return {
        "signals": len(sample),
        "n1": len(scored[1]),
        "mean1_pct": 100 * scored[1]["return1"].mean(),
        "n5": len(r5),
        "mean5_pct": 100 * r5.mean(),
        "median5_pct": 100 * r5.median(),
        "win5_pct": 100 * (r5 > 0).mean(),
        "next_open_gap_pct": 100 * scored[5]["next_open_gap"].mean(),
        "mean5_low_pct": 100 * worst5.mean(),
        "worst5_low_pct": 100 * worst5.min(),
        "n10": len(low10),
        "mean10_pct": 100 * scored[10]["return10"].mean(),
        "within5_of_forward_low10_pct": 100 * (low10 >= 1 / 1.05 - 1).mean(),
    }


def first_in_episode(sample: pd.DataFrame, zone: pd.Series) -> pd.DataFrame:
    positions = pd.Series(range(len(zone)), index=zone.index).loc[zone]
    episode = positions.diff().gt(5).cumsum()
    return sample.loc[~episode.loc[sample.index].duplicated()]


def sample_periods(recent: pd.Timestamp) -> dict:
    return {
        "2025": (START, "2025-12-31"),
        "2026": ("2026-01-01", END),
        "2026_h1": ("2026-01-01", "2026-06-30"),
        "2026_h2": ("2026-07-01", END),
        "recent_63": (recent, END),
    }


def event_tables(data: pd.DataFrame, zones: dict, rules: dict, recent: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for (period, (start, end)), (zone_name, zone), ((window, rule_name), rule) in product(
        sample_periods(recent).items(), zones.items(), rules.items()
    ):
        sample = data.loc[zone & rule].loc[start:end]
        key = {"period": period, "zone": zone_name, "window": window, "rule": rule_name}
        rows.append({**key, "sample": "all_signals", **summarize(sample, pd.Timestamp(end))})
        if zone_name == "drawdown_8":
            first = first_in_episode(sample, zone)
            rows.append({**key, "sample": "first_per_episode", **summarize(first, pd.Timestamp(end))})
    return pd.DataFrame(rows)


def walk_forward(data: pd.DataFrame, zone: pd.Series, rules: dict, recent: pd.Timestamp) -> None:
    daily = data.loc[zone]
    final = pd.Timestamp(END)
    rows = []
    selections = pd.Series("", index=data.index, dtype=str)
    for month in pd.date_range("2026-04-01", END, freq="MS"):
        train = daily.loc[(daily.index >= month - pd.DateOffset(months=3)) & (daily["exit5"] < month)]
        best = (0, "price_only")
        best_mean = train["return5"].mean()
        for key in product(WINDOWS, BUY_RULES):
            returns = train.loc[rules[key].loc[train.index], "return5"]
            if len(returns) >= 5 and returns.mean() > best_mean:
                best, best_mean = key, returns.mean()
        month_days = daily.loc[(daily.index >= month) & (daily.index < month + pd.offsets.MonthBegin())]
        selected = month_days.loc[rules[best].loc[month_days.index]]
        selections.loc[selected.index] = best[1]
        test_stats = summarize(selected, final)
        baseline = summarize(month_days, final)
        rows.append({
            "month": month.date(), "window": best[0], "rule": best[1], "train_base_n": len(train),
            "train_rule_n": int(rules[best].loc[train.index].sum()),
            "train_base_mean5_pct": 100 * train["return5"].mean(),
            "train_rule_mean5_pct": 100 * best_mean,
            "test_rule_n5": test_stats["n5"], "test_rule_mean5_pct": test_stats["mean5_pct"],
            "test_base_n5": baseline["n5"], "test_base_mean5_pct": baseline["mean5_pct"],
        })
    pd.DataFrame(rows).to_csv(RESULTS / "walk_forward_months.csv", index=False, float_format="%.6f")

    masks = {"rolling_selection": selections.ne(""), "price_only": rules[(0, "price_only")]}
    masks.update({f"1d_{name}": rules[(1, name)] for name in BUY_RULES})
    results = []
    for period, start in (("walk_2026", "2026-04-01"), ("recent_63", recent)):
        for name, mask in masks.items():
            sample = data.loc[zone & mask].loc[start:]
            results.append({"period": period, "rule": name, **summarize(sample, final)})
    pd.DataFrame(results).to_csv(RESULTS / "walk_forward_summary.csv", index=False, float_format="%.6f")


def position_table(data: pd.DataFrame, zones: dict, rules: dict, recent: pd.Timestamp) -> pd.DataFrame:
    """Simulate four long/flat interpretations with state changes at the next open."""
    positions = {"hold": pd.Series(1.0, index=data.index)}
    for scope in ("all", "drawdown_8"):
        for group in ("foreign", "dual"):
            buy = zones[scope] & rules[(1, f"{group}_buy")]
            sell = rules[(1, f"{group}_sell")]
            target = pd.Series(float("nan"), index=data.index).mask(buy, 1).mask(sell, 0)
            positions[f"{scope}_{group}"] = target.ffill().shift(1, fill_value=0).fillna(0)

    instruments = {
        "KOSPI": (data["open"], data["close"], 0),
        "226490": (data["etf_open"], data["etf_close"], data["etf_distribution"]),
    }
    rows = []
    for (instrument, (op, close, distributions)), (period, (start, end)), (rule, held) in product(
        instruments.items(), sample_periods(recent).items(), positions.items()
    ):
        gap = (op + distributions) / close.shift(1) - 1
        daytime = close / op - 1
        before_open = held.shift(1, fill_value=0)
        gap_return = (gap * before_open).loc[start:end].copy()
        gap_return.iloc[0] = 0.0
        session_position = held.loc[start:end]
        asset_return = daytime.loc[start:end] * session_position
        equity = ((1 + gap_return) * (1 + asset_return)).cumprod()
        rows.append({
            "instrument": instrument, "period": period, "rule": rule,
            "return_pct": 100 * (equity.iloc[-1] - 1),
            "close_drawdown_pct": 100 * (equity / equity.cummax().clip(lower=1) - 1).min(),
            "held_sessions_pct": 100 * session_position.mean(),
            "entries": int(session_position.diff().gt(0).sum()) + int(session_position.iloc[0]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Download the study's fixed date range")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    snapshot = RESULTS / "daily.csv"
    daily = refresh_snapshot(snapshot) if args.refresh else pd.read_csv(
        snapshot, index_col="date", parse_dates=["date"]
    )
    check_daily(daily)
    data, zones, rules = features(daily)
    recent = data.index[-63]
    tables = event_tables(data, zones, rules, recent)
    tables.to_csv(RESULTS / "event_summary.csv", index=False, float_format="%.6f")
    walk_forward(data, zones["drawdown_8"], rules, recent)
    position_table(data, zones, rules, recent).to_csv(
        RESULTS / "position_summary.csv", index=False, float_format="%.6f"
    )
    print(f"{len(data)} common KOSPI trading dates: {data.index[0].date()} to {data.index[-1].date()}")
    print(f"Recent 63 sessions begin {recent.date()}")


if __name__ == "__main__":
    main()
