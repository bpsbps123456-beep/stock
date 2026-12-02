"""VIX 급등의 SOXX 저점 선행성, 가격 대조, 전방 선택과 5분봉 재생."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yfinance as yf

import replay as base
import spike_replay as intraday
from desk import bottom, bottom_volatility, config
from desk.common import clean, write_atomic

HERE = Path(__file__).resolve().parent
FIRST, WARMUP = "2025-01-02", "2024-08-01"
LOOKBACK, NEAR_DAYS, NEAR_DROP = 63, 10, 0.03
MIN_TRAIN, ROBUST_GAP = 5, 10
MATCH_TOLERANCES = {"soxx_move": 0.04, "up": 0.03, "dd": 0.08}
PRICE_FILTERS = {"day_p90_near": "price_near", "day_p90_reclaim": "price_reclaim"}
PRIMARY = "day_p90"
RULES = {
    "fixed_30_20": "VIX ≥30, 당일 ≥20% 상승",
    "fixed_pct_15": "VIX 당일 ≥15% 상승",
    "fixed_points_3": "VIX 당일 ≥3p 상승",
    "day_p85": "VIX 하루 상승률이 직전 63일 85백분위 이상",
    "day_p90": "VIX 하루 상승률이 직전 63일 90백분위 이상",
    "day_p95": "VIX 하루 상승률이 직전 63일 95백분위 이상",
    "high_p90": "VIX 당일 고점/전일 종가 변화가 직전 63일 90백분위 이상",
    "three_p90": "VIX 3거래일 상승률이 직전 63일 90백분위 이상, 당일도 상승",
    "day_p90_vxn": "하루 90백분위 급등을 VIX·VXN이 동시에 충족",
    "day_p90_level": "VIX 하루 90백분위 상승, 종가 수준도 직전 63일 80백분위 이상",
    "day_p90_near": "VIX 하루 90백분위 상승, SOXX 종가가 관측 저점에서 2% 이내",
    "day_p90_reclaim": "VIX 하루 90백분위 상승, SOXX 종가가 당일 저가에서 1.5% 이상 반등 및 봉 중간 이상",
}


def download(path: Path) -> None:
    end = (pd.Timestamp(base.END) + pd.Timedelta(days=1)).date().isoformat()
    with ThreadPoolExecutor(max_workers=3) as pool:
        prices = pool.submit(yf.download, bottom.SYMBOL, start=WARMUP, end=end, auto_adjust=False,
                             threads=False, progress=False, multi_level_index=False)
        vix = pool.submit(base.read_vix_daily)
        vxn = pool.submit(bottom_volatility.fetch_history, "VXN")
    sessions = config.market_calendar().sessions_in_range(WARMUP, base.END).tz_localize(None)
    data = prices.result()[["Open", "High", "Low", "Close"]].add_prefix("SOXX_")
    data = data.join(vix.result()).join(vxn.result()).reindex(sessions)
    invalid = data.columns[data.isna().any() | data.le(0).any()].tolist()
    if invalid:
        raise ValueError(f"정규장 입력 결측 또는 비정상 값: {invalid}")
    bottom.check_split(data["SOXX_Close"], bottom.SYMBOL)
    data.to_csv(path, index_label="date", lineterminator="\n", float_format="%.12g")


def previous_quantile(rows: pd.Series, quantile: float) -> pd.Series:
    return rows.shift().rolling(LOOKBACK).quantile(quantile)


def make_panel(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = base.make_panel(data, start=FIRST)
    panel["eligible"] = panel["in_dd"] & panel["leading"]
    panel["session_no"] = range(len(panel))
    panel["near_known"] = pd.Series(panel.index, index=panel.index).shift(-NEAR_DAYS)
    after = data["SOXX_Close"].rolling(NEAR_DAYS).min().shift(-NEAR_DAYS)
    panel["after10"] = after / panel["close"] - 1
    panel["near"] = panel["after10"].ge(-NEAR_DROP).where(panel["after10"].notna())
    panel["price_near"] = panel["up"].le(0.02)
    low, high, close = data["SOXX_Low"], data["SOXX_High"], data["SOXX_Close"]
    panel["price_reclaim"] = close.ge(low * 1.015) & close.ge((low + high) / 2)

    vix = data["VIX_CLOSE"]
    day, three = vix.pct_change(fill_method=None), vix.pct_change(3, fill_method=None)
    high_move = data["VIX_HIGH"].div(vix.shift()).sub(1)
    vxn = data["VXN"].pct_change(fill_method=None)
    day_p = {pct: day.gt(0) & day.ge(previous_quantile(day, pct / 100)) for pct in (85, 90, 95)}
    p90 = day_p[90]
    panel["high_p90_limit"] = vix.shift() * (1 + previous_quantile(high_move, 0.90).clip(lower=0))
    masks = pd.DataFrame({
        "fixed_30_20": vix.ge(30) & day.ge(0.20),
        "fixed_pct_15": day.ge(0.15),
        "fixed_points_3": vix.diff().ge(3),
        "day_p85": day_p[85], "day_p90": p90, "day_p95": day_p[95],
        "high_p90": high_move.gt(0) & data["VIX_HIGH"].ge(panel["high_p90_limit"]),
        "three_p90": day.gt(0) & three.gt(0) & three.ge(previous_quantile(three, 0.90)),
        "day_p90_vxn": p90 & vxn.gt(0) & vxn.ge(previous_quantile(vxn, 0.90)),
        "day_p90_level": p90 & vix.ge(previous_quantile(vix, 0.80)),
        "day_p90_near": p90 & panel["price_near"],
        "day_p90_reclaim": p90 & panel["price_reclaim"],
    }).loc[panel.index]
    return panel, masks


def measure(rows: pd.DataFrame) -> dict:
    near = rows["near"].dropna()
    drawdown = rows["after10"].dropna()
    return {**base.measure(rows), "peaks": rows["peak"].nunique(), "near10_n": len(near),
            "near10_hit": int(near.sum()), "after10_median": drawdown.median(),
            "near10_sensitivity": {str(pct): int(drawdown.ge(-pct / 100).sum()) for pct in (1, 5, 10)}}


def price_pairs(events: pd.DataFrame, controls: pd.DataFrame) -> dict:
    """한 구간에서 유사한 SOXX 가격 상태를 비교. 10일 결과 확정 및 대조 날짜 중복 금지."""
    widths = pd.Series(MATCH_TOLERANCES)
    candidates = controls.loc[controls["near"].notna()]
    pairs = []
    for day, row in events.loc[events["near"].notna()].iterrows():
        gaps = candidates[widths.index].sub(row[widths.index]).abs().div(widths)
        distance = candidates["session_no"].sub(row["session_no"]).abs()
        comparable = gaps.le(1).all(axis=1) & distance.between(3, LOOKBACK)
        if comparable.any():
            ordered = gaps.sum(axis=1).loc[comparable].sort_values(kind="stable")
            match = ordered.index[0]
            pairs.append((day, match))
            candidates = candidates.drop(match)
    event_rows = events.loc[[a for a, _ in pairs]]
    control_rows = controls.loc[[b for _, b in pairs]]
    n = len(pairs)
    lift = float(event_rows["near"].mean() - control_rows["near"].mean()) if n else None
    differences = event_rows["r5"].reset_index(drop=True) - control_rows["r5"].reset_index(drop=True)
    return {"event": measure(event_rows), "control": measure(control_rows), "lift": lift,
            "paired_r5_median": differences.median(),
            "dates": [[str(a.date()), str(b.date())] for a, b in pairs]}


def controls_for(qualified: pd.DataFrame, masks: pd.DataFrame, name: str) -> pd.DataFrame:
    recent = qualified.loc[~masks.loc[qualified.index, name]]
    price_filter = PRICE_FILTERS.get(name)
    return recent.loc[recent[price_filter]] if price_filter else recent


def daily_test(panel: pd.DataFrame, masks: pd.DataFrame) -> dict:
    eligible = panel["eligible"]
    signals = {name: base.spaced(panel, eligible & masks[name]) for name in RULES}
    robust = {name: base.spaced(panel, eligible & masks[name], gap=ROBUST_GAP) for name in RULES}
    i = panel.index
    split = pd.Timestamp(base.MID)
    periods = {"2025": i.year == 2025, "h1": (i.year == 2026) & (i < split), "h2": i >= split,
               "q4": i >= "2026-10-01", "recent63": i >= i[-LOOKBACK]}
    cases = {}
    by_period = {}
    for label, window in periods.items():
        group = panel.loc[window & eligible]
        rules = {}
        dates = {}
        for name, triggers in signals.items():
            sample = triggers.loc[triggers.index.intersection(group.index)]
            spaced_10 = robust[name].loc[robust[name].index.intersection(group.index)]
            rules[name] = {"stats": measure(sample), "raw": measure(group.loc[masks[name]]),
                           "gap10": measure(spaced_10), "matches": price_pairs(sample, controls_for(group, masks, name))}
            dates[name] = case_records(sample)
        by_period[label] = {"eligible": measure(group), "rules": rules,
                            "price_near": measure(group.loc[group["price_near"]]),
                            "price_reclaim": measure(group.loc[group["price_reclaim"]]),
                            "all_session_triggers": masks.loc[window].sum().to_dict()}
        cases[label] = dates

    def forward_window(start, cutoff, test_mask):
        train = panel.loc[eligible & (i >= start) & (i < cutoff) & panel["near_known"].lt(cutoff)]
        test = panel.loc[eligible & test_mask]
        results, scores = {}, {}
        for name, all_rows in signals.items():
            sample = all_rows.loc[all_rows.index.intersection(train.index)]
            pairs = price_pairs(sample, controls_for(train, masks, name))
            n = len(pairs["dates"])
            results[name] = {"pairs": n, "lift": pairs["lift"]}
            if n >= MIN_TRAIN:
                scores[name] = (pairs["lift"], pairs["paired_r5_median"], n)
        chosen = max(scores, key=scores.get, default=None)
        test_rows = signals[chosen].loc[signals[chosen].index.intersection(test.index)] if chosen else test.iloc[:0]
        match = price_pairs(test_rows, controls_for(test, masks, chosen)) if chosen else None
        return {"chosen": chosen, "learned": results, "test": measure(test_rows), "matches": match,
                "dates": case_records(test_rows)}

    fixed = forward_window(pd.Timestamp(base.START), split, i >= split)
    rolling = {}
    months = i.to_period("M")
    for month in pd.period_range(base.MID, base.END, freq="M"):
        pos = i.searchsorted(month.start_time)
        selected = months == month
        rows = signals[PRIMARY].loc[signals[PRIMARY].index.intersection(i[selected])]
        rolling[str(month)] = {**forward_window(i[pos - LOOKBACK], month.start_time, selected),
                               "primary_test": measure(rows)}
    return {"by_period": by_period, "cases": cases, "forward": fixed, "rolling": rolling}


def case_records(rows: pd.DataFrame) -> list[dict]:
    fields = ["peak", "low_date", "close", "dd", "up", "soxx_move", "vix_close", "vix_move", "near",
              "after10", "hold", "r5", "r10", "r20", "min5"]
    dates = rows[fields].reset_index(names="date")
    for key in ("date", "peak", "low_date"):
        dates[key] = dates[key].dt.strftime("%Y-%m-%d")
    return dates.to_dict("records")


def intraday_test(data: pd.DataFrame, panel: pd.DataFrame) -> dict:
    bars = pd.read_csv(HERE / "spike_intraday_5m.csv", index_col="time", parse_dates=True)
    complete, missing = intraday.complete_sessions(data, bars)
    vix_prior = data["VIX_CLOSE"].shift()
    thresholds = {"fixed_30_20": vix_prior.mul(1.20).clip(lower=30), "high_p90": panel["high_p90_limit"]}
    results = {}
    for name, limit in thresholds.items():
        cases = []
        for day, session in complete.items():
            hit = session.index[session["VIX_Close"].ge(limit.at[day])]
            if not len(hit):
                continue
            stamp = hit[0]
            price = session.at[stamp, "SOXX_Close"]
            phase, up, low = intraday.intraday_phase(data, panel, day, price)
            entry = minute_entry(data, session, day, stamp)
            partial = session.loc[stamp:]
            low_to_date = session["SOXX_Low"].cummin().loc[stamp:]
            recovered = partial.index[partial["SOXX_Close"].ge(low_to_date * 1.02)]
            confirmed = minute_entry(data, session, day, recovered[0]) if len(recovered) else None
            cases.append({"date": str(day.date()), "vix": session.at[stamp, "VIX_Close"],
                          "vix_pct": session.at[stamp, "VIX_Close"] / vix_prior.at[day] - 1,
                          "limit": limit.at[day], "soxx": price, "phase": phase, "low": low, "up": up,
                          "noticed": (stamp + intraday.FIVE).tz_convert(config.KST).isoformat(timespec="minutes"),
                          "first": entry, "recovered": confirmed})
        results[name] = cases
    return {"sessions": len(complete), "missing": missing, "cases": results}


def minute_entry(data: pd.DataFrame, session: pd.DataFrame, day: pd.Timestamp, stamp: pd.Timestamp) -> dict | None:
    entry = stamp + 2 * intraday.FIVE
    kst = entry.tz_convert(config.KST)
    if not 8 <= kst.hour < 24 or entry not in session.index:
        return None
    result = intraday.intraday_entry(data, session, day, entry)
    result["entry_kst"] = kst.isoformat(timespec="minutes")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Cboe·Yahoo의 확정 일별 입력을 저장한다")
    path = HERE / "bottom_backtest_inputs.csv"
    if parser.parse_args().download:
        download(path)
    data = pd.read_csv(path, index_col="date", parse_dates=True)
    panel, masks = make_panel(data)
    result = {"as_of": base.END, "rules": RULES, "daily": daily_test(panel, masks),
              "intraday": intraday_test(data, panel)}
    write_atomic(HERE / "bottom_backtest_results.json", clean(result))


if __name__ == "__main__":
    main()
