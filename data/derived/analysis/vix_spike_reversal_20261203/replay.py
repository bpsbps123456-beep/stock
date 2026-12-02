"""VIX 급등 후 급락의 2026년 SOXX 마감 재생. 저장소 루트에서 실행."""
from __future__ import annotations

import argparse
from datetime import datetime
from io import StringIO
import sys
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from desk import bottom, bottom_volatility, config
from desk.common import clean, write_atomic

START, MID, END = "2026-01-02", "2026-07-01", "2026-12-01"
WARMUP = "2025-08-01"
SPACING, RECENT, MIN_TRAIN = 5, 63, 3
RULES = {
    "daily": "전일 VIX ≥25, 앞선 10일 저점에서 ≥25% 상승 후 당일 ≥10% 하락",
    "daily_strict": "전일 VIX ≥30, 앞선 10일 저점에서 ≥30% 상승 후 당일 ≥15% 하락",
    "three_day": "직전 3일 내 VIX ≥25 및 10일 저점 대비 ≥25% 상승한 고점에서 ≥20% 하락, 당일도 ≥5% 하락",
    "three_day_strict": "직전 3일 내 VIX ≥30 및 10일 저점 대비 ≥30% 상승한 고점에서 ≥25% 하락, 당일도 ≥5% 하락",
    "intraday": "VIX 당일 고점 ≥25 및 전일 종가 대비 ≥15% 상승, 고점에서 ≥15% 밀려 전일 종가 이하 마감",
    "intraday_strict": "VIX 당일 고점 ≥30 및 전일 종가 대비 ≥20% 상승, 고점에서 ≥20% 밀려 전일 종가 이하 마감",
}
BASES = ("drop10", "price_7")
HORIZONS = (5, 10, 20)


def read_vix_daily() -> pd.DataFrame:
    response = requests.get(bottom_volatility.CBOE_CSV.format("VIX"), timeout=10)
    response.raise_for_status()
    vix = pd.read_csv(StringIO(response.text), usecols=["DATE", "HIGH", "CLOSE"])
    vix["DATE"] = pd.to_datetime(vix["DATE"], format="%m/%d/%Y")
    return vix.drop_duplicates("DATE", keep="last").set_index("DATE").add_prefix("VIX_")


def download() -> None:
    vix = read_vix_daily()
    prices = yf.download(bottom.SYMBOL, start=WARMUP, end=(pd.Timestamp(END) + pd.Timedelta(days=1)).date().isoformat(),
                         auto_adjust=False, progress=False, threads=False, multi_level_index=False)
    calendar = config.market_calendar()
    sessions = calendar.sessions_in_range(WARMUP, END).tz_localize(None)
    data = prices[["Open", "Low", "Close"]].add_prefix("SOXX_").join(vix).reindex(sessions)
    if data.isna().any().any() or data.le(0).any().any():
        raise ValueError("XNYS 정규장 입력에 누락 또는 비정상 값이 있습니다")
    bottom.check_split(data["SOXX_Close"], bottom.SYMBOL)
    data.to_csv(HERE / "inputs.csv", index_label="date", lineterminator="\n", float_format="%.12g")


def make_panel(data: pd.DataFrame, start: str = START, end: str = END) -> pd.DataFrame:
    close = data["VIX_CLOSE"]
    vix_move = close.pct_change(fill_method=None)
    rise = close.div(close.shift().rolling(10).min()).sub(1)
    first_spike = close.ge(25) & rise.ge(0.25)
    big_spike = close.ge(30) & rise.ge(0.30)
    last_peak = close.where(first_spike).shift().rolling(3, min_periods=1).max()
    big_peak = close.where(big_spike).shift().rolling(3, min_periods=1).max()
    high = data["VIX_HIGH"]
    high_up, high_off = high.div(close.shift()).sub(1), close.div(high).sub(1)
    panel = bottom.frame(data["SOXX_Close"])
    panel["early"] = panel["up"] < bottom.CONFIRM
    reached = panel["in_dd"] & panel["up"].ge(bottom.CONFIRM)
    reached_this_low = reached.groupby(panel["low_date"]).cummax().eq(True)
    panel["leading"] = panel["early"] & ~reached_this_low
    panel["soxx_move"] = panel["close"].pct_change(fill_method=None)
    panel["vix_prev"], panel["vix_close"], panel["vix_high"] = close.shift(), close, high
    panel["vix_move"], panel["vix_prev_rise"], panel["vix_peak3"] = vix_move, rise.shift(), close.shift().rolling(3).max()
    panel["drop10"] = vix_move.le(-0.10)
    panel["daily"] = first_spike.shift(fill_value=False) & panel["drop10"]
    panel["daily_strict"] = big_spike.shift(fill_value=False) & vix_move.le(-0.15)
    panel["three_day"] = close.div(last_peak).sub(1).le(-0.20) & vix_move.le(-0.05)
    panel["three_day_strict"] = close.div(big_peak).sub(1).le(-0.25) & vix_move.le(-0.05)
    panel["intraday"] = high.ge(25) & high_up.ge(0.15) & high_off.le(-0.15) & vix_move.le(0)
    panel["intraday_strict"] = high.ge(30) & high_up.ge(0.20) & high_off.le(-0.20) & vix_move.le(0)
    days_7 = {sig["date"] for sig in bottom.signals(panel, start=start)}
    panel["price_7"] = panel.index.strftime("%Y-%m-%d").isin(days_7)
    panel["hold_known"] = pd.Series(panel.index, index=panel.index).shift(-bottom.HOLD)
    entry = data["SOXX_Open"].shift(-1)
    for days in HORIZONS:
        panel[f"r{days}"] = data["SOXX_Open"].shift(-1 - days).div(entry).sub(1)
    panel["min5"] = data["SOXX_Low"].rolling(5).min().shift(-5).div(entry).sub(1)
    return panel.loc[start:end].copy()


def spaced(panel: pd.DataFrame, selected: pd.Series, gap: int = SPACING) -> pd.DataFrame:
    keep, last = [], -gap
    for pos in selected.to_numpy().nonzero()[0]:
        if pos - last >= gap:
            keep.append(pos)
            last = pos
    return panel.iloc[keep]


def measure(rows: pd.DataFrame) -> dict:
    full = rows.loc[rows["hold_known"].notna(), "hold"]
    returns = {}
    for days in HORIZONS:
        values = rows[f"r{days}"].dropna()
        returns[str(days)] = {"n": len(values), "win": int(values.gt(0).sum()), "median": values.median()}
    return {"signals": len(rows), "n20": len(full), "held20": int(full.sum()),
            "pending": len(rows) - len(full),
            "pending_broke": int(rows.loc[rows["hold_known"].isna(), "hold"].eq(0).sum()),
            "returns": returns, "min5_median": rows["min5"].median()}


def match_prices(signals: pd.DataFrame, controls: pd.DataFrame) -> dict:
    keys = ["up", "soxx_move"]
    pairs = []
    for day, row in signals.loc[signals["hold_known"].notna()].iterrows():
        gaps = controls[keys].sub(row[keys]).abs()
        comparable = gaps.le(0.03).all(axis=1) & controls["early"].eq(row["early"]) & controls["hold_known"].notna()
        if comparable.any():
            pairs.append((day, gaps.loc[comparable].sum(axis=1).idxmin()))
    return {"event": measure(signals.loc[[a for a, _ in pairs]]),
            "control": measure(controls.loc[[b for _, b in pairs]]),
            "unique_controls": len({b for _, b in pairs})}


def choose(events: dict, start: pd.Timestamp, cutoff: pd.Timestamp) -> tuple[str | None, dict]:
    scores, counts = {}, {}
    for name in RULES:
        early = events[name].loc[lambda rows: rows["leading"]]
        known = early.loc[early["hold_known"].ge(start) & early["hold_known"].lt(cutoff)]
        counts[name] = len(known)
        if len(known) >= MIN_TRAIN:
            scores[name] = (known["hold"].mean(), known["r5"].median())
    return max(scores, key=scores.get, default=None), counts


def case_records(rows: pd.DataFrame) -> list[dict]:
    dated = rows.reset_index(names="date")
    for key in ("date", "low_date", "hold_known"):
        dated[key] = dated[key].dt.strftime("%Y-%m-%d")
    return dated.to_dict("records")


def replay(data: pd.DataFrame) -> dict:
    panel = make_panel(data)
    periods = {"h1": panel.index[0], "h2": pd.Timestamp(MID), "q4": pd.Timestamp("2026-10-01"),
               "recent63": panel.index[-RECENT]}
    dd = panel.loc[panel["in_dd"]]
    events = {key: spaced(panel, panel[key] & panel["in_dd"]) for key in (*RULES, *BASES)}
    output = {}
    for period, start in periods.items():
        stop = pd.Timestamp(MID) if period == "h1" else pd.Timestamp(END) + pd.Timedelta(days=1)
        sample = dd.loc[(dd.index >= start) & (dd.index < stop)]
        results = {}
        phases = {"early": sample["early"], "before_first_7": sample["leading"], "confirmed": ~sample["early"]}
        for phase, mask in phases.items():
            phase_rows = sample.loc[mask]
            results[phase] = {
                "baseline": measure(phase_rows),
                "rules": {key: measure(rows.loc[rows.index.intersection(phase_rows.index)]) for key, rows in events.items()},
                "raw": {key: measure(phase_rows.loc[phase_rows[key]]) for key in events},
                "daily_price_match": match_prices(events["daily"].loc[events["daily"].index.intersection(phase_rows.index)],
                                                  phase_rows.loc[~phase_rows["daily"]]),
            }
        output[period] = results
    fixed, fixed_train = choose(events, panel.index[0], pd.Timestamp(MID))
    h2_fixed = events[fixed].loc[MID:].loc[lambda rows: rows["leading"]] if fixed else dd.iloc[:0]
    monthly = {}
    for month in pd.period_range(MID, END, freq="M"):
        start = month.start_time
        pos = panel.index.searchsorted(start)
        key, counts = choose(events, panel.index[max(0, pos - RECENT)], start)
        rows = events[key] if key else dd.iloc[:0]
        evaluated = rows.loc[rows["leading"] & (rows.index.to_period("M") == month)]
        monthly[str(month)] = {"rule": key, "train": counts, "test": measure(evaluated)}
    cols = ["vix_prev", "vix_close", "vix_high", "vix_move", "vix_prev_rise", "vix_peak3", "close", "up",
            "soxx_move", "low", "low_date", "early", "leading", "hold", "hold_known", "r5", "r10", "r20", "min5"]
    cases = {key: case_records(rows[cols]) for key, rows in events.items()}
    main_period = panel.loc["2026-11-19":]
    return {"as_of": END, "sessions": len(panel), "recent_from": periods["recent63"].date().isoformat(), "rules": RULES,
            "results": output, "fixed_choice": {"rule": fixed, "train": fixed_train, "test": measure(h2_fixed)},
            "moving_choice": monthly, "cases": cases,
            "november": case_records(main_period[[*cols, *RULES, *BASES]])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="2026-12-01까지 확정 자료를 다시 받는다")
    if parser.parse_args().download:
        download()
    data = pd.read_csv(HERE / "inputs.csv", index_col="date", parse_dates=True)
    last = bottom.latest_completed(datetime.now(config.KST))
    if data.index[-1].strftime("%Y-%m-%d") != END or last < END:
        raise ValueError("평가 마지막 날짜가 완료된 정규장과 맞지 않습니다")
    write_atomic(HERE / "results.json", clean(replay(data)))


if __name__ == "__main__":
    main()
