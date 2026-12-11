"""기존 RSI 연구 정의와 Alpaca 분봉을 연결하는 재시험 거래 생성기."""

from __future__ import annotations

import importlib.util
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

CANDS = Path(__file__).resolve().parents[1]
ANALYSIS = CANDS.parents[1]
ROOT = ANALYSIS.parents[2]
REBOUND_SOURCE = ANALYSIS / "rsi80_resilience_20261204"
FADE_SOURCE = ANALYSIS / "soxl_rsi_fade"
SHARED = ANALYSIS / "soxs_minute_run_20261211"
TICKERS = ("SOXL", "SOXS")
OTHER = dict(zip(TICKERS, reversed(TICKERS)))
BAR_FILES = {ticker: SHARED / "cache" / f"m1_{ticker}.parquet" for ticker in TICKERS}
OHLC = ["open", "high", "low", "close"]
ET, KST = "America/New_York", "Asia/Seoul"
FIRST, END = "2026-01-02", "2026-12-09"
WARM = "2025-12-15"
MINUTE = pd.Timedelta(minutes=1)
TARGET = 0.01


def load_source(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OLD_REBOUND = load_source(REBOUND_SOURCE / "code" / "study.py", "old_rebound")
OLD_FADE = load_source(FADE_SOURCE / "code" / "impl_a.py", "old_fade")


@dataclass(frozen=True)
class Trade:
    signal: pd.Timestamp  # 사용 가능한 시각(봉 마감), 아래 시각은 모두 ET
    entry: pd.Timestamp
    exit: pd.Timestamp    # 시가 체결 또는 체결을 알 수 있는 봉 끝 시각
    symbol: str
    entry_price: float
    exit_price: float
    reason: str

    @property
    def ret(self):
        return self.exit_price / self.entry_price - 1

    def record(self):
        return {
            "signal_et": self.signal.isoformat(),
            "entry_et": self.entry.isoformat(),
            "exit_et": self.exit.isoformat(),
            "symbol": self.symbol,
            "entry_price": self.entry_price,
            "exit_price": self.exit_price,
            "exit_reason": self.reason,
            "ret": self.ret,
        }


def load_minutes(ticker):
    data = pd.read_parquet(BAR_FILES[ticker], columns=["start", *OHLC])
    data.index = data.pop("start").dt.tz_convert(ET).dt.tz_localize(None)
    assert data.index.is_unique and data.index.is_monotonic_increasing
    # 원 SOXL 캐시 시작은 12/15 00:00 UTC, 곧 전날 19:00 ET다.
    return data.loc["2025-12-14 19:00":END]


def schedule():
    calendar = xcals.get_calendar("XNYS", start="2025-12-01", end="2026-12-31")
    dates = calendar.sessions_in_range(WARM, END)
    days = calendar.schedule.loc[dates, ["open", "close"]].copy()
    days.index = days.index.tz_localize(None)
    for col in days:
        days[col] = days[col].dt.tz_convert(ET).dt.tz_localize(None)
    days["eve"] = days.index - pd.Timedelta(hours=4)
    days["pre"] = days.index + pd.Timedelta(hours=4)
    days["cycle_end"] = days.index + pd.Timedelta(hours=20)
    days["deadline"] = at_kst(days.index, "23:45")
    return days


def at_kst(dates, clock):
    return pd.to_datetime(dates.strftime("%Y-%m-%d") + " " + clock).tz_localize(KST).tz_convert(ET).tz_localize(None)


def rebound_trades(soxl, days, config, labels):
    """원 연구와 같은 급락 첫 종가, 같은 2분 미만의 다음 시가 허용."""
    exit_times = pd.Series(at_kst(days.index, config["exit_kst"]), index=days.index)
    trades, skips = [], Counter()
    eligible = days.loc[FIRST:].loc[labels.loc[FIRST:].eq(1)]
    for day in eligible.itertuples():
        closes = soxl.loc[day.pre:day.deadline - MINUTE, "close"]
        hit = closes <= closes.cummax() * (1 - config["dip"])
        if not hit.any():
            continue
        signal = hit.idxmax() + MINUTE
        entry, entry_px = OLD_REBOUND.first_open(soxl, signal)
        exit_time, exit_px = OLD_REBOUND.first_open(soxl, exit_times.at[day.Index])
        if entry is None or exit_time is None or entry >= exit_time:
            skips["missing_fill"] += 1
            continue
        trades.append(Trade(signal, entry, exit_time, "SOXL", entry_px, exit_px, "time"))
    return trades, dict(skips)


def rebound_regime(soxl, days, level):
    crossed = OLD_REBOUND.rsi_crossings(soxl, 1, level)
    counts = OLD_REBOUND.count_table(crossed, days)["데이장"]
    return OLD_REBOUND.regime(counts)


def regular_minutes(data, days):
    session = days.reindex(data.index.normalize())
    keep = (data.index >= session["open"]) & (data.index < session["close"])
    return data.loc[keep.to_numpy()]


def fade_rsi(minutes, step):
    if step == 5:
        minutes = minutes.resample("5min").agg({"close": "last"}).dropna()
    value = pd.Series(OLD_FADE.wilder_rsi(minutes["close"]), index=minutes.index)
    return pd.DataFrame({"value": value, "previous": value.shift()})


def fade_signals(rsi_by_ticker, config):
    level, window = config["rsi"], config["window_minutes"]
    opening = 9 * 60 + 30
    signals = []
    for symbol, rsi in rsi_by_ticker.items():
        minute = rsi.index.hour * 60 + rsi.index.minute
        keep = (minute >= opening) & (minute < opening + window)
        crossed = keep & rsi["previous"].le(level) & rsi["value"].gt(level)
        signals.extend((stamp, symbol) for stamp in rsi.index[crossed & (rsi.index >= FIRST)])
    return sorted(signals)


def fade_trade(minutes, signal, entry, symbol, hold):
    """첫 1분 고가로 목표 여부를 확정. 5분 목표 도달은 1분으로 시각만 세분한다."""
    pos = minutes.index.searchsorted(entry)
    path = minutes.iloc[pos:pos + hold]
    if path.empty or path.index[0] != entry:
        return None
    exit_limit = float(path["open"].iloc[0]) * (1 + TARGET)
    hits = np.flatnonzero(path["high"].to_numpy() >= exit_limit)
    last = min(int(hits[0]), hold - 1) if len(hits) else hold - 1
    if len(path) <= last or path.index[last] != entry + last * MINUTE:
        return None
    hit = len(hits) > 0
    exit_price = exit_limit if hit else float(path["close"].iloc[last])
    return Trade(signal, entry, path.index[last] + MINUTE, symbol, float(path["open"].iloc[0]),
                 exit_price, "target" if hit else "time")


def fade_trades(quotes, signals, config, step, reference_overlap=False):
    trades, skips = [], Counter()
    last_exit = {}
    delay = 2 if step == 1 else step
    for bar, same_bar in groupby(signals, key=lambda signal: signal[0]):
        group = list(same_bar)
        if len(group) > 1 and not reference_overlap:
            skips["simultaneous_signals"] += len(group)
            continue
        signal = bar + step * MINUTE
        entry = bar + delay * MINUTE
        for _, source in group:
            symbol = OTHER[source]
            key = symbol if reference_overlap else "portfolio"
            if (entry if reference_overlap else signal) < last_exit.get(key, pd.Timestamp.min):
                skips["overlap"] += 1
                continue
            trade = fade_trade(quotes[symbol], signal, entry, symbol, config["hold_minutes"])
            if trade is None:
                skips["missing_fill"] += 1
                continue
            last_exit[key] = trade.exit
            trades.append(trade)
    return trades, dict(skips)


def original_rebound_audit():
    soxl, soxs = (OLD_REBOUND.load(ticker) for ticker in TICKERS)
    days = OLD_REBOUND.sessions()
    label = rebound_regime(soxl, days, 80)
    events = OLD_REBOUND.dip_events(soxl, soxs, days, "pre_open", 0.03)
    reproduced = OLD_REBOUND.trades(events, label, "kst2355", 0)
    reproduced = reproduced[reproduced["label"] == 1]
    ledger = REBOUND_SOURCE / "results" / "trades_1분봉_데이장.csv"
    old = pd.read_csv(ledger, parse_dates=["date"]).set_index("date")
    old = old[old["label"] == 1]
    assert reproduced.index.equals(old.index)
    np.testing.assert_allclose(reproduced["soxl"], old["soxl"], atol=1e-12, rtol=0)
    return reproduced["soxl"]


def original_fade_audit(step):
    """원 Yahoo 캐시와 원 비용으로 옛 원장의 건별 체결을 대조한다."""
    old = OLD_FADE
    prices = {ticker: old.load(ticker, f"{step}m") for ticker in TICKERS}
    days = sorted(set(prices["SOXL"].index.date))
    grids = {ticker: old.regular_grid(prices[ticker], days, step) for ticker in TICKERS}
    tables = {ticker: old.trade_table(grids[ticker], hold=30 // step) for ticker in TICKERS}
    signals = {
        ticker: old.signals_for(old.rsi_series(prices[ticker], "R"), days, 60 // step, step)["T1"]
        for ticker in TICKERS
    }
    trades, _, missing = old.run_trades(signals, tables, grids, 2 if step == 1 else 1, "fade")
    assert missing == 0
    trades = trades.assign(day=[pd.Timestamp(days[d]) for d in trades["d"]])
    trade_key = ["day", "source", "signal_time"]
    trades = trades.rename(columns={"X": "source"})
    trades["signal_time"] = [
        (pd.Timestamp("09:30") + slot * step * MINUTE).strftime("%H:%M") for slot in trades["s"]
    ]
    name = "events_a.csv" if step == 1 else "aux5m_events.csv"
    stored = pd.read_csv(FADE_SOURCE / "results" / name, parse_dates=["day"])
    if step == 5:
        stored = stored[stored["mode"] == "fade"]
    stored = stored.rename(columns={"signal_ticker": "source"}).set_index(trade_key).sort_index()
    trades = trades.set_index(trade_key).sort_index()
    assert trades.index.equals(stored.index)
    np.testing.assert_allclose(trades["pnl"], stored["pnl_pct"], atol=0.00000051, rtol=0)
    np.testing.assert_array_equal(trades["hit"], stored["hit"])
    return trades.reset_index().set_index("day")
