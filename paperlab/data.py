"""백테스트용 일봉 묶음(Panel). 배당·분할을 반영한 시가·고가·저가·종가와 거래량.

끝난 거래일만 쓴다. 미국 장이 아직 안 끝난 날의 봉은 버린다.
"""

from __future__ import annotations

import hashlib
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import config

FIELDS = ("open", "high", "low", "close", "volume")


class Panel:
    """fields[이름] = 날짜 x 종목 표. tradable은 전략이 비중을 줄 수 있는 종목이다."""

    def __init__(self, fields: dict[str, pd.DataFrame], tradable: list[str]):
        self.fields = fields
        self.tradable = [t for t in tradable if t in fields["close"].columns]

    def __getattr__(self, name: str) -> pd.DataFrame:
        try:
            return self.__dict__["fields"][name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.fields["close"].index

    def upto(self, day) -> "Panel":
        """day까지만 아는 상태로 자른다(미래 정보 검사용)."""
        return Panel({k: v.loc[:day] for k, v in self.fields.items()}, self.tradable)

    def with_tradable(self, tradable: list[str]) -> "Panel":
        return Panel(self.fields, tradable)


def _completed(frame: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    now = now or datetime.now(ZoneInfo("America/New_York"))
    if len(frame) and frame.index[-1].date() >= now.date() and now.time() < time(16, 15):
        return frame.loc[frame.index.date < now.date()]
    return frame


def download(tickers: list[str], refresh: bool = False) -> dict[str, pd.DataFrame]:
    wanted = sorted(set(tickers))
    key = hashlib.sha1(",".join(wanted).encode()).hexdigest()[:12]
    folder = config.CACHE / f"panel_{key}_{date.today().isoformat()}"
    if not refresh and all((folder / f"{f}.csv").exists() for f in FIELDS):
        return {f: pd.read_csv(folder / f"{f}.csv", index_col=0, parse_dates=True) for f in FIELDS}
    import yfinance as yf

    raw = yf.download(wanted, start=config.PRICE_START, auto_adjust=False, progress=False,
                      threads=True, group_by="column")
    if not isinstance(raw.columns, pd.MultiIndex):   # 종목이 하나면 열이 한 겹이다
        raw.columns = pd.MultiIndex.from_product([raw.columns, wanted])
    raw = _completed(raw.sort_index())
    factor = raw["Adj Close"] / raw["Close"]
    fields = {
        "open": raw["Open"] * factor, "high": raw["High"] * factor, "low": raw["Low"] * factor,
        "close": raw["Adj Close"], "volume": raw["Volume"].astype(float),
    }
    fields = {k: v.dropna(axis=1, how="all").replace([np.inf, -np.inf], np.nan) for k, v in fields.items()}
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in fields.items():
        frame.to_csv(folder / f"{name}.csv")
    return fields


def stock_sessions(fields: dict[str, pd.DataFrame], tradable: list[str]) -> dict[str, pd.DataFrame]:
    """거래 종목의 시가가 있는 날만 남긴다.

    ^VIX 같은 보조 지수는 미국 증시 휴장일에도 값이 찍힌다. 그 행이 끼면 휴장 전후의 시가→시가 수익이
    빠지고 없는 매매 비용이 생긴다(2026-12-04 Codex 지적: 5/25·9/7·11/26)."""
    columns = [t for t in tradable if t in fields["open"].columns]
    count = fields["open"][columns].notna().sum(axis=1)
    listed = count[count > 0]
    if listed.empty:
        return fields
    keep = count >= max(1.0, 0.5 * float(listed.median()))
    return {name: frame.loc[keep] for name, frame in fields.items()}


def panel(tradable: list[str], extra: list[str] = (), refresh: bool = False) -> Panel:
    fields = download(list(tradable) + list(extra), refresh=refresh)
    return Panel(stock_sessions(fields, list(tradable)), list(tradable))


def synthetic(tickers: list[str], tradable: list[str], days: int, rng: np.random.Generator) -> Panel:
    """무작위 가격 묶음. 수식=코드 대조와 미래 정보 검사에 쓴다. 일부 종목은 늦게 상장한 것처럼 앞을 비운다."""
    index = pd.bdate_range("2025-01-02", periods=days)
    n = len(tickers)
    vol = rng.uniform(0.008, 0.04, n)
    drift = rng.uniform(-0.001, 0.002, n)
    rets = rng.standard_normal((days, n)) * vol + drift
    jumps = rng.random((days, n)) < 0.02
    rets = np.where(jumps, rets + rng.standard_normal((days, n)) * 0.08, rets)
    close = rng.uniform(5, 400, n) * np.exp(np.cumsum(rets, axis=0))
    prev = np.vstack([close[:1], close[:-1]])
    open_ = prev * np.exp(rng.standard_normal((days, n)) * vol * 0.4)
    spread = np.abs(rng.standard_normal((days, n))) * vol
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - np.minimum(spread, 0.5))
    volume = np.exp(rng.normal(14, 1, n) + rng.standard_normal((days, n)) * 0.5)
    frames = {"open": open_, "high": high, "low": low, "close": close, "volume": volume}
    late = [i for i in range(n) if tickers[i] in tradable and rng.random() < 0.15]
    fields = {}
    for name, values in frames.items():
        values = values.copy()
        for i in late:
            values[: int(days * 0.3), i] = np.nan
        fields[name] = pd.DataFrame(values, index=index, columns=tickers)
    return Panel(fields, tradable)
