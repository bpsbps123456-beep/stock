"""Cboe 종가로 보는 SOXX 바닥 감지기의 시장 변동성 관찰(§13.6.2)."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config
from .common import write_once

CBOE_SOURCE = "https://www.cboe.com/tradable_products/vix/vix_historical_data/"
CBOE_CSV = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
INDEXES = ("VIX", "VXN", "VIX3M", "VIX9D")
CORE_MOVES = ("VIX", "VXN", "VIX_VIX3M")
CLOSE_DELAY = timedelta(minutes=20)
PAPER_DIR = config.record_dir(config.ROOT / "data" / "news_evidence" / "bottom_volatility")


def fetch_history(symbol: str) -> pd.Series:
    response = requests.get(CBOE_CSV.format(symbol), timeout=6)
    response.raise_for_status()
    rows = pd.read_csv(StringIO(response.text), usecols=lambda col: col in {"DATE", "CLOSE", symbol})
    dates = pd.to_datetime(rows["DATE"], format="%m/%d/%Y", errors="coerce")
    values = pd.to_numeric(rows["CLOSE"] if "CLOSE" in rows else rows[symbol], errors="coerce")
    valid = dates.notna() & np.isfinite(values) & (values > 0)
    series = pd.Series(values[valid].to_numpy(), index=pd.DatetimeIndex(dates[valid]), name=symbol)
    return series[~series.index.duplicated(keep="last")].sort_index()


def measures(levels: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "VIX": levels["VIX"],
        "VXN": levels["VXN"],
        "VIX_VIX3M": levels["VIX"] - levels["VIX3M"],
        "VIX9D_VIX": levels["VIX9D"] - levels["VIX"],
    }).round(4)


def simultaneous_easing(changes: pd.DataFrame) -> pd.Series:
    return changes[list(CORE_MOVES)].lt(0).all(axis=1)


def observe(st: dict, latest: str, now: datetime) -> dict:
    base = {"date": latest, "available": False, "source_url": CBOE_SOURCE}
    if st["date"] != latest:
        return {**base, "reason": "최신 SOXX 종가를 기다립니다."}
    cal = config.market_calendar()
    day = pd.Timestamp(latest)
    if now < cal.session_close(day) + CLOSE_DELAY:
        return {**base, "reason": "Cboe 확정 종가는 미국 주식 마감 20분 뒤부터 확인합니다."}
    prev = cal.previous_session(day)
    dates = pd.DatetimeIndex([prev, day]).tz_localize(None)
    levels = pd.DataFrame(index=dates)
    with ThreadPoolExecutor(max_workers=len(INDEXES)) as pool:
        requests_by_symbol = {symbol: pool.submit(fetch_history, symbol) for symbol in INDEXES}
        for symbol, task in requests_by_symbol.items():
            try:
                levels[symbol] = task.result().reindex(dates)
            except (requests.RequestException, ValueError, KeyError):
                levels[symbol] = np.nan
    missing = [s for s in ("VIX", "VXN", "VIX3M") if levels[s].isna().any()]
    if missing:
        return {**base, "reason": f"같은 거래일의 Cboe 종가 자료 대기 · {', '.join(missing)}"}
    values = measures(levels)
    changes = values.diff().round(4)
    metrics = {key: {"value": float(values[key].iloc[-1]), "change": float(changes[key].iloc[-1])}
               for key in values if pd.notna(changes[key].iloc[-1])}
    return {**base, "available": True, "previous_date": prev.date().isoformat(), "metrics": metrics,
            "easing": bool(simultaneous_easing(changes).iloc[-1])}


def record_and_score(obs: dict, st: dict, close: pd.Series, now: datetime, hold: int,
                     folder: Path = PAPER_DIR) -> dict:
    """다음 개장 전에 실제 관찰한 날만 고정하고, 20세션 뒤 같은 저점의 이탈 여부를 센다."""
    cal = config.market_calendar()
    day = obs["date"]
    if (obs["available"] and st["date"] == day and st["kind"] in ("falling", "confirmed")
            and now < cal.session_open(cal.next_session(day))):
        row = {"date": day, "previous_date": obs["previous_date"], "recorded_at": now.isoformat(timespec="seconds"),
               "stage": st["kind"], "easing": obs["easing"], "metrics": obs["metrics"],
               "close": float(st["close"]), "low": float(st["low"]), "up": float(st["up"])}
        write_once(folder / f"{day}.json", row)

    counts = {stage: {key: {"n": 0, "hits": 0, "pending": 0, "missing": 0} for key in ("easing", "other")}
              for stage in ("falling", "confirmed")}
    as_of = pd.Timestamp(day)
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if pd.Timestamp(row["date"]) > as_of:
            continue
        group = counts[row["stage"]]["easing" if row["easing"] else "other"]
        sessions = cal.sessions_window(row["date"], hold + 1).tz_localize(None)
        if sessions[-1] > as_of:
            group["pending"] += 1
            continue
        prices = close.reindex(sessions)
        if not np.isfinite(prices).all() or (prices <= 0).any():
            group["missing"] += 1
            continue
        # 기준일 종가 비율로 기록 당시와 현재의 주식 분할 단위를 맞춘다.
        low = prices.iloc[1:].min() * row["close"] / prices.iloc[0]
        group["hits"] += int(low >= row["low"] - 1e-12)
        group["n"] += 1
    return counts
