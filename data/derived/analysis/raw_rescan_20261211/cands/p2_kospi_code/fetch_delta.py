"""Extend the preserved KOSPI/226490 snapshot with the original study's providers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import requests

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT))

SOURCE = ROOT / "data/derived/analysis/kospi_investor_flow_20261204"
DELTA = Path(__file__).resolve().parents[1] / "kospi-foreign-switch/cache/daily_delta.csv"
FIRST = "2026-12-04"
LAST = "2026-12-10"
EXPECTED = pd.bdate_range(FIRST, LAST, name="date")


def load_study():
    spec = importlib.util.spec_from_file_location("kospi_study_20261204", SOURCE / "code/study.py")
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
    return study


def main():
    study = load_study()
    study.START, study.END = FIRST, LAST
    # Use the original fetch functions, and check their calendars before storing the delta.
    with requests.Session() as session:
        session.headers.update(study.market.HEADERS)
        first, last = pd.Timestamp(FIRST), pd.Timestamp(LAST)
        inputs = {
            "KOSPI OHLC": study.market.fetch_prices(session, first, last),
            "KOSPI flows": study.market.fetch_flows(session, first, last),
            "226490": study.fetch_etf(session),
        }
    for name, frame in inputs.items():
        if not frame.index.equals(EXPECTED):
            raise ValueError(f"{name} missed or added sessions: {list(frame.index.date)}")
    prices, flows, etf = inputs.values()
    daily = prices.join(flows, validate="one_to_one").join(etf, validate="one_to_one")
    study.check_daily(daily)
    DELTA.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(DELTA)
    print(daily.to_string())


if __name__ == "__main__":
    main()
