"""공개 북미 달력의 라마단 직전·마지막 세션 종가 결정, 다음 시가 체결."""

from datetime import date, timedelta
from functools import lru_cache

import exchange_calendars as xcals
import numpy as np
import pandas as pd

PARAMS = {"fraction": 1.0}
NEIGHBORS = [{"fraction": 0.70}, {"fraction": 0.80}, {"fraction": 1.20}, {"fraction": 1.30}]
MIN_HISTORY = 32

# 북미 천문력 계산표(https://hisabmu.com/fcna.html)의 첫 금식일과 첫 이드.
RAMADAN = (
    ("2022-04-02", "2022-05-02"), ("2023-03-23", "2023-04-21"),
    ("2024-03-11", "2024-04-10"), ("2025-03-01", "2025-03-30"),
    ("2026-02-18", "2026-03-20"), ("2027-02-08", "2027-03-09"),
    ("2028-01-28", "2028-02-26"), ("2029-01-16", "2029-02-14"),
    ("2030-01-05", "2030-02-04"), ("2030-12-26", "2031-01-24"),
    ("2031-12-15", "2032-01-14"),
)


@lru_cache
def _calendar():
    return xcals.get_calendar("XNYS", start="2021-01-01", end="2032-12-31")


def _check_coverage(dates):
    if len(dates) and (dates[0].year < 2022 or dates[-1].year > 2031):
        raise ValueError("북미 라마단 달력의 완전한 연도 범위는 2022~2031년이다.")


def signal(panel, params):
    _check_coverage(panel.dates)
    active = np.zeros(len(panel.dates), dtype=bool)
    for first, eid in RAMADAN:
        start, stop = pd.Timestamp(first), pd.Timestamp(eid)
        length = round((stop - start).days * params["fraction"])
        entry = _calendar().date_to_session(start - pd.Timedelta(days=1), direction="previous")
        exit_ = _calendar().date_to_session(start + pd.Timedelta(days=length - 1), direction="previous")
        active |= (entry <= panel.dates) & (panel.dates < exit_)
    eligible = panel.close[panel.tradable].notna().mul(active, axis=0)
    return eligible.div(eligible.sum(axis=1).clip(lower=1), axis=0)


def reference_signal(panel, params):
    _check_coverage(panel.dates)
    calendar = _calendar()
    ranges = []
    for first, eid in RAMADAN:
        first = date.fromisoformat(first)
        days = round((date.fromisoformat(eid) - first).days * params["fraction"])
        entry_day = first - timedelta(days=1)
        while not calendar.is_session(pd.Timestamp(entry_day)):
            entry_day -= timedelta(days=1)
        exit_day = first + timedelta(days=days - 1)
        while not calendar.is_session(pd.Timestamp(exit_day)):
            exit_day -= timedelta(days=1)
        ranges.append((entry_day, exit_day))
    price = panel.close[panel.tradable].to_numpy()
    weights = np.zeros_like(price)
    for i, day in enumerate(panel.dates):
        if any(begin <= day.date() < end for begin, end in ranges):
            valid = [j for j, value in enumerate(price[i]) if np.isfinite(value)]
            for j in valid:
                weights[i, j] = 1 / len(valid)
    return pd.DataFrame(weights, index=panel.dates, columns=panel.tradable)
