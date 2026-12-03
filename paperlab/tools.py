"""전략 코드가 함께 쓰는 작은 도구. 모두 '그날까지 아는 정보'만 쓴다.

월말 여부는 다음 거래일을 봐야 알 수 있으므로 쓰지 않는다. 대신 '새 달의 첫 거래일'에 결정한다
(그날 종가까지 보고 정해 다음 날 시가에 체결).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def month_start(index: pd.DatetimeIndex) -> np.ndarray:
    """새 달의 첫 거래일이면 True. 자료의 맨 첫날은 False(앞 달을 모른다)."""
    months = index.year * 12 + index.month
    out = np.zeros(len(index), dtype=bool)
    out[1:] = months[1:] != months[:-1]
    return out


def week_start(index: pd.DatetimeIndex) -> np.ndarray:
    """새 주의 첫 거래일이면 True."""
    weeks = index.isocalendar().week.to_numpy() + index.isocalendar().year.to_numpy() * 100
    out = np.zeros(len(index), dtype=bool)
    out[1:] = weeks[1:] != weeks[:-1]
    return out


def every_n(index: pd.DatetimeIndex, n: int) -> np.ndarray:
    """자료 첫날부터 n거래일마다 True(자르는 위치와 무관하게 같은 날이 나온다)."""
    out = np.zeros(len(index), dtype=bool)
    out[::n] = True
    return out


def hold(decisions: pd.DataFrame, decide: np.ndarray) -> pd.DataFrame:
    """결정일의 비중을 다음 결정일까지 그대로 든다. 첫 결정일 전은 0."""
    kept = decisions.where(pd.Series(decide, index=decisions.index), np.nan)
    return kept.ffill().fillna(0.0)
