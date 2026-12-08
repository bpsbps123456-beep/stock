"""회복력 약화 지표(recovery.pine '회복력 약화와 하루·이틀 확인')의 사건 원장을 미국 12/7 종가까지 늘린다.

연구 코드(premarket_recovery_20261204/backtest.py, recovery_loss_20261204/backtest.py)는 고치지 않고 불러 쓴다.
두 연구는 12/2 고정 스냅샷이라 달력 끝(12/3·12/8)과 CUTOFF가 코드에 박혀 있다. 여기서는
  - QQQ·SOXX·SPY 5분봉(SIP 프리장·정규장, BOATS 한국 낮)을 이 폴더 cache/index/에 뉴욕 12/7 23:55까지 받고,
  - 두 모듈의 CUTOFF·CACHE와 달력 끝만 바꿔(판정 논리는 그대로) 같은 원장을 다시 만든다.
12/2까지 평가가 끝난 행은 연구의 sessions.csv와 같아야 한다(check).
  py events.py fetch   # 5분봉 받기(Alpaca, .env 키)
  py events.py         # 원장 다시 만들기·대조 → ../events.csv
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import exchange_calendars as xcals
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
ANALYSIS = HERE.parents[1]
sys.path.insert(0, str(ANALYSIS))
from market_recovery_20261204.study import Pace, download, keys  # noqa: E402
from premarket_recovery_20261204 import backtest as base  # noqa: E402
from recovery_loss_20261204 import backtest as loss  # noqa: E402

CUTOFF = pd.Timestamp("2026-12-08T04:55:00Z")      # 뉴욕 12/7 23:55 — 12/7 정규장 마감 뒤, 12/8 세션 전
CACHE = OUT / "cache" / "index"
RESEARCH = ANALYSIS / "recovery_loss_20261204" / "sessions.csv"


class Calendar:
    """XNYS calendar whose sessions_in_range runs at least to `end` (the studies hard-code their last day)."""

    def __init__(self, end: str):
        self._cal = xcals.get_calendar("XNYS")
        self._end = end

    def sessions_in_range(self, start, end):
        return self._cal.sessions_in_range(start, max(str(end)[:10], self._end))

    def __getattr__(self, name):
        return getattr(self._cal, name)


def patch():
    base.CUTOFF, base.CACHE = CUTOFF, CACHE
    base.xcals = SimpleNamespace(get_calendar=lambda name: Calendar("2026-12-07"))   # 판정일: 12/7까지
    loss.xcals = SimpleNamespace(get_calendar=lambda name: Calendar("2026-12-09"))   # D1·D2 이름표: 두 세션 더


def fetch():
    if pd.Timestamp.now(tz="UTC") < CUTOFF + pd.Timedelta(minutes=16):
        raise ValueError("Snapshot still inside the SIP delay")
    CACHE.mkdir(parents=True, exist_ok=True)
    headers, pace = keys(), Pace()
    for feed in ("sip", "boats"):
        download(feed, "5Min", headers, pace, symbols=base.CORE, start=base.FIRST.isoformat(), cutoff=CUTOFF,
                 destination=CACHE)


def build() -> pd.DataFrame:
    patch()
    ledger, _ = loss.replay()
    return ledger


def check(ledger: pd.DataFrame) -> dict:
    """Rows already scored by the research (terminal by 12/2) must match it; later rows only add information."""
    ref = pd.read_csv(RESEARCH)
    mine = ledger.copy()
    for frame in (ref, mine):
        for key in ("dip_at", "warn_at", "last_seen_at", "intraday_at", "day1_at", "day2_at"):
            frame[key] = pd.to_datetime(frame[key], utc=True)
    keys_ = ["date", "symbol", "mode"]
    both = ref.merge(mine, on=keys_, suffixes=("_ref", "_new"))
    assert len(both) == len(ref), (len(both), len(ref))
    done = both[both.terminal_date_ref <= "2026-12-02"]
    bad = {}
    for col in [c for c in ref.columns if c not in keys_]:
        a, b = done[col + "_ref"], done[col + "_new"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            diff = ~(np.isclose(a.astype(float), b.astype(float), rtol=0, atol=1e-6) | (a.isna() & b.isna()))
        else:
            diff = ~((a.astype(str) == b.astype(str)) | (a.isna() & b.isna()))
        if diff.any():
            bad[col] = int(diff.sum())
    return {"compared_rows": int(len(done)), "mismatched_columns": bad}


def main():
    if sys.argv[1:] == ["fetch"]:
        fetch()
        return
    ledger = build()
    result = check(ledger)
    print("research match:", result)
    assert not result["mismatched_columns"], result
    ledger.to_csv(OUT / "events.csv", index=False, float_format="%.8f")
    new = ledger[(ledger.date > "2026-12-02") & ledger.warn_at.notna()]
    cols = ["date", "symbol", "mode", "warn_at", "line", "close0", "day1_failed", "day2_failed", "selected",
            "intraday_at", "day1_at", "terminal_date"]
    print(new[cols].to_string())


if __name__ == "__main__":
    main()
