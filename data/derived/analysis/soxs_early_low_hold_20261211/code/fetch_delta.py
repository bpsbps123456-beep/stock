"""SOXS 1분봉 12/10 한 세션 더 받기(SIP, 분할 수정) — 앞 연구 캐시(soxs_minute_run_20261211, 12/9 20:00 ET까지)에 잇는다.

받는 구간: 2026-12-09 20:00 ET ~ 2026-12-10 20:00 ET(12/6 밤부터 야간도 SIP, soxs_minute_run fetch.py와 같은 규칙).
결과(Git 제외 cache/): m1_SOXS_delta.parquet — 앞 캐시와 같은 열(start UTC, open, high, low, close, volume, trades, feed)
사용: py fetch_delta.py
"""
from pathlib import Path
import sys

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "cache"
sys.path.insert(0, str(HERE.parents[1] / "alpaca_sip"))
from fetch_alpaca import ET, URL, Pace, keys  # noqa: E402

START = pd.Timestamp("2026-12-09 20:00", tz=ET)
CUTOFF = pd.Timestamp("2026-12-10 20:00", tz=ET)      # 12/10(목) 애프터 끝(받는 시각 12/10 23:55 ET)


def main():
    head, pace = keys(), Pace(3.0)
    params = {"symbols": "SOXS", "timeframe": "1Min", "start": START.tz_convert("UTC").isoformat(),
              "end": (CUTOFF - pd.Timedelta(minutes=1)).tz_convert("UTC").isoformat(),
              "limit": 10000, "sort": "asc", "feed": "sip", "adjustment": "split"}
    rows = []
    with requests.Session() as s:
        while True:
            pace.wait()
            r = s.get(URL, params=params, headers=head, timeout=60)
            r.raise_for_status()
            page = r.json()
            rows.extend((page.get("bars") or {}).get("SOXS", []))
            tok = page.get("next_page_token")
            if not tok:
                break
            params["page_token"] = tok
    d = pd.DataFrame(rows).rename(columns={"t": "start", "o": "open", "h": "high", "l": "low", "c": "close",
                                           "v": "volume", "n": "trades"})
    d["start"] = pd.to_datetime(d["start"], utc=True)
    d = d.drop(columns=[c for c in ("vw",) if c in d]).assign(feed="sip")
    bad = ~((d.low > 0) & (d.low <= d[["open", "close"]].min(axis=1)) & (d.high >= d[["open", "close"]].max(axis=1)))
    d = d[~bad].sort_values("start").reset_index(drop=True)
    CACHE.mkdir(exist_ok=True)
    d.to_parquet(CACHE / "m1_SOXS_delta.parquet")
    print(f"SOXS 12/10: {len(d):,}봉, OHLC 이상 {int(bad.sum())}봉 제거, {d.start.min()} ~ {d.start.max()}")


if __name__ == "__main__":
    main()
