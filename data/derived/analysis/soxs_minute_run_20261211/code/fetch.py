"""SOXS 1·2·3분봉 패턴 연구(2026-12-11) 원자료 받기 — 24시간 1분봉.

24시간 = 미국 야간 20:00~04:00 ET(한국 낮, Alpaca BOATS = Blue Ocean ATS) + 04:00~20:00 ET(Alpaca SIP).
2026-12-06 20:00 ET 뒤 야간은 SIP(거래소 23시간 세션, red_run_short_20261207/code/fetch.py 와 같은 규칙).
분할 수정(adjustment=split). 2025-01-02~ 는 보조 확인·지표 예열, 판정은 2026-01-02~12-09.
결과(Git 제외 cache/): m1_<SYM>.parquet — start(UTC 분 시작), open, high, low, close, volume, trades, feed
사용: py fetch.py
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "cache"
sys.path.insert(0, str(HERE.parents[1] / "alpaca_sip"))
from fetch_alpaca import ET, URL, Pace, keys  # noqa: E402

SYMBOLS = ("SOXS", "SOXL", "SOXX")
START = pd.Timestamp("2025-01-01 20:00", tz=ET)
CUTOFF = pd.Timestamp("2026-12-09 20:00", tz=ET)      # 12/9(수) 애프터 끝 = 마지막 완료 세션의 끝(받는 시각 12/10 10:30 ET)
SIP_NIGHT_FROM = pd.Timestamp("2026-12-06 20:00", tz=ET)


def _get(s, params, head, pace):
    for attempt in range(8):
        pace.wait()
        try:
            r = s.get(URL, params=params, headers=head, timeout=60)
        except requests.exceptions.RequestException:
            time.sleep(3 + 3 * attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 + 3 * attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"재시도 초과 {params.get('symbols')} {params.get('feed')}")


def download(sym, feed, head, pace):
    params = {"symbols": sym, "timeframe": "1Min", "start": START.tz_convert("UTC").isoformat(),
              "end": (CUTOFF - pd.Timedelta(minutes=1)).tz_convert("UTC").isoformat(),
              "limit": 10000, "sort": "asc", "feed": feed, "adjustment": "split"}
    rows = []
    with requests.Session() as s:
        while True:
            page = _get(s, params, head, pace)
            rows.extend((page.get("bars") or {}).get(sym, []))
            tok = page.get("next_page_token")
            if not tok:
                break
            params["page_token"] = tok
    d = pd.DataFrame(rows).rename(columns={"t": "start", "o": "open", "h": "high", "l": "low", "c": "close",
                                           "v": "volume", "n": "trades"})
    d["start"] = pd.to_datetime(d["start"], utc=True)
    d = d.drop(columns=[c for c in ("vw",) if c in d])
    loc = d["start"].dt.tz_convert(ET)
    mins = loc.dt.hour * 60 + loc.dt.minute
    if feed == "sip":
        d = d[((mins >= 240) & (mins < 1200)) | (loc >= SIP_NIGHT_FROM)]
    else:
        d = d[((mins >= 1200) | (mins < 240)) & (loc < SIP_NIGHT_FROM)]
    d = d.assign(feed=feed)
    print(f"{sym} {feed}: {len(d):,}봉", flush=True)
    return d


def main():
    CACHE.mkdir(exist_ok=True)
    head, pace = keys(), Pace(3.0)
    with ThreadPoolExecutor(6) as ex:
        futs = {(s, f): ex.submit(download, s, f, head, pace) for s in SYMBOLS for f in ("sip", "boats")}
    for s in SYMBOLS:
        d = pd.concat([futs[(s, "sip")].result(), futs[(s, "boats")].result()], ignore_index=True)
        d = d.sort_values("start").drop_duplicates("start", keep="first").reset_index(drop=True)
        bad = ~((d.low > 0) & (d.low <= d[["open", "close"]].min(axis=1)) & (d.high >= d[["open", "close"]].max(axis=1)))
        if bad.any():
            print(f"{s}: OHLC 이상 {int(bad.sum())}봉 제거", flush=True)
            d = d[~bad]
        d.to_parquet(CACHE / f"m1_{s}.parquet")
        print(f"{s}: {len(d):,}봉 {d.start.min()} ~ {d.start.max()}", flush=True)


if __name__ == "__main__":
    main()
