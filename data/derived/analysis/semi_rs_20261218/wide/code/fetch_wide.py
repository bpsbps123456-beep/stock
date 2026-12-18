"""나스닥 확대 연구: Alpaca SIP 요청 도우미 `get`(재시도·속도 맞춤)과, 처음 계획했던 30분봉 일괄 받기.
일괄 받기는 쓰지 않았다(2026-12-19): Alpaca가 분봉을 종목마다 약 2주씩 끊어 줘서(쪽당 30분봉 ~430개, limit와 무관)
4,000종목이면 약 16만 번 요청·15시간이 걸린다. 대신 Yahoo 60분봉(fetch_yf60.py)을 쓰고, 이 파일의 `get`은
fetch_daily.py·fetch_patch.py가 가져다 쓴다(일봉과 하루 창은 여러 종목이 한 쪽에 들어간다).
사용(참고): py fetch_wide.py 2025-03-01 "2026-12-18 10:00"  → ../../cache/sip30m_wide/<TICKER>.parquet"""
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.dirname(HERE)
F = os.path.dirname(W)
ROOT = os.path.abspath(os.path.join(F, "../../../.."))
sys.path.insert(0, os.path.join(ROOT, "data/derived/analysis/alpaca_sip"))
import fetch_alpaca as fa  # noqa: E402

OUT = os.path.join(F, "cache", "sip30m_wide")
BATCH = 20
lock = threading.Lock()


def get(params, head, pace):
    for attempt in range(10):
        pace.wait()
        try:
            r = requests.get(fa.URL, headers=head, params=params, timeout=90)
        except requests.exceptions.RequestException:
            time.sleep(5 + 5 * attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 + 3 * attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"재시도 초과: {params['symbols'][:60]}")


def batch(syms, start, end, head, pace):
    params = {"symbols": ",".join(syms), "timeframe": "30Min", "start": start, "end": end, "limit": 10000,
              "adjustment": "split", "feed": "sip", "sort": "asc"}
    got, token = {s: [] for s in syms}, None
    while True:
        if token:
            params["page_token"] = token
        j = get(params, head, pace)
        for s, b in (j.get("bars") or {}).items():
            got.setdefault(s, []).extend(b)
        token = j.get("next_page_token")
        if not token:
            break
    res = []
    for s in syms:
        rows = got.get(s) or []
        if not rows:
            with lock:
                open(os.path.join(OUT, "_empty.txt"), "a").write(s + "\n")
            res.append((s, 0))
            continue
        d = pd.DataFrame(rows)
        d.index = pd.to_datetime(d.pop("t"), utc=True).dt.tz_convert(fa.ET)
        d = d.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume", "n": "Trades",
                              "vw": "VWAP"})
        d = d[["Open", "High", "Low", "Close", "Volume", "Trades", "VWAP"]].sort_index()
        d = d[~d.index.duplicated()]
        m = d.index.hour * 60 + d.index.minute
        d = d[(m >= 570) & (m < 960)]
        if d.empty:
            with lock:
                open(os.path.join(OUT, "_empty.txt"), "a").write(s + "\n")
            res.append((s, 0))
            continue
        d.to_parquet(os.path.join(OUT, f"{s}.parquet"))
        res.append((s, len(d)))
    return res


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    start = pd.Timestamp(sys.argv[1], tz=fa.ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    end = pd.Timestamp(sys.argv[2], tz=fa.ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    syms = pd.read_csv(os.path.join(W, "inputs", "symbols.csv"))["symbol"].tolist()
    empty = set(open(os.path.join(OUT, "_empty.txt")).read().split()) if os.path.exists(os.path.join(OUT, "_empty.txt")) else set()
    todo = [s for s in syms if s not in empty and not os.path.exists(os.path.join(OUT, f"{s}.parquet"))]
    chunks = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    head, pace = fa.keys(), fa.Pace()
    print(f"{len(todo)}종목 {len(chunks)}묶음 {start} → {end}", flush=True)
    t0, done = time.time(), 0
    with ThreadPoolExecutor(6) as ex:
        for res in ex.map(lambda c: batch(c, start, end, head, pace), chunks):
            done += len(res)
            print(f"{done}/{len(todo)} {time.time() - t0:.0f}s " + " ".join(f"{s}:{n}" for s, n in res), flush=True)
    print("끝", flush=True)
