"""매도 시점 연구용 Alpaca SIP 봉 받기(분할 반영). 결과는 ../../cache/exit/*.parquet (Git 제외, 목록은 inputs_manifest.json).

A bars5m_ext  : 멤버 합집합 + QQQ·SOXX·SPY, 5분봉 04:00~20:00 ET, 세션 2026-07-01~12-24(다시 안 보는 날 없음)
B bars1m_open : 같은 종목, 1분봉 09:30~10:05 ET
C bars1m_pick : 진입일·다음 날에 필요한 상위 5종목, 1분봉 정규장
D bars5m_risk : 2025-03-10~2026-06-30 상위 3종목(장세 위험 참고), 5분봉 04:00~20:00 ET
실행: py fetch_exit.py A B C D
"""
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.abspath(os.path.join(F, "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
from desk import config, semi_accel as sa  # noqa: E402

OUT = os.path.join(F, "cache", "exit")
NY = "America/New_York"
CAL = config.market_calendar()
H = sa._headers()
CUT = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=17)
_lk, _next = threading.Lock(), [0.0]
GAP = 60 / 185


def _slot():
    with _lk:
        t = max(time.time(), _next[0])
        _next[0] = t + GAP
    time.sleep(max(0, t - time.time()))


def get(symbols, start, end, tf):
    end = min(end, CUT)
    if end <= start or not symbols:
        return []
    p = {"symbols": ",".join(symbols), "timeframe": tf, "start": sa._utc(start), "end": sa._utc(end),
         "adjustment": "split", "feed": "sip", "limit": 10000, "sort": "asc"}
    rows = []
    while True:
        for k in range(8):
            _slot()
            try:
                r = requests.get(sa.BARS_URL, headers=H, params=p, timeout=60)
            except requests.RequestException:
                time.sleep(2 + 2 * k)
                continue
            if r.status_code == 200:
                break
            if r.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"{r.status_code} {r.text[:200]}")
            time.sleep(3 + 3 * k)
        else:
            raise RuntimeError("재시도 초과")
        d = r.json()
        for s, bs in (d.get("bars") or {}).items():
            rows += [(s, b["t"], b["o"], b["h"], b["l"], b["c"], b["v"], b.get("vw")) for b in bs]
        if not d.get("next_page_token"):
            return rows
        p["page_token"] = d["next_page_token"]


def run(name, jobs, tf):
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        parts = list(ex.map(lambda j: get(j[0], j[1], j[2], tf), jobs))
    d = pd.DataFrame([r for p in parts for r in p], columns=["symbol", "t", "o", "h", "l", "c", "v", "vw"])
    d["t"] = pd.to_datetime(d["t"], utc=True).dt.tz_convert(NY)
    d = d.drop_duplicates(["symbol", "t"]).sort_values(["symbol", "t"]).reset_index(drop=True)
    d.to_parquet(os.path.join(OUT, f"{name}.parquet"))
    print(name, len(jobs), "요청 묶음", len(d), "행", d.symbol.nunique(), "종목", round(time.time() - t0), "s", flush=True)


def at(day, hhmm):
    return pd.Timestamp(f"{day} {hhmm}", tz=NY)


def main(which):
    os.makedirs(OUT, exist_ok=True)
    mem = json.load(open(os.path.join(os.path.dirname(HERE), "results", "members_h2.json"), encoding="utf-8"))
    uni = sorted({m for v in mem.values() for m in v["members"]} | {"QQQ", "SOXX", "SPY"})
    days = [d.date().isoformat() for d in CAL.sessions_in_range("2026-07-01", "2026-12-24")]
    if "A" in which:
        run("bars5m_ext", [(uni, at(d, "04:00"), at(d, "20:00")) for d in days], "5Min")
    if "B" in which:
        run("bars1m_open", [(uni, at(d, "09:30"), at(d, "10:05")) for d in days], "1Min")
    if "C" in which:
        need = {}
        for v in mem.values():
            nx = CAL.next_session(v["entry"]).date().isoformat()
            for d in (v["entry"], nx):
                need.setdefault(d, set()).update(v["ranking"][:5])
        run("bars1m_pick", [(sorted(need[d]), at(d, "09:30"), at(d, "16:00")) for d in days if d in need], "1Min")
    if "D" in which:
        p = pd.read_csv(os.path.join(F, "wide", "results", "main", "picks_N100.csv"))
        p = p[(p["rank"] <= 3) & (p.entry_date < "2026-07-01")]
        need = {}
        for e, g in p.groupby("entry_date"):
            nx = CAL.next_session(e).date().isoformat()
            for d in (e, nx):
                need.setdefault(d, set()).update(g.ticker)
        run("bars5m_risk", [(sorted(need[d]), at(d, "04:00"), at(d, "20:00")) for d in sorted(need)], "5Min")


if __name__ == "__main__":
    main(sys.argv[1:])
