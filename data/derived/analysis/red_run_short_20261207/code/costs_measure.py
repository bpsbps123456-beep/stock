"""반 호가 실측(2026-12-07, 청산·비용·체결 감사). 실행 종목 SOXS·SQQQ·SBIT 의 2026 표본 시각에서 Alpaca 과거 호가로
반 호가 비율 (ask−bid)/2/mid 를 잰다. 야간 20:00~04:00 ET 는 feed=boats(Blue Ocean ATS), 04:00~20:00 ET 는 feed=sip(NBBO).

표본: 2026-01~11 매달 5·15·25일 무렵 거래일 3일 + 12월 1~3일(=36일). 하루에 시간대별 4~6시각.
각 시각 T 에서 [T, T+60초) 호가(최대 1000개)를 받아, 정상 호가(bid>0, ask>bid)의 반 호가 비율 중앙값을 그 시각 값으로 쓴다
(첫 호가 값도 함께 남긴다). 시간대 값 = 그 시각 값들의 중앙값.
결과: ../results/costs_measured.json, ../results/costs_samples.csv
사용: py costs_measure.py   (키는 alpaca_sip/fetch_alpaca.keys() — 출력·저장하지 않는다)
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys
import time

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE.parents[1] / "alpaca_sip"))
from fetch_alpaca import Pace, keys  # noqa: E402

ET = "America/New_York"
SYMS = ("SOXS", "SQQQ", "SBIT")
URL = "https://data.alpaca.markets/v2/stocks/{sym}/quotes"
# (시간대, 세션일 기준 ET 시각, 전날 밤이면 True)
TIMES = ([("overnight", h, True) for h in ("20:30", "22:00", "23:30")] +
         [("overnight", h, False) for h in ("01:00", "02:30", "03:30")] +
         [("pre", h, False) for h in ("04:30", "06:00", "07:30", "08:45", "09:15")] +
         [("regular", h, False) for h in ("09:45", "11:00", "12:30", "14:00", "15:30", "15:55")] +
         [("after", h, False) for h in ("16:10", "17:00", "18:00", "19:00", "19:40")])


def sample_days():
    cal = xcals.get_calendar("XNYS", start="2025-12-01", end="2026-12-31")
    sess = cal.sessions.tz_localize(None) if cal.sessions.tz is not None else cal.sessions
    out = []
    for m in range(1, 12):
        for d in (5, 15, 25):
            t = pd.Timestamp(2026, m, d)
            out.append(sess[sess.searchsorted(t)])
    out += [d for d in sess if pd.Timestamp("2026-12-01") <= d <= pd.Timestamp("2026-12-03")]
    # 야간 세션은 일~목 밤(20:00 ET)에 열린다. 세션일 d 의 야간 = 달력상 전날 밤(월요일 세션이면 일요일 밤).
    prev = {d: d - pd.Timedelta(days=1) for d in out}
    return sorted(set(out)), prev


def fetch(head, pace, sym, feed, T):
    p = {"start": T.tz_convert("UTC").isoformat(), "end": (T + pd.Timedelta(seconds=60)).tz_convert("UTC").isoformat(),
         "limit": 1000, "feed": feed}
    for attempt in range(8):
        pace.wait()
        try:
            r = requests.get(URL.format(sym=sym), headers=head, params=p, timeout=60)
        except requests.exceptions.RequestException:
            time.sleep(3 + 3 * attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 + 3 * attempt)
            continue
        r.raise_for_status()
        return r.json().get("quotes") or []
    raise RuntimeError(f"재시도 초과 {sym} {T}")


def job(args):
    head, pace, sym, day, prevday, phase, hm, night = args
    base = prevday if night else day
    T = pd.Timestamp(f"{base.date()} {hm}", tz=ET)
    feed = "boats" if phase == "overnight" else "sip"
    q = fetch(head, pace, sym, feed, T)
    bid = np.array([x.get("bp", 0) for x in q], float)
    ask = np.array([x.get("ap", 0) for x in q], float)
    ok = (bid > 0) & (ask > bid)
    hs = (ask[ok] - bid[ok]) / 2 / ((ask[ok] + bid[ok]) / 2)
    return {"sym": sym, "day": str(day.date()), "phase": phase, "time": hm, "feed": feed,
            "n_quotes": len(q), "n_ok": int(ok.sum()), "n_crossed_or_empty": int((~ok).sum()),
            "hs_median": float(np.median(hs)) if len(hs) else np.nan,
            "hs_first": float(hs[0]) if len(hs) else np.nan}


def main():
    head, pace = keys(), Pace(3.0)
    days, prev = sample_days()
    only = sys.argv[1] if len(sys.argv) > 1 else None      # 예: overnight → 그 시간대만 다시 받고 나머지는 기존 표본 재사용
    keep = pd.DataFrame()
    if only and (ROOT / "results" / "costs_samples.csv").exists():
        keep = pd.read_csv(ROOT / "results" / "costs_samples.csv")
        keep = keep[keep["phase"] != only]
    jobs = [(head, pace, s, d, prev[d], ph, hm, night) for s in SYMS for d in days for ph, hm, night in TIMES
            if not only or ph == only]
    print(f"{len(days)}일 × {len(TIMES)}시각 × {len(SYMS)}종목 중 {len(jobs)} 요청", flush=True)
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(job, jobs))
    df = pd.concat([keep, pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(ROOT / "results" / "costs_samples.csv", index=False)
    half, detail = {}, {}
    for s in SYMS:
        half[s], detail[s] = {}, {}
        for ph in ("overnight", "pre", "regular", "after"):
            g = df[(df.sym == s) & (df.phase == ph)]
            v = g["hs_median"].dropna()
            half[s][ph] = round(float(v.median()), 6) if len(v) else None
            mon = g.assign(m=g["day"].str[:7]).groupby("m")["hs_median"].median()
            detail[s][ph] = {"samples": int(len(v)), "sample_points": int(len(g)),
                             "no_quote_points": int(g["hs_median"].isna().sum()),
                             "median": half[s][ph], "p25": float(v.quantile(.25)) if len(v) else None,
                             "p75": float(v.quantile(.75)) if len(v) else None,
                             "p90": float(v.quantile(.90)) if len(v) else None,
                             "first_quote_median": float(g["hs_first"].dropna().median()) if len(v) else None,
                             "median_h1": float(g[g.day < "2026-07-01"]["hs_median"].median()),
                             "median_h2": float(g[g.day >= "2026-07-01"]["hs_median"].median()),
                             "monthly_median": {k: round(float(x), 6) for k, x in mon.dropna().items()},
                             "by_time": {k: round(float(x), 6) for k, x in g.groupby("time")["hs_median"].median().dropna().items()}}
    out = {"half_spread": half,
           "detail": detail,
           "method": ("Alpaca v2 stocks quotes. 야간(달력 전날 20:30·22:00·23:30, 당일 01:00·02:30·03:30 ET)=feed boats, "
                      "프리(04:30·06:00·07:30·08:45·09:15)·정규(09:45·11:00·12:30·14:00·15:30·15:55)·"
                      "애프터(16:10·17:00·18:00·19:00·19:40)=feed sip(NBBO). 각 시각 [T,T+60s) 호가의 "
                      "(ask-bid)/2/mid 중앙값 → 시간대 중앙값. bid<=0·ask<=bid 호가 제외."),
           "days": [str(d.date()) for d in days],
           "measured": pd.Timestamp.now(tz=ET).isoformat()}
    (ROOT / "results" / "costs_measured.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(half, indent=1), flush=True)


if __name__ == "__main__":
    main()
