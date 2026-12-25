"""10세대 입력: 나스닥 상위 100에 든 적 있는 종목의 Alpaca 뉴스 제목(2025-12-22~2026-12-24). 출력 ../../cache/combo/news.parquet (Git 제외)
열: id, created_at(UTC), symbols(쉼표), headline, summary(앞 300자), source. 실행: py fetch_news.py  (주 단위 창을 4줄로 나눠 받음, 분당 180회 이하)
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
sys.path.insert(0, os.path.abspath(os.path.join(F, "..", "..", "..", "..")))
from desk import semi_accel as sa  # noqa: E402

URL, OUT = "https://data.alpaca.markets/v1beta1/news", os.path.join(F, "cache", "combo")
LOCK, LAST = threading.Lock(), [0.0]


def get(s, params):
    for k in range(8):
        with LOCK:
            w = LAST[0] + 60 / 180 - time.time()
            if w > 0:
                time.sleep(w)
            LAST[0] = time.time()
        try:
            r = s.get(URL, headers=sa._headers(), params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            if r.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"{r.status_code} {r.text[:200]}")
        except requests.RequestException:
            pass
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"받기 실패 {params['start']}")


def job(a):
    syms, st, en = a
    s, tok, out = requests.Session(), None, []
    while True:
        p = {"symbols": ",".join(syms), "start": st, "end": en, "limit": 50, "sort": "asc", "include_content": "false"}
        if tok:
            p["page_token"] = tok
        j = get(s, p)
        out += [(n["id"], n["created_at"], ",".join(n.get("symbols") or []), n.get("headline") or "", (n.get("summary") or "")[:300], n.get("source") or "") for n in j.get("news") or []]
        tok = j.get("next_page_token")
        if not tok:
            return out


def main():
    mem = {}
    for f in ("adapt/results/members_h1.json", "exit/results/members_h2.json"):
        mem.update(json.load(open(os.path.join(F, f), encoding="utf-8")))
    u = sorted({m for v in mem.values() for m in v["members"]})
    wk = pd.date_range("2025-12-22", "2026-12-28", freq="7D", tz="America/New_York")
    jobs = [(u[i:i + 50], a.isoformat(), b.isoformat()) for a, b in zip(wk[:-1], wk[1:]) for i in range(0, len(u), 50)]
    t, rows = time.time(), []
    with ThreadPoolExecutor(4) as ex:
        for k, r in enumerate(ex.map(job, jobs), 1):
            rows += r
            if k % 20 == 0:
                print(k, len(jobs), len(rows), f"{time.time() - t:.0f}s", flush=True)
    d = pd.DataFrame(rows, columns=["id", "created_at", "symbols", "headline", "summary", "source"]).drop_duplicates("id").sort_values("created_at")
    d["created_at"] = pd.to_datetime(d.created_at, utc=True)
    d.to_parquet(os.path.join(OUT, "news.parquet"), index=False)
    print("종목", len(u), "기사", len(d), d.created_at.min(), d.created_at.max())


if __name__ == "__main__":
    main()
