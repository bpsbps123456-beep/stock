"""지표 다섯 개 11월 이후 점검용 1분봉 보충 받기 (2026-12-09).

공용 캐시(alpaca_sip/cache/)에 KORU가 없고 모든 종목이 2026-12-07까지라 두 가지를 받는다.
- alp1m_ind1209: SOXL·SOXS·KORU·MU·SOXX 2026-10-29~2026-12-09(끝 미포함) — 12/08까지.
- alp1m_ind1209_koru: KORU 2025-12-10~2026-10-29.
받기 함수는 공용 fetch_alpaca.py(keys·Pace·one). 키는 저장소 루트 .env(Git 제외).
실행(저장소 루트): py data/derived/analysis/indicator_review_20261209/code/fetch.py
"""
import os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../../.."))
sys.path.insert(0, os.path.join(ROOT, "data/derived/analysis/alpaca_sip"))
import fetch_alpaca as FA  # noqa: E402

CACHE = os.path.join(ROOT, "data/derived/analysis/alpaca_sip/cache")


def run(syms, a, b, part):
    out = os.path.join(CACHE, part)
    os.makedirs(out, exist_ok=True)
    start = pd.Timestamp(a, tz=FA.ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    cap = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=16)
    end = min(pd.Timestamp(b, tz=FA.ET).tz_convert("UTC"), cap).strftime("%Y-%m-%dT%H:%M:%SZ")
    head, pace = FA.keys(), FA.Pace()
    for s in syms:
        if os.path.exists(os.path.join(out, f"{s}.parquet")):
            continue
        print(part, FA.one(s, start, end, head, pace, out), flush=True)


if __name__ == "__main__":
    run(["SOXL", "SOXS", "KORU", "MU", "SOXX"], "2026-10-29", "2026-12-09", "alp1m_ind1209")
    run(["KORU"], "2025-12-10", "2026-10-29", "alp1m_ind1209_koru")
