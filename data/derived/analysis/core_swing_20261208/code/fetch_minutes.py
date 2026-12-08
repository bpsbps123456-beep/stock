"""핵심 N종목 + 40분봉 단타 연구용 1분봉 보충 받기 (2026-12-08).

기존 공용 캐시(data/derived/analysis/alpaca_sip/cache/)는 2025-12-10~2026-10-28까지다. 두 가지를 더 받는다.
- alp1m_2026q4: 2026-10-29~2026-12-08(끝 미포함) — 두 펀드 2026 미국 보유 합집합 + AI_SUBSECTOR 미국 + 지수·레버리지 ETF.
- alp1m_fill2026: 2025-12-10~2026-10-29 — 위 합집합 중 기존 캐시(alp1m_2026h1·alp1m 둘 다)에 없던 종목.
받기 함수는 공용 fetch_alpaca.py(keys·Pace·one)를 그대로 쓴다. 키는 저장소 루트 .env(Git 제외).
실행(저장소 루트): py data/derived/analysis/core_swing_20261208/code/fetch_minutes.py
"""
from __future__ import annotations

import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../../.."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data/derived/analysis/alpaca_sip"))
import fetch_alpaca as FA  # noqa: E402
import watchlist  # noqa: E402
from desk import strategies as S  # noqa: E402
from gbrc.etf.market import exclusion_reason, is_cash_holding, listing_market, yahoo_ticker  # noqa: E402
from gbrc.etf.trades import load_fund_snapshots  # noqa: E402

CACHE = os.path.join(ROOT, "data/derived/analysis/alpaca_sip/cache")
EXTRA = ["SPY", "QQQ", "SOXX", "SOXL", "SOXS", "TQQQ"]


def fund_us_symbols() -> set[str]:
    out = set()
    for fid in ("456600", "2ETFQ1"):
        for day, snap in load_fund_snapshots(fid, "9999-12-31").items():
            if day < "2025-12-01":
                continue
            for row in snap["holdings"]:
                if is_cash_holding(row) or exclusion_reason(row):
                    continue
                key = S.research_key(row.get("code"))
                if listing_market(key) == "US":
                    t = yahoo_ticker(key)
                    if t:
                        out.add(t)
    return out


def have(part: str) -> set[str]:
    return {os.path.basename(f)[:-8] for f in glob.glob(os.path.join(CACHE, part, "*.parquet"))}


def run(syms: list[str], a: str, b: str, part: str) -> None:
    out = os.path.join(CACHE, part)
    os.makedirs(out, exist_ok=True)
    todo = [s for s in syms if not os.path.exists(os.path.join(out, f"{s}.parquet"))]
    start = pd.Timestamp(a, tz=FA.ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    # 무료 키는 최근 15분 안의 SIP를 주지 않는다(끝이 미래면 403) → 끝을 지금−16분으로 자른다.
    cap = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=16)
    end = min(pd.Timestamp(b, tz=FA.ET).tz_convert("UTC"), cap).strftime("%Y-%m-%dT%H:%M:%SZ")
    head, pace = FA.keys(), FA.Pace()
    print(f"[{part}] {len(todo)}종목 {a} → {b}", flush=True)

    def safe(sym):
        alp = sym.replace("-", ".")          # 야후 MOG-A → Alpaca MOG.A
        try:
            got = FA.one(alp, start, end, head, pace, out)
            if alp != sym and got[1]:
                os.replace(os.path.join(out, f"{alp}.parquet"), os.path.join(out, f"{sym}.parquet"))
            return sym, got[1]
        except Exception as exc:  # 없는 종목·상장 전 등은 건너뛴다
            return sym, f"실패 {type(exc).__name__}"

    with ThreadPoolExecutor(8) as ex:
        for sym, n in ex.map(safe, todo):
            print(part, sym, n, flush=True)


def main() -> None:
    funds = fund_us_symbols()
    ai = {s for s in watchlist.AI_SUBSECTOR if "." not in s}
    universe = sorted(funds | ai | set(EXTRA))
    old = have("alp1m_2026h1") & have("alp1m")
    fill = sorted(s for s in universe if s not in old)
    print(f"전체 {len(universe)}종목, 기존 캐시에 없는 종목 {len(fill)}개", flush=True)
    run(fill, "2025-12-10", "2026-10-29", "alp1m_fill2026")
    run(universe, "2026-10-29", "2026-12-08", "alp1m_2026q4")
    print("끝", flush=True)


if __name__ == "__main__":
    main()
