"""40분봉 디스크 캐시를 미리 만든다(정규장·연장) — 여러 갈래가 동시에 같은 파일을 쓰지 않게(2026-12-08).
결과: cache/bars40_reg/, cache/bars40_ext/, results/coverage.csv(종목별 1분봉 기간·봉 수).
실행(저장소 루트): py data/derived/analysis/core_swing_20261208/code/prebuild_bars.py
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def universe() -> list[str]:
    syms = set(C.ai_us()) | set(C.EXTRA_ETFS)
    for day in C.sessions():
        syms |= set(C.both_members(day))
    return sorted(syms)


def build(sym: str) -> dict:
    first, last = C.coverage(sym)
    row = {"symbol": sym, "first": first, "last": last}
    for sess in ("reg", "ext"):
        b = C.bars(sym, 40, sess)
        row[f"bars_{sess}"] = len(b)
    return row


def main() -> None:
    syms = universe()
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(build, syms))
    df = pd.DataFrame(rows)
    os.makedirs(C.RESULTS, exist_ok=True)
    df.to_csv(os.path.join(C.RESULTS, "coverage.csv"), index=False)
    print(f"{len(df)}종목, 1분봉 없음 {int(df['first'].isna().sum())}개:",
          sorted(df.loc[df['first'].isna(), 'symbol']))
    print("12/7까지 오는 종목", int((df['last'] == C.END).sum()), "/", int(df['first'].notna().sum()))
    print(df[df['first'].notna() & (df['last'] != C.END)].to_string(index=False))


if __name__ == "__main__":
    main()
