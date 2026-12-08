"""시점 확인 시험 + 봉 정렬 확인 (갈래 A3 'ema40', 2026-12-08).

1) 두 종목의 1분봉을 무작위 5개 시각에서 자르고(봉·EMA를 잘린 자료로 다시 만든다), 자른 시각 전에 끝난 거래가
   전체 자료 결과와 완전히 같은지 본다(설정 24개: 사용자 규칙 4개 + 무작위 20개, 손절·보유 한도 포함).
2) 봉 시작 시각이 트레이딩뷰와 같은 규칙인지(정규장 09:30 기준 40분, 연장 04:00 기준 40분) 본다.
결과: results/ema40/checks.json
"""
from __future__ import annotations

import json
import os
import random
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import common as C  # noqa: E402
import engine as E  # noqa: E402
import run_grid as G  # noqa: E402

SYMS = ("NVDA", "AAOI")
COLS = ["entry_sig", "entry_fill", "entry_px", "exit_sig", "exit_fill", "exit_px", "reason", "bars_held", "net",
        "delayed"]


def truncated(sym: str, cut: pd.Timestamp):
    full = C.minute(sym)
    d = full[full.index < cut]
    orig = C.minute
    try:
        C.minute = lambda s: d  # _build가 잘린 자료로 봉을 만들게 잠시 바꾼다
        bars = {s: C._build(sym, 40, s) for s in ("reg", "ext")}
    finally:
        C.minute = orig
    return d, bars


def main():
    rng = random.Random(20261208)
    cfgs = [E.Cfg(sess=s, exe=x) for s in ("reg", "ext") for x in ("X0", "X1")]
    pool = G.all_cfgs()
    cfgs += rng.sample(pool, 20)
    lo, hi = pd.Timestamp("2026-02-01", tz=C.ET).value, pd.Timestamp("2026-12-05", tz=C.ET).value
    out = {"lookahead": [], "alignment": {}}
    bad = 0
    for sym in SYMS:
        full = {c.cid: E.trades(sym, c) for c in cfgs}
        for _ in range(5):
            cut = pd.Timestamp(rng.randrange(lo, hi), unit="ns", tz="UTC").tz_convert(C.ET).floor("min")
            d, bars = truncated(sym, cut)
            n_cmp = n_bad = 0
            for c in cfgs:
                a = full[c.cid]
                a = a[(a["exit_fill"] < cut) & (a["reason"] != "mtm")].reset_index(drop=True)[COLS]
                b = E.trades(sym, c, minute_df=d, bars_df=bars[c.sess])
                b = b[(b["exit_fill"] < cut) & (b["reason"] != "mtm")].reset_index(drop=True)[COLS]
                same = len(a) == len(b) and a.astype(str).equals(b.astype(str))
                n_cmp += len(a)
                n_bad += 0 if same else 1
            bad += n_bad
            out["lookahead"].append({"symbol": sym, "cut": str(cut), "configs": len(cfgs),
                                     "trades_compared": n_cmp, "configs_mismatch": n_bad})
            print(sym, cut, "비교 거래", n_cmp, "불일치 설정", n_bad, flush=True)
    for sess, start in (("reg", "09:30"), ("ext", "04:00")):
        starts = set()
        for sym in SYMS:
            b = C.bars(sym, 40, sess)
            starts |= set(b.index.strftime("%H:%M"))
            dur = (pd.DatetimeIndex(b["end"]) - b.index).total_seconds() / 60
            out["alignment"].setdefault(f"{sess}_duration_minutes", {})[sym] = sorted(set(dur.astype(int).tolist()))
        s0 = pd.Timestamp(f"2026-01-05 {start}")
        expect = {(s0 + pd.Timedelta(minutes=40 * i)).strftime("%H:%M") for i in range(24 if sess == "ext" else 10)}
        out["alignment"][sess] = {"bar_starts": sorted(starts), "expected": sorted(expect),
                                  "match": starts == expect}
    out["lookahead_all_identical"] = bad == 0
    path = os.path.join(G.OUT, "checks.json")
    os.makedirs(G.OUT, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out["alignment"], ensure_ascii=False), "\n불일치 합", bad)


if __name__ == "__main__":
    main()
