"""R1 4개 청산안 원장. 별도 프로세스에서 py -B r1.py <증분 폴더>로 실행한다."""
import csv
import math
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "raw_rescan_20261211" / "cands" / "p2_soxs_red_code"))
import backtest as bt
import market
from config import BASELINE

START = market.ns("2026-01-02 00:00")
MID = market.ns("2026-07-01 00:00")
END = market.ns("2026-12-11 20:00")
OPEN = 2**63 - 1
BASE = BASELINE["r1"]
VARIANTS = {
    "base": BASE,
    "pm4": dict(BASE, stop=.04, target=.04),
    "pm6": dict(BASE, stop=.06, target=.06),
    "c0": dict(BASE, cap="C0"),
}


def extend(folder):
    """기존 원장 재현 뒤 이 프로세스만 입력과 종료 시각을 바꾼다. 봉 조립·체결은 원 엔진 그대로."""
    frames = {}
    for ticker in ("SOXS", "SOXL", "SOXX"):
        start = market.EXEC_END if ticker == "SOXS" else market.SIGNAL_END
        delta = pd.read_parquet(folder / f"{ticker}.parquet")
        ts = pd.DatetimeIndex(delta.start).as_unit("ns").asi8
        if (not len(ts) or ts.min() < start or ts.max() != END - market.MIN
                or not delta.feed.eq("sip").all()):
            raise ValueError(f"{ticker} SIP 증분 범위 오류")
        df = pd.concat([market.read_minutes(ticker), delta], ignore_index=True).sort_values("start")
        if df.start.duplicated().any():
            raise ValueError(f"{ticker} 분봉 중복")
        frames[ticker] = df

    market.read_minutes = frames.__getitem__
    market.EXEC_END = market.SIGNAL_END = bt.EXEC_END = bt.SIGNAL_END = END
    for fn in (market.raw_five, market.base_five, market.buckets, market.daily_premise,
               market.signal_times):
        fn.cache_clear()


def main(folder):
    before, pending = bt.simulate("r1", BASE, entries_after=MID)
    cumulative = bt.metrics(before)["cum"]
    if (pending or len(before) != 137
            or not math.isclose(cumulative, 2.7139471186804207, abs_tol=1e-10, rel_tol=0)):
        raise ValueError("기존 R1 원장 재현 실패")
    print(f"R1 original: {len(before)} {cumulative:+.8%}")
    extend(folder)

    rows = []
    for variant, config in VARIANTS.items():
        first, _ = bt.simulate("r1", config, entries_after=START)
        first = [tr for tr in first if tr["exit"] < MID]
        second, pending = bt.simulate("r1", config, entries_after=MID)
        if variant == "base" and second[:len(before)] != before:
            raise ValueError("증분 연결 후 재현 구간 원장 불일치")
        trades = first + second
        if pending:
            trades.append(dict(pending, exit=OPEN, ret=None, how="OPEN"))
        free = START
        for tr in trades:
            if not (free <= tr["entry"] < END and tr["entry"] < tr["exit"]
                    and (tr["exit"] <= END or tr["exit"] == OPEN)
                    and market.kst_open(tr["entry"]) and market.kst_open(tr["signal"])):
                raise ValueError(f"{variant} 거래 시간 오류 {tr}")
            free = tr["exit"]
            rows.append(("r1", variant, tr["entry"], tr["exit"], tr["entry_px"],
                         tr["ret"], tr["how"]))
        print(f"{variant}: H1={len(first)} H2={len(second)} open={int(bool(pending))}")

    with (folder / "r1.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("rule", "variant", "entry", "exit", "entry_px", "ret", "reason"))
        writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
