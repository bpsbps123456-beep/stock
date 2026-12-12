"""원 엔진의 자리 제한 전 신호 복원. 모듈 이름 충돌을 피하려고 지표마다 독립 실행한다."""

from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd
from sources import END, JUL, INF, MIN, scratch


def b50(temp):
    from b50 import sim

    sim.END = END
    delta = pd.concat([pd.read_parquet(sim.DELTA), pd.read_parquet(temp / "SOXS.parquet")])
    sim.DELTA = temp / "joined.parquet"
    delta.to_parquet(sim.DELTA, index=False)
    spec = sim.CANDIDATES["soxs-minute-pullback-b50"]
    trigger, filters, _ = sim.atoms(spec["label"], spec["base"])
    engine = sim.Research()
    t, j = engine.signals(trigger, tuple(filters), 0, False)
    take = t >= JUL
    result = sim.minute_outcomes(engine.minute, t[take], j[take], spec["base"], END)
    return result.assign(reason=result.kind.map({0: "close", 1: "target", 2: "stop", -1: "open"}))


def r1(temp):
    from r1 import market, bt, extend, BASE

    extend(temp)
    tape = market.base_five("SOXS", True, True)
    candidates = market.signal_times("r1", BASE["size"], BASE["count"], BASE["window"], True)
    when = tape["t"]
    costs = np.zeros(len(when))
    data = []
    for sig in candidates[candidates >= JUL]:
        j = when.searchsorted(sig)
        if j < len(when) and tape["wall"][j] == 240:
            j += 1
        if j >= len(when):
            break
        t = int(when[j])
        if t >= END or t - sig > 15 * MIN or not market.kst_open(sig) or not market.kst_open(t):
            continue
        price = tape["o"][j]
        result = bt.resolve(tape, j, END, BASE["cap"], BASE["stop"], BASE["target"], costs, True, False, 0.0)
        leave, sold, how = result or (INF, np.nan, "OPEN")
        data.append(
            dict(signal=sig, entry=t, exit=leave, ready=leave, entry_px=price, ret=sold / price - 1, reason=how)
        )
    return pd.DataFrame(data)


def low(temp):
    import low as mirror

    with tempfile.TemporaryDirectory(dir=temp) as work:
        day, minute, session = mirror.load(temp, Path(work))
        # 일중 저점과 평균은 예열하되, 거래 결과로 쓰이는 행은 하반기만 남긴다.
        mirror.H.START = "2026-07-01"
        rows = list(mirror.events(day, minute, session))
    df = pd.DataFrame(rows, columns=["entry", "exit", "entry_px", "ret", "reason", "sma", "kst"])
    return df.assign(signal=df.entry, ready=df.exit)


def main():
    rule = sys.argv[1]
    temp = scratch()
    df = {"b50": b50, "low": low, "r1": r1}[rule](temp)
    df["rule"] = rule
    assert df.entry.is_monotonic_increasing and df.entry.ge(JUL).all() and df.entry.lt(END).all()
    assert df.signal.le(df.entry).all() and (df.exit > df.entry).all()
    df[["rule", "signal", "entry", "exit", "ready", "entry_px", "ret", "reason"]].to_csv(
        temp / f"raw_{rule}.csv", index=False, lineterminator="\n"
    )
    print(rule, "자리 제한 전", len(df), flush=True)


if __name__ == "__main__":
    main()
