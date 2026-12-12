"""기본값·손절 미러, 평가 손실, 월 경계, 동일 종목 동시 노출 재검산. py -B verify.py"""
from pathlib import Path
import os
import sys
import tempfile

import numpy as np
import pandas as pd

from review import HERE, ANALYSIS, OPEN, JUL, OCT, END, MIN, stamp, metrics, choose, forward, prepare


def checks():
    # 실현 손익 0이어도 가격이 내려가면 평가와 낙폭에 반영한다.
    df = pd.DataFrame(dict(entry=[OCT], exit=[OPEN], entry_px=[100.], ret=[np.nan]))
    marks = (OCT + MIN * np.arange(1, 4), np.array([110., 88., 95.]))
    stats = metrics(df, marks)
    assert stats["closed"] == 0 and np.isclose(stats["mdd"], -.2) and np.isclose(stats["cum"], -.05)
    assert np.isclose(metrics(df, marks, OCT + MIN * 2)["cum"], -.12)

    # 경계 직전 진입한 미완료 거래가 결과를 뒤집어도 선택에는 쓰지 않는다.
    x = pd.DataFrame(dict(entry=range(1, 19, 2), exit=range(2, 20, 2), ret=[.01] * 9))
    y = x.assign(ret=[.02] * 5 + [-.99] + [.03] * 3)
    assert choose(dict(base=x, alt=y), 1, 12) == "alt"
    assert choose(dict(base=x, alt=x), 1, 12) == "base"
    assert choose(dict(base=x, alt=y), 1, 10) == "base"
    y.loc[6, "exit"] = 18
    y = y.iloc[:7]
    picks, trades = forward(dict(base=x, alt=y), [(1, 12, 15), (1, 15, 20)])
    assert picks == "alt/base" and trades.entry.tolist() == [13]


def mirror(folder):
    sys.path.insert(0, str(ANALYSIS / "raw_rescan_20261211/pine/verify"))
    import soxs_rest_and_go_mirror as M
    holidays = M.close_days(M.PINE.read_text(encoding="utf8"))
    M.check_replay(holidays)
    M.check_bucket()
    M.check_calendar(holidays)
    extra = pd.read_parquet(folder / "SOXS.parquet")
    extra["ns"] = extra.start.dt.as_unit("ns").astype("int64")
    extra["enter"] = True
    frame = pd.concat([M.minute_frame(True), extra], ignore_index=True)
    data = pd.read_csv(HERE / "results/ledger.csv")
    for variant, stop, count in [("base", 0., 2), ("sl5", .05, 2), ("c0", 0., 1)]:
        tr, _ = M.replay(frame[frame.ns >= JUL - 24 * 60 * MIN], holidays, deadline_count=count, stop=stop)
        ref = data[(data.rule == "b50") & (data.variant == variant) & (data.entry >= JUL) & (data.exit <= END)]
        assert len(ref) == len(tr)
        for a, b in zip(ref.itertuples(), tr):
            assert a.entry == b.entry_ns and a.exit == b.exit_ns and abs(a.ret - b.ret) < 1e-10
            assert abs(a.entry_px - b.entry_px) < 1e-8
        print("B50", variant, len(tr), "건 일치")
    # 같은 SOXS 보유 구간을 반열린 구간으로 센다. 동시 진입은 한 묶음으로 처리한다.
    base = data[(data.variant == "base") & (data.entry >= JUL)]
    for start in [JUL, OCT, stamp("11-20 16:00")]:
        events = base[(base.entry >= start)]
        timeline = np.unique(np.r_[events.entry, events.exit.clip(upper=END)])
        busy = np.array([((events.entry <= t) & (events.exit > t)).sum() for t in timeline[:-1]])
        print(pd.Timestamp(start, tz="UTC"), "max concurrent", busy.max(),
              "minutes >=2 / any", np.diff(timeline)[busy >= 2].sum() // MIN,
              np.diff(timeline)[busy >= 1].sum() // MIN)
        for a in events.rule.unique():
            s = events[events.rule == a]
            r = (1 + s.mark_ret).prod() - 1
            assert np.isfinite(r)
            window = {JUL: "h2", OCT: "q4", stamp("11-20 16:00"): "recent"}[start]
            table = pd.read_csv(HERE / "results/metrics.csv")
            row = table[(table.window == window) & (table.rule == a) & (table.variant == "base")].iloc[0]
            assert row.n == len(s) and np.isclose(row["cum"], r, atol=1e-9, rtol=0)


if __name__ == "__main__":
    checks()
    with tempfile.TemporaryDirectory() as name:
        os.environ["NUMBA_CACHE_DIR"] = str(Path(name) / "jit")
        prepare(Path(name))
        mirror(Path(name))
