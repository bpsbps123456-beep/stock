"""쉬었다 간다. 원 엔진으로 기본부터 재현한 뒤 증분 및 대안 3개와 지연 1개를 계산."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from inputs import CANDS

sys.path.insert(0, str(CANDS / "p2_soxs_min_code"))
import simulation as sim


def main(temp):
    E = sim.E
    start, july = map(sim.stamp, ("2026-01-02", "2026-07-01"))
    spec = sim.CANDIDATES["soxs-minute-pullback-b50"]
    old_end = sim.END
    sim.END = sim.stamp("2026-12-11 20:00")
    delta = pd.concat([pd.read_parquet(sim.DELTA), pd.read_parquet(temp / "SOXS.parquet")])
    sim.DELTA = temp / "delta2.parquet"
    delta.to_parquet(sim.DELTA, index=False)
    study = sim.Research()
    m = study.minute
    base = spec["base"]
    trigger, filters, _ = sim.atoms(spec["label"], base)
    t, j = study.signals(trigger, tuple(filters), 0, False)
    old = sim.minute_outcomes(m, t[t < old_end], j[t < old_end], base, old_end)
    done = sim.choose(old, july, old_end, flat_at=old_end)
    assert len(done) == 122 and abs((1 + done.ret).prod() - 8.877664193998701) < 1e-9
    print("B50 12/10", len(done), (1 + done.ret).prod() - 1)

    # 직전 확정 SOXX 일봉. 추가로 필요한 12/10~11의 정규장 종가 경매도 같은 방식으로 산출한다.
    x = E.load_1m("SOXX")
    extra = pd.read_parquet(temp / "SOXX.parquet")
    for k, col in [("ns", "start"), ("o", "open"), ("c", "close")]:
        values = extra[col].astype("int64") if k == "ns" else extra[col]
        x[k] = np.r_[x[k], values.to_numpy()]
    x["n"] = len(x["ns"])
    assert np.all(np.diff(x["ns"]) > 0)
    E.END_NS = sim.END
    close, below = E.soxx_regime()
    at = np.searchsorted(close, t, side="left") - 1
    assert at.min() >= 0
    ctx = below[at]
    delayed = E.entry_index(m, t, delay_min=1)
    rows = []
    for name, params, ts, idx in [
        ("base", base, t, j), ("c0", base | dict(deadline="C0"), t, j),
        ("sl5", base | dict(sl=.05), t, j), ("ema20", base, t[ctx], j[ctx]),
        ("delay1", base, t[delayed >= 0], delayed[delayed >= 0]),
    ]:
        raw = sim.minute_outcomes(m, ts, idx, params, sim.END)
        tr = pd.concat([sim.choose(raw, start, july, flat_at=july - 1), sim.choose(raw, july, sim.END)])
        tr["rule"], tr["variant"] = "b50", name
        tr["reason"] = tr.kind.map({0: "close", 1: "target", 2: "stop", -1: "open"})
        rows.append(tr)
    pd.concat(rows)[["rule", "variant", "entry", "exit", "entry_px", "ret", "reason"]].to_csv(
        temp / "b50.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
