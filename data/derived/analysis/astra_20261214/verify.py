"""Time-prefix invariance, cash accounting and multiple-trial diagnostics."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from gbrc.overfit import report_line
from run import lock
from minute import bars, tape, signals, features, protection, OTHER, CAND
from large import TEST


def check_signals():
    assert protection(100, 130, 89, 90, 125) == (90, "stop")
    assert protection(87, 130, 86, 90, 125) == (87, "stop")
    assert protection(128, 130, 85, 90, 125) == (128, "target")
    m = tape("SOXS")
    b = bars(m, 15)
    z = features(b)
    assert (z.long.between(0, 100) & z.short.between(0, 100)).all()
    buys, sells = signals(z, "70")
    assert not (buys & sells).any()
    assert ((z.long[buys] >= 70) & (z.long.shift()[buys] < 70) & (z["rank"][buys] < 90)).all()
    # Recreate the signal stream without any later input, including a partially completed 4h block.
    last = z.index[buys][-30]
    mask = m.t < last
    for name in ("t", "wall", "o", "h", "l", "c", "v"):
        setattr(m, name, getattr(m, name)[mask])
    short = features(bars(m, 15))
    pd.testing.assert_frame_equal(z.loc[:last], short)
    assert signals(short, "70")[0].iloc[-1]


def audit():
    q = pd.read_csv(HERE / "large_daily.csv", index_col=0)
    d = pd.read_csv(HERE / "minute_daily.csv", index_col=0)
    tables = []
    for mode in ("switch", "always"):
        g = q[q["mode"] == mode]
        assert d.index.equals(g.index)
        tables.append(g[TEST].add_prefix(mode + "_"))
    a = pd.concat(tables, axis=1)
    r = d[
        [
            f"{sym}_{case}_{rule}"
            for sym in ("SOXS", "SOXL")
            for case in ("lag1", "regular")
            for rule in CAND + OTHER
        ]
    ]
    u = d.filter(like="_atr_")
    assert (len(r), r.shape[1], u.shape[1], a.shape[1]) == (115, 88, 5, 16)
    result = {}
    for tag, x, target, gen in (
        ("desk", a, "switch_70", 26),
        ("leveraged", r, "SOXS_lag1_15m_70", 10),
        ("common", pd.concat([r, u], axis=1), "SOXS_lag1_15m_70", 11),
    ):
        assert np.isfinite(x).all().all()
        result[tag] = report_line(x.to_numpy(), x.columns.get_loc(target), gen)
        print(tag, result[tag])
    # Equal-time cumulative curves use carry, distinct from the entry-window summaries.
    t = pd.read_csv(HERE / "minute_trades.csv")
    q4 = t[
        (t.sym == "SOXS")
        & (t["case"] == "lag1")
        & (t.model == "15m_70")
        & (t.entry_kst >= "2026-10-01 13:00")
    ]
    assert not q4.tie.any()
    assert (q4.exit_kst.iloc[:-1].values <= q4.plan_kst.iloc[1:].values).all()
    assert (pd.to_datetime(q4.entry_kst).dt.hour >= 8).all()
    for key in ["b50", "r1", "15m_70", "15m_original", "15m_ema", "60m_70"]:
        rows = t[(t.sym == "SOXS") & (t["case"] == "lag1") & (t.model == key)]
        np.testing.assert_allclose(
            (1 + rows.ret).prod(), (1 + d["SOXS_lag1_" + key]).prod(), rtol=1e-8
        )
    for key in ("b50", "r1", "15m_ema"):
        z = d.loc["2026-10-01":, ["SOXS_lag1_" + s for s in ("15m_70", key)]]
        weeks = (1 + z).groupby(pd.to_datetime(z.index).to_period("W")).prod()
        gaps = weeks.iloc[:, 0] - weeks.iloc[:, 1]
        result["vs_" + key] = (
            f"주간 우위 {sum(gaps > 0)}/{len(weeks)}, 가장 유리한 주 제외 차이 {np.subtract(*weeks.drop(gaps.idxmax()).prod().values) * 100:+.2f}%p"
        )
    import json

    (HERE / "checks.json").write_bytes(
        (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()
    )


if __name__ == "__main__":
    lock()
    check_signals()
    audit()
