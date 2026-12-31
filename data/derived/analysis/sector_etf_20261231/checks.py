"""이미 계산된 간격을 해석할 때의 보조 비교. checks.md 참고."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from gbrc import manifest
from data.derived.analysis.sector_etf_20261231.collect import HERE, START, INPUTS, read_study
from data.derived.analysis.sector_etf_20261231.study import (
    boards,
    ranking,
    path,
    switches,
    PERIODS,
    churn,
)

OLD = HERE.parent / "leadership_20261231"
FOLDER = HERE / "checks"


def stock():
    manifest.verify(OLD / "inputs_manifest.json")
    p = pd.read_csv(OLD / "prices.csv").pivot(index="date", columns="ticker", values="close")
    q = pd.read_csv(OLD / "members.csv").pivot(index="t", columns="ticker", values="group").notna()
    if not q.sum(axis=1).eq(100).all():
        raise ValueError("기존 나스닥 상위 100 입력 불일치")
    q["GOOG"] &= ~q.GOOGL
    r = (100 * p.pct_change(20, fill_method=None)).where(p.rolling(21).count().eq(21))
    raw = ranking(r.reindex(index=q.index, columns=q.columns).where(q))
    return path(raw, 3)


def shuffled(logret, ix, last):
    # logret은 날마다 모든 대업종을 묶어서 섞는다. 첫 20일을 순위 형성에 쓰고 2월부터 판정한다.
    cs = np.vstack((np.zeros(logret.shape[1]), logret.cumsum(axis=0)))
    order = np.argsort(-(cs[20:] - cs[:-20]).round(12), axis=1, kind="stable")
    win = order[:, 0]
    now = -1
    shifts = []
    for i in np.flatnonzero((win[2:] == win[1:-1]) & (win[2:] == win[:-2])) + 2:
        if win[i] != now:
            if now >= 0 and i >= ix - 20:
                shifts.append(i)
            now = win[i]
    gaps = np.diff(shifts)
    top = order[ix - 20 :, :3]
    if len(top) != last:
        raise ValueError("무작위 비교 창 크기")
    meet = (top[20:, :, None] == top[:-20, None, :]).sum(axis=(1, 2))
    return len(shifts), (np.median(gaps) if len(gaps) else np.nan), 100 * np.mean(meet <= 1)


def simulate(p):
    ix = p.index.get_loc(START)
    z = np.diff(np.log(p.values), axis=0)
    results = []
    for seed in range(10):
        rng = np.random.default_rng(20261231 + seed)
        for trial in range(200):
            zz = z.copy()
            rng.shuffle(zz[ix - 1 :], axis=0)
            changes, med, turn = shuffled(zz, ix, len(p) - ix)
            results.append((seed, trial, changes, med, turn))
    print("실제 대업종 독립 계산", shuffled(z, ix, len(p) - ix))
    sims = pd.DataFrame(results, columns=["seed", "trial", "changes", "median", "turn"])
    print(sims[["changes", "median", "turn"]].quantile([0.1, 0.5, 0.9]))
    print(
        "시드별 중앙값 범위",
        sims.groupby("seed")[["changes", "median", "turn"]].median().agg(["min", "max"]),
    )
    return sims


def main():
    c, p, f, tag = read_study()
    m = FOLDER / "inputs_manifest.json"
    if not m.exists() and "--freeze" in sys.argv:
        manifest.write(
            m,
            [HERE / v for v in INPUTS] + [OLD / "prices.csv", OLD / "members.csv"],
            provider="ETFIQ · Alpaca SIP · GBRC 나스닥 일별 거래대금 상위 100 (7c035befad5e)",
        )
    print("기본", tag, "보조", manifest.sha12(manifest.verify(m)))
    pool = stock()
    eligible = p.loc[p.index[p.index.get_loc(START) - 20] :].notna().all()
    fixed = c[(c.kind != "theme") | c.ticker.isin(eligible[eligible].index)]
    themes = boards(fixed, p)[0]["theme"]
    print(
        "고정 테마",
        len(fixed.query("kind=='theme'")),
        themes["ranks"][20].loc[START:].count(axis=1).unique(),
    )
    records = []
    for name, result in [("stock", pool), ("fixed", themes["trails"][20, 3])]:
        for per, (a, b) in PERIODS.items():
            summary = switches(result, a, b)[0]
            records.append(dict(panel=name, period=per, **summary))
    result = pd.DataFrame(records)
    print(result.to_string(index=False))
    print(pool[pool.change].loc[START:].to_string())
    result.to_csv(FOLDER / "sensitivity.csv", index=False, lineterminator="\n")
    pool.loc[START:].to_csv(FOLDER / "companies.csv", lineterminator="\n")
    sectors = p[sorted(c.loc[c.sector != "", "ticker"])]
    sim = simulate(sectors)
    sim.to_csv(FOLDER / "shuffle.csv", index=False, float_format="%.8g", lineterminator="\n")
    r = ranking(sectors.pct_change(20, fill_method=None)).le(3)
    blocks = []
    for per, (a, b) in PERIODS.items():
        events = churn(r, a, b, 20)[1]
        for offset in range(min(20, len(events))):
            sample = events[offset::20]
            n = sum(m >= 2 for t, u, m in sample)
            blocks.append(
                dict(
                    period=per, offset=offset, n=len(sample), changed=n, rate=100 * n / len(sample)
                )
            )
    d = pd.DataFrame(blocks)
    print(d.groupby("period").rate.agg(["min", "mean", "max"]))
    d.to_csv(FOLDER / "blocks.csv", index=False, float_format="%.8g", lineterminator="\n")


if __name__ == "__main__":
    main()
