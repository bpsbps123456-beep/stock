"""장세 위험 한 줄: '실험' 탭에 기록하는 방법 14개를 2026년 1~6월에 돌린 성적. 판정에 쓰지 않는다. (데스크 정본 desk/experiments.py로 계산)

사용: py -B first_half.py   (results/first_half.csv)"""
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(OUT.parents[3]))
from desk import experiments as X, soxs_rules as R  # noqa: E402
from tests.test_desk_soxs_rules import research_tape  # noqa: E402

end = pd.Timestamp("2026-06-30 20:00", tz=R.ET).value
bars = {s: (d := research_tape(s, "2025-11-15"))[d.t + R.MIN <= end].reset_index(drop=True) for s in ("SOXS", "SOXL", "SOXX")}
trades = R.play(bars, R.session_start("2026-01-02"), end)
soxx = X.closes_of(bars["SOXX"], end)
books = {c: tuple(X.Past(X.book_of(trades, c), w) for w in "SL") for c in X.CASES}
use = {d: X.decide(books, soxx, d) for d in X._days("2026-01-02", end)}
got = X.arms_daily(trades, bars, "2026-01-02", end, use, "lag1")
half = [i for i, d in enumerate(got["days"]) if d >= "2026-04-01"][0]
rows = [dict(방법=a.name, key=a.key, **{"1~6월": X._cum(r), "1~3월": X._cum(r[:half]), "4~6월": X._cum(r[half:]), "낙폭": X._drawdown(r)},
             SOXL판날=sum(use[d]["weights"]["lag1"][a.key][0] < .5 for d in use)) for a in X.ARMS for r in [got["arms"][a.key][0]]]
t = pd.DataFrame(rows).set_index("방법")
for s in ("SOXS", "SOXL"):
    a, b = R.mark(bars[s], pd.Series([R.session_start("2026-01-02"), end]).to_numpy())
    t.loc[f"{s} 보유", "1~6월"] = b / a - 1
t.to_csv(OUT / "results/first_half.csv", float_format="%.6g", lineterminator="\n")
print(len(use), "거래일", pd.Series([(q["world"], q["case"]) for q in trades]).value_counts().to_dict())
print(t.round(3).to_string())
