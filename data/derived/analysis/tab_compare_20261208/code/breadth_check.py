"""거인의 어깨 '시장 폭'을 추세 등급으로 옮길 가치가 있나 (2026-12-08, Path-Q 연구, compare.py 뒤에 실행).

사용자 질문(2026-12-08): "기존 거인의 어깨에서 추세 추종에 남길 부분은 없는 거지?"
거인의 어깨 구성 중 '언제 추세를 따라야 하나'를 알려 줄 수 있는 후보는 시장 폭 하나다. 10/5 검증
(giant_validation/validation.md)에서 시장 폭 19% 이상일 때만 ◆·63일 모멘텀 같은 추세 추종 바구니가 이겼다.

방법(결과를 보기 전에 정함)
- 시장 폭: 결정일 종가에 AI 유니버스 중 전고점 −10% 안 종목 비율(desk/giant.py breadth_series 그대로).
- 경계: 19%(giant.BREADTH_CHECK, 2026-02~09로 정한 값, 고치지 않는다). 10~12월은 이 경계에 대해 앞을 보지 않은 구간.
- 보는 값: 그 주 추세 S의 두 펀드 미국 보유 전체 대비 초과(주간, compare.py와 같은 체결), 추세 S 자체 수익, SOXX.
  참고로 거인 ◆(비면 AI 전체)의 AI 전체 대비 초과도 같이 본다(10/5 결과의 재현 확인).

실행(저장소 루트): py data/derived/analysis/tab_compare_20261208/code/breadth_check.py
desk/giant.py는 2026-12-08에 지웠다. 다시 돌리려면 `git show 612d9a0d:desk/giant.py > desk/giant.py`로 잠시 되살린다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
import ai_ath_gap  # noqa: E402
from desk import giant  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CACHE = BASE / "cache" / "bars"
RES = BASE / "results"
SPLIT = giant.BREADTH_CHECK["split"]
OOS_FROM = "2026-10-01"


def welch_t(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float((a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def main() -> None:
    weekly = pd.read_csv(RES / "weekly.csv", parse_dates=["decision", "entry"])
    syms = [s for _, _, s in ai_ath_gap.universe_rows()]
    bars = {}
    for s in syms:
        p = CACHE / f"{s.replace('/', '_').replace('^', '_')}.parquet"
        if p.exists():
            bars[s] = pd.read_parquet(p)
    cal = pd.DatetimeIndex(weekly["decision"])
    breadth = giant.breadth_series(bars, syms, cal)
    w = weekly.assign(breadth=breadth.to_numpy(),
                      ex_T=weekly["T_S"] - weekly["T_ALL"], ex_G=weekly["G_STAR"] - weekly["G_ALL"])
    w["wide"] = w["breadth"] >= SPLIT
    rows = []
    for label, part in (("2026 전체", w), ("1~9월", w[w.decision < OOS_FROM]), ("10~12월(경계 밖)", w[w.decision >= OOS_FROM])):
        for name, sel in (("넓은 장", part[part.wide]), ("좁은 장", part[~part.wide])):
            rows.append({"구간": label, "장": name, "주": len(sel),
                         "추세 S 초과 평균": round(sel.ex_T.mean(), 2) if len(sel) else None,
                         "추세 S 초과 적중": round((sel.ex_T > 0).mean() * 100) if len(sel) else None,
                         "추세 S 평균": round(sel.T_S.mean(), 2) if len(sel) else None,
                         "추세 S 누적": round((np.prod(1 + sel.T_S / 100) - 1) * 100, 1) if len(sel) else None,
                         "SOXX 평균": round(sel.SOXX.mean(), 2) if len(sel) else None,
                         "거인 ◆ 초과 평균": round(sel.ex_G.mean(), 2) if len(sel) else None})
        wide, narrow = part[part.wide], part[~part.wide]
        rows.append({"구간": label, "장": "차이 t(초과)", "주": len(part),
                     "추세 S 초과 평균": round(welch_t(wide.ex_T.to_numpy(), narrow.ex_T.to_numpy()), 2),
                     "거인 ◆ 초과 평균": round(welch_t(wide.ex_G.to_numpy(), narrow.ex_G.to_numpy()), 2)})
    table = pd.DataFrame(rows)
    rho = float(pd.Series(w.breadth).corr(w.ex_T, method="spearman"))
    out = {"split": SPLIT, "oos_from": OOS_FROM, "spearman_breadth_vs_T_excess": round(rho, 3),
           "weeks_wide": int(w.wide.sum()), "weeks": len(w), "table": table.to_dict("records"),
           "by_week": w[["decision", "breadth", "T_S", "T_ALL", "ex_T", "G_STAR", "G_ALL", "ex_G", "SOXX"]]
           .assign(decision=lambda x: x.decision.dt.date.astype(str)).round(2).to_dict("records")}
    (RES / "breadth_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(table.to_string(index=False))
    print(f"\n넓은 장 {int(w.wide.sum())}/{len(w)}주, 시장 폭과 추세 S 초과의 순위상관 {rho:+.3f}")
    tail = w[["decision", "breadth", "ex_T", "T_S", "SOXX"]].tail(14)
    print(tail.assign(decision=tail.decision.dt.date).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
