"""전략 코드 검증 두 가지.

1. 수식=코드: 빠른 구현 signal()과 논문 수식을 한 줄씩 옮긴 reference_signal()을
   무작위 가격 묶음 여러 개에 넣어 비중이 같은지 본다.
2. 미래 정보: 날짜 t까지만 준 자료로 계산한 t의 비중이 전체 자료로 계산한 t의 비중과 같은지 본다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import data, spec

TOLERANCE = 1e-9
LOOKAHEAD_PANELS = 5
LOOKAHEAD_DATES = 12
MAX_SYNTHETIC_TRADABLE = 12


def _aligned(panel: data.Panel, weights: pd.DataFrame) -> np.ndarray:
    return weights.reindex(index=panel.dates, columns=panel.tradable).astype(float).fillna(0.0).to_numpy()


def _synthetic_for(item: dict, module, rng: np.random.Generator) -> data.Panel:
    impl = item["implementation"]
    tradable = spec.tickers_of(impl["universe"])
    if len(tradable) > MAX_SYNTHETIC_TRADABLE:
        tradable = sorted(rng.choice(tradable, MAX_SYNTHETIC_TRADABLE, replace=False).tolist())
    others = list(impl.get("extra_data", []))
    if str(impl["benchmark"]).startswith("ticker:"):
        others.append(impl["benchmark"].split(":", 1)[1])
    tickers = list(dict.fromkeys(tradable + others))
    days = int(getattr(module, "MIN_HISTORY", 150)) + 60
    return data.synthetic(tickers, tradable, days, rng)


def run(item: dict, cases: int = 200, seed: int = 7) -> dict:
    module = spec.load_module(item)
    rng = np.random.default_rng(seed)
    worst, mismatches, first_error = 0.0, 0, ""
    for case in range(cases):
        panel = _synthetic_for(item, module, rng)
        try:
            fast = _aligned(panel, module.signal(panel, dict(module.PARAMS)))
            slow = _aligned(panel, module.reference_signal(panel, dict(module.PARAMS)))
        except Exception as exc:
            return {"ok": False, "cases": case, "error": f"{type(exc).__name__}: {exc}"}
        gap = float(np.abs(fast - slow).max()) if fast.size else 0.0
        worst = max(worst, gap)
        if gap > TOLERANCE:
            mismatches += 1
            first_error = first_error or f"case {case}: 최대 차이 {gap:.3g}"
        if not np.isfinite(fast).all():
            return {"ok": False, "cases": case, "error": "비중에 무한대가 있다"}

    leaks = 0
    nonzero = 0
    for _ in range(LOOKAHEAD_PANELS):
        panel = _synthetic_for(item, module, rng)
        full = module.signal(panel, dict(module.PARAMS)).reindex(index=panel.dates, columns=panel.tradable).fillna(0.0)
        nonzero += int((full.abs().sum(axis=1) > 0).sum())
        for day in rng.choice(panel.dates[-60:], LOOKAHEAD_DATES, replace=False):
            day = pd.Timestamp(day)
            cut = panel.upto(day)
            part = module.signal(cut, dict(module.PARAMS)).reindex(index=cut.dates, columns=cut.tradable).fillna(0.0)
            if float((part.loc[day] - full.loc[day]).abs().max()) > TOLERANCE:
                leaks += 1
    ok = mismatches == 0 and leaks == 0 and nonzero > 0
    return {"ok": ok, "cases": cases, "formula_mismatch": mismatches, "max_gap": worst,
            "lookahead_checks": LOOKAHEAD_PANELS * LOOKAHEAD_DATES, "lookahead_leaks": leaks,
            "nonzero_signal_days": nonzero, "first_error": first_error}
