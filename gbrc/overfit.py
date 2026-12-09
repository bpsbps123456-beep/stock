"""대량 탐색의 선택 편향 측정 공용 함수(2026-12-09 사용자 "나머지 4~8번도 진행해요", 지난 S&P 500 프로젝트 교훈 7번).

지난 섹터 회전 프로젝트는 같은 2년 창에서 후보를 이어서 고를수록 표본 안 1위가 41% → 145%로 올랐지만 실전은 −11%였다.
GBRC는 CSCV-PBO·DSR을 2026-09 strategy_lab에서 한 번만 쟀다(`data/derived/analysis/strategy_lab/code/analyze2.py`).
그 계산을 테스트 있는 함수 하나로 옮겼다. AGENTS.md 연구 보고 규칙: 설정 100개가 넘는 격자는 이 셋을 보고한다.

- cscv_pbo: 기간을 연속 블록 S개(기본 8)로 나눠 절반 조합(8C4 = 70)마다 표본 안 1위를 고르고, 그 1위가 표본 밖에서
  몇 백분위인지 본다. PBO = 표본 밖에서 중앙 아래로 떨어진 비율(Bailey·Borwein·López de Prado·Zhu 2015).
- effective_trials: 일별 수익 상관이 threshold(기본 0.8) 이상인 설정을 하나로 묶은 개수(탐욕 묶음).
- deflated_sharpe: 시행 수만큼 운으로 나올 최고 샤프를 빼고 왜도·첨도를 반영한 확률(Bailey·López de Prado 2014).
"""
from __future__ import annotations

import math
from itertools import combinations
from statistics import NormalDist

import numpy as np

_N = NormalDist()
EULER = 0.5772156649015329


def _metric(r: np.ndarray, kind: str) -> np.ndarray:
    if kind == "return":
        return np.prod(1 + r, axis=0) - 1
    mu, sd = r.mean(axis=0), r.std(axis=0, ddof=1)
    return np.where(sd > 0, mu / np.where(sd > 0, sd, 1), 0.0)


def cscv_pbo(returns, blocks: int = 8, metric: str = "sharpe") -> dict:
    """returns: (T 기간 × N 설정) 수익 행렬. 반환 pbo, 표본 안 1위의 표본 밖 백분위 중앙값, 조합 수."""
    r = np.asarray(returns, float)
    if r.ndim != 2 or r.shape[1] < 2:
        raise ValueError("설정이 2개 이상인 (기간 × 설정) 행렬이어야 합니다")
    if blocks % 2 or blocks < 2 or r.shape[0] < blocks * 2:
        raise ValueError("블록 수는 짝수이고, 블록마다 기간이 2개 이상이어야 합니다")
    parts = np.array_split(np.arange(r.shape[0]), blocks)
    logits, pct = [], []
    for ins in combinations(range(blocks), blocks // 2):
        is_idx = np.concatenate([parts[b] for b in ins])
        oos_idx = np.concatenate([parts[b] for b in range(blocks) if b not in ins])
        best = int(np.argmax(_metric(r[is_idx], metric)))
        oos = _metric(r[oos_idx], metric)
        w = (oos < oos[best]).sum() / (len(oos) - 1)          # 1위를 뺀 나머지 중 아래에 있는 비율
        w = min(max(w, 1e-6), 1 - 1e-6)
        pct.append(w)
        logits.append(math.log(w / (1 - w)))
    logits = np.array(logits)
    return {"pbo": float(np.mean(logits <= 0)), "median_oos_percentile": float(np.median(pct)),
            "splits": int(len(logits)), "configs": int(r.shape[1]), "blocks": blocks, "metric": metric}


def effective_trials(returns, threshold: float = 0.8) -> int:
    """상관이 threshold 이상인 설정을 대표 하나로 묶은 개수."""
    r = np.asarray(returns, float)
    z = r - r.mean(axis=0)
    norm = np.linalg.norm(z, axis=0)
    z = np.divide(z, norm, out=np.zeros_like(z), where=norm > 0)
    reps = np.empty((r.shape[0], 0))
    count = 0
    for j in range(r.shape[1]):
        col = z[:, j]
        if reps.shape[1] and (np.abs(col @ reps) >= threshold).any():
            continue
        reps = np.column_stack([reps, col])
        count += 1
    return count


def deflated_sharpe(best_returns, trial_sharpes, n_trials: int | None = None) -> dict:
    """best_returns: 고른 설정의 기간 수익. trial_sharpes: 모든 시행의 기간 샤프(같은 기간 단위).
    n_trials: 유효 시행 수(없으면 trial_sharpes 개수). 반환 dsr(확률), 운으로 기대되는 최고 샤프 sr0, 고른 샤프 sr."""
    r = np.asarray(best_returns, float)
    s = np.asarray(trial_sharpes, float)
    n = int(n_trials or len(s))
    if len(r) < 3 or n < 2:
        raise ValueError("기간 3개 이상, 시행 2개 이상이 필요합니다")
    sr = r.mean() / r.std(ddof=1)
    sd = r.std()
    g3 = float(((r - r.mean()) ** 3).mean() / sd ** 3)
    g4 = float(((r - r.mean()) ** 4).mean() / sd ** 4)
    sr0 = math.sqrt(s.var(ddof=1)) * ((1 - EULER) * _N.inv_cdf(1 - 1 / n) + EULER * _N.inv_cdf(1 - 1 / (n * math.e)))
    denom = 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2
    z = (sr - sr0) * math.sqrt(len(r) - 1) / math.sqrt(max(denom, 1e-12))
    return {"dsr": float(_N.cdf(z)), "sr": float(sr), "sr0": float(sr0), "n_trials": n, "skew": g3, "kurtosis": g4}


def report_line(returns, chosen: int, generation: int, threshold: float = 0.8, blocks: int = 8) -> str:
    """연구 색인 한 줄용 요약: 'PBO · 유효 시행 · DSR · 탐색 세대'."""
    r = np.asarray(returns, float)
    pbo = cscv_pbo(r, blocks)
    eff = effective_trials(r, threshold)
    dsr = deflated_sharpe(r[:, chosen], _metric(r, "sharpe"), eff)
    return (f"PBO {pbo['pbo']:.0%}(표본 밖 백분위 중앙 {pbo['median_oos_percentile']:.0%}, 조합 {pbo['splits']}) · "
            f"유효 시행 {eff}/{r.shape[1]} · DSR {dsr['dsr']:.2f} · 같은 창 탐색 {generation}세대")
