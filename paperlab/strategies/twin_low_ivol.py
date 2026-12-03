"""전월 잔차 표준편차가 작은 종목의 매수 다리."""
from .twin_residual_momentum import ranked_residuals, reference_residuals

PARAMS = {"fraction": 0.10, "min_days": 15}
NEIGHBORS = [{"fraction": q} for q in (0.05, 0.08, 0.12, 0.15)]
MIN_HISTORY = 65


def signal(panel, params):
    return ranked_residuals(panel, params, "ivol")


def reference_signal(panel, params):
    return reference_residuals(panel, params, "ivol")
