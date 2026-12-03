"""직전 여섯 달 예측보다 전월 고유 변동성이 낮은 종목의 매수 다리."""
from .twin_residual_momentum import ranked_residuals, reference_residuals

PARAMS = {"fraction": 0.10, "min_days": 15, "forecast_months": 6}
NEIGHBORS = [{"forecast_months": n} for n in (3, 4, 8, 9)]
MIN_HISTORY = 200


def signal(panel, params):
    return ranked_residuals(panel, params, "transitory")


def reference_signal(panel, params):
    return reference_residuals(panel, params, "transitory")
