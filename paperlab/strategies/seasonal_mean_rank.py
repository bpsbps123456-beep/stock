"""과거 같은 달의 특징을 이용한 동일 달 평균수익 순위."""
from .seasonal_composite import PARAMS, NEIGHBORS, season_reference, season_weights

MIN_HISTORY = 560


def signal(panel, params):
    return season_weights(panel, params, "mean")


def reference_signal(panel, params):
    return season_reference(panel, params, "mean")
