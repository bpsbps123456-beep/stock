"""과거 같은 달의 특징을 이용한 그래디언트 부스팅 트리 순위."""
from .seasonal_composite import PARAMS, NEIGHBORS, season_reference, season_weights

MIN_HISTORY = 800


def signal(panel, params):
    return season_weights(panel, params, "boost")


def reference_signal(panel, params):
    return season_reference(panel, params, "boost")
