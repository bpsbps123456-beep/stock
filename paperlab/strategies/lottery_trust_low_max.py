"""Bradrania·Gao 표 3의 고신뢰 지역·저MAX 매수 다리."""
from .lottery_low_max import MIN_HISTORY, NEIGHBORS, PARAMS, monthly_max_reference, monthly_max_weights


def signal(panel, params):
    return monthly_max_weights(panel, params, True)


def reference_signal(panel, params):
    return monthly_max_reference(panel, params, True)
