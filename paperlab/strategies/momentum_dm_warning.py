"""Daniel–Moskowitz 예보가 음수인 달에 위험 예산을 줄이는 변형."""
from .momentum_vol_target import scaled_reference, scaled_weights

PARAMS = {"asset": "MTUM", "target": 0.15, "min_days": 15, "warning_scale": 0.5}
NEIGHBORS = [{"target": n} for n in (0.10, 0.12, 0.18, 0.20)]
MIN_HISTORY = 550


def signal(panel, params):
    return scaled_weights(panel,params,True)


def reference_signal(panel, params):
    return scaled_reference(panel,params,True)
