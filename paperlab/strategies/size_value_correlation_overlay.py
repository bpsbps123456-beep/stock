"""Ge 제2검정. 미국 규모·스타일 수익의 평균 상관을 이용한 노출 조정."""
from .industry_phase_overlay import MIN_HISTORY, NEIGHBORS, overlay, overlay_reference

PARAMS = {"asset":"MTUM", "window":63, "history":12, "scale":0.5, "target":0.15,
          "styles":["IVE","IVW","IJJ","IJK","IJS","IJT"]}


def signal(panel, params):
    return overlay(panel,params,False)


def reference_signal(panel, params):
    return overlay_reference(panel,params,False)
