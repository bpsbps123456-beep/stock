"""사전 등록한 다섯 후보의 원형과 소형 격자."""
from itertools import product


IDS = {
    "r1": "soxs-r1-red-run", "u4": "soxs-u4-red-run", "j1": "soxs-j1-ema-flip",
    "flip": "soxs-ema60flip-four-red", "dead": "soxs-ema-deadcross-four",
}
RULES = {
    "r1": "SOXL 뉴욕 00:00 기준 40분봉 정확히 두 번째 음봉 마감과 SOXX 마지막 확정 정규 일봉 종가 < EMA20. 한국 주문창에 SOXS 진입, 손절·목표 ±5% 또는 C1.",
    "u4": "SOXL 20:00 ET 세션 기준 40분봉 정확히 네 번째 음봉 마감. 한국 주문창에 SOXS 진입, C0.",
    "j1": "SOXX 20:00 ET 기준 30분봉 정확히 한 음봉 뒤 진행봉의 5분봉 종가가 직전 30분봉 저가를 처음 하향 돌파. 마지막 완성 30분봉에서 EMA60의 3봉 차가 음수이고 직전 6봉 안 양수. 한국 주문창에 SOXS 진입, 목표 8% 또는 C2.",
    "flip": "SOXL 20:00 ET 기준 40분봉 정확히 네 번째 음봉 마감에 EMA60의 3봉 차가 음수이고 직전 6봉 안 양수. 원형은 시간 제한 없이 SOXS 진입, C0.",
    "dead": "SOXL 20:00 ET 기준 40분봉 정확히 세 음봉 뒤 진행봉의 5분봉 종가가 직전 40분봉 저가를 처음 하향 돌파. 마지막 완성 40분봉까지 20봉 안에 EMA20이 EMA60을 하향 교차. 원형은 시간 제한 없이 SOXS 진입, C0.",
}


def make(size, count, window, cap, target=0.0, stop=0.0, kst=True):
    return dict(size=size, count=count, window=window, cap=cap, target=target, stop=stop, kst=kst)


BASELINE = {
    "r1": make(40, 2, 20, "C1", 0.05, 0.05),
    "u4": make(40, 4, 0, "C0"),
    "j1": make(30, 2, 6, "C2", 0.08),
    "flip": make(40, 4, 6, "C0", kst=False),
    "dead": make(40, 4, 20, "C0", kst=False),
}


def configs(candidate):
    caps = ("C0", "C1", "K2355")
    if candidate == "r1":
        return [make(40, k, w, "C1", b, b) for k, w, b in product((1, 2, 3), (15, 20, 25), (.04, .05, .06))]
    if candidate == "u4":
        return [make(s, k, 0, c) for s, k, c in product((35, 40, 45), (3, 4, 5), caps)]
    if candidate == "j1":
        return [make(30, k, w, c, b) for k, w, b, c in product((2, 3), (3, 6, 9), (.06, .08, .10), ("C1", "C2"))]
    windows = (3, 6, 9) if candidate == "flip" else (10, 20, 30)
    return [make(40, k, w, c) for k, w, c in product((3, 4, 5), windows, caps)]
