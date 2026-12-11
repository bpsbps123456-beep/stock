"""원본 연구의 후보 7개와 계산 전에 고정한 재시험 격자."""
from itertools import product

MINUTE = "soxs_minute_run_20261211"
OPEN = "soxs_breakout_accel_20261211"
REBOUND = "soxs_rebound_accel_20261211"

CANDIDATES = {
    "soxs-three-red-kst-close": {
        "label": "U1", "source": MINUTE,
        "rule": "SOXS 1분 연속 음봉 세 번째 마감 뒤 다음 실행봉 시가 진입. +3% 목표, 손절 없이 KST 자정 청산.",
        "base": {"run": 3, "tp": .03, "deadline": "KEND"},
        "axes": {"run": (2, 3, 4), "tp": (.025, .03, .04)},
        "published": {"H1": (262, -.694), "H2": (330, .673), "Q4": (149, .159)},
    },
    "soxs-three-green-next-close": {
        "label": "U2", "source": MINUTE,
        "rule": "SOXS 2분 연속 양봉 세 번째 마감 뒤 다음 실행 1분봉 시가 진입. +3% 목표, −3% 손절, C1 청산.",
        "base": {"run": 3, "tp": .03, "sl": .03, "deadline": "C1"},
        "axes": {"run": (2, 3, 4), "tp": (.025, .03), "deadline": ("C0", "C1")},
        "published": {"H1": (501, -.689), "H2": (642, .629), "Q4": (312, .729)},
    },
    "soxs-open-reclaim": {
        "label": "시가 회복", "source": OPEN,
        "rule": "정규장 진행 고점 대비 1분 저가 −5% 이후 시가선 이하 종가를 관측하고 처음 시가선 위에 닫힌 다음 1분 시가 진입. 하루 한 번, 당일 종가 경매 청산.",
        "base": {"drop": .05, "shift": 0., "deadline": "close"},
        "axes": {"drop": (.04, .05, .06), "shift": (-.005, 0., .005)},
        "published": {"Q3": (17, .8020358), "Q4": (20, .0807718)},
    },
    "soxs-drop5-rebound4-bracket": {
        "label": "저점 반등", "source": REBOUND,
        "rule": "정규장 진행 고점 대비 1분 저가 −5%를 처음 기록한 봉부터 저점을 추적. 저점 대비 +4% 이상 첫 종가 뒤 다음 1분 시가 진입. 하루 한 번, +5% 목표·−3% 손절·당일 종가 경매 청산.",
        "base": {"drop": .05, "rebound": .04, "tp": .05, "sl": .03, "deadline": "close"},
        "axes": {"drop": (.04, .05, .06), "rebound": (.03, .04), "tp": (.04, .05)},
        "published": {"Q3": (27, .327114), "Q4": (31, .160992)},
    },
    "soxs-minute-b2": {
        "label": "B2", "source": MINUTE,
        "rule": "SOXS 3분 20봉 수익이 −1% 이하에 처음 진입하고, 1분 5봉 중 양봉 3개 이상·2분 20봉 수익 −1% 이하·SOXX 마지막 완료 정규 종가 < EMA20이면 다음 실행 1분봉 시가 진입. +5% 목표, 손절 없이 C1 청산.",
        "base": {"drop": .01, "tp": .05, "deadline": "C1"},
        "axes": {"drop": (.0075, .01, .0125), "tp": (.04, .05), "deadline": ("C0", "C1")},
        "published": {"H1": (13, -.157), "H2": (49, 3.244), "Q4": (28, .615)},
    },
    "soxs-minute-a100": {
        "label": "A100#8", "source": MINUTE,
        "rule": "SOXS 2분 두 번째 음봉 마감 때 1분 음봉 2개 이상 연속·3분 10봉 수익 +1% 이상·SOXX 마지막 완료 정규 종가 ≥ EMA20이면 다음 실행 1분봉 시가 진입. +1% 목표, 손절 없이 C1 청산.",
        "base": {"rise": .01, "tp": .01, "deadline": "C1"},
        "axes": {"rise": (.005, .01, .015), "tp": (.01, .02), "deadline": ("C0", "C1")},
        "published": {"H1": (111, 1.591), "Q3": (34, .245), "Q4": (19, .068)},
    },
    "soxs-minute-pullback-b50": {
        "label": "B50#3", "source": MINUTE,
        "rule": "SOXS 1분 두 번째 음봉 마감 때 2분 5봉 수익 +0.5% 이상·3분 양봉 5개 이상 연속이면 다음 실행 1분봉 시가 진입. +2% 목표, 손절 없이 C1 청산.",
        "base": {"green": 5, "tp": .02, "deadline": "C1"},
        "axes": {"green": (4, 5, 6), "tp": (.015, .02), "deadline": ("C0", "C1")},
        "published": {"H1": (49, -.744), "Q3": (55, 1.832), "Q4": (66, 2.073)},
    },
}


def grid(spec):
    axes = spec["axes"]
    return [spec["base"] | dict(zip(axes, values)) for values in product(*axes.values())]


def atoms(label, params):
    """각 후보의 (방아쇠, 추가 상태, SOXX 문맥)."""
    if label == "U1":
        return (1, ("RUN", "r", params["run"])), [], 0
    if label == "U2":
        return (2, ("RUN", "g", params["run"])), [], 0
    if label == "B2":
        return (3, ("RISE", "d", 20, params["drop"])), [(1, ("CNT", "g", 5, 3)), (2, ("RISE", "d", 20, .01))], 1
    if label == "A100#8":
        return (2, ("RUN", "r", 2)), [(1, ("RUN", "r", 2)), (3, ("RISE", "u", 10, params["rise"]))], 2
    if label == "B50#3":
        return (1, ("RUN", "r", 2)), [(2, ("RISE", "u", 5, .005)), (3, ("RUN", "g", params["green"]))], 0
    raise ValueError(label)

