"""9세대 준비 구간(2026-01~06) Alpaca SIP 봉과 전 구간 일봉. exit/code/fetch_exit.py의 받기 함수를 쓴다. 출력 ../../cache/adapt/*.parquet (Git 제외)
O bars1m_open_h1 : 1분봉 09:30~10:05, 2025-12-08~2026-06-30 / P bars5m_pre_h1 : 5분봉 04:00~09:30, 2026-01-02~06-30 / D bars1d : 일봉(분할 반영), 2025-11-03~2026-12-24, H1+H2 멤버
실행: py fetch_h1.py O P D
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(F, "exit", "code"))
import fetch_exit as X  # noqa: E402

X.OUT = os.path.join(F, "cache", "adapt")


def main(which):
    os.makedirs(X.OUT, exist_ok=True)
    h1 = json.load(open(os.path.join(F, "adapt", "results", "members_h1.json"), encoding="utf-8"))
    h2 = json.load(open(os.path.join(F, "exit", "results", "members_h2.json"), encoding="utf-8"))
    u1 = sorted({m for v in h1.values() for m in v["members"]} | {"QQQ", "SOXX", "SPY"})
    ua = sorted(set(u1) | {m for v in h2.values() for m in v["members"]})
    ds = lambda a, b: [d.date().isoformat() for d in X.CAL.sessions_in_range(a, b)]
    if "O" in which:
        X.run("bars1m_open_h1", [(u1, X.at(d, "09:30"), X.at(d, "10:05")) for d in ds("2025-12-08", "2026-06-30")], "1Min")
    if "P" in which:
        X.run("bars5m_pre_h1", [(u1, X.at(d, "04:00"), X.at(d, "09:29")) for d in ds("2026-01-02", "2026-06-30")], "5Min")
    if "D" in which:
        X.run("bars1d", [(ua[i:i + 25], X.at("2025-11-03", "00:00"), X.at("2026-12-24", "20:00")) for i in range(0, len(ua), 25)], "1Day")


if __name__ == "__main__":
    main(sys.argv[1:])
