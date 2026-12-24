"""보고서용 표를 summary.json·add.json에서 만든다(손으로 옮기지 않기 위해). 실행: py tables.py"""
import json
import os
import sys

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
S = json.load(open(os.path.join(RES, "summary.json"), encoding="utf-8"))
A = json.load(open(os.path.join(RES, "add.json"), encoding="utf-8"))
NAME = {"D1_0935": "산 날 23:35(5분 뒤)", "D1_0945": "산 날 23:45", "D1_1000": "산 날 24:00", "D1_1030": "산 날 00:30", "D1_1100": "산 날 01:00",
        "D1_1200": "산 날 02:00", "D1_1400": "산 날 04:00", "D1_CLOSE": "산 날 종가(06:00)", "AH_K08": "다음 날 아침 08:00", "PM_04": "프리장 18:00",
        "PM_06": "프리장 20:00", "PM_08": "프리장 22:00", "PM_09": "프리장 23:00", "D2_OPEN": "**다음 날 시가 23:30(지금)**", "D2_0935": "다음 날 23:35(5분 뒤)",
        "D2_0945": "다음 날 23:45", "D2_1000": "다음 날 24:00", "D2_1030": "다음 날 00:30", "D2_1100": "다음 날 01:00", "D2_CLOSE": "다음 날 종가",
        "H_2": "2세션 보유", "H_3": "3세션 보유", "H_5": "5세션 보유"}


def line(k, z, nm):
    c = [nm] + [f"{z[w]['cum']*100:+.1f} ({z[w]['delta_pp']:+.1f})" for w in ("H2", "N2", "Q3", "Q4")]
    c += [f"{z['H2']['excess_pp']:+.1f} / {z['N2']['excess_pp']:+.1f}", f"{z['H2']['sd']*100:.1f}", "—" if z["H2"]["nw_t"] is None else f"{z['H2']['nw_t']:+.2f} / {z['N2']['nw_t']:+.2f}"]
    return "| " + " | ".join(c) + " |"


def main():
    out = ["| 매도 시각(한국, 표준시) | 7월 이후 | 11월 이후 | 7~9월 | 10/1 이후 | 평균 대비 %p(7월~ / 11월~) | 하루 표준편차 % | 차이의 t(7월~ / 11월~) |", "|---|---|---|---|---|---|---|---|"]
    out += [line(k, S["settings"][k], n) for k, n in NAME.items()]
    out += ["", "| 묶음 | 7월 이후 | 11월 이후 | 7~9월 | 10/1 이후 | 평균 대비 | 표준편차 | t |", "|---|---|---|---|---|---|---|---|"]
    out += [line(k, S["blocks"][k], k) for k in S["blocks"]]
    out += ["", "| 묶음 | 1 | 2 | 3 | 4 | 5 | 6 | 통과 |", "|---|---|---|---|---|---|---|---|"]
    out += [f"| {k} | " + " | ".join("✓" if v[str(i)] else "✗" for i in range(1, 7)) + f" | {v['n_pass']}/6 |" for k, v in S["judge"].items()]
    out += ["", "| 방법 | 7월 이후 | 11월 이후 | 7~9월 | 10/1 이후 |", "|---|---|---|---|---|"]
    for k in A["plans"]["H2"]:
        out.append(f"| {k} | " + " | ".join(f"{A['plans'][w][k]['cum']*100:+.1f}" for w in ("H2", "N2", "Q3", "Q4")) + " |")
    open(os.path.join(RES, "tables.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
