"""보고서용 표를 results/summary.json에서 만든다(손으로 옮기지 않기 위해). 실행: py tables.py → results/tables.txt"""
import json
import os

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
S = json.load(open(os.path.join(RES, "summary.json"), encoding="utf-8"))
SHAPE = {"S1": "S1 시가 대비", "S2": "S2 전일 대비", "S3": "S3 깨끗한 상승", "S4": "S4 거래량 급증", "S5": "S5 프리장 고점 돌파", "S6": "S6 가속 상위 10 + 모양", "S3x": "S3x 깨끗한 상승 + 첫 봉 양봉(1차 계산)", "S0": "S0 많이 내린 순(대조)"}
EXIT = {"2400": "24:00", "CLOSE": "정규장 종가", "NEXT": "다음 날 시가"}
W = ("H2", "N2", "Q3", "Q4")


def p(x):
    return f"{x * 100:+.1f}"


def main():
    out = ["[묶음 판정: 익절 4개 평균, 손절 없음]", "| 모양 → 파는 시각 | 7월 이후 | 11월 이후 | 7~9월 | 10/1 이후 | 무작위 백분위(7월~ / 11월~) | 초과의 t(7월~ / 11월~) | 기준 1 2 3 4 5 6 | 통과 |", "|---|---|---|---|---|---|---|---|---|"]
    for k, b in S["blocks"].items():
        s, e = k.split("|")
        j = S["judge"][k]
        out.append("| " + " | ".join([f"{SHAPE[s]} → {EXIT[e]}"] + [f"{p(b[w]['cum'])} / {p(b[w]['ew'])}" for w in W] + [f"{b['H2']['rnd_pct']:.0f} / {b['N2']['rnd_pct']:.0f}", f"{b['H2']['nw_t']:+.2f} / {b['N2']['nw_t']:+.2f}",
                   " ".join("✓" if j[str(i)] else "✗" for i in range(1, 7)), f"{j['n_pass']}/6" + ("" if j["judged"] else " (설명용)")]) + " |")
    for s in ("S3", "S4"):
        out += ["", f"[{SHAPE[s]}: 익절 %별, 손절 없음 — 7월 이후 / 11월 이후 / 10월 이후]", "| 익절 | 24:00 | 정규장 종가 | 다음 날 시가 | 24:00 + 손절 2% |", "|---|---|---|---|---|"]
        for t in (0, 1, 2, 3, 5):
            c = [S["settings"][f"{s}|TP{t}|SL0|{e}"] for e in EXIT] + [S["settings"][f"{s}|TP{t}|SL2|2400"]]
            out.append(f"| {'없음' if t == 0 else f'+{t}%'} | " + " | ".join(" / ".join(p(z[w]["cum"]) for w in ("H2", "N2", "Q4")) for z in c) + " |")
    out += ["", "[매수 시각과 스프레드 민감도, 24:00 매도 익절 4개 평균 — 7월 이후 / 11월 이후]", "| 모양 | 09:33 매수 | 09:34 매수(본값) | 09:35 매수 | 편도 0.1% | 편도 0.25% |", "|---|---|---|---|---|---|"]
    for s in ("S3", "S4"):
        b = S["blocks"][f"{s}|2400"]
        out.append(f"| {SHAPE[s]} | " + " | ".join(" / ".join(p(b[w][f]) for w in ("H2", "N2")) for f in ("buy0933", "cum", "buy0935", "cum_s10", "cum_s25")) + " |")
    with open(os.path.join(RES, "tables.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
