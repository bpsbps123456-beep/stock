"""Offline comparison with CSS tabs and day-end curves. Rebuild after run.py."""

from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
COLORS = ["#086e65", "#5954b2", "#bc541f", "#467eac"]
STYLES = """
:root{color:#192c3b;background:#f3f5f7;font:16px/1.56 system-ui,'Malgun Gothic',sans-serif;word-break:keep-all}
body{max-width:1050px;margin:3% auto;padding:0 3% 42px}h1{font-size:clamp(24px,4vw,36px);letter-spacing:-.04em;margin:6px 0}
h2{margin:0 0 .45em;letter-spacing:-.03em;font-size:22px}p,small{color:#496070}p{margin:8px 0 18px}
header{margin-bottom:22px}header b{color:#086e65;font-size:13px;letter-spacing:.07em}
main{display:flex;flex-wrap:wrap;gap:7px}input{position:absolute;opacity:0}
label{border:1px solid #ccd6db;padding:9px 15px;border-radius:24px;cursor:pointer;font-size:14px;background:#fff}
input:checked+label{background:#172f40;color:white;border-color:#172f40}input:focus-visible+label{outline:3px solid #cb662e}
section{display:none;order:1;width:100%;margin-top:12px;border-radius:16px;background:white;padding:3%;box-sizing:border-box}
input:checked+label+section{display:block}
svg{width:100%;display:block;margin:10px 0 1px;font-size:15px;fill:#51697a}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:10px 9px;text-align:right;border-bottom:1px solid #e3e9ed}td:first-child,th:first-child{text-align:left}
th{color:#496070;font-weight:500}tbody tr:first-child{font-weight:700;background:#eaf6f3}tr:hover{background:#f1f4fc}
span{font-weight:700;font-size:14px;margin-right:14px;display:inline-block}div{overflow:auto;margin:18px 0}
a{color:#086e65}footer{font-size:14px;margin-top:18px;color:#496070}small{display:block;font-size:13px}
"""


def chart(g, keys, names):
    ret = np.vstack((np.zeros(len(keys)), (1 + g[keys]).cumprod().values - 1)) * 100
    step = 5 if np.ptp(ret) < 50 else (10 if np.ptp(ret) < 95 else 25)
    lo, hi = np.floor(ret.min() / step) * step, np.ceil(ret.max() / step) * step
    x = np.linspace(67, 918, len(ret))

    def y(v):
        return 18 + (hi - v) * 263 / (hi - lo)

    svg = ['<svg viewBox="0 0 936 322" role="img" aria-label="4분기 일별 누적수익률">']
    for val in np.arange(lo, hi + 1, step):
        color = "#a0b4be" if val == 0 else "#e5ebef"
        svg.append(
            f'<path d="M67 {y(val)}H918" stroke="{color}"/><text x="56" y="{y(val) + 5}" text-anchor="end">{val:.0f}%</text>'
        )
    for i in (1, 11, 22, 33, 44, len(g)):
        svg.append(
            f'<text x="{x[i]}" y="309" text-anchor="middle">{g.index[i - 1][5:].replace("-", "/")}</text>'
        )
    for j in reversed(range(len(keys))):
        pts = " ".join(f"{a:.1f},{y(b):.1f}" for a, b in zip(x, ret[:, j]))
        svg.append(
            f'<polyline fill="none" stroke="{COLORS[j]}" stroke-linejoin="round" stroke-width="{3.7 if j == 0 else 2.2}" points="{pts}"/>'
        )
    labels = "".join(
        f'<span style="color:{c}">━ {names[k]} {v:+.2f}%</span>'
        for c, k, v in zip(COLORS, keys, ret[-1])
    )
    return labels + "".join(svg) + "</svg>"


def build():
    m = pd.read_csv(HERE / "minute_summary.csv")
    d = pd.read_csv(HERE / "large_summary.csv")
    mic = pd.read_csv(HERE / "minute_daily.csv", index_col=0).loc["2026-10-01":]
    day = pd.read_csv(HERE / "large_daily.csv", index_col=0).loc[lambda x: x.index >= "2026-10-01"]
    names = {
        "15m_70": "Astra 15분",
        "15m_original": "Astra 신호가 기준",
        "60m_70": "Astra 60분",
        "b50": "쉬었다 간다",
        "r1": "R1",
        "day": "오늘도 간다",
        "gap": "속지마",
        "low": "안죽었다",
        "15m_ema": "EMA20 회복",
        "fixed": "3분기 선발",
        "rolling": "두 달 이동 선발",
        "70": "Astra 일봉",
        "desk": "기본 데스크",
        "pair.D.05.main": "하루·3일 결합",
        "rv.A.05.main": "상대거래량",
        "sector.A.05.main": "업종 보정",
        "def_cash": "달러 현금 방어",
        "ema": "EMA20 회복",
        "original": "Astra 신호가 기준",
    }
    page = [
        '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Astra와 기존 전략 비교</title><style>"
        + STYLES
        + "</style><body><header><b>GBRC　 /　 2026. 12. 14</b>",
        "<h1>Astra와 기존 전략의 4분기 수익 비교</h1>미국 10월 1일~12월 11일 · 51거래일 · 거래비용 0% · 모의 계좌</header><main>",
    ]
    for i, (mode, label, title, note) in enumerate(
        [
            (
                "lag1",
                "SOXS · 장외 포함",
                "Astra는 수익 3위, 낙폭은 두 선두보다 작았습니다",
                "기존 다섯 지표와 Astra 15분 기본값을 비교했습니다. 기존 두 선두는 남은 포지션의 평가손익까지 포함했습니다.",
            ),
            (
                "regular",
                "SOXS · 정규장 보호",
                "장외 보호주문이 빠지면 Astra의 최대낙폭이 47%를 넘습니다",
                "진입 시간은 같습니다. 지정가 익절과 손절만 정규장으로 제한하고 반대 신호와 기한 청산은 유지했습니다.",
            ),
            (
                "switch",
                "대형주 · 방어 교체",
                "Astra 방어와 달러 현금 방어의 차이는 0.03%p입니다",
                "SOXX 100일선 위에서는 모두 같은 TIME 주간 전략을 따릅니다. 아래에서만 방어 바구니를 바꿨습니다.",
            ),
            (
                "always",
                "대형주 · 상시 적용",
                "매일 Astra로 선발해도 거래량 전략이 앞섭니다",
                "같은 503종목에서 선발한 독립 계좌입니다. 종목마다 같은 날 청산한 돈은 다음 개장부터 씁니다.",
            ),
        ]
    ):
        daily = i >= 2
        if daily:
            g = day[day["mode"] == mode]
            z = d[d["mode"] == mode].set_index(["rule", "period"])
            keys = ["70", "pair.D.05.main", "rv.A.05.main", "sector.A.05.main"]
            if mode == "switch":
                keys += ["desk", "def_cash"]
            keys += ["ema", "original", "fixed", "rolling"]
            ordered = ["70", "pair.D.05.main", "desk", "def_cash"] if mode == "switch" else keys[:4]
            fields = ["Q3", "Q4", "Nov+", "Dec", "H2"]
            cols = ["ret", "dd", "fee10", "fee25"]
            subtitle = "원화 · 7월부터 이어진 계좌 · 정규장 종가 기준 최대낙폭"
        else:
            g = mic.filter(like="SOXS_" + mode + "_").rename(
                columns=lambda k: k.removeprefix("SOXS_" + mode + "_")
            )
            z = m[(m.sym == "SOXS") & (m["case"] == mode)].set_index(["rule", "window"])
            keys = [
                "15m_70",
                "b50",
                "r1",
                "day",
                "gap",
                "low",
                "15m_original",
                "60m_70",
                "15m_ema",
                "fixed",
                "rolling",
            ]
            ordered = keys[:4]
            fields = ["q3", "q4", "nov", "m12", "h2"]
            cols = ["cum", "mdd", "cost10", "cost25"]
            subtitle = (
                "달러 · 한국 08~24시 진입 · 1분 지연 · 보유 중 1분 종가와 청산가 기준 최대낙폭"
            )
        page.append(
            f'<input type="radio" id="t{i}" name="tab" {"checked" if not i else ""}><label for="t{i}">{label}</label><section><h2>{title}</h2><small>{subtitle}</small><p>{note}</p>'
        )
        for k in ordered:
            assert abs((1 + g[k]).prod() - 1 - z.loc[(k, fields[1]), cols[0]]) < 1e-7
        page.append(chart(g, ordered, names))
        page.append(
            "<div><table><thead><tr><th>전략</th><th>3분기</th><th>4분기</th><th>4분기 낙폭</th><th>11월부터</th><th>12월</th><th>7월부터</th><th>편도 0.1%</th><th>편도 0.25%</th></tr></thead><tbody>"
        )
        for k in keys:
            vals = [z.loc[(k, f), cols[0]] if (k, f) in z.index else np.nan for f in fields]
            q = z.loc[(k, fields[1])]
            vals.insert(2, q[cols[1]])
            vals.extend(q[cols[2:]])
            page.append(
                "<tr><td>"
                + names[k]
                + "</td>"
                + "".join(f"<td>{v:+.2%}</td>" if np.isfinite(v) else "<td>—</td>" for v in vals)
                + "</tr>"
            )
        page.append(
            "</tbody></table></div><small>오른쪽 두 열은 4분기 편도 비용 민감도입니다. 3분기 선발과 두 달 이동 선발은 10월부터 평가합니다. 신호가 기준은 손절·목표가를 확정 봉 종가에서 계산합니다.</small></section>"
        )
    page.append(
        '</main><footer>SOXS는 각 구간 안에 새로 진입한 거래를 집계해 월별 수익을 곱한 값과 분기 수익이 다를 수 있습니다. 그래프는 미국 동부 시각으로 SOXS는 20시, 대형주는 정규장 종가에 평가했습니다. 장외 주문 체결과 과거 AI 판단은 확인되지 않았습니다. <a href="report.md">계산 조건과 검증</a></footer></body></html>'
    )
    (HERE / "compare.html").write_bytes("\n".join(page).encode())


if __name__ == "__main__":
    build()
