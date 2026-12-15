"""Render a standalone comparison of the two stop policies and the baseline."""

from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
data = pd.read_csv(HERE / "daily.csv")
series = {
    "SS": ("원본", "#00695c"),
    "SC": ("5분 종가 확인", "#bf530c"),
    "SW": ("30분간 −8%", "#4558a1"),
}
nav = (1 + data[list(series)]).cumprod() * 100
top = int(nav.max().max() // 50 + 1) * 50


def xy(i, v):
    return 86 + 760 * i / len(data), 390 - 270 * (v - 50) / (top - 50)


out = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 480" role="img" aria-labelledby="title desc">',
    '<title id="title">R1 개장 손절 방식별 4분기 모의 자산</title>',
    '<desc id="desc">10월부터 12월 11일까지 시작 자산 100 기준. 개장 손절을 늦춘 두 규칙이 원본에 뒤처졌다.</desc>',
    '<rect width="1100" height="480" fill="#f8fafc"/>',
    '<g fill="#172c42" font-family="sans-serif" font-size="16">',
    '<text x="38" y="45" font-size="25" font-weight="bold">개장 후 30분 · 손절을 늦춘 두 규칙 모두 원본보다 낮았다</text>',
    '<text x="38" y="80">2026.10.01 – 12.11　 |　시작 자산 100　 |　거래일 마지막 5분 종가 평가　 |　비용 0%</text>',
]
for v in range(50, top + 1, 50):
    x, y = xy(0, v)
    out.append(
        f'<path d="M86 {y}H846" stroke="#d7e1ea"/><text x="72" y="{y + 5}" text-anchor="end">{v}</text>'
    )
for i in [0, 10, 20, 30, 40, 50]:
    x, y = xy(i + 1, 50)
    out.append(
        f'<text x="{x}" y="421" text-anchor="middle">{data.session.iloc[i][5:].replace("-", "/")}</text>'
    )
for n, (key, (label, color)) in enumerate(series.items()):
    pts = [xy(i, v) for i, v in enumerate([100] + list(nav[key]))]
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    x, y = pts[-1]
    ty = 156 + 64 * n
    out.append(
        f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{coords}"/><path d="M{x} {y}L879 {ty - 5}" stroke="{color}"/><text x="887" y="{ty}" fill="{color}" font-weight="bold">{label}</text><text x="887" y="{ty + 23}" fill="{color}">{nav[key].iloc[-1]:.2f}</text>'
    )
out.append(
    '<text x="38" y="461" fill="#53657b">세 규칙 모두 야간 손절은 원본 유지 · 12월 14일 사례 제외 · 실제 계좌와 다를 수 있음</text></g></svg>'
)
(HERE / "compare.svg").write_text("\n".join(out) + "\n", encoding="utf-8")
