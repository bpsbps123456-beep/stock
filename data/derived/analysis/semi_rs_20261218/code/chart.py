"""비교 차트(compare.html): 7/1~12/17 누적수익 선 6개 + 반도체 상승일·하락일 초과수익 막대. 외부 라이브러리 없이 인라인 SVG.
META(이동 선택)는 config_returns에서 BRIEF 규칙(진입일 d의 점수 창 = d−M−1…d−2, 동점은 사전순)으로 다시 계산하고 summary.json과 맞춘다."""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.dirname(HERE)
R = pd.read_parquet(os.path.join(F, "results/engine/config_returns_u51_open.parquet"))
R.index = pd.to_datetime(R.index)
TOP = sorted(c for c in R.columns if c.endswith("|K3|TOP"))


def meta(m):
    log = np.log1p(R[TOP])
    out = pd.Series(0.0, index=R.index)
    for i in range(m + 1, len(R)):
        score = log.iloc[i - m - 1:i - 1].sum()           # 진입일 i−M−1 … i−2
        best = score[score == score.max()].index.min()
        out.iloc[i] = R[best].iloc[i]
    return out


def cum(s, a="2026-07-01", b="2026-12-17"):
    x = s.loc[a:b]
    return (1 + x).cumprod() - 1


series = {
    "반도체 51종목 고르게(EW)": R["EW"],
    "SOXX": R["SOXX"],
    "매일 이동 선택 M=20(본 시험)": meta(20),
    "매일 이동 선택 M=10(민감도)": meta(10),
    "7~10월 1위 고정 S9 15분 20일 1종목": R["S9|15m|W20|K1|TOP"],
    "반등 힘: 상승 포착률 15분 3일 상위 3": R["S3|15m|W3|K3|TOP"],
}
summary = json.load(open(os.path.join(F, "results/analysis/summary.json"), encoding="utf-8"))
back = {k: float(((1 + v.loc["2026-11-02":"2026-12-17"]).prod() - 1) * 100) for k, v in series.items()}
assert abs(back["매일 이동 선택 M=20(본 시험)"] - (-35.07)) < 0.01, back
assert abs(back["매일 이동 선택 M=10(민감도)"] - 26.34) < 0.01, back

COLORS = ["#6b7280", "#9ca3af", "#dc2626", "#f59e0b", "#2563eb", "#7c3aed"]
DASH = ["", "4 3", "", "6 3", "", ""]
W, H, L, T, B, RM = 980, 430, 60, 20, 40, 250
curves = {k: cum(v) * 100 for k, v in series.items()}
dates = curves["SOXX"].index
lo = min(c.min() for c in curves.values())
hi = max(c.max() for c in curves.values())
lo, hi = np.floor(lo / 10) * 10, np.ceil(hi / 10) * 10


def x(i):
    return L + (W - L - RM) * i / (len(dates) - 1)


def y(v):
    return T + (H - T - B) * (hi - v) / (hi - lo)


svg = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="누적수익 비교">']
b0 = dates.get_loc(dates[dates >= "2026-11-02"][0])
svg.append(f'<rect x="{x(b0):.1f}" y="{T}" width="{x(len(dates)-1)-x(b0):.1f}" height="{H-T-B}" fill="#fde68a" opacity="0.25"/>')
svg.append(f'<text x="{x(b0)+4:.1f}" y="{T+14}" font-size="12" fill="#92400e">11/2~12/17 본 판정</text>')
for v in np.arange(lo, hi + 1, 10):
    svg.append(f'<line x1="{L}" x2="{W-RM}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#e5e7eb"/>')
    svg.append(f'<text x="{L-6}" y="{y(v)+4:.1f}" font-size="11" text-anchor="end" fill="#6b7280">{v:+.0f}%</text>')
for i, d in enumerate(dates):
    if d.day <= 7 and (i == 0 or dates[i - 1].month != d.month):
        svg.append(f'<text x="{x(i):.1f}" y="{H-B+16}" font-size="11" text-anchor="middle" fill="#6b7280">{d.month}월</text>')
for (k, c), col, dash in zip(curves.items(), COLORS, DASH):
    pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(c.values))
    svg.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2" stroke-dasharray="{dash}"/>')
for j, ((k, c), col) in enumerate(zip(curves.items(), COLORS)):
    yy = T + 14 + j * 34
    svg.append(f'<line x1="{W-RM+12}" x2="{W-RM+30}" y1="{yy-4}" y2="{yy-4}" stroke="{col}" stroke-width="3"/>')
    svg.append(f'<text x="{W-RM+36}" y="{yy}" font-size="11.5" fill="#111827">{k}</text>')
    svg.append(f'<text x="{W-RM+36}" y="{yy+14}" font-size="11" fill="#6b7280">7/1~ {c.iloc[-1]:+.1f}% · 11/2~ {back[k]:+.1f}%</text>')
svg.append("</svg>")

diag = json.load(open(os.path.join(F, "results/diag/diag.json"), encoding="utf-8"))["Q2_conditional"]["ports"]
bars = [("상승 포착률 상위 3", "S3|15m|W3|K3|TOP"), ("자기 저점 반등 상위 3", "S6|60m|W5|K3|TOP"), ("상대수익 3일 상위 3", "S0|na|W3|K3|TOP")]
bw, bh = 980, 260
bsvg = [f'<svg viewBox="0 0 {bw} {bh}" width="100%" role="img" aria-label="상승일·하락일 초과수익">']
zero = 100


def by(v):
    return zero - v * 36


bsvg.append(f'<line x1="40" x2="{bw-20}" y1="{zero}" y2="{zero}" stroke="#9ca3af"/>')
for gi, (name, key) in enumerate(bars):
    for pi, per in enumerate(["front", "back"]):
        for si, side in enumerate(["up", "down"]):
            v = diag[key][per][side]["mean"] * 100
            bx = 60 + gi * 310 + pi * 140 + si * 52
            col = "#16a34a" if side == "up" else "#dc2626"
            top, hgt = (by(v), zero - by(v)) if v >= 0 else (zero, by(v) - zero)
            bsvg.append(f'<rect x="{bx}" y="{top:.1f}" width="44" height="{max(hgt,1):.1f}" fill="{col}" opacity="{0.55 if per=="front" else 0.95}"/>')
            bsvg.append(f'<text x="{bx+22}" y="{(top-4) if v>=0 else (top+hgt+13):.1f}" font-size="11" text-anchor="middle">{v:+.2f}</text>')
        bsvg.append(f'<text x="{60+gi*310+pi*140+48}" y="{bh-22}" font-size="11" text-anchor="middle" fill="#6b7280">{"7~10월" if per=="front" else "11~12월"}</text>')
    bsvg.append(f'<text x="{60+gi*310+118}" y="{bh-6}" font-size="12.5" text-anchor="middle" fill="#111827">{name}</text>')
bsvg.append("</svg>")

html = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>반도체 상대강도·반등 힘 — 매일 고르기</title>
<style>body{{font-family:'Malgun Gothic',sans-serif;max-width:1000px;margin:20px auto;color:#111827;padding:0 12px}}h1{{font-size:20px}}h2{{font-size:16px;margin-top:28px}}p{{font-size:13.5px;line-height:1.6;color:#374151}}</style>
<h1>반도체 51종목 안에서 '상방 힘이 센 종목'을 매일 사면? (비용 0%, 다음 날 시가 매매)</h1>
<p>누적수익. 노란 칸이 본 판정 구간(11/2~12/17). 12/17 진입분은 그날 종가에 판다. 입력 해시 ffb8e763b1cd.</p>
{''.join(svg)}
<h2>상승일·하락일 하루 평균 초과수익(%p, 반도체 고르게 대비) — 초록 = 반도체가 오른 날, 빨강 = 내린 날</h2>
{''.join(bsvg)}
<p>상승 포착률 상위 3은 오르는 날 +1.73%p를 더 벌고 내리는 날 −1.65%p를 더 잃었다(11~12월). 반등 힘처럼 보이는 것의 대부분은 베타다(20일 베타와 상관 0.70~0.78).</p>
</html>"""
open(os.path.join(F, "compare.html"), "w", encoding="utf-8").write(html)
print({k: round(v, 2) for k, v in back.items()})
