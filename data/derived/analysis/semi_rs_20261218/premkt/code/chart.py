"""premkt/compare.html: 가속 상위 3을 언제 사나 — 시가·프리장 묶음·프리장 마지막 30분·애프터·10:00 누적, 구간 나누기 막대. 인라인 SVG."""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.dirname(HERE)
SER = [("O|X1", "정규장 시가(지금 방식, 한국 23:30)", "#dc2626", ""),
       ("PM6|X1", "프리장 6개 시각 평균(한국 18~23시)", "#f59e0b", "6 3"),
       ("P09|X1", "프리장 마지막 30분(한국 23:00)", "#2563eb", "2 2"),
       ("A1|X1", "전날 애프터 한국 08:00(체결 미확인)", "#6b7280", "4 3"),
       ("M10|X1", "개장 30분 뒤 10:00(한국 00:00)", "#7c3aed", "8 3")]


def load(year, a, b):
    d = pd.read_csv(os.path.join(A, f"results/main/daily_{year}.csv"), index_col=0, parse_dates=True)
    return d.loc[a:b]


def panel(title, d):
    W, H, L, T, B, RM = 980, 330, 60, 26, 34, 290
    curves = {k: ((1 + d[k].fillna(0)).cumprod() - 1) * 100 for k, *_ in SER}
    dates = d.index
    step = 20 if max(c.max() for c in curves.values()) < 120 else 40
    lo = np.floor(min(c.min() for c in curves.values()) / step) * step
    hi = np.ceil(max(c.max() for c in curves.values()) / step) * step
    x = lambda i: L + (W - L - RM) * i / (len(dates) - 1)
    y = lambda v: T + (H - T - B) * (hi - v) / (hi - lo)
    s = [f'<h2>{title}</h2><svg viewBox="0 0 {W} {H}" width="100%">']
    for v in np.arange(lo, hi + 1, step):
        s.append(f'<line x1="{L}" x2="{W-RM}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#e5e7eb"/><text x="{L-6}" y="{y(v)+4:.1f}" font-size="11" text-anchor="end" fill="#6b7280">{v:+.0f}%</text>')
    for i, dt in enumerate(dates):
        if i == 0 or dates[i - 1].month != dt.month:
            s.append(f'<text x="{x(i):.1f}" y="{H-B+16}" font-size="11" text-anchor="middle" fill="#6b7280">{dt.month}월</text>')
    for (k, lab, col, dash) in SER:
        c = curves[k]
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(c.values))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{2.6 if k == "O|X1" else 1.8}" stroke-dasharray="{dash}"/>')
    for j, (k, lab, col, dash) in enumerate(SER):
        yy = T + 12 + j * 34
        s.append(f'<line x1="{W-RM+12}" x2="{W-RM+30}" y1="{yy-4}" y2="{yy-4}" stroke="{col}" stroke-width="3" stroke-dasharray="{dash}"/><text x="{W-RM+36}" y="{yy}" font-size="11.5">{lab}</text>')
        s.append(f'<text x="{W-RM+36}" y="{yy+14}" font-size="11" fill="#6b7280">누적 {curves[k].iloc[-1]:+.1f}%</text>')
    s.append("</svg>")
    return "".join(s), {k: round(float(curves[k].iloc[-1]), 2) for k, *_ in SER}


def bars():
    seg = json.load(open(os.path.join(A, "results/main/segments.json"), encoding="utf-8"))["2026"]
    names = [("A0->A1", "전날 종가→애프터 08시"), ("A1->P04", "→프리장 시작(밤)"), ("P04->P08", "프리장 앞쪽"),
             ("P08->O", "프리장 뒤쪽→시가"), ("O->M10", "개장 첫 30분"), ("M10->C1", "10:00→종가"), ("C1->O2", "종가→다음 시가")]
    groups = [("full 05-08~12-16", "2026 전체", "#9ca3af"), ("11-02~12-16", "11/2~12/16", "#dc2626")]
    W, H, L, T, B = 980, 300, 60, 20, 60
    vals = [[seg[g]["picks_minus_EW_pp_per_day"][k] for k, _ in names] for g, *_ in groups]
    m = max(0.8, np.ceil(max(abs(v) for row in vals for v in row) * 5) / 5)
    y = lambda v: T + (H - T - B) * (m - v) / (2 * m)
    cw = (W - L - 20) / len(names)
    s = ['<h2>고른 3종목이 51종목 평균보다 더 오르는 시점 (하루 평균 %p, 사후 설명용)</h2>', f'<svg viewBox="0 0 {W} {H}" width="100%">']
    for v in np.linspace(-m, m, 5):
        s.append(f'<line x1="{L}" x2="{W-20}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{"#9ca3af" if abs(v) < 1e-9 else "#e5e7eb"}"/><text x="{L-6}" y="{y(v)+4:.1f}" font-size="11" text-anchor="end" fill="#6b7280">{v:+.1f}</text>')
    for i, (k, lab) in enumerate(names):
        x0 = L + i * cw
        if k == "O->M10":
            s.append(f'<rect x="{x0+4:.1f}" y="{T}" width="{cw-8:.1f}" height="{H-T-B}" fill="#fee2e2" opacity="0.5"/>')
        for j, (row, (g, glab, col)) in enumerate(zip(vals, groups)):
            v = row[i]
            bx = x0 + cw * (0.22 + 0.29 * j)
            s.append(f'<rect x="{bx:.1f}" y="{min(y(v), y(0)):.1f}" width="{cw*0.26:.1f}" height="{abs(y(v)-y(0)):.1f}" fill="{col}"/>')
            s.append(f'<text x="{bx+cw*0.13:.1f}" y="{(y(v)-4) if v >= 0 else (y(v)+12):.1f}" font-size="10.5" text-anchor="middle">{v:+.2f}</text>')
        s.append(f'<text x="{x0+cw/2:.1f}" y="{H-B+18}" font-size="11.5" text-anchor="middle">{lab}</text>')
    for j, (g, glab, col) in enumerate(groups):
        s.append(f'<rect x="{L+10+j*130}" y="{H-22}" width="12" height="12" fill="{col}"/><text x="{L+28+j*130}" y="{H-12}" font-size="11.5">{glab}</text>')
    s.append("</svg>")
    return "".join(s)


p1, e1 = panel("2026년 5/8~12/16 진입 (매도는 모두 이틀째 정규장 시가)", load(2026, "2026-05-08", "2026-12-16"))
p2, e2 = panel("2025년 3/10~12/30 진입 (보조, 프리장 거래가 얇아 대체 비율 32%)", load(2025, "2025-03-10", "2025-12-30"))
html = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>가속 상위 3 — 언제 사나</title>
<style>body{{font-family:'Malgun Gothic',sans-serif;max-width:1000px;margin:20px auto;padding:0 12px;color:#111827}}h1{{font-size:20px}}h2{{font-size:15px;margin-top:22px}}p{{font-size:13.5px;line-height:1.6;color:#374151}}</style>
<h1>반도체 '2일 상대강도 가속' 상위 3 — 프리장에 미리 사면 나은가 (비용 0%)</h1>
<p>종목은 같고(전날 종가 판단 상위 3) 사는 시각만 다르다. 한국 시각은 표준시 기준. 입력 ffb8e763b1cd · 28cc0b97d16f.</p>
{p1}{p2}{bars()}
<p>고른 종목이 평균보다 더 오르는 몫은 개장 첫 30분(붉은 칸)에 몰린다. 프리장 구간은 평균보다 조금씩 처진다. 그래서 프리장에 미리 사면 처지는 구간을 떠안고, 10:00에 사면 오르는 구간을 놓친다.</p></html>"""
open(os.path.join(A, "compare.html"), "w", encoding="utf-8").write(html)
print(e1, e2)
