"""accel2/compare.html: 2일 상대강도 가속(S2 W2) 대표·계열 묶음·EW 누적수익, 2025-03~12와 2026-05~12 두 판. 인라인 SVG."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.dirname(HERE)
F = os.path.dirname(A)
REP = "S2|60m|W2|K3|TOP"
FAM = [f"S2|{b}|W2|K{k}|TOP" for b in ("15m", "40m", "60m", "240m") for k in (1, 3, 5)]


def load(path, a, b):
    r = pd.read_parquet(path)
    r.index = pd.to_datetime(r.index)
    r = r.loc[a:b]
    return {"대표: 60분봉 2일 가속 상위 3": r[REP], "계열 묶음(봉 4 × 보유 수 3 평균)": r[FAM].mean(axis=1),
            "반도체 51종목 고르게(EW)": r["EW"], "SOXX": r["SOXX"]}


PANELS = [
    ("2026년 5/7~12/17 (5~6월은 확인 구간, 7월~ 은 발견 구간)", load(os.path.join(F, "results/engine/config_returns_u51_open.parquet"), "2026-05-07", "2026-12-17"), "2026-07-01"),
    ("2025년 3~12월 (보조 확인)", load(os.path.join(A, "results/main/config_returns_2025_u51_open.parquet"), "2025-03-03", "2025-12-31"), None),
]
COLORS = ["#dc2626", "#f59e0b", "#6b7280", "#9ca3af"]
DASH = ["", "6 3", "", "4 3"]


def panel(title, series, mark):
    W, H, L, T, B, RM = 980, 340, 60, 26, 34, 270
    curves = {k: ((1 + v.fillna(0)).cumprod() - 1) * 100 for k, v in series.items()}
    dates = next(iter(curves.values())).index
    lo = np.floor(min(c.min() for c in curves.values()) / 20) * 20
    hi = np.ceil(max(c.max() for c in curves.values()) / 20) * 20
    x = lambda i: L + (W - L - RM) * i / (len(dates) - 1)
    y = lambda v: T + (H - T - B) * (hi - v) / (hi - lo)
    s = [f'<h2>{title}</h2><svg viewBox="0 0 {W} {H}" width="100%">']
    if mark:
        i0 = int(np.searchsorted(dates, pd.Timestamp(mark)))
        s.append(f'<rect x="{L}" y="{T}" width="{x(i0)-L:.1f}" height="{H-T-B}" fill="#bbf7d0" opacity="0.35"/>')
        s.append(f'<text x="{L+4}" y="{T+14}" font-size="12" fill="#166534">처음 여는 확인 구간</text>')
    for v in np.arange(lo, hi + 1, 20):
        s.append(f'<line x1="{L}" x2="{W-RM}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#e5e7eb"/><text x="{L-6}" y="{y(v)+4:.1f}" font-size="11" text-anchor="end" fill="#6b7280">{v:+.0f}%</text>')
    for i, d in enumerate(dates):
        if i == 0 or dates[i - 1].month != d.month:
            s.append(f'<text x="{x(i):.1f}" y="{H-B+16}" font-size="11" text-anchor="middle" fill="#6b7280">{d.month}월</text>')
    for (k, c), col, dash in zip(curves.items(), COLORS, DASH):
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(c.values))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2" stroke-dasharray="{dash}"/>')
    for j, ((k, c), col) in enumerate(zip(curves.items(), COLORS)):
        yy = T + 14 + j * 34
        s.append(f'<line x1="{W-RM+12}" x2="{W-RM+30}" y1="{yy-4}" y2="{yy-4}" stroke="{col}" stroke-width="3"/><text x="{W-RM+36}" y="{yy}" font-size="11.5">{k}</text>')
        s.append(f'<text x="{W-RM+36}" y="{yy+14}" font-size="11" fill="#6b7280">누적 {c.iloc[-1]:+.1f}%</text>')
    s.append("</svg>")
    return "".join(s), {k: round(float(c.iloc[-1]), 2) for k, c in curves.items()}


body, ends = [], []
for t, sr, m in PANELS:
    h, e = panel(t, sr, m)
    body.append(h)
    ends.append(e)
html = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>2일 상대강도 가속</title>
<style>body{{font-family:'Malgun Gothic',sans-serif;max-width:1000px;margin:20px auto;padding:0 12px;color:#111827}}h1{{font-size:20px}}h2{{font-size:15px;margin-top:22px}}p{{font-size:13.5px;line-height:1.6;color:#374151}}</style>
<h1>반도체 51종목 '2일 상대강도 가속' 상위 3 — 종가에 판단, 다음 날 시가에 사서 하루 보유(비용 0%)</h1>
<p>가속 = 최근 2세션 60분봉 상대강도선 기울기 − 그 앞 2세션 기울기. 3~4일 전에는 다른 반도체보다 약했는데 최근 2일 강해진 종목을 고른다. 입력 ffb8e763b1cd · 28cc0b97d16f.</p>
{''.join(body)}
<p>고른 종목의 평균 베타는 1.10(2026 하반기)~1.35(2025)이고, 초과수익은 종목 간 등락 차이가 큰 날에 몰렸다. 월별로는 2026년 8개월 중 5개월, 2025년 10개월 중 5개월만 이겼다.</p></html>"""
open(os.path.join(A, "compare.html"), "w", encoding="utf-8").write(html)
print(ends)
