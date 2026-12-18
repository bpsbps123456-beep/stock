"""zero/compare.html: 그날 봉만 쓴 개장 15분 상대강도의 누적수익(7/1~12/17)과 33거래일 이동 초과수익. 인라인 SVG.
하위 3(대조, 사후)은 signals_main의 O15|M1 오름차순 3종목을 같은 진입(09:45 봉 VWAP)·청산(다음 시가)으로 다시 계산한다."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
Z = os.path.dirname(HERE)
E = os.path.join(Z, "results/engine")
R = pd.read_parquet(os.path.join(E, "config_returns_main.parquet"))
R.index = pd.to_datetime(R.index)
S = pd.read_parquet(os.path.join(E, "signals_main.parquet"))
P = pd.read_parquet(os.path.join(E, "stock_paths.parquet"))

df = S[["O15|M1"]].join(P[["entry_vwap_15", "exit_x2"]]).dropna()
df["ret"] = df["exit_x2"] / df["entry_vwap_15"] - 1
bottom = {}
for d, g in df.groupby(level="date"):
    g = g.reset_index().sort_values(["O15|M1", "ticker"])
    bottom[pd.Timestamp(d)] = g["ret"].head(3).mean()
bottom = pd.Series(bottom).reindex(R.index)

series = {
    "개장 15분 SOXX 대비 상위 3(본 시험)": R["O15|M1|K3|F0|X2"],
    "같은 시각 51종목 고르게(EW)": R["EW|O15|X2"],
    "같은 시각 SOXX": R["SOXX|O15|X2"],
    "개장 15분 하위 3(대조, 사후)": bottom,
    "개장 60분 상위 3(겨울 주문 불가)": R["O60|M1|K3|F0|X2"],
}
a, b = "2026-07-01", "2026-12-17"
curves = {k: ((1 + v.loc[a:b].fillna(0)).cumprod() - 1) * 100 for k, v in series.items()}
back = {k: float(((1 + v.loc["2026-11-02":b]).prod() - 1) * 100) for k, v in series.items()}
assert abs(back["개장 15분 SOXX 대비 상위 3(본 시험)"] - 18.39) < 0.01, back

ex = (R["O15|M1|K3|F0|X2"] - R["EW|O15|X2"]).loc[a:b]
roll = (np.log1p(R["O15|M1|K3|F0|X2"]) - np.log1p(R["EW|O15|X2"])).loc[a:b].rolling(33).sum().mul(100)

COLORS = ["#dc2626", "#6b7280", "#9ca3af", "#16a34a", "#2563eb"]
DASH = ["", "", "4 3", "6 3", "2 3"]
W, H, L, T, B, RM = 980, 400, 60, 20, 36, 260
dates = curves["같은 시각 SOXX"].index
lo = np.floor(min(c.min() for c in curves.values()) / 10) * 10
hi = np.ceil(max(c.max() for c in curves.values()) / 10) * 10
x = lambda i: L + (W - L - RM) * i / (len(dates) - 1)
y = lambda v: T + (H - T - B) * (hi - v) / (hi - lo)
b0 = int(np.searchsorted(dates, pd.Timestamp("2026-11-02")))
svg = [f'<svg viewBox="0 0 {W} {H}" width="100%">',
       f'<rect x="{x(b0):.1f}" y="{T}" width="{x(len(dates)-1)-x(b0):.1f}" height="{H-T-B}" fill="#fde68a" opacity="0.25"/>',
       f'<text x="{x(b0)+4:.1f}" y="{T+14}" font-size="12" fill="#92400e">11/2~12/17 본 판정</text>']
for v in np.arange(lo, hi + 1, 10):
    svg.append(f'<line x1="{L}" x2="{W-RM}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#e5e7eb"/><text x="{L-6}" y="{y(v)+4:.1f}" font-size="11" text-anchor="end" fill="#6b7280">{v:+.0f}%</text>')
for i, d in enumerate(dates):
    if i == 0 or dates[i - 1].month != d.month:
        svg.append(f'<text x="{x(i):.1f}" y="{H-B+16}" font-size="11" text-anchor="middle" fill="#6b7280">{d.month}월</text>')
for (k, c), col, dash in zip(curves.items(), COLORS, DASH):
    pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(c.values))
    svg.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2" stroke-dasharray="{dash}"/>')
for j, ((k, c), col) in enumerate(zip(curves.items(), COLORS)):
    yy = T + 14 + j * 36
    svg.append(f'<line x1="{W-RM+12}" x2="{W-RM+30}" y1="{yy-4}" y2="{yy-4}" stroke="{col}" stroke-width="3"/><text x="{W-RM+36}" y="{yy}" font-size="11.5">{k}</text>')
    svg.append(f'<text x="{W-RM+36}" y="{yy+14}" font-size="11" fill="#6b7280">7/1~ {c.iloc[-1]:+.1f}% · 11/2~ {back[k]:+.1f}%</text>')
svg.append("</svg>")

rv = roll.dropna()
rlo, rhi = np.floor(rv.min() / 10) * 10, np.ceil(rv.max() / 10) * 10
H2 = 220
y2 = lambda v: T + (H2 - T - B) * (rhi - v) / (rhi - rlo)
svg2 = [f'<svg viewBox="0 0 {W} {H2}" width="100%">',
        f'<line x1="{L}" x2="{W-RM}" y1="{y2(0):.1f}" y2="{y2(0):.1f}" stroke="#374151"/>']
for v in np.arange(rlo, rhi + 1, 10):
    svg2.append(f'<text x="{L-6}" y="{y2(v)+4:.1f}" font-size="11" text-anchor="end" fill="#6b7280">{v:+.0f}</text>')
for i, d in enumerate(dates):
    if i == 0 or dates[i - 1].month != d.month:
        svg2.append(f'<text x="{x(i):.1f}" y="{H2-B+16}" font-size="11" text-anchor="middle" fill="#6b7280">{d.month}월</text>')
pts = " ".join(f"{x(dates.get_loc(d)):.1f},{y2(v):.1f}" for d, v in rv.items())
svg2.append(f'<polyline points="{pts}" fill="none" stroke="#dc2626" stroke-width="2"/></svg>')

html = f"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>개장 15분 상대강도(그날 봉만)</title>
<style>body{{font-family:'Malgun Gothic',sans-serif;max-width:1000px;margin:20px auto;padding:0 12px;color:#111827}}h1{{font-size:20px}}h2{{font-size:15px;margin-top:24px}}p{{font-size:13.5px;line-height:1.6;color:#374151}}</style>
<h1>그날 개장 15분 동안 SOXX보다 많이 오른 반도체 3종목을 09:45에 사서 다음 날 시가에 팔면 (비용 0%)</h1>
<p>누적수익. 비교선은 같은 시각에 사고판 값. 12/17 진입분은 그날 종가. 입력 해시 ffb8e763b1cd.</p>
{''.join(svg)}
<h2>본 시험의 EW 대비 33거래일 이동 초과(로그 %p) — 0 위면 그 33일 동안 이김</h2>
{''.join(svg2)}
<p>7/1 이후 33일 창의 {(rv > 0).mean():.0%}만 양수였고, 10월 초 −29에서 12/17 +19까지 올라왔다. 하위 3(대조)도 11~12월에 EW를 이겨, 효과는 상대강도보다 '많이 움직인 종목'에서 나왔다.</p></html>"""
open(os.path.join(Z, "compare.html"), "w", encoding="utf-8").write(html)
print({k: round(v, 2) for k, v in back.items()}, "roll>0 share", round(float((rv > 0).mean()), 3))
