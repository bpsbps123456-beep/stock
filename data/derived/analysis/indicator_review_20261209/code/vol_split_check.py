"""경고·대피 이득이 레버리지 배수가 아니라 '변동성'으로 갈리나 — 미리 알 수 있는 전년도 변동성으로 나눈다 (2026-12-10).
시점: 2026 성적은 2025 일 로그수익 표준편차로, 2025 성적(보조)은 2024-06-03~12-31 표준편차로 나눈다(그해가 시작되기 전에 아는 값).
종목: broad_leverage_check.py와 같은 171개(1배 개별주·ETF, 2배·3배 롱, 3배 인버스). 인버스는 따로 본다.
나눔: 변동성 하위·중간·상위 3분위(인버스 제외 롱 종목 안에서). 비용 0%.
결과: results/vol_split_check.txt
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import broad_exitband_nov as B  # noqa: E402
import broad_leverage_check as L  # noqa: E402

d = pd.concat([B.load(), L.load_extra()])
d = d[~d.reset_index().duplicated(["date", "sym"]).to_numpy()]
P = pd.read_csv(os.path.join(B.OUT, "broad_leverage_per_symbol.csv"), encoding="utf-8-sig")
P = P[P.cost == 0].copy()
P["diff"] = (P.rule - P.hold) * 100
vol = {}
for s, x in d.groupby("sym"):
    c = x.sort_index()["Close"].dropna()
    lr = np.log(c).diff()
    vol[(s, "2026 전체")] = lr.loc["2025-01-01":"2025-12-31"].std() * np.sqrt(252)
    vol[(s, "최근 분기 9/1~")] = lr.loc["2025-01-01":"2025-12-31"].std() * np.sqrt(252)
    vol[(s, "2025(보조)")] = lr.loc["2024-06-03":"2024-12-31"].std() * np.sqrt(252) if lr.loc["2024-06-03":"2024-12-31"].count() > 100 else np.nan
P["vol"] = [vol.get((s, w), np.nan) for s, w in zip(P.sym, P.win)]
lines = []
for wn in ["2026 전체", "최근 분기 9/1~", "2025(보조)"]:
    q = P[(P.win == wn) & (P.group != "3배 인버스")].dropna(subset=["vol"]).copy()
    q["t"] = pd.qcut(q.vol, 3, labels=["저변동", "중간", "고변동"])
    rho = q[["vol", "diff"]].corr(method="spearman").iloc[0, 1]
    lines.append(f"== {wn} (롱 {len(q)}개, 전년도 변동성과 '규칙−보유' 순위 상관 {rho:+.2f})")
    for t, g in q.groupby("t", observed=True):
        lev = (g.group.isin(["2배 롱", "3배 롱"])).mean() * 100
        lines.append(f"  {t} (연 변동성 {g.vol.min()*100:.0f}~{g.vol.max()*100:.0f}%, n {len(g)}, 레버리지 {lev:.0f}%): 규칙>보유 {(g.rule > g.hold).mean()*100:.0f}% | 차이 중앙 {g['diff'].median():+.1f}%p 평균 {g['diff'].mean():+.1f}%p | 낙폭 작음 {(g.mdd_rule > g.mdd_hold).mean()*100:.0f}% | 낙폭 중앙 {g.mdd_rule.median()*100:.1f}% 대 {g.mdd_hold.median()*100:.1f}%")
    # 1배만 따로(레버리지 효과를 빼고 변동성만)
    o = q[q.group.isin(["1배 개별주(AI)", "1배 ETF"])].copy()
    o["t1"] = pd.qcut(o.vol, 3, labels=["저변동", "중간", "고변동"])
    for t, g in o.groupby("t1", observed=True):
        lines.append(f"    1배만 {t} (n {len(g)}, {g.vol.min()*100:.0f}~{g.vol.max()*100:.0f}%): 규칙>보유 {(g.rule > g.hold).mean()*100:.0f}% | 차이 중앙 {g['diff'].median():+.1f}%p")
txt = "\n".join(lines)
open(os.path.join(B.OUT, "vol_split_check.txt"), "w", encoding="utf-8").write(txt + "\n")
print(txt)
