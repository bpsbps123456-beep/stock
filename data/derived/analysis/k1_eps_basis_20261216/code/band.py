"""K1 EPS 기준 점검 3단계 — 발표문 속 '주당' 줄에서 숫자를 찾아 ① 야후 발표 EPS와 같은 줄 ② K1 통과 폭(예상 +3~15%)에 드는 줄을 보여 준다.
사람이 읽고 판정하기 위한 보조 출력이다. 실행: py .../code/band.py live_out | live_in | research"""
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PR = HERE / "cache/pr"
EPSLINE = re.compile(r"per (diluted |basic |common |ordinary |ADS|ADR)?.{0,25}(share|unit|ADS)|\bEPS\b|diluted", re.I)
ADJ = re.compile(r"adjusted|non-GAAP|core|operating income per|excluding|comparable|normalized", re.I)


def est_exact(r) -> float:
    return r["y_est"] if pd.isna(r["eps_yahoo"]) or r["eps_yahoo"] <= -99 else (
        r["y_rep"] / (1 + r["eps_yahoo"] / 100) if r["y_est"] > 0 else r["y_est"])


def lines(t: str, lo: float, hi: float):
    for l in t.split("\n"):
        l = re.sub(r"\s+", " ", l).strip()
        if not EPSLINE.search(l) or re.search(r"dividend|par value|repurchas", l, re.I):
            continue
        for m in re.finditer(r"(\(?)\$? ?\|? ?\$? ?(\d{1,3}\.\d{2})\b(?!\d|%| ?billion| ?million)", l):
            v = float(m.group(2)) * (-1 if m.group(1) else 1)
            if lo <= v < hi:
                a = max(0, m.start() - 170)
                yield v, l[a:m.end() + 40]
                break


def main(mode: str) -> None:
    c = pd.read_csv(HERE / "results/candidates.csv")
    k = (c["eps_yahoo"] >= 3) & (c["eps_yahoo"] < 15)
    c = c[(c["set"] == "live") & (k if mode == "live_in" else ~k)] if mode.startswith("live") else c[(c["set"] == "research") & k]
    for _, r in c.iterrows():
        p = PR / f"{r['ticker']}_{r['reaction']}.txt"
        if not p.exists() or pd.isna(r["y_est"]):
            print(f"== {r['ticker']} {r['reaction']} 발표문/예상치 없음")
            continue
        e = est_exact(r)
        lo, hi = (e * 1.03, e * 1.15) if e > 0 else (e + abs(e) * 0.03, e + abs(e) * 0.15)
        hit = list(lines(p.read_text(encoding="utf-8"), round(lo, 2) - 1e-9, round(hi, 2) + 0.004))
        print(f"== {r['ticker']} {r['reaction']} 예상 {e:.3f} 야후발표 {r['y_rep']} ({r['eps_yahoo']}%) 통과폭 {lo:.2f}~{hi:.2f} · 해당 줄 {len(hit)}")
        for v, l in hit[:3]:
            print("     ", v, "|", l)


if __name__ == "__main__":
    main(sys.argv[1])
