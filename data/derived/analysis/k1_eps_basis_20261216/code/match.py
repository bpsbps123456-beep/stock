"""K1 EPS 기준 점검 4단계 — 야후 '발표 EPS'가 회사 조정 EPS인지 GAAP인지 자동 분류(사람 확인 대상을 고른다).

분류: adj = 조정 EPS로만 적힌 숫자 / both = 조정·GAAP 양쪽에 같은 숫자(사람 확인) / gaap_only = 조정 EPS를 안 내는 회사
      GAAP_USED? = 야후 값은 GAAP에만 있고 조정 EPS는 따로 있음(WSM형) / CHECK = 발표문에서 못 찾음 / nofile = 발표문 없음
양성 대조: WSM 2026-11-19는 반드시 'adj'가 아니어야 한다(GAAP 2.38, 조정 2.19).
실행: py .../code/match.py  → results/match.csv
"""
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
PR = HERE / "cache/pr"
EPSLINE = re.compile(r"per .{0,40}(share|unit|ADS)|\bEPS\b|diluted|basic", re.I)
ADJ = re.compile(r"adjusted|non-GAAP|\bcore\b|operating (income|earnings) per|excluding|comparable|normalized|net investment income|FFO", re.I)
ONEOFF = re.compile(r"IEEPA|tariff refund|refunds? of|gain on (the )?(sale|divest|disposal)|one-time|non-?recurring|tax benefit|legal settlement|insurance recover", re.I)
NUM = re.compile(r"(\()?\s?\$?\s?\|?\s?\$?\s?(\()?(\d{1,3}\.\d{2,3})\b(?!\d|\s?%| ?billion| ?million| ?B\b| ?M\b)")


def classify(t: str, rep: float) -> tuple[str, str, int]:
    """야후 값과 같은 숫자마다 '바로 앞 표현'(앞 숫자·문장 경계부터 그 숫자까지)을 보고 조정/GAAP 근거를 나눈다.
    한 줄에 GAAP과 조정이 함께 적힌 경우(WSM)를 줄 단위로 보면 놓치므로 표현 단위로 본다."""
    adj, gaap, other_adj = [], [], False
    prev = ""
    for l in t.split("\n"):
        l = re.sub(r"\s+", " ", l).strip()
        if not l:
            continue
        row = "|" in l
        last = 0
        for m in NUM.finditer(l):
            v = (-1 if m.group(1) or m.group(2) else 1) * float(m.group(3))
            label = l[:l.find("|")] if row and "|" in l and l.find("|") > 3 else l[last:m.start()]
            if len(re.sub(r"[^A-Za-z]", "", label)) < 4:      # 표에서 이름 칸이 윗줄에 있는 경우
                label = prev[-150:] + " " + label
            seg = re.split(r"[;•]|\. (?=[A-Z])", label)[-1] if not row else label
            last = m.end() if not row else last
            if not EPSLINE.search(seg + " " + l[m.end():m.end() + 30]):
                continue
            is_adj = bool(ADJ.search(seg))
            if abs(abs(v) - abs(rep)) < 0.0051:
                (adj if is_adj else gaap).append((seg[-110:] + " → " + m.group(3)).strip())
            elif is_adj:
                other_adj = True
        prev = l if len(l) < 200 else l[-160:]
    one = len(ONEOFF.findall(t))
    if adj and not gaap:
        return "adj", adj[0], one
    if adj and gaap:
        return "both", adj[0] + "  ///  " + gaap[0], one     # GAAP과 조정이 같은 값이거나 표 구조가 애매 → 사람 확인
    if gaap and other_adj:
        return "GAAP_USED?", gaap[0], one                     # 야후 값은 GAAP 줄에만 있고 조정 EPS는 따로 있음(WSM형)
    if gaap:
        return "gaap_only", gaap[0], one
    return "CHECK", "", one


def main() -> None:
    c = pd.read_csv(HERE / "results/candidates.csv")
    c = c[(c["eps_yahoo"] >= 3) & (c["eps_yahoo"] < 15)].copy()
    rows = []
    for _, r in c.iterrows():
        p = PR / f"{r['ticker']}_{r['reaction']}.txt"
        kind, line, one = classify(p.read_text(encoding="utf-8"), r["y_rep"]) if p.exists() else ("nofile", "", 0)
        rows.append({"set": r["set"], "ticker": r["ticker"], "reaction": r["reaction"], "y_est": r["y_est"], "y_rep": r["y_rep"],
                     "eps_yahoo": r["eps_yahoo"], "z_est": r["z_est"], "z_eps": r["z_eps"], "z_surp": r["z_surp"],
                     "kind": kind, "oneoff_words": one, "line": line})
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "results/match.csv", index=False, encoding="utf-8")
    print(df.groupby(["set", "kind"]).size())


if __name__ == "__main__":
    main()
