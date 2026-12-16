"""K1 EPS 기준 점검 2단계 — 회사 실적 발표문(SEC 8-K 2.02의 Ex.99 계열)을 받아 텍스트로 남긴다.

실행: py .../code/fetch_pr.py live       (실전 가격 조건 통과 84건)
      py .../code/fetch_pr.py research   (2026년 1~9월 연구 K1 102건)
      py .../code/fetch_pr.py extra GAP SIRI ...   (연구 후보 중 K1이 아닌 종목)
출력: cache/pr/<티커>_<반응일>.txt
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from desk import erules as E  # noqa: E402

PR = HERE / "cache" / "pr"
PR.mkdir(parents=True, exist_ok=True)


def text(raw: bytes) -> str:
    s = raw.decode("utf-8", errors="replace")
    s = re.sub(r"(?is)<(script|style|ix:header).*?</\1>", " ", s)
    s = re.sub(r"(?i)</t[dh]>", " | ", s)
    s = re.sub(r"(?i)</(p|div|tr|li|h\d)>|<br\s*/?>", "\n", s)
    s = html.unescape(re.sub(r"<[^>]+>", " ", s)).replace("\xa0", " ").replace("\u200b", "")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"(\| )+", "| ", s)
    return re.sub(r"\n[\s|]*\n+", "\n", s)


def main(argv: list[str]) -> None:
    c = pd.read_csv(HERE / "results/candidates.csv")
    ciks = E.read_state()["ciks"]
    if argv == ["research"]:
        c = c[(c["set"] == "research") & (c["eps_yahoo"] >= 3) & (c["eps_yahoo"] < 15)]
    elif argv[0] == "extra":      # 연구 후보 중 K1이 아닌 종목을 골라 확인: extra GAP SIRI ...
        c = c[(c["set"] == "research") & c["ticker"].isin(argv[1:])]
    else:
        c = c[c["set"] == "live"]
    want = [{"ticker": r["ticker"], "reaction": r["reaction"], "cal_day": r["report_day"]} for _, r in c.iterrows()]
    sec = E.Sec()
    for e in want:
        out = PR / f"{e['ticker']}_{e['reaction']}.txt"
        if out.exists():
            continue
        cik = ciks.get(e["ticker"]) or ciks.get(e["ticker"].replace("-", "."))
        if isinstance(cik, dict):
            cik = cik.get("cik")
        if not cik:
            print(e["ticker"], "CIK 없음")
            continue
        cik = int(cik)
        try:
            rec = sec.json(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")["filings"]["recent"]
        except Exception as exc:
            print(e["ticker"], "SEC", type(exc).__name__)
            continue
        best = None
        for i, form in enumerate(rec["form"]):
            gap = abs((date.fromisoformat(rec["filingDate"][i]) - date.fromisoformat(e["cal_day"])).days)
            if gap <= 4 and ((form == "8-K" and "2.02" in (rec["items"][i] or "")) or form == "6-K"):
                if best is None or gap < best[0]:
                    best = (gap, rec["accessionNumber"][i].replace("-", ""), form)
        if not best:
            print(e["ticker"], "8-K 2.02 없음")
            continue
        base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{best[1]}"
        items = sec.json(base + "/index.json")["directory"]["item"]
        names = [x["name"] for x in items if x["name"].lower().endswith((".htm", ".html"))
                 and not re.search(r"index|^R\d+\.htm", x["name"], re.I)]
        ex = [n for n in names if re.search(r"ex.{0,3}99|exhibit.{0,2}99|99.?1|press|earnings|release", n, re.I)] or names
        parts = []
        for n in ex[:4]:
            time.sleep(E.SEC_GAP_SEC)
            parts.append(f"### {base}/{n}\n" + text(E._get(f"{base}/{n}", E.SEC_HEADERS, timeout=60)))
        out.write_text("\n".join(parts), encoding="utf-8")
        print(e["ticker"], best[2], len(ex), sum(map(len, parts)))


if __name__ == "__main__":
    main(sys.argv[1:] or ["live"])
