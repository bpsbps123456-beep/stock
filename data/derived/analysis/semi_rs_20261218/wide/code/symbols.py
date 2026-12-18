"""나스닥 확대 연구(5세대) 종목 목록. 결과를 보기 전에 고정한다(BRIEF §2).

- 나스닥 상장: Nasdaq Trader `nasdaqlisted.txt`(2026-12-18 10:01 ET 생성본, inputs/에 보관) 중 ETF=N, 시험 종목=N,
  이름이 워런트·유닛·권리·우선주·채권류가 아닌 것.
- 생존 편향 줄이기: Alpaca 비활성(상장 폐지·티커 변경) 자산 중 거래소 NASDAQ이고 같은 이름 거름을 통과한 것.
  (inputs/alpaca_inactive_nasdaq.json에 받은 그대로 보관)
- 비교용: watchlist.AI_UNIVERSE 미국 상장 115종목(NYSE 포함), 51종목 반도체, 지수 ETF SPY·QQQ·SOXX.
실행: py symbols.py  → inputs/symbols.csv
"""
import json
import os
import re
import sys

import pandas as pd
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.dirname(HERE)
F = os.path.dirname(W)
ROOT = os.path.abspath(os.path.join(F, "../../../.."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(F, "code"))
sys.path.insert(0, os.path.join(ROOT, "data/derived/analysis/alpaca_sip"))
import watchlist  # noqa: E402
from universe import universe  # noqa: E402

BAD = re.compile(r"warrant|\bunits?\b|\brights?\b|preferred|depositary shares,? each representing a 1/|notes due|%|"
                 r"subordinated|debenture|\bsubunit", re.I)
BENCH = ["SPY", "QQQ", "SOXX"]


def ai115():
    out = []
    for big, subs in watchlist.AI_UNIVERSE.items():
        for sub, syms in subs.items():
            out += [s for s in syms if "." not in s]
    return sorted(set(out))


def main():
    d = pd.read_csv(os.path.join(W, "inputs", "nasdaqlisted_20261218.txt"), sep="|", dtype=str)
    d = d[d["Symbol"].notna() & ~d["Symbol"].str.startswith("File Creation")]
    d = d[(d["ETF"] == "N") & (d["Test Issue"] == "N") & ~d["Security Name"].str.contains(BAD)]
    rows = [dict(symbol=r.Symbol, src="nasdaq_active", name=r["Security Name"], cat=r["Market Category"],
                 fin=r["Financial Status"]) for _, r in d.iterrows()]
    ip = os.path.join(W, "inputs", "alpaca_inactive_nasdaq.json")
    if not os.path.exists(ip):
        import fetch_alpaca as fa
        r = requests.get("https://paper-api.alpaca.markets/v2/assets", headers=fa.keys(),
                         params={"status": "inactive", "asset_class": "us_equity", "exchange": "NASDAQ"}, timeout=60)
        r.raise_for_status()
        js = sorted(r.json(), key=lambda a: a["symbol"])
        for a in js:   # 계정에 묶인 값은 빼고 남긴다
            for k in ("id", "maintenance_margin_requirement", "margin_requirement_long", "margin_requirement_short",
                      "easy_to_borrow", "borrow_status", "shortable", "marginable", "fractionable"):
                a.pop(k, None)
        json.dump(js, open(ip, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    act = {r["symbol"] for r in rows}
    for a in json.load(open(ip, encoding="utf-8")):
        s, nm = a["symbol"], a.get("name") or ""
        if s in act or "." in s or "/" in s or BAD.search(nm) or not re.fullmatch(r"[A-Z]{1,5}", s):
            continue
        rows.append(dict(symbol=s, src="nasdaq_inactive", name=nm, cat="", fin=""))
    have = {r["symbol"] for r in rows}
    for s in ai115():
        if s not in have:
            rows.append(dict(symbol=s, src="ai115_other_exchange", name="", cat="", fin=""))
    for s in BENCH:
        rows.append(dict(symbol=s, src="bench", name="", cat="", fin=""))
    out = pd.DataFrame(rows).drop_duplicates("symbol").sort_values("symbol")
    out["ai115"] = out["symbol"].isin(ai115())
    out["semi51"] = out["symbol"].isin(universe())
    out.to_csv(os.path.join(W, "inputs", "symbols.csv"), index=False)
    print(out["src"].value_counts().to_dict(), "ai115", int(out.ai115.sum()), "semi51", int(out.semi51.sum()))


if __name__ == "__main__":
    main()
