"""Freeze the S&P SmallCap 600 roster from the last Wikipedia revision on or before 2025-12-31.

Same pattern as finviz_rotation_20261119/add_midcaps.py (fixed pre-2026 roster, kept
through actual corporate termination). Output: results/build/roster_sp600.csv.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
ROT = STUDY.parent / "finviz_rotation_20261119"
sys.path.insert(0, str(ROT))
from universe import API, HEADERS  # noqa: E402

RESULTS = STUDY / "results" / "build"
CACHE = STUDY / "cache" / "build"
TITLE = "List of S&P 600 companies"
CUTOFF = "2025-12-31T23:59:59Z"


def plain(text: str) -> str:
    text = re.sub(r'^style="[^"]*"\s*\|\s*', "", text.strip()).lstrip("| ")
    text = re.sub(r"\{\{Anchor\|[^}]*\}\}", "", text)
    text = re.sub(r"\[\[(?:[^\]|]+\|)?([^\]]+)\]\]", r"\1", text)
    return re.sub(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", "", text).strip()


def fetch_revision():
    params = {"action": "query", "prop": "revisions", "titles": TITLE, "rvstart": CUTOFF,
              "rvlimit": 1, "rvslots": "main", "rvprop": "ids|timestamp|content",
              "formatversion": 2, "format": "json"}
    r = requests.get(API, headers=HEADERS, params=params, timeout=40)
    r.raise_for_status()
    rev = r.json()["query"]["pages"][0]["revisions"][0]
    assert rev["timestamp"] < "2026-01-01", rev["timestamp"]
    return rev


def parse(content: str):
    table = content.split('id="constituents"', 1)[1].split("\n|}", 1)[0]
    rows = []
    for para in re.split(r"\n\|-+[^\n]*\n", table)[1:]:
        if para.lstrip().startswith("!"):
            continue
        syms = re.findall(r"\{\{(?:nysesymbol|nasdaqsymbol|bzx link|nyse american symbol|amex)\s*\|\s*([^|}]+)", para, re.I)
        syms += re.findall(r"\{\{#invoke:Stock tickers/[^|]+\|GetURL\|([^|}]+)", para, re.I)
        lines = [ln[1:] for ln in para.split("\n") if ln.startswith("|")]
        if not syms or len(lines) < 7:
            raise ValueError(f"Cannot parse S&P 600 constituent: {para[:200]}")
        cik = re.search(r"\b(\d{7,10})\b", lines[-1]) or re.search(r"CIK=(\d+)", para)
        for sym in syms:
            rows.append(dict(symbol=sym.strip().replace(".", "-"), company=plain(lines[1]),
                             sector=plain(lines[2]), sub_industry=plain(lines[3]),
                             headquarters=plain(lines[4]),
                             cik=str(int(cik.group(1))) if cik else ""))
    return pd.DataFrame(rows)


def freeze():
    RESULTS.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    rev = fetch_revision()
    roster = parse(rev["slots"]["main"]["content"])
    assert 595 <= len(roster) <= 610 and roster.symbol.is_unique, len(roster)
    roster["revision"] = rev["revid"]
    roster["revision_timestamp_utc"] = rev["timestamp"]
    roster.to_csv(CACHE / "roster_raw.csv", index=False)
    meta = {"revision": rev["revid"], "timestamp_utc": rev["timestamp"],
            "url": f"https://en.wikipedia.org/w/index.php?oldid={rev['revid']}",
            "securities": len(roster), "issuers": int(roster.cik.nunique()),
            "missing_cik": roster.loc[roster.cik.eq(""), "symbol"].tolist(),
            "roster": "Fixed pre-2026 S&P 600 membership; retained until actual corporate termination."}
    (RESULTS / "roster_source.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return roster, meta


if __name__ == "__main__":
    r, m = freeze()
    print(json.dumps(m, indent=2))
    print(r.sector.value_counts().to_string())
