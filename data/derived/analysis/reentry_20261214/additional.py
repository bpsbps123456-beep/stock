"""Pull a disjoint, dated equity list for a separate daily-volume challenge."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import requests

import pandas as pd

from inputs import HERE, STUDY, CACHE, members, manifest
from fetch_alpaca import keys, Pace, URL

EXTRA = CACHE / "additional"
LIST = STUDY.parent / "earnings_trend/results/wide_universe.csv"
SNAP = EXTRA/"daily.parquet"
LOCK2 = HERE/"additional_manifest.json"


def groups():
    base = members()
    wide = pd.read_csv(LIST,encoding="utf-8-sig").set_index("ticker").sector
    others = wide[~wide.index.isin(base.index)].fillna("분류 없음").sort_index()
    assert wide.index.is_unique and len(wide) == 1726 and len(others) == 1613
    return base,others


def fetch(names, head, pace):
    params = dict(symbols=",".join(names), timeframe="1Day", start="2025-01-01",
                  end="2026-12-12", limit=10000, adjustment="split", feed="sip",sort="asc")
    rows = []
    while True:
        for attempt in range(7):
            pace.wait()
            try:
                r = requests.get(URL,headers=head,params=params,timeout=50)
                if r.ok:
                    break
                if r.status_code < 500 and r.status_code != 429:
                    r.raise_for_status()
            except (requests.Timeout,requests.ConnectionError):
                pass
            time.sleep(2+3*attempt)
        else:
            raise RuntimeError("요청 실패",names[0])
        data = r.json()
        for sym, chunk in (data["bars"] or {}).items():
            rows.extend((sym,x["t"][:10],x["o"],x["h"],x["l"],x["c"],x["v"]) for x in chunk)
        if not data.get("next_page_token"):
            break
        params["page_token"] = data["next_page_token"]
    d = pd.DataFrame(rows,columns=["sym","date","o","h","l","c","volume"])
    assert set(d.sym).issubset(names)
    return d


def check_inputs():
    m = manifest.verify(LOCK2,EXTRA)
    assert manifest.sha12(m) == "32557686eab5"
    assert (EXTRA/LIST.name).read_bytes() == LIST.read_bytes().replace(b"\r\n",b"\n")
    print("추가 입력 검증",manifest.sha12(m), flush=True)
    return manifest.sha12(m)


def prepare():
    if SNAP.is_file() and LOCK2.is_file():
        check_inputs()
        return
    base, others = groups()
    syms = sorted([*base.index,*others.index])
    head, pace = keys(),Pace(2.3)
    EXTRA.mkdir(exist_ok=True,parents=True)
    chunks = [syms[i:i+80] for i in range(0,len(syms),80)]
    with ThreadPoolExecutor(4) as jobs:
        work = {jobs.submit(fetch,b,head,pace):i for i,b in enumerate(chunks)}
        parts = {}
        for i,job in enumerate(as_completed(work),1):
            piece = job.result()
            parts[work[job]] = piece
            if i % 5 == 0 or i==len(work):
                print("일봉 묶음",i,len(work),flush=True)
    d = pd.concat([parts[k] for k in sorted(parts)],ignore_index=True)
    d["date"] = pd.to_datetime(d.date)
    assert not d.duplicated(["sym","date"]).any()
    d = d.sort_values(["sym","date"]).reset_index(drop=True)
    d.to_parquet(SNAP,index=False)
    (EXTRA/LIST.name).write_bytes(LIST.read_bytes().replace(b"\r\n",b"\n"))
    print("일봉 수",len(d),d.sym.nunique(),d.date.min(),d.date.max(),flush=True)
    if not LOCK2.exists():
        prior = manifest.ROOT
        try:
            manifest.ROOT=EXTRA
            manifest.write(LOCK2,[SNAP,EXTRA/LIST.name],provider="Alpaca SIP 1Day split · Oct 29 frozen universe (LF)")
        finally:
            manifest.ROOT=prior
    check_inputs()


if __name__ == "__main__":
    prepare()
