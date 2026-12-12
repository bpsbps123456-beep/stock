"""기존 입력과 12/11까지의 SIP 증분 대조. 신규 원시 봉은 임시 디렉터리에서만 처리."""
from pathlib import Path
import json
import sys
import shutil

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
ROOT = ANALYSIS.parents[2]
CANDS = ANALYSIS / "raw_rescan_20261211/cands"
sys.path[:0] = [str(ROOT), str(ANALYSIS / "alpaca_sip")]
from gbrc import manifest
from fetch_alpaca import ET, URL, keys


def fetch(temp):
    file = temp / "sip.csv"
    if not file.exists():
        start = pd.Timestamp("2026-12-09 20:00", tz=ET)
        end = pd.Timestamp("2026-12-11 19:59", tz=ET)
        query = dict(symbols="SOXS,SOXL,SOXX", timeframe="1Min", start=start.isoformat(),
                     end=end.isoformat(), limit=10000, sort="asc", feed="sip", adjustment="split")
        r = requests.get(URL, params=query, headers=keys(), timeout=60)
        r.raise_for_status()
        page = r.json()
        assert not page.get("next_page_token")
        d = pd.concat([pd.DataFrame(rows).assign(symbol=sym) for sym, rows in page["bars"].items()])
        d = d.rename(columns=dict(t="start", o="open", h="high", l="low", c="close", v="volume", n="trades"))
        d = d[["symbol", "start", "open", "high", "low", "close", "volume", "trades"]].sort_values(["symbol", "start"])
        d = d[(d.symbol != "SOXS") | (pd.to_datetime(d.start, utc=True) >= pd.Timestamp("2026-12-10 20:00", tz=ET))]
        d.to_csv(file, index=False, lineterminator="\n")
    d = pd.read_csv(file, float_precision="round_trip").assign(feed="sip")
    d.start = pd.to_datetime(d.start, utc=True).dt.as_unit("ns")
    assert (d.low.gt(0) & d.low.le(d[["open", "close"]].min(axis=1)) & d.high.ge(d[["open", "close"]].max(axis=1))).all()
    for symbol in ("SOXS", "SOXL", "SOXX"):
        x = d.loc[d.symbol == symbol].drop(columns="symbol")
        assert x.start.is_monotonic_increasing and not x.start.duplicated().any()
        assert x.start.max() >= pd.Timestamp("2026-12-11 19:55", tz=ET)
        x.to_parquet(temp / (symbol + ".parquet"), index=False)
        print(symbol, len(x), x.start.min(), x.start.max())


def prepare(temp):
    fetch(temp)
    # 임시 루트 아래 같은 상대경로로 모아 기존 manifest의 검증과 해시 계산을 그대로 쓴다.
    sources = set()
    for rid in ("soxs-r1-red-run", "soxl-pre-gap3-soxs-0945", "soxs-prev-sma5-open",
                "soxs-minute-pullback-b50"):
        m = manifest.verify(CANDS / rid / "inputs_manifest.json")
        sources.update(f["path"] for f in m["files"])
    paths = [temp / "sip.csv"]
    for rel in sorted(sources):
        p = temp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, p)
        paths.append(p)
    out = HERE / "inputs_manifest.json"
    if out.exists():
        m = manifest.verify(out, temp)
        assert {f["path"] for f in m["files"]} == {p.relative_to(temp).as_posix() for p in paths}
    else:
        old = manifest.ROOT
        try:
            manifest.ROOT = temp
            m = manifest.write(out, paths, provider="Alpaca SIP·BOATS, R1 Yahoo SOXX 일봉, 기존 검증 입력, sip.csv 증분(임시)")
        finally:
            manifest.ROOT = old
    print("입력", manifest.sha12(m))
