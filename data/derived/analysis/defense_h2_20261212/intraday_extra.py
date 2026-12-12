"""First observed trade / valid quote up to but excluding the five-minute boundary.

Strict one-minute misses are retained and counted. Late prints never cross
10:00 ET, which is the midnight KST boundary in winter.
"""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd

from engine import HERE, Panel
from intraday_input import Get, LOCK, TEMP
from gbrc import manifest

EXTRA = HERE / "observations_manifest.json"


def collect():
    if EXTRA.exists():
        print("verified", manifest.sha12(manifest.verify(EXTRA)))
        return
    p = Panel()
    manifest.verify(LOCK)
    # Normalize generated JSON before the second manifest hashes it on Windows.
    if b"\r\n" in LOCK.read_bytes():
        LOCK.write_bytes(LOCK.read_bytes().replace(b"\r\n", b"\n"))
    data = pd.read_csv(HERE / "intraday.csv")
    gaps = data[data.price.isna() | data.bid.isna()].copy()
    api = Get()
    TEMP.mkdir(exist_ok=True, parents=True)

    def job(pair):
        day, f = pair
        file = TEMP / ("extra-"+day+".json")
        if file.exists():
            return json.loads(file.read_text())
        start = pd.Timestamp(day+" 09:30", tz="America/New_York")
        i = p.days.get_loc(day)
        sym = {name: p.symbol_at(p.id[name], i).replace("-", ".") for name in f.ticker.unique()}
        bars = api.fetch(sorted(set(sym.values())), "bars", start, start+pd.Timedelta(minutes=30))
        filled = []
        for row in f.itertuples():
            t = start+pd.Timedelta(minutes=row.delay)
            assert (t+pd.Timedelta(minutes=4)).tz_convert("Asia/Seoul").hour < 24
            k = sym[row.ticker]
            later = [b for b in bars.get(k, []) if 0 <= (pd.Timestamp(b["t"])-t).total_seconds() < 300]
            t_price = later[0]["o"] if later else None
            lag = (pd.Timestamp(later[0]["t"])-t).total_seconds() if later else None
            if not pd.isna(row.price):
                assert t_price == row.price and lag == 0
            q = [None]*3
            if np.isnan(row.bid) and np.isfinite(p.op[i, p.id[row.ticker]]):
                for lo, hi in [(60, 90), (90, 150), (150, 300)]:
                    resp = api.fetch([k], "quotes", t+pd.Timedelta(seconds=lo), t+pd.Timedelta(seconds=hi))
                    for b in resp.get(k, []):
                        seconds = (pd.Timestamp(b["t"]).value-t.value)/1e9
                        if (60 <= seconds < 300 and 0 < b["bp"] <= b["ap"]
                                and min(b["as"], b["bs"]) > 0):
                            q = [b["bp"], b["ap"], round(seconds, 6)]
                            break
                    if q[0] is not None:
                        break
            filled.append([day, row.ticker, row.delay, t_price, lag, *q])
        file.write_text(json.dumps(filled), encoding="utf-8")
        return filled

    with ThreadPoolExecutor(4) as pool:
        items = [item for rows in pool.map(job, gaps.groupby("day")) for item in rows]
    df = pd.DataFrame(items, columns=["day", "ticker", "delay", "later", "trade_lag", "b", "a", "wait"])
    assert len(df) == len(gaps)
    df.to_csv(HERE / "delayed.csv", index=False, lineterminator="\n")
    m = manifest.write(EXTRA, [HERE/"delayed.csv", LOCK], provider="SIP gaps. First later print or quote < 5 minutes.")
    EXTRA.write_bytes(EXTRA.read_bytes().replace(b"\r\n", b"\n"))
    print("extras", len(df), "requests", api.count, manifest.sha12(m))


if __name__ == "__main__":
    collect()
