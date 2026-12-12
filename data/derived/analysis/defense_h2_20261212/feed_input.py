"""Independent volume check. Cache provider responses outside OneDrive."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
from threading import local, Lock
import time
from urllib.parse import quote

import pandas as pd
import requests

from engine import HERE, Panel
from gbrc import manifest

SOURCE = HERE.parent/"finviz_smallcap_20261208/cache/build/daily_prices.parquet"
LOCK = HERE/"feed_manifest.json"
TEMP = Path(tempfile.gettempdir())/"gbrc_defense_h2_20261212"/"comparison"


class Tail:
    def __init__(self):
        self.pace = Lock()
        self.next = 0
        self.local = local()

    def __call__(self, name):
        path = TEMP/(name+".json")
        if path.exists():
            return json.loads(path.read_text())
        if not hasattr(self.local, "web"):
            self.local.web = requests.Session()
        url = "https://query1.finance.yahoo.com/v8/finance/chart/"+quote(name)
        params = dict(period1=int(pd.Timestamp("2026-12-07", tz="UTC").timestamp()),
                      period2=int(pd.Timestamp("2026-12-12", tz="UTC").timestamp()),
                      interval="1d", events="splits")
        for retry in range(4):
            with self.pace:
                time.sleep(max(0., self.next-time.monotonic()))
                self.next = time.monotonic()+.53
            try:
                resp = self.local.web.get(url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
                if resp.status_code == 404:
                    return {}
                if resp.status_code == 429:
                    with self.pace:
                        self.next = max(self.next, time.monotonic()+30)
                    continue
                resp.raise_for_status()
                v = resp.json()["chart"]["result"][0]
                times = pd.to_datetime(v["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
                data = dict(zip(times.strftime("%Y-%m-%d"), v["indicators"]["quote"][0]["volume"]))
                path.write_text(json.dumps(data), encoding="utf-8")
                return data
            except (requests.RequestException, KeyError, ValueError, IndexError, TypeError):
                time.sleep(2**retry)
        return {}


def gather():
    if LOCK.exists():
        print("verified", manifest.sha12(manifest.verify(LOCK)))
        return
    p = Panel()
    TEMP.mkdir(exist_ok=True, parents=True)
    df = pd.read_parquet(SOURCE, columns=["date", "symbol", "volume", "feed"])
    names = p.roster.index[p.large]
    df = df[df.symbol.isin(names) & (df.date >= "2026-01-02")].copy()
    df["date"] = df.date.dt.strftime("%Y-%m-%d")
    vol = df.pivot(index="date", columns="symbol", values="volume").reindex(index=p.days, columns=names)
    source = df.drop_duplicates("symbol").set_index("symbol").feed.reindex(names)
    active = [t for t in names if pd.notna(p.cl[-1, p.id[t]])]
    print(len(active), source.value_counts().to_dict(), flush=True)
    missing, revisions = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j, (name, data) in enumerate(zip(active, pool.map(Tail(), active))):
            if j and j % 100 == 0:
                print(j, "missing", len(missing), flush=True)
            if data.get("2026-12-07") != vol.at["2026-12-07", name]:
                revisions.append(name)
            for day in p.days[-4:]:
                if data.get(day, 0):
                    vol.at[day, name] = data[day]
                else:
                    missing.append((name, day))
    if len(missing) > 20:
        raise ValueError(f"Insufficient coverage ({len(missing)})")
    out = HERE/"other_volume.csv"
    vol.to_csv(out, lineterminator="\n", float_format="%.12g")
    src = HERE/"other_volume_source.json"
    proof = manifest.build([SOURCE], provider="GBRC 12/08 cache and Yahoo chart API US daily volume")
    proof.update(fallback=source[source != "yahoo"].to_dict(), missing=missing, revised_1207=revisions,
                 tail_first="2026-12-08", tail_last="2026-12-11",
                 tail="https://query1.finance.yahoo.com/v8/finance/chart/")
    src.write_text(json.dumps(proof, indent=1)+"\n", encoding="utf-8", newline="\n")
    m = manifest.write(LOCK, [out, src, HERE/"inputs_manifest.json"],
                       provider="Yahoo daily volume, previous GBRC 2026-12-08 research and frozen tail")
    LOCK.write_bytes(LOCK.read_bytes().replace(b"\r\n", b"\n"))
    print(manifest.sha12(m), missing, len(revisions))


if __name__ == "__main__":
    gather()
