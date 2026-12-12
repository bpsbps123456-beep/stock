"""For the reconstructed 14 names, did a live bid back the first qualifying minute?"""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import gzip
import json

import pandas as pd
import numpy as np

from market import Market, MINUTES, HERE, manifest
from collect import TEMP, Get
from package import save, write_lock
from exits import limit_price, LEVELS

LOCK = HERE / "limit_manifest.json"


def demand(p):
    # Only use minute highs to locate observations to challenge, never prices for exits.
    rows = []
    for start, end in ((p.nov, p.dec), (p.dec, p.t), (p.late, p.t)):
        weights = p.fresh("old", start)[start]
        allbars = {}
        for i in range(start, end):
            with gzip.open(TEMP / (p.days[i] + ".json.gz"), "rt", encoding="utf8") as f:
                body = json.load(f)["rows"]
            allbars[i] = {p.tickers[j]: np.array(body[p.tickers[j]]) for j in weights}
        for j, w in weights.items():
            symbol = p.tickers[j]
            assert (p.scale[start:end, j] == 1).all()
            for m in MINUTES:
                for k in LEVELS:
                    px = limit_price(p.op[start, j], k, 1.0)
                    found = {}
                    for i, z in allbars.items():
                        bar = z[symbol]
                        idx = np.flatnonzero((bar[:, 0] >= m) & (bar[:, 2] >= px + 0.01 - 1e-9))
                        if len(idx):
                            b = bar[idx[0]]
                            found = dict(
                                day=p.days[i], minute=int(b[0]), high=b[2], close=b[4], volume=b[5]
                            )
                            break
                    rows.append(
                        dict(
                            start=p.days[start],
                            symbol=symbol,
                            delay=m,
                            level=k,
                            basis=p.op[start, j],
                            limit_px=px,
                            **found,
                        )
                    )
    return pd.DataFrame(rows)


def get_minutes(jobs):
    print("Quote minutes", len(jobs), flush=True)
    api = Get()

    def job(x):
        day, symbol, m = x
        path = TEMP / f"b-{day}-{symbol}-{m}.json"
        if path.is_file():
            return json.loads(path.read_text())
        t0 = pd.Timestamp(day + " 09:30", tz="America/New_York") + pd.Timedelta(minutes=m)
        t1 = t0 + pd.Timedelta(seconds=60)
        data = api.fetch([symbol], "quotes", t0, t1)
        quotes = [
            (b["bp"], b["ap"], b["bs"], b["t"])
            for b in data.get(symbol, [])
            if 0 < b["bp"] <= b["ap"] and min(b["as"], b["bs"]) > 0 and t0 <= pd.Timestamp(b["t"]) < t1
        ]
        top = max(quotes, key=lambda y: y[0]) if quotes else [None] * 4
        row = [day, symbol, m, len(quotes), *top]
        path.write_text(json.dumps(row), encoding="utf8")
        return row

    with ThreadPoolExecutor(max_workers=4) as workers:
        obs = list(workers.map(job, jobs))
    print("requests", api.count, flush=True)
    return pd.DataFrame(
        obs, columns=["day", "symbol", "minute", "updates", "max_bid", "ask", "size", "time_utc"]
    )


def freeze():
    if LOCK.exists():
        print("bid evidence", manifest.sha12(manifest.verify(LOCK)))
        return
    p = Market()
    wanted = demand(p)
    jobs = sorted(
        set((z.day, z.symbol, int(z.minute)) for z in wanted.dropna(subset=["minute"]).itertuples())
    )
    proof = get_minutes(jobs)
    joined = wanted.merge(proof, on=["day", "symbol", "minute"], how="left", validate="many_to_one")
    assert len(joined) == 3 * 7 * len(MINUTES) * len(LEVELS)
    save(joined, "limit_proof")
    digest = write_lock(
        LOCK,
        [HERE / "limit_proof.csv", HERE / "inputs_manifest.json"],
        "SIP live quotes within the first qualifying minute only. Counts and best valid bid.",
    )
    print("verified", digest, len(joined), flush=True)


AUDIT = HERE / "bid_manifest.json"


def audit():
    # A standing DAY order can remain active past the first qualifying print.
    # Look for another firm bid later. These checks never improve the sale price.
    manifest.verify(LOCK)
    if AUDIT.exists():
        print("bid challenge", manifest.sha12(manifest.verify(AUDIT)))
        return
    p = Market()
    wanted = pd.read_csv(HERE / "limit_proof.csv")
    jobs, links = set(), []
    for idx, group in wanted[wanted.max_bid < wanted.limit_px].groupby("start"):
        lo = p.days.get_loc(idx)
        hi = p.dec if lo == p.nov else p.t
        for day in p.days[lo:hi]:
            with gzip.open(TEMP / (day + ".json.gz"), "rt", encoding="utf8") as f:
                tab = json.load(f)["rows"]
            for row in group.itertuples():
                if day < row.day:
                    continue
                x = np.array(tab[row.symbol])
                x = x[(x[:, 0] >= row.delay) & (x[:, 2] >= row.limit_px + 0.01 - 1e-9)]
                if day == row.day:
                    x = x[x[:, 0] > row.minute]
                if not len(x):
                    continue
                # One later, liquid test minute per eligible DAY, chosen for its close.
                m = int(x[x[:, 4].argmax(), 0])
                key = (day, row.symbol, m)
                links.append((row.Index, *key))
                jobs.add(key)
    obs = get_minutes(sorted(jobs))
    ref = pd.DataFrame(links, columns=["id", "day", "symbol", "minute"])
    joined = ref.merge(obs, on=["day", "symbol", "minute"], how="left", validate="many_to_one")
    save(joined, "bid_audit")
    print(
        "bid challenge",
        write_lock(
            AUDIT,
            [HERE / "bid_audit.csv", LOCK],
            "Additional valid bids at a later crossing selected only to check execution, no price improvement.",
        ),
    )


if __name__ == "__main__":
    freeze()
    audit()
