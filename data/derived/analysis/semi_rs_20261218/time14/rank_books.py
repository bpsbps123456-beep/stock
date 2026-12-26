"""After the timing grid, mirror three candidate times for ranks two and three.

The aim is a like-for-like comparison with the daily allocations, not another search.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json

import pandas as pd

from capture import D, SRC, TMP, LOCK, book, save, manifest

CHECK = ("0330", "0405", "0500")
RANKS = D / "ranks_manifest.json"


def collect(job):
    day, clock, names = job
    f = TMP / f"ranks_{day}_{clock}.json"
    if not f.exists():
        f.write_text(json.dumps(book(day, clock, names)), encoding="utf8")
    rows = json.loads(f.read_text(encoding="utf8"))
    assert [r[:3] for r in rows] == [[day, clock, s] for s in sorted(names)]
    return rows


def main():
    manifest.verify(LOCK)
    if RANKS.is_file():
        print(manifest.sha12(manifest.verify(RANKS)))
        return
    base = pd.read_csv(SRC / "input.csv")
    extra = base[base["rank"].isin([2, 3])]
    jobs = [(day, c, list(g.ticker)) for day, g in extra.groupby("e") for c in CHECK]
    assert len(jobs) == 369 and all(len(set(names)) == 2 for _, _, names in jobs)
    TMP.mkdir(exist_ok=True)
    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j, rows in enumerate(pool.map(collect, reversed(jobs)), 1):
            records.extend(rows)
            if j % 100 == 0:
                print(j, "of", len(jobs), flush=True)
    cols = ["e", "clock", "ticker", "feed"] + [
        k + n for n in ("1", "2") for k in ("time", "bid", "ask", "bs", "as")
    ]
    save("rank_quotes.csv", sorted(records), cols)
    print(
        manifest.sha12(
            manifest.write(
                RANKS,
                [D / "rank_quotes.csv", D / "quotes.csv", SRC / "input.csv", SRC / "comparison.csv"],
                provider="Alpaca SIP/BOATS ranks two and three at 03:30 04:05 05:00 ET",
                fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
        )
    )


if __name__ == "__main__":
    main()
