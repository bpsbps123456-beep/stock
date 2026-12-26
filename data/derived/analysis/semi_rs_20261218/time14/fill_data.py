"""Additional exit quotes and final release timestamp requested in the independent review."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import time

import pandas as pd

from capture import D, SRC, TMP, LOCK, cache, save, manifest, sa
from context_data import PICKS
from neighbors import LOCK2

ADDED = ("0936", "0941", "0946", "0951", "0956", "0958")
SUMMER = "1000"
STAMP = D / "fill_manifest.json"


def fetch(job):
    # When recovering alongside earlier collection, share its provider rate limit.
    if not LOCK.exists():
        time.sleep(11 if LOCK2.exists() else 32)
    return cache(job)


def main():
    if STAMP.exists():
        print(manifest.sha12(manifest.verify(STAMP)))
        return
    manifest.verify(SRC / "inputs_manifest.json")
    TMP.mkdir(exist_ok=True)
    base = pd.read_csv(SRC / "input.csv")
    a = base[base["rank"] == 1]
    rec = json.loads((PICKS / (a.e.iloc[-1] + ".json")).read_text(encoding="utf8"))
    assert rec["entry_date"] == a.exit.iloc[-1] and rec["decision_date"] == a.e.iloc[-1]
    release = D / "last_lock.json"
    release.write_bytes(
        (json.dumps({k: rec[k] for k in ("decision_date", "entry_date", "locked_at")}) + "\n").encode()
    )
    todo = []
    for r in a.itertuples():
        clocks = list(ADDED)
        if sa._session_open(r.e).tz_convert(sa.NY).dst() != pd.Timedelta(0):
            clocks.append(SUMMER)
        todo.extend((r.e, c, [r.ticker]) for c in clocks)
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j, block in enumerate(pool.map(fetch, reversed(todo)), 1):
            rows.extend(block)
            if j % 100 == 0:
                print(j, len(todo), flush=True)
    cols = ["e", "clock", "ticker", "feed"] + [
        k + n for n in ("1", "2") for k in ("time", "bid", "ask", "bs", "as")
    ]
    save("additional.csv", sorted(rows), cols)
    print(
        manifest.sha12(
            manifest.write(
                STAMP,
                [D / "additional.csv", release, D / "DESIGN.md", SRC / "input.csv"],
                provider="Alpaca SIP exit quotes and last desk lock",
                fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            )
        )
    )


if __name__ == "__main__":
    main()
