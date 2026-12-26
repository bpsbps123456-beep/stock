"""Stricter exit test on the two finalist ledgers. Inspect actual bids in the first crossing minute."""

from depth import HERE, load, Rule, BASE, book, TIMES, pd, manifest
from transition import TRANS
from quotes import Get, ThreadPoolExecutor
from source import TMP
from desk.daily_settlement import window
from datetime import timedelta
from functools import lru_cache
import json

CAND = Rule(mod="if_loss_1_1.2")
FILE = HERE / "proof_manifest.json"


def run():
    m = load()
    if FILE.exists():
        return manifest.verify(FILE)
    api = Get()

    @lru_cache(None)
    def minute(day, k):
        start, end = window(day)
        f = TMP / f"touch_{day}_{k}.json"
        if not f.exists():
            bars = api.fetch([k], "bars", start, end - timedelta(seconds=1))[k]
            f.write_text(json.dumps([(b["t"], b["h"]) for b in bars]))
        return json.loads(f.read_text())

    def bid(key):
        day, k, clock, cents = key
        t0 = window(day)[0] + timedelta(minutes=clock - 15)
        at = next(
            pd.Timestamp(t)
            for t, h in minute(day, k)
            if pd.Timestamp(t) >= t0 and h >= (cents + 1) / 100 - 1e-9
        )
        f = TMP / f"bid_{day}_{k}_{at.hour}_{at.minute}.txt"
        if not f.exists():
            rows = api.fetch([k], "quotes", at, at + pd.Timedelta(seconds=60)).get(k, [])
            top = max(
                [
                    q["bp"]
                    for q in rows
                    if q["bs"] > 0
                    and 0 < q["bp"] <= q["ap"]
                    and pd.Timestamp(q["t"]) < at + pd.Timedelta(seconds=60)
                ],
                default=0.0,
            )
            f.write_text(str(top))
        return (*key, at.isoformat(), float(f.read_text()))

    results = {}
    for attempt in range(10):
        pending = set()

        def verify(t, k, minute, limit):
            if t < "2026-11":
                return True
            key = (t, k, minute, round(limit * 100))
            if key not in results:
                pending.add(key)
                return True
            return results[key][-1] >= limit

        for r in (BASE, CAND):
            for j in (0, *TIMES):
                book(m, r, j, proof=verify)
        if not pending:
            break
        print("checking", len(pending), flush=True)

        # Group by symbol and day to avoid concurrent writes to the same cache entry.
        def group(keys):
            return [bid(k) for k in keys]

        groups = {}
        for key in sorted(pending):
            groups.setdefault(key[:2], []).append(key)
        with ThreadPoolExecutor(4) as pool:
            for rows in pool.map(group, groups.values()):
                for row in rows:
                    results[row[:4]] = row
    else:
        raise RuntimeError("unresolved bid checks")
    pd.DataFrame(
        sorted(results.values()), columns=["day", "ticker", "minute", "cents", "cross", "bid"]
    ).to_csv(HERE / "confirmed.csv", index=False, lineterminator="\n")
    return manifest.write(
        FILE,
        [TRANS, HERE / "confirmed.csv"],
        provider="Highest valid SIP bid during the first qualifying minute since November",
    )


if __name__ == "__main__":
    print(manifest.sha12(run()))
