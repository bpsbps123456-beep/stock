"""Inspect SIP quotes and trades in the two first breach minutes, in isolation."""

import sys
import pandas as pd
from prepare import CACHE, A, HERE, manifest, START, END
from study import load, run, BASE, P, kst

sys.path.insert(0, str(A / "soxs_execution_20261212"))
from quotes import History, iso, MIN


def fetch(api, kind, t):
    file = CACHE / f"{kind}_{t}.csv"
    if not file.exists():
        data = []
        params = {}
        for _ in range(100):
            page = api.fetch(
                kind, start=iso(t), end=iso(t + MIN), limit=10000, feed="sip", **params
            )
            data.extend((page.get(kind) or {}).get("SOXS", []))
            if not page.get("next_page_token"):
                break
            params["page_token"] = page["next_page_token"]
        else:
            raise ValueError("incomplete minute")
        df = pd.DataFrame(data)
        df = df[pd.to_datetime(df.t, utc=True, format="mixed") < pd.Timestamp(t + MIN, tz="UTC")]
        df.to_csv(file, index=False, lineterminator="\n")
    return file


def main():
    bars = load()
    api = History(CACHE)
    _, book, _ = run(bars, START, END, BASE)
    events = {
        kst(row.exit - P)[11:]: row.entry_px
        for row in book.itertuples()
        if row.reason == "SL" and kst(row.exit - P).startswith("2026-12-14")
    }
    assert len(events) == 2
    jobs = []
    for hm, entry in events.items():
        t = pd.Timestamp("2026-12-14 " + hm, tz="Asia/Seoul").value
        jobs.append((hm, entry * 0.95, fetch(api, "trades", t), fetch(api, "quotes", t)))
    lock = HERE / "ticks_manifest.json"
    if not lock.exists():
        manifest.ROOT = CACHE
        try:
            manifest.write(
                lock,
                [p for j in jobs for p in j[2:]],
                provider="SOXS SIP trades and quotes, 2026-12-14 KST",
            )
        finally:
            manifest.ROOT = HERE.parents[3]
    print(manifest.sha12(manifest.verify(lock, CACHE)))
    out = []
    for hm, stop, a, b in jobs:
        tr = pd.read_csv(a)
        q = pd.read_csv(b)
        q = q[(q.bp > 0) & (q.ap >= q.bp) & (q.bs > 0) & (q["as"] > 0)]
        hit = tr[tr.p <= stop]
        assert len(hit) and len(q)
        tm = pd.to_datetime(hit.t, utc=True, format="mixed")
        quotes = pd.to_datetime(q.t, utc=True, format="mixed")
        assert quotes.is_monotonic_increasing
        indices = quotes.searchsorted(tm, side="right") - 1
        bids = q.bp.to_numpy()[indices[indices >= 0]]
        out.append(
            dict(
                kst=hm,
                stop=stop,
                prints=len(tr),
                low=tr.p.min(),
                hits=len(hit),
                shares=hit.s.sum(),
                first=tm.min().isoformat(),
                last=tm.max().isoformat(),
                paired=len(bids),
                bid_at_hit_min=bids.min(),
                paired_hits=(bids <= stop).sum(),
                quotes=len(q),
                bid_min=q.bp.min(),
                ask_min=q.ap.min(),
                bid_hits=(q.bp <= stop).sum(),
                ask_hits=(q.ap <= stop).sum(),
            )
        )
        print(hit.head(2).to_string(), q.head(1).to_string())
    df = pd.DataFrame(out)
    print(df.to_string(index=False))
    df.to_csv(HERE / "ticks.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
