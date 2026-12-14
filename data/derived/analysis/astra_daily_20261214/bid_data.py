"""Supplemental sensitivity for exit minutes. Capture minimum bid updates in time order.
Only historical quotes through Dec 11 are used here. No execution endpoints.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from market import HERE, EXEC, MIN, END, read, save, seal, prior, lock_inputs
from grid import TEMP
from liquidity import LOCK_Q, locked_quotes
from quotes import History, iso, scale_at
from rules import Engine, Spec
from stress import offers, single
from sources import arrivals
from gbrc import manifest

BID_LOCK = HERE / "bid_manifest.json"
FILE = "bid_minutes.csv"
STOP_SET = (1.5, 0.75, 3.0, 0.0, 1.25)
FOLDER = TEMP / "closing_bids"


def summarize(api, t, feed):
    dest = FOLDER / f"{t}_{feed}.json"
    if dest.exists():
        with dest.open(encoding="utf8") as f:
            row = json.load(f)
        assert row["t"] == t and row["feed"] == feed
        return row
    raw = []
    page = {}
    for _ in range(90):
        j = api.fetch("quotes", feed=feed, start=iso(t), end=iso(t + MIN), limit=10000, **page)
        raw.extend((j.get("quotes") or {}).get("SOXS", []))
        if not j.get("next_page_token"):
            break
        page = {"page_token": j["next_page_token"]}
    else:
        raise ValueError("Unfinished quote pagination")
    valid, first, high = 0, (0, None, None), None
    lows = []
    if raw:
        stamp = pd.to_datetime([r["t"] for r in raw], utc=True, format="ISO8601").as_unit("ns").asi8
        assert np.all(np.diff(stamp) >= 0)
        for quote, at in zip(raw, stamp):
            bid, ask = quote["bp"], quote["ap"]
            if not (t <= at < t + MIN and 0 < bid <= ask and quote["bs"] > 0 and quote["as"] > 0):
                continue
            if not valid:
                first = (int(at), bid, ask)
            valid += 1
            if not lows or bid < lows[-1]:
                lows.append(bid)
            high = bid if high is None else max(high, bid)
    row = dict(
        t=int(t),
        feed=str(feed),
        raw=len(raw),
        n=valid,
        at=first[0],
        bid=first[1],
        ask=first[2],
        high=high,
        lows=json.dumps(lows, separators=(",", ":")),
        sha256=hashlib.sha256(
            json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    )
    dest.write_text(json.dumps(row), encoding="utf8")
    return row


class TapeBids:
    def __init__(self, m):
        self.m = m
        self.pinned = BID_LOCK.is_file()
        self.memo = {}
        self.api = None
        self.index = {}
        self.used = set()
        self.base = locked_quotes()
        self.factors = scale_at(
            HERE / "splits.csv", m.t[m.t >= pd.Timestamp("2026-06-30", tz="UTC").value]
        )
        self.offset = m.n - len(self.factors)
        if self.pinned:
            manifest.verify(BID_LOCK)
            data = read(FILE)
            assert data.t.is_unique and np.all(data.t.diff().dropna() > 0)
            self.index = {int(x["t"]): x for x in data.to_dict("records")}

    def get(self, i):
        t = int(self.m.t[i])
        assert self.offset <= i < self.m.n and t < END
        self.used.add(t)
        if t not in self.memo:
            return None
        return self.memo[t]

    def fetch(self, ts):
        m = self.m
        ts = sorted(set(int(t) for t in ts) - set(self.memo))
        if not ts:
            return
        idx = m.t.searchsorted(ts)
        assert np.all(m.t[idx] == ts) and min(idx) >= self.offset and max(ts) < END
        if self.pinned:
            records = [self.index[t] for t in ts]
        else:
            FOLDER.mkdir(exist_ok=True, parents=True)
            self.api = self.api or History(TEMP)

            def getone(pair):
                return summarize(self.api, *pair)

            with ThreadPoolExecutor(max_workers=3) as pool:
                records = []
                for j, row in enumerate(pool.map(getone, zip(ts, m.feed[idx])), 1):
                    records.append(row)
                    if j % 100 == 0:
                        print("price evidence", j, "/", len(ts), "queries", self.api.n, flush=True)
        for t, i, z in zip(ts, idx, records):
            assert z["t"] == t and z["feed"] == m.feed[i]
            f = float(self.factors[i - self.offset])
            lo = np.array(json.loads(z["lows"]), dtype=float) * f
            if z["n"]:
                assert len(lo) > 0 and np.all(np.diff(lo) < 0) and lo[0] == z["bid"] * f
                assert 0 < z["bid"] <= z["ask"] and z["high"] >= z["bid"] and t <= z["at"] < t + MIN
                check = self.base.loc[t] if t in self.base.index else None
                if check is not None:
                    assert (
                        check["at"] == z["at"] and z["bid"] == check.bid and z["ask"] == check.ask
                    )
                vals = (z["ask"] * f, z["bid"] * f, f * 0.01, z["high"] * f, lo)
            else:
                assert not len(lo)
                vals = (None, None, None, -np.inf, lo)
            self.memo[t] = vals
            self.index[t] = z

    def freeze(self):
        used = self.used
        assert used and used.issubset(set(self.index))
        if not self.pinned:
            save([self.index[t] for t in sorted(used)], FILE)
        assert set(read(FILE).t) == used
        return seal(
            BID_LOCK,
            [
                LOCK_Q,
                HERE / FILE,
                HERE / "FILLS.md",
                HERE / "adapt_selection.csv",
                HERE / "review_manifest.json",
                HERE / "forecast_inputs_manifest.json",
                EXEC / "replay.py",
                EXEC / "results/ledger.csv",
                HERE / "bid_data.py",
                HERE / "bid_replay.py",
            ],
            "SOXS SIP and BOATS. Historical bid traces at exit and entry minutes, recursively checked. Frozen choices only.",
        )


def b50_rows(m):
    df = pd.read_csv(EXEC / "results/ledger.csv", float_precision="round_trip")
    ref = df[(df.rule == "b50") & (df.scenario == "chart")]
    arr = arrivals(ref, m, 1)
    return [(x, arr[x.id]) for x in ref.itertuples() if not isinstance(arr[x.id], str)]


def warmup(e, tape):
    m = e.m
    o = offers(tape.base)
    jobs = {int(m.t[i]) for x, i in b50_rows(m)}
    for level in STOP_SET:
        for x in single(e, Spec(sl=level), "ask_tick", o):
            if x.exit < END:
                jobs.add(x.exit - MIN if x.why in ("stop", "target") else x.exit)
                if x.why == "stop":
                    j = m.first_open(x.exit)
                    if j >= 0:
                        jobs.add(m.t[j])
    print("first batch", len(jobs), flush=True)
    tape.fetch(jobs)


if __name__ == "__main__":
    lock_inputs()
    tape = prior.tape("SOXS")
    src = TapeBids(tape)
    if sys.argv[-1] == "prepare" and not src.pinned:
        warmup(Engine(tape), src)
    else:
        print("prices fixed", src.pinned)
