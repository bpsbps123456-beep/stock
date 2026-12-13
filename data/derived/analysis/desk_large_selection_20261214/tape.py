"""One-time extraction of same-session signals from completed 30-minute SIP bars.

Only compact per-session aggregates are shared. Request staging stays in the OS temp area.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import local, Lock
import argparse
import time
import json
import math

import numpy as np
import pandas as pd
import requests
import history as h
from engine import Panel
from desk.defensive_screener import _alpaca_credentials, ALPACA_BARS_URL


class HalfHours:
    def __init__(self):
        key, secret = _alpaca_credentials()
        self.headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        self.thread = local()
        self.guard = Lock()
        self.next = 0
        self.count = 0

    def fetch(self, names, begin, finish):
        assert len(names) <= 260 and begin < finish
        if not hasattr(self.thread, "session"):
            self.thread.session = requests.Session()
        params = dict(
            symbols=",".join(names),
            feed="sip",
            adjustment="raw",
            asof="-",
            timeframe="30Min",
            start=begin.isoformat(),
            end=finish.isoformat(),
            sort="asc",
            limit=10000,
        )
        data = {}
        pages = set()
        while True:
            for attempt in range(6):
                with self.guard:
                    time.sleep(max(0, self.next - time.monotonic()))
                    self.next = time.monotonic() + 1.25
                    self.count += 1
                try:
                    res = self.thread.session.get(
                        ALPACA_BARS_URL, params=params, headers=self.headers, timeout=40
                    )
                    if res.status_code != 429 and res.status_code < 500:
                        res.raise_for_status()
                        page = res.json()
                        break
                except (requests.Timeout, requests.ConnectionError):
                    pass
                time.sleep(2**attempt)
            else:
                raise RuntimeError(("30m read", begin))
            for sym, seq in (page.get("bars") or {}).items():
                assert sym in names
                data.setdefault(sym, []).extend(seq)
            token = page.get("next_page_token")
            if not token:
                return data
            assert token not in pages
            pages.add(token)
            params["page_token"] = token


def reduce_day(day, symbol, items, start, length):
    # Keep genuinely missing bins missing and publish their count.
    cells = {}
    for cell in items:
        delta = (
            datetime.fromisoformat(cell["t"].replace("Z", "+00:00")) - start
        ).total_seconds() / 1800
        assert delta == int(delta) and 0 <= delta < length and delta not in cells
        assert min(cell[k] for k in ("o", "h", "l", "c", "v", "n", "vw")) > 0
        assert cell["l"] <= min(cell["o"], cell["c"]) <= max(cell["o"], cell["c"]) <= cell["h"]
        cells[int(delta)] = cell
    if not cells:
        return dict(day=day, symbol=symbol, bars=0, slots=length)
    keys = sorted(cells)
    seq = [cells[x] for x in keys]
    start_px = seq[0]["o"]
    end_px = seq[-1]["c"]
    changes = [
        math.log(cell["c"] / (seq[k - 1]["c"] if k else start_px)) for k, cell in enumerate(seq)
    ]
    assert abs(sum(changes) - math.log(end_px / start_px)) < 1e-9
    volume = sum(c["v"] for c in seq)
    early = [c for j, c in cells.items() if j < 2]
    late = [c for j, c in cells.items() if j >= length - 2]
    signed = sum(c["v"] * np.sign(r) for c, r in zip(seq, changes, strict=True)) / volume
    return dict(
        day=day,
        symbol=symbol,
        bars=len(seq),
        slots=length,
        early_n=len(early),
        late_n=len(late),
        regular=volume,
        prints=sum(c["n"] for c in seq),
        early=sum(c["v"] for c in early),
        late=sum(c["v"] for c in late),
        eprints=sum(c["n"] for c in early),
        lprints=sum(c["n"] for c in late),
        start_px=start_px,
        end_px=end_px,
        hi=max(c["h"] for c in seq),
        lo=min(c["l"] for c in seq),
        first_r=early[-1]["c"] / start_px - 1 if early else None,
        last_r=end_px / late[0]["o"] - 1 if late else None,
        vw=sum(c["vw"] * c["v"] for c in seq) / volume,
        signed=signed,
        variation=sum(map(abs, changes)),
        rv_sq=sum(r * r for r in changes),
    )


def capture(p):
    assert not h.LOCK.exists()
    frame = h.config.market_calendar()
    api = HalfHours()
    work = h.TEMP / "summaries"
    work.mkdir(parents=True, exist_ok=True)
    sessions = range(p.july - 26, p.t - 1)
    chosen = np.flatnonzero(p.large)

    def one(i):
        day = p.days[i]
        name = work / (day + ".json")
        if name.exists():
            return json.loads(name.read_bytes())
        start = frame.session_open(day)
        end = frame.session_close(day)
        length = int((end - start).total_seconds() / 1800)
        assert length in (7, 13)
        names = {
            p.symbol_at(j, i).replace("-", "."): str(p.tickers[j])
            for j in chosen
            if np.isfinite(p.op[i, j])
        }
        assert len(names) == np.isfinite(p.op[i, chosen]).sum()
        records = []
        syms = sorted(names)
        for x in range(0, len(syms), 255):
            batch = syms[x : x + 255]
            raw = api.fetch(batch, start, end - pd.Timedelta(seconds=1))
            for sym in batch:
                records.append(
                    reduce_day(day, names[sym], raw.get(sym, []), start.to_pydatetime(), length)
                )
        tmp = name.with_suffix(".partial")
        tmp.write_bytes(json.dumps(records, allow_nan=False).encode())
        tmp.replace(name)
        return records

    allobs = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for k, records in enumerate(pool.map(one, sessions), 1):
            allobs.extend(records)
            if k % 20 == 0:
                print("completed sessions", k, "API calls", api.count, flush=True)
    z = pd.DataFrame(allobs).sort_values(["day", "symbol"])
    assert not z.duplicated(["day", "symbol"]).any()
    assert z.day.nunique() == len(sessions) and z.symbol.nunique() == 503
    print(
        "Aggregate",
        len(z),
        "bars",
        z.bars.sum(),
        "incomplete days",
        sum(z.bars != z.slots),
        flush=True,
    )
    for label, group in zip(
        h.PANELS[:3],
        (z.day < "2026-07", z.day.between("2026-07", "2026-10"), z.day >= "2026-10"),
        strict=True,
    ):
        if not (h.HERE / (label + ".csv")).exists():
            h.save(label, z[group])
    check(p)
    for i in sessions:
        (work / (p.days[i] + ".json")).unlink(missing_ok=True)
    if not any(work.iterdir()):
        work.rmdir()


def check(p):
    z = pd.concat([h.read(k) for k in h.PANELS[:3]], ignore_index=True)
    i = p.days.get_indexer(z.day)
    j = p.tickers.get_indexer(z.symbol)
    assert i.min() == p.july - 26 and i.max() == p.t - 2 and j.min() >= 0 and p.large[j].all()
    assert not z.duplicated(["day", "symbol"]).any()
    assert len(z) == np.isfinite(p.op[p.july - 26 : p.t - 1, : p.n][:, p.large]).sum()
    assert np.isfinite(p.op[i, j]).all()
    assert (z.bars <= z.slots).all()
    ok = z.bars > 0
    assert (
        (z.loc[ok, ["regular", "prints", "vw", "start_px", "end_px", "hi", "lo"]] > 0).all().all()
    )
    assert ((z.early + z.late <= z.regular) & (z.lprints + z.eprints <= z.prints))[ok].all()
    assert z.signed[ok].abs().max() <= 1
    a = z.end_px / p.raw[i, j] - 1
    print(
        "daily close vs 30m endpoint: abs median/99th/max",
        a.abs().quantile([0.5, 0.99, 1]).to_list(),
        flush=True,
    )
    print(
        "incomplete",
        "all",
        int((~ok).sum()),
        "first hour",
        int((z.early_n != 2).sum()),
        "last hour",
        int((z.late_n != 2).sum()),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    if h.LOCK.exists():
        h.manifest.verify(h.LOCK)
    if args.capture and not h.LOCK.exists():
        capture(Panel())
    else:
        check(Panel())
