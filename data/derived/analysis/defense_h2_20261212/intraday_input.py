"""Read market data only. Retain just the observations used to stress-test execution."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
from threading import Lock, local
import time

import numpy as np
import pandas as pd
import requests

from engine import HERE, Panel
from scores import Liquid, make_plan, rank_order, pick
from desk.defensive_screener import _alpaca_credentials, ALPACA_BARS_URL
from gbrc import manifest

TEMP = Path(tempfile.gettempdir()) / "gbrc_defense_h2_20261212" / "delays"
TIME = (5, 15, 25)
LOCK = HERE / "intraday_manifest.json"


def books(p):
    sig = Liquid(p)
    scores = sig.volume_scores()
    order = rank_order(scores)
    plans = {k: make_plan(p, scores, start=start, order=order)
             for k, start in [("h2", p.july), ("q4", p.oct), ("recent", p.nov), ("dec", p.dec)]}
    plans["desk"] = make_plan(p, scores, switched=True, order=order)
    plans["old"] = p.control("20s")
    plans["hold"] = p.control("keep")
    plans["old_desk"] = p.control("20s", True)
    return plans, scores, order


def replacements(p, s, order, i, target, missing):
    """Keep filled slots and take the next eligible issuers from the same prior close."""
    kept = set(target)-set(missing)
    return pick(p, order[i-1], s[i-1], 2, held=kept, retain=p.n, exclude=missing)


def symbols_needed(p):
    plans, s, order = books(p)
    out = {i: set() for i in range(p.july, p.t)}
    for name, plan in plans.items():
        held = set()
        for i, w in sorted(plan.items()):
            next_set = set(w)
            if i >= p.july:
                out[i].update(held | next_set)
                if name in ("desk", "h2", "q4", "recent", "dec") and (name != "desk" or p.off[i]):
                    missing = [j for j in w if not np.isfinite(p.op[i, j])]
                    if missing:
                        next_set.update(replacements(p, s, order, i, w, missing))
                        out[i].update(next_set)
                    # Collect extra names for any delayed opening in the first five minutes.
                    out[i].update(order[i-1, :12])
            held = next_set
    return {i: sorted((p.symbol_at(j, i).replace("-", "."), str(p.tickers[j])) for j in v)
            for i, v in out.items() if v}


class Get:
    def __init__(self):
        key, secret = _alpaca_credentials()
        self.headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        self.local = local()
        self.guard = Lock()
        self.next = 0
        self.count = 0

    def fetch(self, names, field, t0, t1, **kw):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        extra = {"timeframe": "1Min", "adjustment": "raw"} if field == "bars" else {}
        args = dict(symbols=",".join(names), feed="sip", start=t0.isoformat(), end=t1.isoformat(),
                    limit=10000, asof="-", sort="asc", **extra, **kw)
        result = {}
        for _ in range(15):
            for retry in range(6):
                with self.guard:
                    time.sleep(max(0, self.next - time.monotonic()))
                    self.next = time.monotonic()+.46
                    self.count += 1
                try:
                    url = ALPACA_BARS_URL.rsplit("/", 1)[0]+"/"+field
                    r = self.local.session.get(url, params=args, headers=self.headers, timeout=40)
                    if r.status_code != 429 and r.status_code < 500:
                        r.raise_for_status()
                        page = r.json()
                        break
                except (requests.Timeout, requests.ConnectionError):
                    pass
                time.sleep(2**retry)
            else:
                raise RuntimeError((field, t0))
            for k, v in (page.get(field) or {}).items():
                result.setdefault(k, []).extend(v)
            if not page.get("next_page_token"):
                return result
            args["page_token"] = page["next_page_token"]
        raise RuntimeError("Incomplete pagination")

    def day(self, job):
        day, pairs = job
        dest = TEMP / f"{day}.json"
        if dest.exists():
            cached = json.loads(dest.read_text())
            if cached["pairs"] == [list(x) for x in pairs]:
                return cached["rows"]
        names = dict(pairs)
        t0 = pd.Timestamp(day+" 09:30", tz="America/New_York")
        bars = self.fetch(names, "bars", t0, t0+pd.Timedelta(minutes=26))
        all_rows = []
        for minute in TIME:
            now = t0+pd.Timedelta(minutes=minute)
            assert 8 <= now.tz_convert("Asia/Seoul").hour < 24
            quotes = {}
            need = {k for k in names if k in bars}
            for a, b in [(0, 2), (2, 10), (10, 60)]:
                if not need:
                    break
                batch = self.fetch(sorted(need), "quotes", now+pd.Timedelta(seconds=a), now+pd.Timedelta(seconds=b))
                for k, qq in batch.items():
                    for q in qq:
                        if 0 < q["bp"] <= q["ap"] and min(q["as"], q["bs"]) > 0:
                            gap = (pd.Timestamp(q["t"]).value-now.value)/1e9
                            if 0 <= gap < 60:
                                quotes[k] = [q["bp"], q["ap"], round(gap, 6)]
                                break
                need -= set(quotes)
            for k, label in names.items():
                t = {int((pd.Timestamp(b["t"])-t0).total_seconds()//60): b for b in bars.get(k, [])}
                opened = any(m in t for m in range(5))
                all_rows.append([day, label, minute, int(opened), t.get(minute, {}).get("o"),
                                 *quotes.get(k, (None, None, None))])
        dest.write_text(json.dumps(dict(pairs=pairs, rows=all_rows)), encoding="utf-8")
        return all_rows


def gather(p):
    if LOCK.exists():
        print("verified", manifest.sha12(manifest.verify(LOCK)))
        return
    TEMP.mkdir(exist_ok=True, parents=True)
    tasks = [(p.days[i], pairs) for i, pairs in symbols_needed(p).items()]
    print("sessions", len(tasks), "names", sum(len(x[1]) for x in tasks), flush=True)
    get = Get()
    combined = []
    with ThreadPoolExecutor(4) as pool:
        for i, rows in enumerate(pool.map(get.day, tasks), 1):
            combined.extend(rows)
            if i % 20 == 0:
                print(i, get.count, flush=True)
    df = pd.DataFrame(combined, columns=["day", "ticker", "delay", "opened", "price", "bid", "ask", "lag_s"])
    df.sort_values(["day", "ticker", "delay"], inplace=True)
    print(df[["price", "bid", "ask"]].isna().sum(), get.count)
    assert not df.duplicated(["day", "ticker", "delay"]).any()
    df.to_csv(HERE / "intraday.csv", index=False, lineterminator="\n")
    m = manifest.write(LOCK, [HERE / k for k in ["intraday.csv", "inputs_manifest.json", "CHALLENGE.md"]],
                       provider="US SIP. Raw minute opening trade and first valid quote within that minute, ET")
    print("locked", manifest.sha12(m))


if __name__ == "__main__":
    gather(Panel())
