"""Post-selection check only. Challenge modeled limit sales with valid same-minute SIP bids."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import json
from pathlib import Path
import tempfile
import source23 as src
import pandas as pd
from overlay23 import Environment, paths
from sweep23 import MODES, stats
from rules23 import RULES, LIMIT

# Chosen only for diagnostics. Never used by the sweep or the monthly selector.
INSPECT = {
    "pair5": ("L3h", "L3", "R2", "R8", "V1", "L10"),
    "sector8": ("L3h", "R8", "R5", "V2"),
    "sector5": ("L3h", "L8", "K8", "R8", "V2", "L6"),
}
assert all(RULES[x].kind in LIMIT for a in INSPECT.values() for x in a)
WORK = Path(tempfile.gettempdir()) / "gbrc_profit23_proof"
LOCK = src.HERE / "bid_manifest.json"


def seal(create=False):
    if not create and not LOCK.exists():
        raise FileNotFoundError(LOCK)
    return src.h.seal(
        LOCK,
        {
            src.BASE,
            src.HERE / "bids.csv",
            src.HERE / "touches.csv",
            src.HERE / "overlay23.py",
            src.HERE / "rules23.py",
        },
        "SIP selected sell-limit audit, 2026-11-02 to 12-11. First qualifying minute and, if needed, the strongest subsequent qualifying close of the day. Independent of model choice.",
    )


def trials(e, queries, policy, ledger=None):
    p = e.p
    rows = []
    for model, rules in INSPECT.items():
        for rule in rules:
            for mode in MODES:

                def callback(i, j, m, raw):
                    if i < p.nov:
                        return True
                    key = (p.days[i], str(p.tickers[j]), m, int(round(raw * 100)))
                    issue = queries.get(key)
                    if issue is None:
                        queries[key] = {}
                        return True
                    return bool(issue.get(policy, True))

                code = "proof" if mode == "open" else "qproof"
                book = paths(e, model, "defense", rule, code, proof=callback, audit=True)
                if ledger is not None and policy == "reported":
                    for q, z in zip(src.CLOCKS, book, strict=True):
                        for a in z.fills:
                            if a.date < p.nov:
                                continue
                            assert a.role == "limit"
                            key = (
                                p.days[a.date],
                                str(p.tickers[a.j]),
                                a.minute,
                                int(round(100 * a.target / p.scale[a.date, a.j])),
                            )
                            trial = queries[key]
                            ledger.append(
                                dict(
                                    model=model,
                                    rule=rule,
                                    mode=mode,
                                    clock=q,
                                    day=key[0],
                                    symbol=key[1],
                                    active=key[2],
                                    cents=key[3],
                                    first=trial["first"],
                                    later=trial["any"],
                                    touch=trial["minute"],
                                    best=trial["next_minute"],
                                )
                            )
                rows.append(
                    dict(
                        model=model, rule=rule, mode=mode, policy=policy, **stats(book, p.nov, p.t)
                    )
                )
    return rows


def cached(key, fn):
    path = WORK / (key + ".json")
    if not path.exists():
        value = fn()
        t = path.with_suffix(".tmp")
        t.write_bytes(json.dumps(value, allow_nan=False, separators=(",", ":")).encode())
        t.replace(path)
    return json.loads(path.read_bytes())


def fetch(e):
    assert not LOCK.exists()
    WORK.mkdir(parents=True, exist_ok=True)
    p = e.p
    api = src.Get()
    cal = src.h.config.market_calendar()
    queries = {}
    quotes = {}
    bars = {}

    def ticker(day, symbol):
        return p.symbol_at(p.id[symbol], p.days.get_loc(day)).replace("-", ".")

    def minute_data(day):
        start = cal.session_open(day)
        end = cal.session_close(day)
        names = sorted(s for d, s in requested if day == d)

        def read():
            tape = api.fetch(
                [ticker(day, s) for s in names], "bars", start, end - pd.Timedelta(seconds=1)
            )
            return {
                s: [
                    [
                        int((pd.Timestamp(r["t"]).value - start.value) // 60000000000),
                        float(r["h"]),
                        float(r["c"]),
                    ]
                    for r in tape[ticker(day, s)]
                ]
                for s in names
            }

        data = cached(day + "_" + "_".join(names), read)
        assert sorted(data) == names
        return day, data

    def minute_quotes(job):
        day, minute, names = job
        start = cal.session_open(day) + pd.Timedelta(minutes=minute)
        end = start + pd.Timedelta(minutes=1)
        assert end <= cal.session_close(day)

        def read():
            tape = api.fetch([ticker(day, s) for s in names], "quotes", start, end)
            out = {}
            for sym in names:
                q = [
                    t
                    for t in tape.get(ticker(day, sym), [])
                    if 0 < t["bp"] <= t["ap"]
                    and min(t["bs"], t["as"]) > 0
                    and start <= pd.Timestamp(t["t"]) < end
                ]
                top = max(q, key=lambda t: t["bp"], default=None)
                out[sym] = dict(
                    updates=len(q),
                    bid=top["bp"] if top else None,
                    ask=top["ap"] if top else None,
                    at=top["t"] if top else None,
                )
            return out

        return (day, minute), cached(f"{day}_{minute}_" + "_".join(names), read)

    def verify(jobs):
        need = defaultdict(set)
        for day, sym, m in jobs - quotes.keys():
            need[day, m].add(sym)
        work = [(d, m, sorted(n)) for (d, m), n in sorted(need.items())]
        print("SIP minute batches", len(work), flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for k, ((day, minute), data) in enumerate(pool.map(minute_quotes, work), 1):
                for s, v in data.items():
                    quotes[day, s, minute] = v
                if k % 100 == 0:
                    print("checked", k, api.count, flush=True)

    trials(e, queries, "reported")
    for step in range(20):
        demand = [k for k, v in queries.items() if not v]
        print("pass", step, "new targets", len(demand), flush=True)
        if not demand:
            break
        requested = {(d, s) for d, s, m, px in demand if (d, s) not in bars}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for day, data in pool.map(minute_data, sorted({d for d, s in requested})):
                for sym, obs in data.items():
                    bars[day, sym] = obs
        jobs = set()
        for key in demand:
            day, s, m, px = key
            info = e.tape[p.days.get_loc(day), p.id[s], m]
            tape = [a for a in bars[day, s] if a[0] >= m]
            assert (
                max(x[1] for x in tape) == info.high and max(x[2] for x in tape) == info.confirmed
            )
            available = [x for x in tape if x[1] >= px / 100 + 0.01 - 1e-9]
            first = available[0]
            alt = max(available[1:], key=lambda x: x[2], default=None)
            queries[key].update(
                minute=first[0], high=first[1], close=first[2], next_minute=alt[0] if alt else -1
            )
            jobs.add((day, s, first[0]))
        verify(jobs)
        follow = set()
        for key in demand:
            d, s, m, px = key
            a = queries[key]
            a["first"] = (quotes[d, s, a["minute"]]["bid"] or 0) >= px / 100 - 1e-9
            if not a["first"] and a["next_minute"] != -1:
                follow.add((d, s, a["next_minute"]))
            else:
                a["next_minute"] = -1
        verify(follow)
        for key in demand:
            d, s, m, px = key
            a = queries[key]
            a["any"] = a["first"] or (
                a["next_minute"] != -1
                and (quotes[d, s, a["next_minute"]]["bid"] or 0) >= px / 100 - 1e-9
            )
        for policy in ("first", "any"):
            trials(e, queries, policy)
    else:
        raise AssertionError("unresolved bid queries")
    src.save(
        src.HERE,
        "bids",
        [dict(day=d, symbol=s, minute=m, **x) for (d, s, m), x in sorted(quotes.items())],
    )
    src.save(
        src.HERE,
        "touches",
        [
            dict(day=d, symbol=s, active=m, cents=px, **v)
            for (d, s, m, px), v in sorted(queries.items())
        ],
    )
    print("frozen", seal(True), len(quotes), len(queries), "calls", api.count, flush=True)
    for fn in WORK.glob("2026-*.json"):
        fn.unlink()
    if not any(WORK.iterdir()):
        WORK.rmdir()


def replay(e, root):
    print("bid digest", seal(), flush=True)
    q = {(r.day, r.symbol, r.minute): r for r in src.read("bids").itertuples()}
    data = {}
    for r in src.read("touches").itertuples():
        assert r.minute >= r.active and r.high >= (r.cents + 1) / 100 - 1e-9
        k = (r.day, r.symbol, r.active, r.cents)
        test = q[r.day, r.symbol, r.minute].bid >= r.cents / 100 - 1e-9
        assert test == r.first
        both = test
        if r.next_minute != -1:
            assert not test and r.next_minute > r.minute
            both = q[r.day, r.symbol, r.next_minute].bid >= r.cents / 100 - 1e-9
        assert both == r.any
        data[k] = r._asdict()
    before = len(data)
    ledger = []
    rows = []
    for policy in ("reported", "first", "any"):
        rows.extend(trials(e, data, policy, ledger))
    assert before == len(data)
    a = src.save(root, "bid_fills", ledger)
    b = src.save(root, "bid_replay", rows)
    for mode in MODES:
        g = (
            src.read("grid_" + mode)
            .query("period=='Nov+' and case=='defense'")
            .set_index(["model", "rule"])
        )
        for r in b[b["mode"].eq(mode) & b.policy.eq("reported")].itertuples():
            base = g.loc[(r.model, r.rule)]
            assert abs(base.ret - r.ret) < 1e-10 and abs(base.dd - r.dd) < 1e-10
    print(
        a.groupby(["model", "rule"])[["first", "later"]]
        .sum()
        .assign(count=a.groupby(["model", "rule"]).size()),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    e = Environment()
    if args.collect and not LOCK.exists():
        fetch(e)
    if args.write:
        replay(e, src.HERE)
    else:
        with tempfile.TemporaryDirectory(prefix="gbrc_bids23_") as tmp:
            replay(e, Path(tmp))
            for filename in ("bid_fills.csv", "bid_replay.csv"):
                assert (src.HERE / filename).read_bytes() == (Path(tmp) / filename).read_bytes()
            print("Verified identical files", 2)
