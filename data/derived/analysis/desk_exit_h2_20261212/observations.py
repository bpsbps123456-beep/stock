"""Additional two-sided opening quotes, record lows and executable-price sensitivities."""

from __future__ import annotations
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gzip
import json

import numpy as np
import pandas as pd

from market import HERE, MINUTES, Market, manifest
from collect import ROOT, BASE, TEMP, Get
from engine import run
from package import save, write_lock

LOCK = HERE / "observations_manifest.json"
EVIDENCE = ROOT / "data/normalized/desk_finviz"
LATER = {5: 9, 15: 19, 25: 29}


def modes(p):
    return {**p.both, "monthly": p.fresh("old", p.july), "daily": p.fresh("volume", p.july)}


def needs(p):
    plans = list(modes(p).values())
    for name in ("old", "volume", "keep", "late"):
        for start in (p.oct, p.nov, p.days.get_loc("2026-11-20"), p.dec, p.late):
            if name in ("keep", "late") and start not in (p.nov, p.days.get_loc("2026-11-20")):
                continue
            plans.append(p.fresh(name, start))
    names = defaultdict(set)
    for plan in plans:
        path = run(p, plan, detail=True)
        for i, w in path.holdings.items():
            for j in w:
                for t in (i, i + 1):
                    if t >= p.july and t < p.t and np.isfinite(p.op[t, j]):
                        names[p.days[t]].add(p.tickers[j])
        for i, order in plan.items():
            if i >= p.july:
                names[p.days[i]].update(p.tickers[j] for j in order if np.isfinite(p.op[i, j]))
    return names


def prior_quotes():
    for f in ("intraday_manifest", "observations_manifest"):
        manifest.verify(BASE / (f + ".json"))
    df = pd.read_csv(BASE / "intraday.csv").merge(
        pd.read_csv(BASE / "delayed.csv"), on=["day", "ticker", "delay"], how="left", validate="one_to_one"
    )
    for k, col in [("bid", "b"), ("ask", "a"), ("lag_s", "wait")]:
        df[k] = df[k].fillna(df[col])
    return {
        (r.day, r.ticker, int(r.delay)): (r.bid, r.ask, r.lag_s)
        for r in df.itertuples()
        if np.isfinite(r.bid) and r.lag_s < 240
    }


def fetch_quotes(p, names, *, add=False):
    old = prior_quotes()
    if add:
        for r in pd.read_csv(HERE / "new_quotes.csv").itertuples():
            old[r.day, r.symbol, r.minute] = (r.bid, r.ask, r.delay)
    needed = [
        (day, m, tuple(sorted(t for t in s if (day, t, m) not in old)))
        for day, s in sorted(names.items())
        for m in MINUTES
    ]
    jobs = [(d, m, ts) for d, m, ts in needed if ts]
    api = Get()
    TEMP.mkdir(exist_ok=True, parents=True)
    print("Additional quote jobs", len(jobs), sum(len(ts) for d, m, ts in jobs), flush=True)

    def job(fields):
        day, m, ts = fields
        dest = TEMP / (("more-" if add else "q-") + f"{day}-{m}.json")
        if dest.exists():
            cached = json.loads(dest.read_text())
            if tuple(cached["names"]) == ts:
                return cached["rows"]
        i = p.days.get_loc(day)
        start = pd.Timestamp(day + " 09:30", tz="America/New_York") + pd.Timedelta(minutes=m)
        assert 8 <= (start + pd.Timedelta(seconds=239)).tz_convert("Asia/Seoul").hour < 24
        vendor = {p.symbol_at(p.id[t], i).replace("-", "."): t for t in ts}
        need = set(vendor)
        data = []
        for lo, hi in [(0, 2), (2, 10), (10, 30), (30, 60), (60, 120), (120, 240)]:
            if not need:
                break
            q = api.fetch(
                sorted(need), "quotes", start + pd.Timedelta(seconds=lo), start + pd.Timedelta(seconds=hi)
            )
            for name, body in q.items():
                for obs in body:
                    s = (pd.Timestamp(obs["t"]).value - start.value) / 1e9
                    if 0 <= s < 240 and 0 < obs["bp"] <= obs["ap"] and min(obs["as"], obs["bs"]) > 0:
                        data.append((day, vendor[name], m, obs["bp"], obs["ap"], round(s, 6)))
                        need.remove(name)
                        break
        if need:
            print("Unquoted", day, m, sorted(need), flush=True)
        dest.write_text(json.dumps(dict(names=ts, rows=data)), encoding="utf8")
        return data

    out = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, z in enumerate(pool.map(job, jobs), 1):
            out.extend(z)
            if n % 60 == 0:
                print(n, "jobs", api.count, "requests", flush=True)
    print(len(out), "new quotes", api.count, "requests", flush=True)
    save(
        pd.DataFrame(out, columns=["day", "symbol", "minute", "bid", "ask", "delay"]),
        "start_quotes" if add else "new_quotes",
    )


def freeze():
    if LOCK.exists():
        print("verified", manifest.sha12(manifest.verify(LOCK)))
        return
    p = Market()
    names = needs(p)
    fetch_quotes(p, names)
    compact(p, names)


def attach(p):
    p.execution_digest = manifest.sha12(manifest.verify(LOCK))
    for row in pd.read_csv(HERE / "extra_minutes.csv").to_dict("records"):
        i, j = p.days.get_loc(row["day"]), p.id[row["symbol"]]
        assert np.isnan(p.intra[5]["high"][i, j])
        for m in MINUTES:
            for k in p.intra[m]:
                p.intra[m][k][i, j] = row[k + str(m)]
        p.first_trade[i, j] = row["first"]
    for m in LATER.values():
        p.intra[m] = {k: np.full(p.cl.shape, np.nan) for k in ("high", "px")}
    q = prior_quotes()
    for row in pd.read_csv(HERE / "new_quotes.csv").itertuples():
        q[row.day, row.symbol, row.minute] = (row.bid, row.ask, row.delay)
    p.quotes = {m: defaultdict(dict) for m in MINUTES}
    for (day, name, m), (bid, ask, delay) in q.items():
        i, j = p.days.get_loc(day), p.id[name]
        scale = p.scale[i, j]
        if np.isfinite(scale):
            assert 0 < bid <= ask and 0 <= delay < 240
            p.quotes[m][i][j] = (bid * scale, ask * scale)
    for m in MINUTES:
        for i in range(p.initial, p.july):
            for j, price in enumerate(p.op[i]):
                if np.isfinite(price):
                    p.quotes[m][i][j] = (price, price)
    p.records = {}
    for m in MINUTES:
        z = pd.read_csv(HERE / f"records_{m}.csv", float_precision="round_trip")
        for row in z.itertuples():
            i, j = p.days.get_loc(row.day), p.id[row.symbol]
            if row.minute in LATER.values():
                p.intra[row.minute]["high"][i, j] = row.high
                p.intra[row.minute]["px"][i, j] = row.first
            elif row.minute == m:
                assert abs(p.intra[m]["high"][i, j] - row.high) < 1e-7
            p.records[i, j, row.minute] = json.loads(row.floor)
    p.capture = json.loads((HERE / "capture.json").read_text(encoding="utf8"))
    return p


def compact(p, names):
    data = defaultdict(list)
    additional = []
    for day, ts in sorted(names.items()):
        i = p.days.get_loc(day)
        with gzip.open(TEMP / (day + ".json.gz"), "rt", encoding="utf8") as f:
            tab = json.load(f)["rows"]
        for symbol in sorted(ts):
            j = p.id[symbol]
            sym = p.symbol_at(j, i).replace("-", ".")
            if sym not in tab:
                t0 = pd.Timestamp(day + " 09:30", tz="America/New_York")
                until = pd.Timestamp(day + " 16:00", tz="America/New_York")
                assert day in ("2026-11-20", "2026-11-23") and sym == "CI"
                z = Get().fetch([sym], "bars", t0, until - pd.Timedelta(seconds=1))[sym]
                tab[sym] = [
                    [
                        int((pd.Timestamp(b["t"]) - t0).total_seconds() // 60),
                        b["o"],
                        b["h"],
                        b["l"],
                        b["c"],
                        b["v"],
                    ]
                    for b in z
                ]
                extra = dict(day=day, symbol=symbol, first=tab[sym][0][0])
                for m in MINUTES:
                    y = np.array([w for w in tab[sym] if w[0] >= m], dtype=float)
                    for k, v in dict(
                        first=y[0, 0],
                        px=y[0, 1],
                        high=y[:, 2].max(),
                        highminute=y[y[:, 2].argmax(), 0],
                        low=y[:, 3].min(),
                        close=y[:, 4].max(),
                        second=np.sort(y[:, 2])[-2],
                    ).items():
                        extra[k + str(m)] = v
                        p.intra[m][k][i, j] = v
                additional.append(extra)
            x = np.array(tab[sym], dtype=float)
            for m in MINUTES:
                for t in (m, LATER[m]):
                    a = x[x[:, 0] >= t]
                    if not len(a):
                        continue
                    assert np.isfinite(p.intra[m]["high"][i, j])
                    # Record lows are sufficient for ANY fixed intraday downside barrier.
                    before = np.r_[np.inf, np.minimum.accumulate(a[:-1, 3])]
                    idx = np.flatnonzero(a[:, 3] < before)
                    floor = [[int(a[k, 0]), a[k, 3], a[k + 1, 1] if k + 1 < len(a) else None] for k in idx]
                    data[m].append(
                        (day, symbol, t, a[0, 1], a[:, 2].max(), json.dumps(floor, separators=(",", ":")))
                    )
    print("additional intraday", len(additional), flush=True)
    save(pd.DataFrame(additional), "extra_minutes")
    files = [HERE / "extra_minutes.csv"]
    for m, rows in data.items():
        name = f"records_{m}"
        save(pd.DataFrame(rows, columns=["day", "symbol", "minute", "first", "high", "floor"]), name)
        files.append(HERE / (name + ".csv"))
    snap = {}
    for month in ("2026-11", "2026-12"):
        path = EVIDENCE / (month + ".json")
        ob = json.loads(path.read_text(encoding="utf-8"))
        snap[month] = {k: ob[k] for k in ("signal_date", "effective_date", "captured_at")}
        snap[month]["source"] = path.relative_to(ROOT).as_posix()
    (HERE / "capture.json").write_bytes((json.dumps(snap, indent=2) + "\n").encode())
    if (HERE / "new_quotes.csv").exists():
        files.extend(
            [
                HERE / "capture.json",
                HERE / "new_quotes.csv",
                HERE / "inputs_manifest.json",
                HERE / "CHALLENGE.md",
                BASE / "observations_manifest.json",
            ]
        )
        print(
            "additional",
            write_lock(LOCK, files, "Record lows and follow-on prints from SIP, quotes, timestamps"),
        )


if __name__ == "__main__":
    freeze()
