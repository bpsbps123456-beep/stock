"""Supplement previously sealed SIP minutes only for newly held security-days."""

from __future__ import annotations
import argparse
import tempfile
import json
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import source27 as f
from plans28 import assemble, missing
from overlay23 import Environment, Window

LOCK = f.HERE / "extension_manifest.json"
ADD = "supplement28"
TABLE = f.HERE / (ADD + ".csv")


def seal(create=False):
    if not create and not LOCK.is_file():
        raise FileNotFoundError(LOCK)
    assert f.sealed() == "d65817407ff5"
    inputs = {f.ROOT / g["path"] for g in f.manifest.verify(f.LOCK)["files"]}
    inputs.update(
        [
            f.LOCK,
            TABLE,
            *[
                f.HERE / n
                for n in [
                    "EXTENSION.md",
                    "fit.csv",
                    "shortlist.csv",
                    "phases.csv",
                    "results.csv",
                    "daily_quote.csv",
                    "daily_open.csv",
                    "plans28.py",
                    "clock27.py",
                    "source27.py",
                    "source28.py",
                ]
            ],
        ]
    )
    return f.src.h.seal(
        LOCK,
        inputs,
        "Generation 28. Frozen daily and quote panels plus Alpaca SIP minute maxima after each activation time for additional stock rotations. Limit exits only.",
    )


def old(e):
    p = e.p
    for name in ("control_windows", "lag_windows"):
        for r in f.src.read(name).itertuples():
            i, j = p.days.get_loc(r.day), p.id[r.symbol]
            e.first[i, j] = r.first
            w = Window(r.at, r.px, r.high, r.settled, tuple(json.loads(r.records)))
            assert e.tape.setdefault((i, j, r.minute), w) == w


def attach(e, need):
    p = e.p
    keys = {(i, j) for i, a in need.items() for j in a}
    df = f.read(ADD)
    for r in df.itertuples():
        i, j = p.days.get_loc(r.day), p.id[r.symbol]
        keys.remove((i, j))
        assert r.bars > 0 and 0 <= r.first <= r.last < r.span and r.first < 25
        assert r.span == (210 if r.day == "2026-11-27" else 390)
        assert abs(r.last_close / p.raw[i, j] - 1) < 0.02
        e.first[i, j] = r.first
        for m in f.src.TIMES:
            when, px, hi, close = [getattr(r, k + str(m)) for k in ("at", "px", "hi", "cl")]
            assert m <= when < r.span and hi >= max(px, close) > 0
            assert (i, j, m) not in e.tape
            e.tape[i, j, m] = Window(when, px, hi, close, ())
    assert not keys
    print("Supplement", len(df), int(df.bars.sum()), flush=True)


def collect(e, wanted):
    assert not LOCK.exists() and not TABLE.exists()
    p = e.p
    api = f.src.Get()
    cal = f.src.h.config.market_calendar()
    temp = Path(tempfile.gettempdir()) / "gbrc_research_20261214_stock_periods_sip"
    temp.mkdir(parents=True, exist_ok=True)

    def job(i):
        day = p.days[i]
        vendor = {p.symbol_at(j, i).replace("-", "."): str(p.tickers[j]) for j in sorted(wanted[i])}
        assert len(vendor) == len(wanted[i])
        trace = hashlib.sha256(json.dumps(vendor, sort_keys=True).encode()).hexdigest()[:12]
        path = temp / (day + "_" + trace + ".json")
        start, end = cal.session_open(day), cal.session_close(day)
        span = int((end - start).total_seconds() / 60)
        assert all(
            8 <= (start + pd.Timedelta(minutes=m)).tz_convert("Asia/Seoul").hour < 24
            for m in f.src.TIMES
        )
        if path.exists():
            rows = json.loads(path.read_bytes())
            assert [r["symbol"] for r in rows] == list(vendor.values())
            return path, rows
        rows = []
        records = api.fetch(sorted(vendor), "bars", start, end - pd.Timedelta(seconds=1))
        assert set(vendor) == set(records), (day, set(vendor) - set(records))
        for key, ticker in vendor.items():
            data = f.src.summarize(records[key], start, span)
            out = {
                "day": day,
                "symbol": ticker,
                "span": span,
                "first": data["first"],
                "last": data["last"],
                "bars": data["bars"],
                "last_close": data["bar_close"],
            }
            for m, s in data["stats"].items():
                for label, field in zip(
                    ("at", "px", "hi", "cl"), ("at", "px", "high", "settled"), strict=True
                ):
                    out[label + str(m)] = s[field]
            rows.append(out)
        partial = path.with_suffix(".tmp")
        partial.write_bytes(json.dumps(rows, allow_nan=False).encode())
        partial.replace(path)
        return path, rows

    files = []
    rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for count, (path, records) in enumerate(pool.map(job, sorted(wanted)), 1):
            files.append(path)
            rows.extend(records)
            if not count % 10:
                print("Fetched", count, len(rows), api.count, flush=True)
    assert len(rows) == sum(map(len, wanted.values()))
    f.save(f.HERE, ADD, rows)
    for path in files:
        assert path.parent == temp
        path.unlink(missing_ok=True)
    if not any(temp.iterdir()):
        temp.rmdir()


def setup(collect_now=False):
    print("Base", f.sealed(), flush=True)
    if not collect_now:
        print("Extended", seal(), flush=True)
    e = Environment()
    schedules, scores = assemble(e)
    old(e)
    need = missing(e, schedules)
    print("Need", len(need), sum(map(len, need.values())), flush=True)
    if collect_now and not TABLE.exists():
        collect(e, need)
    attach(e, need)
    if collect_now:
        print("Extended", seal(True), flush=True)
    return e, schedules, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    setup(parser.parse_args().collect)
