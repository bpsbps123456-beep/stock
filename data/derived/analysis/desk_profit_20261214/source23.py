"""Frozen source for the three existing selection plans and executable intraday windows."""
# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "desk_large_selection_20261214"
DEF = PREV / "defense"
BASE = HERE / "inputs_manifest.json"
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
sys.dont_write_bytecode = True
sys.path[:0] = [str(PREV), str(DEF)]
import pandas as pd
import regime22 as reg
from regime22 import h, c
from engine import run
from intraday_input import Get
from gbrc import manifest

SPECS = {"pair5": "pair.D.05.main", "sector8": "sector.A.08.fixed", "sector5": "sector.A.05.main"}
CLOCKS = (5, 15, 25)
TIMES = (5, 9, 15, 19, 25, 29)
LABELS = {"pair5": "결합 5개", "sector8": "업종 보정 8개", "sector5": "업종 보정 5개"}
TMP = Path(tempfile.gettempdir()) / "gbrc_profit_20261214_sip"
FEEDS = ("sessions", "windows", "lows_open", "lows_quote")


def read(label, base=HERE):
    return pd.read_csv(base / (label + ".csv"), float_precision="round_trip")


def save(base, label, rows):
    df = pd.DataFrame(rows)
    path = base / (label + ".csv")
    df.to_csv(path, index=False, lineterminator="\n", float_format="%.13g")
    assert path.stat().st_size < 10000000, (label, path.stat().st_size)
    return df


def dump(base, label, x):
    (base / (label + ".json")).write_bytes(
        (json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    )


def load(label, base=HERE):
    return json.loads((base / (label + ".json")).read_bytes())


def lock(create=False):
    if not create and not BASE.exists():
        raise FileNotFoundError(BASE)
    assert reg.lock() == "7a048a4dc8c2"
    items = {h.ROOT / e["path"] for e in manifest.verify(reg.LOCK)["files"]}
    items.update(
        [
            reg.LOCK,
            HERE / "BRIEF.md",
            HERE / "source23.py",
            h.D / "evaluate.py",
            h.D / "highs.py",
            h.D.parent / "desk_exit_h2_20261212" / "exits.py",
            h.B / "engine.py",
            h.ROOT / "gbrc/manifest.py",
            PREV / "fresh11.csv",
            PREV / "fresh12.csv",
        ]
    )
    items.update(
        DEF / k
        for k in (
            "regime22.py",
            "review22.py",
            "open.csv",
            "quote.csv",
            "daily.csv",
            "book.csv",
            "bias.json",
        )
    )
    items.update(HERE / (k + ".csv") for k in FEEDS)
    return h.seal(
        BASE,
        items,
        "Gen 23. Frozen defense choices, H2 2026 daily panels, FX, actual quote snapshots and derived SIP regular-session minute windows for three candidate sets.",
    )


def selectors():
    return {k: c.Spec.parse(v) for k, v in SPECS.items()}


def gather_keys(s):
    p = s.p
    wanted = defaultdict(set)
    for a in selectors().values():
        # Union is only a data request. It never becomes the eligible universe.
        for start in (None, p.july, *range(p.oct, p.t)):
            switch = start is None
            plan = s.plan(a, start=start, switch=switch)
            path = run(p, plan, detail=True)
            for i, held in path.holdings.items():
                if i >= p.july and (not switch or p.off[i]):
                    wanted[i].update(held)
    assert len(wanted) == 115 and sum(map(len, wanted.values())) == 1553
    return wanted


def summarize(tape, start, span):
    vals = [
        (
            int((pd.Timestamp(bar["t"]).value - start.value) // 60000000000),
            float(bar["o"]),
            float(bar["h"]),
            float(bar["l"]),
            float(bar["c"]),
        )
        for bar in tape
    ]
    assert vals and 0 <= vals[0][0] <= vals[-1][0] < span
    assert all(a[0] < b[0] for a, b in zip(vals, vals[1:]))
    assert all(0 < low <= min(op, cl) <= max(op, cl) <= hi for _, op, hi, low, cl in vals)
    z = {}
    for minute in TIMES:
        sub = [v for v in vals if v[0] >= minute]
        assert sub
        # Store only the sequence of decreasing barriers. It identifies the first
        # crossing for any precommitted sell stop and the next tradeable minute.
        lows = []
        for index, (t, op, hi, low, cl) in enumerate(sub):
            if not lows or low < lows[-1][1]:
                nxt = sub[index + 1] if index + 1 < len(sub) else (None, None)
                lows.append([t, low, nxt[0], nxt[1]])
        z[minute] = dict(
            at=sub[0][0],
            px=sub[0][1],
            high=max(x[2] for x in sub),
            settled=max(x[4] for x in sub),
            count=len(sub),
            floor=lows,
        )
    return dict(
        first=vals[0][0],
        last=vals[-1][0],
        bars=len(vals),
        bar_open=vals[0][1],
        bar_close=vals[-1][4],
        max_high=max(v[2] for v in vals),
        min_low=min(v[3] for v in vals),
        stats=z,
    )


def capture(s):
    p = s.p
    assert not BASE.exists()
    work = gather_keys(s)
    api = Get()
    cal = h.config.market_calendar()
    TMP.mkdir(exist_ok=True, parents=True)
    samples = []

    def job(i):
        day = p.days[i]
        symbols = {p.symbol_at(j, i).replace("-", "."): str(p.tickers[j]) for j in sorted(work[i])}
        assert len(symbols) == len(work[i])
        fn = TMP / (day + ".json")
        start = cal.session_open(day)
        end = cal.session_close(day)
        span = int((end - start).total_seconds() / 60)
        assert span == (210 if day == "2026-11-27" else 390)
        assert all(
            8 <= (start + pd.Timedelta(minutes=m)).tz_convert("Asia/Seoul").hour < 24 for m in TIMES
        )
        if fn.exists():
            contents = json.loads(fn.read_bytes())
            assert contents["symbols"] == symbols and contents["v"] == 1
            return contents
        bars = api.fetch(sorted(symbols), "bars", start, end - pd.Timedelta(seconds=1))
        assert set(bars) == set(symbols), (day, sorted(set(symbols) - set(bars)))
        data = dict(v=1, day=day, symbols=symbols, span=span, records={})
        for raw, name in symbols.items():
            fact = summarize(bars[raw], start, span)
            data["records"][name] = fact
        payload = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
        tmp = fn.with_suffix(".partial")
        tmp.write_bytes(payload)
        tmp.replace(fn)
        return json.loads(payload)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for k, res in enumerate(pool.map(job, sorted(work)), 1):
            samples.append(res)
            if k % 15 == 0 or k == len(work):
                print("regular SIP", k, api.count, flush=True)
    sessions = []
    windows = []
    lows = {k: [] for k in ("open", "quote")}
    for rec in samples:
        day = rec["day"]
        i = p.days.get_loc(day)
        for symbol, source in rec["records"].items():
            j = p.id[symbol]
            data = dict(day=day, symbol=symbol)
            z = source.pop("stats")
            sessions.append(
                dict(
                    **data,
                    span=rec["span"],
                    **source,
                    open_gap=source["bar_open"] * p.scale[i, j] / p.op[i, j] - 1,
                    close_gap=source["bar_close"] / p.raw[i, j] - 1,
                )
            )
            for m in TIMES:
                details = z[str(m)]
                trace = details.pop("floor")
                windows.append(dict(**data, minute=m, **details))
                lows["open" if m in CLOCKS else "quote"].append(
                    dict(**data, minute=m, records=json.dumps(trace, separators=(",", ":")))
                )
    rows = save(HERE, "sessions", sessions)
    save(HERE, "windows", windows)
    for key, z in lows.items():
        save(HERE, "lows_" + key, z)
    print(
        "sessions",
        len(rows),
        rows.bars.sum(),
        "bar coverage",
        rows.bars.sum() / rows.span.sum(),
        flush=True,
    )
    assert len(rows) == 1553
    print(rows[["open_gap", "close_gap"]].abs().quantile([0.50, 0.95, 0.99, 1]))
    print("last first", rows["first"].max())
    for i in sorted(work):
        (TMP / (p.days[i] + ".json")).unlink(missing_ok=True)
    if not any(TMP.iterdir()):
        TMP.rmdir()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", action="store_true")
    ap.add_argument("--seal", action="store_true")
    args = ap.parse_args()
    if BASE.exists():
        print(lock())
    elif args.capture:
        assert reg.lock() == "7a048a4dc8c2"
        capture(c.Research(h.market()))
    elif args.seal:
        print(lock(True))
    else:
        ap.error("Source is not yet sealed.")
