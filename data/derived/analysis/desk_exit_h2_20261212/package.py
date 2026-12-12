"""Freeze the exact dated universe, prices and executable parts of the intraday record."""

from __future__ import annotations

import gzip
import importlib.util
import json

import numpy as np
import pandas as pd
from collect import (
    HERE,
    ROOT,
    REF,
    BASE,
    TEMP,
    MINUTES,
    DATES,
    FUNDS,
    funds,
    universe,
    requests_by_day,
    verify_replay,
)
from desk import strategies as S
from gbrc import manifest


def save(data, name):
    data.to_csv(HERE / (name + ".csv"), index=False, float_format="%.15g", lineterminator="\n")


def write_lock(path, files, provider):
    meta = manifest.write(path, files, provider=provider)
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    return manifest.sha12(meta)


def membership():
    lock = HERE / "daily_manifest.json"
    if lock.exists():
        print("daily", manifest.sha12(manifest.verify(lock)))
        return
    manifest.verify(REF / "inputs_manifest.json")
    manifest.verify(BASE / "inputs_manifest.json")
    raw, split, adj = [
        pd.read_csv(TEMP / (key + ".csv")).set_index(["symbol", "day"])
        for key in ("raw", "split", "split,spin-off")
    ]
    assert raw.index.equals(split.index) and raw.index.equals(adj.index)
    assert np.abs(raw.cl / adj.cl - 1).max() < 0.002
    assert np.abs(raw.cl / split.cl - 1).max() < 0.002
    save(raw.reset_index(), "extra_daily")
    spec = importlib.util.spec_from_file_location("reference_desk", REF / "study.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    snaps = funds()
    books, _ = ref.books(snaps)
    first = DATES[0]
    rows, starts, validation = [], [], []
    paths = set()
    for label, b in books.items():
        path = S.run_model(b)
        for k, day in enumerate(path.days):
            if day < first:
                continue
            if day == first:
                for key in path.weights[k - 1]:
                    starts.append((label, key))
            if day in path.rebalances:
                validation.extend(
                    (label, day, b.ticker[key], v) for key, v in path.rebalances[day].items()
                )
            pdf = S.latest_before(b.pdfs, day)
            assert pdf < day
            for fund in FUNDS:
                paths.add(ROOT / "data/normalized/etf_holdings" / f"{pdf}_{fund}.json")
            if label == "Union":
                continue
            for key, w in sorted(b.weights(pdf).items()):
                if w > 0:
                    rows.append((day, pdf, label, key, b.ticker[key], b.sector[key], w))
    names = sorted(universe())
    df = pd.DataFrame(rows, columns=["day", "pdf", "fund", "key", "symbol", "sector", "nav"])
    assert set(df.symbol) <= set(names)
    for col in ("key", "sector"):
        assert df.groupby("symbol")[col].nunique().max() == 1
    save(df, "membership")
    save(pd.DataFrame(starts, columns=["fund", "key"]), "inherited")
    save(pd.DataFrame(validation, columns=["fund", "day", "symbol", "weight"]), "weekly_check")
    daily = books["Union"].adj[sorted(set(names) | {"QQQ", "SOXX"})].loc["2026-01-02" : DATES[1]]
    assert len(daily) == 238
    save(daily.copy().reset_index(names="day"), "signal_closes")
    paths.update(
        [
            REF / "inputs_manifest.json",
            REF / "adj_close.csv",
            BASE / "inputs_manifest.json",
            ROOT / "watchlist.py",
            ROOT / "desk/strategies.py",
            ROOT / "desk/config.py",
            ROOT / "gbrc/etf/market.py",
        ]
    )
    write_lock(
        HERE / "source_proof.json",
        list(paths),
        "Lineage of dated fund weights and ranking closes. No live inputs.",
    )
    print(
        "daily",
        write_lock(
            lock,
            [
                HERE / (name + ".csv")
                for name in ("signal_closes", "weekly_check", "inherited", "membership", "extra_daily")
            ]
            + [HERE / "source_proof.json", HERE / "BRIEF.md", BASE / "inputs_manifest.json"],
            "Desk SIP daily bars, prior available US listings and NAV, GBRC ranking closes",
        ),
        flush=True,
    )
    print("names", len(names), "rows", len(df), "weekly", len(validation))


def intraday():
    lock = HERE / "inputs_manifest.json"
    if lock.exists():
        print("all", manifest.sha12(verify_replay()))
        return
    manifest.verify(HERE / "daily_manifest.json")
    wanted = list(requests_by_day(universe()))
    assert all((TEMP / (day + ".json.gz")).is_file() for day, *_ in wanted)
    rows = []
    for day, names, op, end in wanted:
        with gzip.open(TEMP / (day + ".json.gz"), "rt", encoding="utf-8") as f:
            obj = json.load(f)
        assert names == obj["universe"]
        for symbol, obs in sorted(obj["rows"].items()):
            z = np.array(obs, dtype=float)
            if not len(z):
                continue
            assert (
                (np.diff(z[:, 0]) > 0).all()
                and z[0, 0] >= 0
                and z[-1, 0] < (end - op).total_seconds() / 60
            )
            assert (z[:, 1:5] > 0).all()
            assert (z[:, 2] >= z[:, 4]).all() and (z[:, 3] <= z[:, 4]).all()
            row = dict(
                day=day,
                symbol=symbol.replace(".", "-"),
                n=len(z),
                first=int(z[0, 0]),
                opening=z[0, 1],
                high=z[:, 2].max(),
                low=z[:, 3].min(),
                last=int(z[-1, 0]),
                final=z[-1, 4],
            )
            for minute in MINUTES:
                y = z[z[:, 0] >= minute]
                if len(y):
                    j = int(y[:, 2].argmax())
                    fields = dict(
                        first=int(y[0, 0]),
                        px=y[0, 1],
                        high=y[j, 2],
                        highminute=int(y[j, 0]),
                        low=y[:, 3].min(),
                        close=y[:, 4].max(),
                        second=np.sort(y[:, 2])[-2] if len(y) > 1 else None,
                    )
                    row.update({k + str(minute): v for k, v in fields.items()})
            rows.append(row)
    frame = pd.DataFrame(rows)
    assert not frame.duplicated(["day", "symbol"]).any()
    save(frame, "intraday")
    print(
        "all",
        write_lock(
            lock,
            [
                HERE / "intraday.csv",
                HERE / "daily_manifest.json",
                BASE / "inputs_manifest.json",
                BASE / "comparison.csv",
                BASE / "scores.py",
                BASE / "engine.py",
                REF / "returns.csv",
            ],
            "2026 H2. Alpaca SIP regular minutes, locked daily panel, references and timing.",
        ),
        flush=True,
    )
    print(len(frame), "symbol-days", frame.n.sum(), "1-minute bars")


if __name__ == "__main__":
    import sys

    membership()
    if "--daily" not in sys.argv:
        intraday()
