"""Complete the pre-midnight SIP quote panel without deriving signals from its coverage."""

from pathlib import Path
from collections import defaultdict
import argparse
import json
import hashlib
import sys
import tempfile

import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
TARGET = HERE
PAST = HERE.parent / "desk_universe_20261213"
sys.path.insert(0, str(PAST))
import universe as u  # noqa: E402
import acquire  # noqa: E402
from selection import ROOT, manifest, seal, config as config  # noqa: E402

V = u.V
B = V.parent / "defense_h2_20261212"
D = V.parent / "desk_selection_h2_20261212"
T = u.t
LOCK = HERE / "inputs_manifest.json"
SIGNAL = HERE / "signal_manifest.json"
PRE = HERE / "training_manifest.json"
TEMP = Path(tempfile.gettempdir()) / "gbrc_large_20261214"
PANELS = ("tape_warm", "tape_q3", "tape_q4", "quotes_q3", "quotes_q4")


def save(label, rows):
    data = pd.DataFrame(rows)
    dest = TARGET / (label + ".csv")
    data.to_csv(dest, index=False, lineterminator="\n", float_format="%.12g")
    assert dest.stat().st_size < 10_000_000
    return data


def read(label):
    folder = HERE if label in PANELS else TARGET
    return pd.read_csv(folder / (label + ".csv"), float_precision="round_trip")


def dump(label, x):
    (TARGET / (label + ".json")).write_bytes(
        (json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    )


def cached():
    assert u.h.lock() == "7426e2d1988f"
    prior = json.loads(u.LOCK.read_bytes())
    assert prior["combined_sha256"].startswith("f1cafea6ffc1")
    dest = PAST / "supplement.csv"
    orig = next(e for e in prior["files"] if ROOT / e["path"] == dest)
    assert hashlib.sha256(dest.read_bytes()).hexdigest() == orig["sha256"]
    p = T.panel()
    u.h.attach(p)
    u.attach(p)
    return p


def wanted(p):
    targets = defaultdict(set)
    large = set(np.flatnonzero(p.large).tolist())
    prior = set()
    for i in range(p.initial, p.t):
        if i in p.attack:
            prior = set(p.attack[i])
        if i >= p.july:
            keep = large | prior | {p.id[x] for x in ["SPY", "RSP", "USMV", "QQQ", "SPLV"]}
            for j in sorted(keep):
                if np.isfinite(p.op[i, j]) and any(
                    j not in p.quotes[m][i] and (i, j) not in p.blank[m] for m in T.CLOCKS
                ):
                    targets[p.days[i]].add(p.tickers[j])
    return targets


def get_quotes(p):
    need = wanted(p)
    print("Unpriced symbol-days", sum(map(len, need.values())), flush=True)
    work = TEMP / "tape_quotes"
    files = [HERE / (label + ".csv") for label in PANELS[-2:]]
    if all(x.exists() for x in files):
        return
    assert not LOCK.exists()
    old = acquire.old()
    acquire.WORK = work
    work.mkdir(parents=True, exist_ok=True)
    acquire.discover(p, need)
    obs = []
    for day, names in sorted(need.items()):
        i = p.days.get_loc(day)
        for m in T.CLOCKS:
            fn = work / f"quotes-{day}-{m}.json"
            db = json.loads(fn.read_bytes()) if fn.exists() else {}
            for symbol in sorted(names):
                j = p.id[symbol]
                if j in p.quotes[m][i] or (i, j) in p.blank[m]:
                    continue
                idx = (day, symbol, m)
                bid, ask, delay = old[idx] if idx in old else db[symbol] or (None, None, None)
                obs.append(
                    dict(
                        day=day,
                        symbol=symbol,
                        minute=m,
                        bid=bid,
                        ask=ask,
                        delay=delay,
                        source="prior" if idx in old else "sip",
                    )
                )
    table = pd.DataFrame(obs)
    for name, rows in (
        ("quotes_q3", table[table.day < "2026-10-01"]),
        ("quotes_q4", table[table.day >= "2026-10-01"]),
    ):
        if not (HERE / (name + ".csv")).exists():
            save(name, rows)
    attach(p)
    assert not wanted(p)
    print("additional", len(obs), "observed", table.bid.count(), flush=True)
    if work.resolve().parent == TEMP.resolve() and work.name == "tape_quotes":
        for day in need:
            for m in T.CLOCKS:
                (work / f"quotes-{day}-{m}.json").unlink(missing_ok=True)
        if not any(work.iterdir()):
            work.rmdir()


def attach(p):
    df = pd.concat([read(key) for key in PANELS[-2:]], ignore_index=True)
    assert not df.duplicated(["day", "symbol", "minute"]).any()
    for z in df.itertuples():
        i, j, m = p.days.get_loc(z.day), p.id[z.symbol], z.minute
        assert j not in p.quotes[m][i] and (i, j) not in p.blank[m]
        if pd.isna(z.bid):
            assert pd.isna(z.ask) and pd.isna(z.delay)
            p.blank[m].add((i, j))
        else:
            assert 0 < z.bid <= z.ask and 0 <= z.delay < 240 and p.scale[i, j] > 0
            p.quotes[m][i][j] = (z.bid * p.scale[i, j], z.ask * p.scale[i, j])


def sources():
    assert u.lock() == "f1cafea6ffc1"
    listed = {ROOT / e["path"] for e in manifest.verify(u.LOCK)["files"]}
    listed.update(
        [
            u.LOCK,
            HERE / "BRIEF.md",
            HERE / "PRICE.md",
            ROOT / "gbrc/overfit.py",
            B / "intraday_input.py",
        ]
    )
    for folder, names in [
        (
            PAST,
            "universe.py replay_pool.py fund_quotes.py matched.py sector_results.csv returns.csv",
        ),
        (V, "split_daily.csv defense.csv controls.csv defense_stress.py"),
        (V.parent / "desk_time_volume_5_20261213", "summary.csv"),
        (D, "cap_check.py challenge.py blend.py cap.py acquire.py selection.py verify.py"),
    ]:
        listed.update(folder / item for item in names.split())
    return listed | {HERE / (label + ".csv") for label in PANELS[:3]}


def training_lock(create=False):
    if not PRE.exists() and not create:
        raise FileNotFoundError(PRE)
    return seal(
        PRE,
        sources() - {HERE / "tape_q4.csv"},
        "Q3 and July-August, August-September selections. All new order inputs cut at 2026-09-29, all price and return rows cut at 2026-09-30 before calculation.",
    )


def lock(with_quotes=True, create=False):
    if not SIGNAL.exists() and not create:
        raise FileNotFoundError(SIGNAL)
    manifest.verify(PRE)
    items = sources() | {PRE}
    digest = seal(
        SIGNAL,
        items,
        "2026 H2 large-cap studies 20 and 21. Prior stock lists, SIP, corporate events, KRW, frozen baselines, sector diagnostics and 30-minute summaries.",
    )
    if not with_quotes:
        return digest
    if not LOCK.exists() and not create:
        raise FileNotFoundError(LOCK)
    return seal(
        LOCK,
        items | {SIGNAL, *(HERE / (label + ".csv") for label in PANELS[-2:])},
        "2026 H2 studies 20 and 21. All signal inputs plus full coverage attempts at US open +5, +15 and +25 minutes. Unobserved quotes stay blank.",
    )


def market(with_quotes=True):
    digest = lock(with_quotes=with_quotes)
    p = cached() if with_quotes else T.pair.setup()
    if with_quotes:
        attach(p)
        assert not wanted(p)
    p.generation20 = digest
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", action="store_true")
    ap.add_argument("--seal", action="store_true")
    ap.add_argument("--signals", action="store_true")
    flags = ap.parse_args()
    if flags.seal or LOCK.exists():
        print("locked", lock(with_quotes=not flags.signals, create=flags.seal))
    elif flags.capture:
        get_quotes(cached())
    else:
        print("Pending", sum(map(len, wanted(cached()).values())))
