"""Frozen market data, closed-candle state and input locks shared by this study."""

from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
A = HERE.parent
PRIOR = A / "astra_20261214"
EXEC = A / "soxs_execution_20261212"
sys.path[:0] = [str(PRIOR), str(ROOT)]
from gbrc import manifest
import minute as prior
from signals import features, signals
from sources import ET, JUL, OCT, END, MIN, INF, MONTHS, tradable
from sources import kst as kst, DAY as DAY, KST as KST
from replay import Trade as Trade
from account import numbers as numbers, interval as interval
from fetch_alpaca import URL, keys

LOCK = HERE / "inputs_manifest.json"
MONDAY = pd.Timestamp("2026-12-14", tz=ET).value
ASOF = MONDAY
PARTS = ("trend", "momentum", "strength", "volume", "htf")
WIN = {
    "H2": (JUL, END),
    "Q3": (JUL, OCT),
    "Q4": (OCT, END),
    "Nov+": (MONTHS[4], END),
    "recent": (pd.Timestamp("2026-11-20 16:00", tz=ET).value, END),
}
WIN.update({f"M{i + 7}": (a, b) for i, (a, b) in enumerate(zip(MONTHS, MONTHS[1:]))})


def save(df, filename, folder=HERE):
    data = pd.DataFrame(df).to_csv(index=False, lineterminator="\n", float_format="%.13g").encode()
    assert len(data) < 10000000, filename
    (folder / filename).write_bytes(data)


def write_json(obj, name, folder=HERE):
    (folder / name).write_bytes(
        (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    )


def read(name):
    return pd.read_csv(HERE / name, float_precision="round_trip")


def seal(lock, files, label):
    items = set(Path(f).resolve() for f in files)
    assert all(f.is_relative_to(ROOT) for f in items)
    if not lock.exists():
        manifest.write(lock, items, provider=label)
        # Nested manifests must keep the original Windows bytes on checkout.
        lock.write_bytes(lock.read_text(encoding="utf8").replace("\n", "\r\n").encode())
    m = manifest.verify(lock)
    assert {ROOT / e["path"] for e in m["files"]} == items
    assert m["combined_sha256"] == manifest.build(items)["combined_sha256"]
    print(lock.name, manifest.sha12(m), flush=True)
    return manifest.sha12(m)


def extra_bars(start, end):
    """ET upper bound excluded. Do not ask the provider for any later observation."""
    import requests

    assert end <= pd.Timestamp.now(tz="UTC").value
    stamp = lambda t: pd.Timestamp(t, tz="UTC").isoformat()
    q = dict(
        symbols="SOXS",
        timeframe="1Min",
        start=stamp(start),
        end=stamp(end - MIN),
        limit=10000,
        sort="asc",
        feed="sip",
        adjustment="split",
    )
    r = requests.get(URL, headers=keys(), params=q, timeout=45)
    r.raise_for_status()
    raw = r.json()
    assert not raw.get("next_page_token")
    z = pd.DataFrame(raw["bars"]["SOXS"])[list("tohlcv")]
    z.t = pd.to_datetime(z.t, utc=True).dt.as_unit("ns").astype("int64")
    assert z.t.between(start, end - MIN).all() and (z.t.diff().dropna() > 0).all()
    assert (z.l.le(z[["o", "c"]].min(axis=1)) & z.h.ge(z[["o", "c"]].max(axis=1))).all()
    return z


def lock_inputs():
    if not LOCK.exists() and not (HERE / "before_open.csv").exists():
        z = extra_bars(MONDAY - 180 * MIN, MONDAY)
        assert len(z) == 180
        save(z, "before_open.csv")
    files = {
        PRIOR / x
        for x in (
            "minute.py",
            "signals.py",
            "sip.csv",
            "xnys.csv",
            "minute_summary.csv",
            "minute_daily.csv",
            "inputs_manifest.json",
        )
    }
    proof = json.loads((PRIOR / "inputs_manifest.json").read_bytes())
    for e in proof["files"]:
        p = ROOT / e["path"]
        if p.suffix == ".parquet" or p.name in (
            "sip.csv",
            "xnys.csv",
            "engine.py",
            "account.py",
            "sources.py",
            "replay.py",
            "ledger.csv",
            "execution.csv",
            "inputs.py",
        ):
            assert hashlib.sha256(p.read_bytes()).hexdigest() == e["sha256"], p.name
            files.add(p)
    files |= {
        EXEC / "results/raw_signals.csv",
        A / "soxs_five_20261212/results/ledger.csv",
        HERE / "before_open.csv",
        HERE / "BRIEF.md",
        ROOT / "gbrc/overfit.py",
    }
    return seal(
        LOCK,
        files,
        "SOXS, SOXL Alpaca SIP/BOATS split-adjusted, XNYS, previous Astra & R1/B50 ledgers; ET 12/14 preceding 180 minutes sealed separately from outcomes.",
    )


def dates():
    cal = pd.read_csv(PRIOR / "xnys.csv", index_col=0)
    cal = cal.loc["2026-07-01":"2026-12-11"].copy()
    assert len(cal) == 115
    return pd.DatetimeIndex(cal.index, tz=ET).as_unit("ns").asi8


def et(t):
    return (
        pd.Timestamp(int(t), tz="UTC").tz_convert(ET).strftime("%Y-%m-%d %H:%M") if t != INF else ""
    )


def extend(m, extra):
    """Append a separately sealed post-weekend SIP sample without changing Friday's tape."""
    import copy

    m = copy.copy(m)
    assert extra.t.iloc[0] > m.t[-1]
    for key in "tohlcv":
        setattr(m, key, np.r_[getattr(m, key), extra[key].values])
    m.ends = m.t + MIN
    m.n = len(m.t)
    dt = pd.DatetimeIndex(extra.t, tz="UTC").tz_convert(ET)
    m.wall = np.r_[m.wall, dt.hour * 60 + dt.minute]
    m.ok = np.r_[m.ok, np.ones(len(dt), bool)]
    m.available = np.flatnonzero(tradable(m.t) & m.ok)
    m.rth = np.r_[m.rth, (extra.t >= MONDAY + 570 * MIN) & (extra.t < MONDAY + 960 * MIN)]
    m.auction = np.r_[m.auction, extra.t == MONDAY + 960 * MIN]
    m.feed = np.r_[m.feed, np.repeat("sip", len(dt))]
    return m


def chart(m):
    b = prior.bars(m, 15)
    z = features(b, details=True)
    z[["o", "h", "l", "v"]] = b[["o", "h", "l", "v"]]
    for side in ("long", "short"):
        assert (z[[side + "_" + x for x in PARTS]].sum(axis=1) == z[side]).all()
    spread = (b.h - b.l).replace(0, np.nan)
    z["loc"] = ((b.c - b.l) / spread).fillna(0.5)
    z["body"] = ((b.c - b.o) / spread).fillna(0)
    z["wick"] = ((b.h - np.maximum(b.c, b.o)) / spread).fillna(0)
    z["piv"] = (
        b.h.shift(5)
        .where((b.h.shift(5) == b.h.rolling(11).max()) & (b.h.shift(5) > b.h.rolling(5).max()))
        .ffill()
    )
    z["ceiling20"] = b.h.rolling(20).max().shift()
    z["r1h"] = b.c.pct_change(4)
    z["r4h"] = b.c.pct_change(16)
    z["r15"] = b.c.pct_change()
    # Regular-session levels first become usable after the session actually ends.
    reg = m.rth & (m.t >= b.index[0] - 15 * MIN)
    groups = m.closes.searchsorted(m.t[reg], side="right")
    daily = (
        pd.DataFrame({"t": m.closes[groups], "h": m.h[reg], "l": m.l[reg], "c": m.c[reg]})
        .groupby("t")
        .agg(dict(h="max", l="min", c="last"))
    )
    daily = daily[daily.index <= m.ends[-1]]
    daily.columns = ["pdh", "pdl", "pdc"]
    z[daily.columns] = daily.reindex(z.index, method="ffill")
    z["buy"], z["sell"] = signals(z, "70")
    return z


def visible():
    d = pd.read_csv(EXEC / "results/raw_signals.csv", float_precision="round_trip")
    result = {}
    for rule in ("b50", "r1"):
        raw = d[d.rule == rule].copy()
        free = -1
        flags = []
        for x in raw.itertuples():
            flags.append(x.signal >= free)
            if flags[-1]:
                free = x.ready
        assert np.array_equal(flags, raw.visible)
        g = raw[raw.visible]
        assert (g.signal <= g.entry).all()
        result[rule] = g
    return result


if __name__ == "__main__":
    lock_inputs()
