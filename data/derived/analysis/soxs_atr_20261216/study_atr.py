"""SOXS stop overlays on unchanged, timestamped chart alerts. No network or orders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
A, ROOT = HERE.parent, HERE.parents[3]
AST, EXEC = A / "astra_20261214", A / "soxs_execution_20261212"
OLD, AD = A / "soxs_b50_july_20261214", A / "astra_daily_20261214"
CACHE = Path(tempfile.gettempdir()) / "gbrc_r1_open_20261215"
PINE = A / "raw_rescan_20261211/pine"
LOCK = HERE / "inputs_manifest.json"
sys.path[:0] = [str(AST), str(ROOT)]
import minute as prior  # noqa: E402
from sources import ET as ET, JUL, OCT, END, MONTHS, MIN, INF, tradable, kst as kst  # noqa: E402
from account import numbers as numbers, Clock as Clock  # noqa: E402
from replay import Trade, thresholds  # noqa: E402
from gbrc import manifest, overfit as overfit  # noqa: E402

RULES = ("r1", "v3", "low", "gap", "day")
WIDTH = {"r1": 0.05, "v3": 0.08, "low": 0.10}
COMMON = ("base", "entry", "refresh", "raise", "minute")
DEC = MONTHS[5]
PERIODS = {
    "Q3": (JUL, OCT),
    "Q4": (OCT, END),
    "M10": (OCT, MONTHS[4]),
    "M11": (MONTHS[4], DEC),
    "M12": (DEC, END),
}
MONTH = [(MONTHS[i - 2], MONTHS[i], MONTHS[i + 1]) for i in range(3, 6)]


def menu(rule):
    return COMMON + (("wider", "scale") if rule in WIDTH else ())


def read(f):
    return pd.read_csv(f, float_precision="round_trip")


def save(name, data):
    out = pd.DataFrame(data).to_csv(index=False, lineterminator="\n", float_format="%.13g").encode()
    assert len(out) < 10_000_000
    (HERE / (name + ".csv")).write_bytes(out)


def verify():
    # Do not make a fresh source request. The earlier R1 study can reconstruct this cache.
    manifest.verify(A / "r1_open_20261215/inputs_manifest.json", CACHE)
    files = [
        HERE / "BRIEF.md",
        ROOT / "gbrc/overfit.py",
        ROOT / "gbrc/manifest.py",
        *(
            EXEC / name
            for name in (
                "results/ledger.csv",
                "results/execution.csv",
                "sources.py",
                "account.py",
                "replay.py",
            )
        ),
        *(AST / name for name in ("minute.py", "signals.py", "sip.csv", "xnys.csv")),
        *(
            A / "r1_open_20261215" / name
            for name in ("prepare.py", "study.py", "inputs_manifest.json")
        ),
        A / "r1_entry_20261215/summary.csv",
        *(CACHE / name for name in ("bars.csv", "signals.csv")),
        OLD / "results/ledger.csv",
        AD / "current_ledger.csv",
        A / "soxs_five_20261212/inputs.py",
        A / "soxs_minute_run_20261211/cache/m1_SOXS.parquet",
        A / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet",
        A / "red_run_short_20261207/r1_soxs_v3.pine",
        A / "soxs_early_low_hold_20261211/soxs_low_rebound.pine",
        *(
            PINE / f
            for f in (
                "soxs_rest_and_go_v3.pine",
                "soxs_keeps_going_v3.pine",
                "soxl_kimchi_gap_v3.pine",
            )
        ),
    ]
    with tempfile.TemporaryDirectory(prefix="gbrc_soxs_atr_") as fold:
        tmp = Path(fold)
        copies = []
        for src in files:
            dest = tmp / (
                src.relative_to(ROOT) if src.is_relative_to(ROOT) else Path("r1_temp") / src.name
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            if src.suffix == ".parquet":
                shutil.copyfile(src, dest)
            else:
                dest.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
            copies.append(dest)
        with patch.object(manifest, "ROOT", tmp):
            if not LOCK.exists():
                manifest.write(
                    LOCK,
                    copies,
                    provider="Split-adjusted SOXS SIP/BOATS plus XNYS, chart alerts, rule sources. LF normalization. r1_temp = gbrc_r1_open_20261215.",
                )
                LOCK.write_bytes(LOCK.read_bytes().replace(b"\r\n", b"\n"))
            obj = manifest.verify(LOCK, tmp)
            assert manifest.build(copies)["combined_sha256"] == obj["combined_sha256"]
    print("input", manifest.sha12(obj), flush=True)
    return manifest.sha12(obj)


def volatility(m):
    bars = prior.bars(m, 15)
    av = prior.features(bars).atr
    frac = av / bars.c
    factor = (frac / frac.shift().rolling(92).median()).clip(1, 1.5).to_numpy()
    t = bars.index.to_numpy()
    a = av.to_numpy()
    z = t.searchsorted(m.t, side="right") - 1
    known = np.flatnonzero(m.t >= JUL)
    assert np.all(t[z[known]] <= m.t[known])
    assert np.isfinite(factor[z[known]]).all()
    assert (a[z[known]] > 0).all()
    # Model a real-time preview just AFTER the previous minute has closed.
    # A running high/low is from the current 15-minute group only. Wilder smoothing
    # always reuses the previous confirmed ATR, never the previous preview.
    start = np.flatnonzero(m.t >= t[0])[0]
    bucket = m.t[start:] - m.wall[start:].astype("int64") % 15 * MIN
    sub = pd.DataFrame({"hi": m.h[start:], "lo": m.l[start:]}).groupby(bucket)
    h = sub.hi.cummax().to_numpy()
    low = sub.lo.cummin().to_numpy()
    prev = bars.c.to_numpy()[z[start:]]
    updated = (13 * a[z[start:]] + np.maximum(h, prev) - np.minimum(low, prev)) / 14
    completed = m.ends[start:] == bucket + 15 * MIN
    ix = completed & (m.t[start:] >= JUL)
    np.testing.assert_allclose(updated[ix], a[z[start:][ix] + 1], rtol=1e-11)
    preview = a[z].copy()
    within = np.flatnonzero(bucket[1:] == bucket[:-1])
    preview[start + within + 1] = updated[within]
    m.atime, m.atr, m.factor, m.partial = t[z], a[z], factor[z], preview
    # The first minute of every 15m interval uses only completed information.
    edge = known[m.wall[known] % 15 == 0]
    np.testing.assert_array_equal(m.partial[edge], m.atr[edge])
    return int(ix.sum())


@dataclass(frozen=True)
class Signal:
    no: int
    rule: str
    plan: int
    i: int
    until: int


def orders(m):
    df = read(EXEC / "results/ledger.csv")
    chart = df.query("scenario=='chart' and rule!='b50'")
    b = read(OLD / "results/ledger.csv").query("window=='h2' and code=='T8a180'")
    assert len(b) == 103
    rows = [(r.rule, r.plan, r.exit) for r in chart.itertuples()]
    for r in b.itertuples():
        plan, expires = [pd.Timestamp(t, tz="Asia/Seoul").value for t in (r.signal_kst, r.end_kst)]
        rows.append(("v3", plan, expires))
    candidates = {k: [] for k in RULES}
    for no, (rule, plan, expires) in enumerate(sorted(rows, key=lambda x: x[1])):
        if not tradable(plan):
            continue
        i = m.first_open(plan + MIN)
        if i < 0 or not tradable(m.t[i]) or m.t[i] >= expires:
            continue
        entry = m.t[i]
        if rule == "gap":
            # Time exit (09:45) is scheduled from the open. No future exit price input.
            end = m.opens[m.opens.searchsorted(entry)] + 15 * MIN
            assert end == expires
        else:
            end = m.closes[m.closes.searchsorted(entry, "right") + int(rule != "day")]
        assert m.atime[i] <= entry and plan < entry < end
        candidates[rule].append(Signal(no, rule, int(plan), i, int(end)))
    return candidates


def widths(rule, mode, price, initial, ratio, atr, elapsed, allowed, common=None):
    """Return the scheduled distance to the entry, as a fraction of entry price."""
    if mode in ("entry", "refresh", "raise", "minute"):
        width = 3 * initial / price
        if mode == "entry":
            return np.full(len(atr), width)
        v = np.r_[width, 3 * atr / price]
        last = np.maximum.accumulate(np.where(allowed, np.arange(1, len(v)), 0))
        out = v[last]
        return np.minimum.accumulate(np.minimum(width, out)) if mode == "raise" else out
    if mode == "percent":
        assert common is not None and 0 < common < 1
        return np.full(len(atr), common)
    width = WIDTH.get(rule, np.inf)
    if rule == "v3":
        level = (elapsed >= 180).astype(int) + (elapsed >= 480)
        phase = np.maximum.accumulate(np.where(allowed, level, 0))
        base = np.array([0.08, 0.06, 0.04])[phase]
    else:
        base = np.full(len(atr), width)
    if mode == "wider":
        return np.maximum(base, 3 * initial / price)
    if mode == "scale":
        return base * ratio
    assert mode == "base"
    return base


@dataclass(frozen=True)
class Replay(Trade):
    policy: str = "base"
    initial: float = np.nan
    final: float = np.nan
    changes: int = 0
    lowered: int = 0
    afterhours: bool = False


def simulate(m, s, mode, scenario="main", common=None, quote=None):
    i, r = s.i, s.rule
    t, price = int(m.t[i]), m.o[i]
    tick = None
    if quote is not None:
        price, tick = quote
        assert price > 0 and tick > 0
    a = m.t.searchsorted(t + (5 if r == "r1" else 1) * MIN)
    b = m.t.searchsorted(s.until)
    cut = slice(a, b)
    starts = m.t[cut]
    can = m.ok[cut] & (tradable(starts) | (scenario == "auto"))
    vol = m.partial if mode == "minute" else m.atr
    # The line at entry precedes all scheduled changes, including a change before
    # the first protected minute (e.g. R1's five-minute waiting period).
    w = widths(
        r,
        mode,
        price,
        m.atr[i],
        m.factor[i],
        np.r_[m.atr[i], vol[cut]],
        np.r_[0, (starts - t) // MIN],
        np.r_[True, can],
        common,
    )
    lines = price * (1 - w[1:])
    if r in WIDTH:
        goal, touch, _ = thresholds("b50" if r == "v3" else r, price, tick)
    else:
        goal = touch = np.inf
    reg = scenario == "regular" or r == "low"
    high, low = m.h[cut], m.l[cut]
    if reg:
        auction = m.auction[cut] & (r != "v3")
        high = np.where(m.rth[cut], high, np.where(auction, m.o[cut], -np.inf))
        low = np.where(m.rth[cut], low, np.where(auction, m.o[cut], np.inf))
    hit = np.flatnonzero((low <= lines) | (high >= touch))
    both = outside = False
    if len(hit):
        k = int(hit[0])
        j = a + k
        stop = bool(low[k] <= lines[k])
        both = stop and bool(high[k] >= touch)
        if r == "v3" and m.o[j] >= touch:
            stop = False
        when = int(m.t[j] if reg and m.auction[j] else m.ends[j])
        if stop:
            sold, reason = min(lines[k], m.o[j]), "stop"
        else:
            sold, reason = goal if r == "v3" else max(goal, m.o[j]), "target"
        outside = not (m.rth[j] or (reg and m.auction[j]))
        w = w[: k + 2]
    elif s.until >= END:
        when, sold, reason = INF, np.nan, "open"
    elif r == "gap":
        when, sold, reason = s.until, m.mark(s.until), "time"
    else:
        when, sold, reason = s.until, m.auction_px(s.until), "close"
    if r not in WIDTH and mode == "base":
        w = np.array([np.nan])
    changes = np.diff(w)
    assert when > t
    if mode == "raise":
        assert not (changes > 1e-12).any()
    return Replay(
        s.no,
        r,
        s.plan,
        t,
        when,
        price,
        sold,
        reason,
        both,
        mode,
        w[0],
        w[-1],
        int((abs(changes) > 1e-12).sum()),
        int((changes > 1e-12).sum()),
        outside,
    )


def book(xs, start=JUL, end=END):
    slots = []
    free = start
    for x in xs:
        if x.plan < free or x.entry >= end:
            continue
        slots.append(x)
        free = x.exit + int(x.rule == "v3" and x.why == "close")
    assert all(x.exit <= y.plan for x, y in zip(slots, slots[1:]))
    return slots


def match(books):
    df = read(EXEC / "results/ledger.csv").rename(columns={"entry_px": "paid", "exit_px": "sold"})
    v = read(AD / "current_ledger.csv")
    checked = {}
    for case in ("main", "regular"):
        key = "lag1" if case == "main" else case
        for r in RULES:
            ref = (
                v[v.book == key + "_v3"] if r == "v3" else df[(df.rule == r) & (df.scenario == key)]
            )
            xs = book(books[r, case, "base"])
            for k in ("plan", "entry", "exit", "paid", "sold", "reason"):
                got = [getattr(x, "why" if k == "reason" else k) for x in xs]
                if k in ("paid", "sold"):
                    np.testing.assert_allclose(
                        got, ref[k], atol=1e-8, rtol=0, err_msg=f"{r} {case} {k}"
                    )
                else:
                    np.testing.assert_array_equal(got, ref[k], err_msg=f"{r} {case} {k}")
            checked[r + "_" + case] = len(xs)
    print("Verified ledgers", checked, flush=True)
    return checked


def prepare():
    digest = verify()
    m = prior.tape("SOXS")
    checks = {"input": digest, "bars": volatility(m)}
    sources = orders(m)
    pools = {}
    constant = {}
    for r in RULES:
        for scenario in ("main", "regular", "auto"):
            for policy in menu(r):
                pools[r, scenario, policy] = [simulate(m, s, policy, scenario) for s in sources[r]]
        train = book(pools[r, "main", "base"], JUL, OCT)
        constant[r] = float(
            np.median([3 * m.atr[m.t.searchsorted(x.entry)] / x.paid for x in train])
        )
        pools[r, "main", "percent"] = [
            simulate(m, s, "percent", common=constant[r]) for s in sources[r]
        ]
    checks["baseline"] = match(pools)
    checks["training_medians"] = constant
    return m, pools, checks


if __name__ == "__main__":
    prepare()
