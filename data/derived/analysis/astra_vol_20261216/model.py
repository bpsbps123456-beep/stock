"""SOXS Astra replay. All trigger, fill, accounting and clock conventions come from earlier studies."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT, A = HERE.parents[3], HERE.parent
AD, AST, EX = A / "astra_daily_20261214", A / "astra_20261214", A / "soxs_execution_20261212"
sys.path[:0] = [str(AD), str(ROOT)]
import market as mk  # noqa: E402
from market import ET, JUL, OCT, END, MIN, DAY, INF, MONTHS, Trade, tradable, prior  # noqa: E402
from rules import Engine, BASE  # noqa: E402
from gbrc import manifest  # noqa: E402

LOCK = HERE / "inputs_manifest.json"
# Keep the study tied to the original fixed-stop version after the live Pine changes.
BASELINE_REV = "6d85426d533d68a0236f7d808e4edcdeb06f4e07"
TAIL = "before_open open_prices finish_prices carry_prices_12 carry_prices_14 carry_prices_17 carry_prices_20 carry_prices_2330 carry_prices_06".split()
LAST = pd.Timestamp("2026-12-15 20:00", tz=ET).value
DEC = MONTHS[5]
SPANS = {
    "Q3": (JUL, OCT),
    "Q4": (OCT, END),
    "Oct": (OCT, MONTHS[4]),
    "Nov": (MONTHS[4], DEC),
    "Dec": (DEC, END),
    "extra": (END, LAST),
    "Q4plus": (OCT, LAST),
    "DecPlus": (DEC, LAST),
    "all": (JUL, LAST),
}
SOURCES = "native p100 p460 p1840 slot rv100".split()
MAPS = "lin thirds half top".split()
MODES = "entry reset both tighten expand day".split()
FIX = {f"F{i}": i / 100 for i in range(150, 301, 25)}
DYN = ["_".join(x) for x in product(SOURCES, MAPS, MODES)]
GRID = [*FIX, *DYN]
MAIN = "p100_lin_entry"
INVERSE = "reverse_lin_entry"
BOOKS = ["F150", "F225", "F300", *("p100_lin_" + x for x in MODES), INVERSE]


def read(file):
    return pd.read_csv(file, float_precision="round_trip")


def save(file, rows):
    mk.save(rows, file + ".csv", HERE)


def lock():
    tail = HERE / "dec15_close.csv"
    if not LOCK.exists() and not tail.exists():
        z = mk.extra_bars(LAST - 240 * MIN, LAST)
        assert np.array_equal(z.t, np.arange(LAST - 240 * MIN, LAST, MIN))
        save("dec15_close", z)
    inputs = [
        HERE / "BRIEF.md",
        tail,
        ROOT / "gbrc/overfit.py",
        ROOT / "gbrc/manifest.py",
        *(
            AST / f
            for f in (
                "signals.py",
                "minute.py",
                "sip.csv",
                "xnys.csv",
                "minute_summary.csv",
                "gpt-6.3-astra-indicator-soxs.pine",
            )
        ),
        *(EX / f for f in ("replay.py", "sources.py", "account.py")),
        *(AD / f for f in ("market.py", "rules.py", "stress_ledger.csv", "first_quotes.csv")),
        *(AD / (s + ".csv") for s in TAIL),
        A / "soxs_five_20261212/inputs.py",
        A / "soxs_minute_run_20261211/cache/m1_SOXS.parquet",
        A / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet",
    ]
    with tempfile.TemporaryDirectory(prefix="astra_vol_") as folder:
        tmp = Path(folder)
        paths = []
        for src in inputs:
            dst = tmp / src.relative_to(ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.suffix == ".parquet":
                shutil.copyfile(src, dst)
            elif src.suffix == ".pine":
                baseline = subprocess.check_output(
                    ["git", "show", f"{BASELINE_REV}:{src.relative_to(ROOT).as_posix()}"], cwd=ROOT
                )
                dst.write_bytes(baseline.replace(b"\r\n", b"\n"))
            else:
                dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
            paths.append(dst)
        with patch.object(manifest, "ROOT", tmp):
            if not LOCK.exists():
                manifest.write(
                    LOCK,
                    paths,
                    provider="SOXS Alpaca SIP and BOATS, split adjusted, XNYS. LF text, original parquet.",
                )
                LOCK.write_bytes(LOCK.read_bytes().replace(b"\r\n", b"\n"))
            m = manifest.verify(LOCK, tmp)
            assert m["combined_sha256"] == manifest.build(paths)["combined_sha256"]
    print("Input", manifest.sha12(m), flush=True)
    return manifest.sha12(m)


def tape():
    m = prior.tape("SOXS")
    tail = pd.concat(
        [*(read(AD / (f + ".csv")) for f in TAIL), read(HERE / "dec15_close.csv")], ignore_index=True
    )
    ts = np.r_[
        np.arange(LAST - DAY - 1380 * MIN, LAST - DAY, MIN), np.arange(LAST - 1380 * MIN, LAST, MIN)
    ]
    assert np.array_equal(tail.t, ts) and (tail.l > 0).all()
    assert ((tail.l <= np.minimum(tail.o, tail.c)) & (tail.h >= np.maximum(tail.o, tail.c))).all()
    m = mk.extend(m, tail)
    i = m.opens.searchsorted(m.t, "right") - 1
    m.rth = (i >= 0) & (m.t < m.closes[i])
    m.auction = np.isin(m.t, m.closes)
    assert m.rth[-2760:].sum() == 780 and m.auction[-2760:].sum() == 2
    return m


def ranks(z):
    def pct(s, n):
        return (s.rolling(n + 1).rank(method="max") - 1) / n

    frac = z.atr / z.close
    et = pd.DatetimeIndex(z.index, tz="UTC").tz_convert(ET)
    slot = et.hour * 60 + et.minute
    out = pd.DataFrame(
        dict(
            native=z["rank"] / 100,
            p100=pct(frac, 100),
            p460=pct(frac, 460),
            p1840=pct(frac, 1840),
            slot=frac.groupby(slot).transform(lambda x: pct(x, 20)),
            rv100=pct(np.log(z.close).diff().rolling(14).std(), 100),
        )
    )
    valid = out.loc[JUL:]
    assert (valid.min() >= 0).all() and (valid.max() <= 1).all()
    return out


def multipliers(p):
    r = {"reverse_lin": 3 - 1.5 * p.p100.values}
    for src in SOURCES:
        f = p[src].values
        r[src + "_lin"] = 1.5 + 1.5 * f
        r[src + "_thirds"] = 1.5 + 0.75 * ((f >= 1 / 3) * 1.0 + (f >= 2 / 3) * 1.0)
        r[src + "_half"] = 1.5 + 1.5 * (f >= 0.5)
        r[src + "_top"] = 1.5 + 1.5 * (f >= 0.75)
    return r


@dataclass(frozen=True)
class Position(Trade):
    base: float = 0.0
    atr: float = 0.0
    start: float = 0.0
    final: float = 0.0
    updates: int = 0
    touches: bool = False

    @property
    def t1(self):
        return self.base + 2.25 * self.atr

    @property
    def t2(self):
        return self.base + 4.5 * self.atr


def visible(z):
    """Rebuild the original Pine openedLong flag on all chart bars, including outside KST."""
    active = False
    stop, target = -np.inf, np.inf
    seen = set()
    for x in z.itertuples():
        if active and (x.l <= stop or x.h >= target or x.sell):
            active = False
        if x.buy and not active:
            active = True
            stop = x.close - 1.5 * x.atr
            target = x.close + 4.5 * x.atr
            seen.add(x.Index)
    return seen


def asof(t, m, lag, daily=False):
    minute = m.t - lag * MIN
    allowed = m.ok & tradable(m.t) & tradable(minute)
    # The day boundary in the 08:00 KST rule is 23:00 UTC of the previous date.
    known = ((minute + 60 * MIN) // DAY) * DAY - 60 * MIN if daily else minute
    return np.maximum.accumulate(np.where(allowed, t.searchsorted(known, "right") - 1, -1))


class Lab:
    def __init__(self, m):
        self.m = m
        self.e = Engine(m, peers=False, end=LAST)
        self.z = z = self.e.z
        self.t = z.index.values
        self.atr = z.atr.values
        self.p = ranks(z)
        assert self.p.loc[JUL:].notna().all().all()
        self.mult = multipliers(self.p)
        self.visible = visible(z)
        self.alerts = {lag: self.e.candidates(BASE, lag) for lag in (1, 5)}
        self.offset = {
            (lag, daily): asof(self.t, m, lag, daily) for lag in (1, 5) for daily in (False, True)
        }
        self.reg_high = np.where(m.rth, m.h, np.where(m.auction, m.o, -np.inf))
        self.reg_low = np.where(m.rth, m.l, np.where(m.auction, m.o, np.inf))
        q = read(AD / "first_quotes.csv").dropna(subset=["ask"])
        assert q.t.is_unique and (q["at"] >= q.t).all() and (q["at"] < q.t + MIN).all()
        self.ask = dict(zip(q.t, q.ask * q.factor))

    def widths(self, rule, u, a, j, lag):
        key, mode = rule.rsplit("_", 1)
        series = self.mult[key]
        initial = series[u]
        if mode == "entry":
            return initial, None
        ix = np.maximum(u, self.offset[lag, mode == "day"][a:j])
        widths = series[ix]
        if mode == "both":
            widths = np.clip(widths * (self.atr[ix] / self.atr[u]), 1.5, 3.0)
        if mode == "tighten":
            widths = np.minimum.accumulate(np.minimum(initial, widths))
        if mode == "expand":
            widths = np.maximum.accumulate(np.maximum(initial, widths))
        return initial, widths

    def one(self, signal, rule, case="line", num=0):
        t, i, j, atr, close = signal
        m = self.m
        if case in ("visible", "visible_regular") and t not in self.visible:
            return
        if case == "ask" and m.t[i] >= END:
            return
        paid = self.ask.get(m.t[i], np.nan) if case == "ask" else m.o[i]
        anchor = paid if case == "fill" else close
        a = i + 1
        u = self.t.searchsorted(t)
        if rule in FIX:
            first, widths = FIX[rule], None
        else:
            first, widths = self.widths(rule, u, a, j, 5 if case == "lag5" else 1)
        initial = anchor - first * atr
        goal = anchor + 4.5 * atr
        if not initial < paid < goal:
            return
        regular = case in ("regular", "visible_regular")
        high, low = (self.reg_high, self.reg_low) if regular else (m.h, m.l)
        hi, lo = high[a:j], low[a:j]
        stops = initial if widths is None else anchor - widths * atr
        touch = (hi >= goal * 1.0002) | (lo <= stops)
        # At an amendment a gap through the previously live order may precede replacement.
        if case == "old_first" and widths is not None and a < j:
            touch |= m.o[a:j] <= np.r_[initial, stops[:-1]]
        tie = False
        if touch.any():
            h = touch.argmax()
            k = a + h
            sl = initial if widths is None else stops[h]
            if case == "old_first" and widths is not None:
                old = initial if h == 0 else stops[h - 1]
                if m.o[k] <= old:
                    sl = old
            tie = bool(lo[h] <= sl and hi[h] >= goal * 1.0002)
            sold, why = prior.protection(m.o[k], hi[h], lo[h], sl, goal, 0.0002)
            end = m.t[k] if regular and m.auction[k] else m.ends[k]
            length = h + 1
        else:
            length = max(0, j - a)
            end, sold, why = (m.t[j], m.o[j], "opposite") if j < m.n else (INF, np.nan, "open")
        n, final = 0, first
        if widths is not None and length:
            changes = np.diff(widths[:length], prepend=first)
            n, final = np.count_nonzero(np.abs(changes) > 1e-12), widths[length - 1]
        hit1 = bool((hi[:length] >= anchor + 2.25 * atr).any())
        return Position(
            num, rule, t, m.t[i], end, paid, sold, why, tie, anchor, atr, first, final, n, hit1
        )

    def run(self, rule, case="line", *, lo=JUL, hi=LAST):
        book = []
        for signal in self.alerts[5 if case == "lag5" else 1]:
            t = signal.t
            if t < lo or t >= hi or (book and book[-1].exit > t):
                continue
            label = rule if isinstance(rule, str) else rule(t)
            x = self.one(signal, label, case, len(book))
            if x is not None:
                book.append(x)
        return book


def performance(xs, m, period):
    a, b = SPANS[period]
    book = mk.interval(xs, a, b)
    row = mk.numbers(book, m, a, b)
    done = [x for x in book if x.exit <= b]
    row.update({key: sum(x.why == key for x in done) for key in ("stop", "target", "opposite")})
    row["changes"] = sum(x.updates for x in done)
    row["width"] = np.mean([x.start for x in book]) if book else np.nan
    row["risk_pct"] = (
        np.mean([(x.paid - x.base + x.start * x.atr) / x.paid for x in book]) if book else np.nan
    )
    return row


if __name__ == "__main__":
    lock()
    lab = Lab(tape())
    for name in BOOKS:
        book = lab.run(name)
        print(name, {k: round(float(performance(book, lab.m, k)["cum"]) * 100, 2) for k in SPANS})
