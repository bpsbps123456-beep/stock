"""SOXS 쉬었다 간다. 하반기 원 신호 복원, 1분 청산·재진입과 계좌 곡선."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
EXEC = ANALYSIS / "soxs_execution_20261212"
ROOT = ANALYSIS.parents[2]
sys.path[:0] = [str(EXEC), str(ROOT)]
from sources import (DAY, MIN, END, JUL, OCT, MONTHS, ET, INF, Tape, WINDOWS, kst, stamp, tradable)
from account import Clock, numbers
from replay import Trade
from gbrc import manifest

GRID = tuple(i / 2 for i in range(41))
MODES = ("chart", "regular", "rth_stop", "lag1", "lag1_next", "pause")
RAW = EXEC / "results" / "raw_signals.csv"
FIVE = ANALYSIS / "soxs_five_20261212" / "results"
FILES = (
    ANALYSIS / "soxs_minute_run_20261211/cache/m1_SOXS.parquet",
    ANALYSIS / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet",
    RAW, FIVE / "ledger.csv", FIVE / "metrics.csv", EXEC / "results/ledger.csv",
)
SOXX_FILES = (ANALYSIS / "soxs_minute_run_20261211/cache/m1_SOXX.parquet",
              EXEC / "results/confirmation_ledger.csv")


@contextmanager
def inputs(source, *, compare_soxx=False):
    """Pin only the files used. Normalize tracked CSV to LF and never put PC names in the manifest."""
    source = Path(source).resolve()
    if source.is_relative_to(ROOT) or Path(tempfile.gettempdir()).resolve().is_relative_to(ROOT):
        raise ValueError("공유 폴더 밖의 임시 위치를 사용하세요")
    with tempfile.TemporaryDirectory(prefix="soxs_b50_") as td:
        scratch = Path(td)
        paths = []
        for path in FILES + (SOXX_FILES if compare_soxx else ()):
            rel = path.relative_to(ROOT)
            src = path if path.is_file() else source / rel
            dst = scratch / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".csv":
                dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
            else:
                shutil.copyfile(src, dst)
            paths.append(dst)
        for name in ("sip.csv", "xnys.csv"):
            dst = scratch / name
            shutil.copyfile(source / name, dst)
            paths.append(dst)
        ref = json.loads((EXEC / "inputs_manifest.json").read_text(encoding="utf8"))
        known = {e["path"]: e["sha256"] for e in ref["files"]}
        for path in paths:
            rel = path.relative_to(scratch).as_posix()
            if rel in known and hashlib.sha256(path.read_bytes()).hexdigest() != known[rel]:
                raise manifest.ManifestMismatch("기존 8fa1cb0c2e04 입력과 다름 " + rel)
        listing = HERE / ("soxx_manifest.json" if compare_soxx else "inputs_manifest.json")
        if not listing.exists():
            saved = manifest.ROOT
            try:
                manifest.ROOT = scratch
                sym = "SOXS·SOXX" if compare_soxx else "SOXS"
                manifest.write(listing, paths, provider=f"Alpaca SIP·BOATS {sym} 1분, XNYS, 5종 기본·SL5와 신호 대조 원장(LF)")
            finally:
                manifest.ROOT = saved
        meta = manifest.verify(listing, scratch)
        keys = {p.relative_to(scratch).as_posix() for p in paths}
        if {e["path"] for e in meta["files"]} != keys:
            raise manifest.ManifestMismatch("입력 경로 집합 변경")
        full = "\n".join(f"{e['path']} {e['sha256']}" for e in meta["files"])
        if hashlib.sha256(full.encode()).hexdigest() != meta["combined_sha256"]:
            raise manifest.ManifestMismatch("합친 해시 불일치")
        print("입력", manifest.sha12(meta), flush=True)
        # The incremental parquet is derived here solely from the checked, immutable SIP CSV.
        sip = pd.read_csv(scratch / "sip.csv", float_precision="round_trip")
        for symbol in (("SOXS", "SOXX") if compare_soxx else ("SOXS",)):
            tail = sip[sip.symbol == symbol].copy()
            tail["start"] = pd.to_datetime(tail.start, utc=True).dt.as_unit("ns")
            tail.drop(columns="symbol").assign(feed="sip").to_parquet(scratch / f"{symbol}.parquet", index=False)
        cal = pd.read_csv(scratch / "xnys.csv", index_col=0, parse_dates=[0, 1, 2])
        tape = Tape("SOXS", scratch, cal)
        rows = pd.read_csv(scratch / RAW.relative_to(ROOT), usecols=["rule", "signal", "entry", "id"])
        rows = rows.loc[rows.rule == "b50"].sort_values("signal")
        assert len(rows) == 162 and rows.signal.is_unique and rows.signal.ge(JUL).all()
        assert ((rows.entry - rows.signal >= 0) & (rows.entry - rows.signal < 5 * MIN)).all()
        assert (tape.t[tape.t.searchsorted(rows.entry)] == rows.entry).all() and tradable(rows.entry).all()
        yield scratch, tape, list(rows.itertuples(index=False)), cal


def resolve(m, event_id, signal, i, pct, mode):
    """First touch in an active session. The deadline auction has no after-hours high/low."""
    t, paid = int(m.t[i]), float(m.o[i])
    deadline = int(m.closes[m.closes.searchsorted(t, "right") + 1])
    q = paid * (1 - pct / 100)
    target = paid * 1.02
    a = i + int(mode in ("lag1", "lag1_next"))
    b = int(m.t.searchsorted(deadline))
    sl = m.l[a:b] <= q if pct else np.zeros(b - a, dtype=bool)
    tp = m.h[a:b] >= target * 1.0002
    if mode in ("regular", "rth_stop"):
        sl &= m.rth[a:b]
    if mode == "regular":
        tp &= m.rth[a:b]
    hits = np.flatnonzero(sl | tp)
    def sell(at, px, why, tie=False):
        return Trade(event_id, "b50", signal, t, int(at), paid, float(px), why, bool(tie))
    if hits.size:
        k = int(hits[0])
        j = a + k
        if not sl[k]:
            return sell(m.ends[j], target, "target")
        if mode != "lag1_next":
            return sell(m.ends[j], min(q, m.o[j]), "stop", tp[k])
        # A stop notice at the bar's end cannot be filled at the earlier intrabar threshold.
        y = j + 1
        while y < b and not m.ok[y]:
            y += 1
        if y < b:
            return sell(m.t[y], m.o[y], "late_stop", tp[k])
    if deadline >= END:
        return sell(INF, np.nan, "open")
    return sell(deadline, m.auction_px(deadline), "close")


def ready(x, mode):
    if mode == "pause" and x.why == "stop":
        # The following Korean calendar date at 08:00. Other skipped signals stay skipped.
        return ((x.exit + 540 * MIN) // DAY + 1) * DAY - 60 * MIN
    return x.exit + int(x.why == "close")


@dataclass
class Replay:
    tape: Tape
    signals: list

    def __post_init__(self):
        self.pool = {}
        for mode in ("chart", "regular", "rth_stop"):
            for pct in GRID:
                self.pool[mode, pct] = [
                    resolve(self.tape, x.id, x.signal, int(self.tape.t.searchsorted(x.entry)), pct, mode)
                    for x in self.signals
                ]
        self.clock = Clock(self.tape)

    def run(self, plan, mode="chart", start=JUL, end=END):
        """Evaluate a fixed stop or a schedule [(start, end, pct)]. Exit policy is locked at entry."""
        if mode in ("lag1", "lag1_next"):
            visible = self.run(plan, "chart", start, end)
            return self.delay(visible, plan, mode, end)
        if isinstance(plan, (int, float)):
            plan = [(start, end, plan)]
        result = []
        free = start
        for a, b, pct in plan:
            pool = self.pool["chart" if mode == "pause" else mode, pct]
            for x in pool:
                if x.plan < max(free, a) or x.plan >= min(b, end) or x.entry >= end:
                    continue
                result.append(x)
                free = ready(x, mode)
        return result

    def delay(self, chart, plan, mode, end):
        free = 0
        result = []
        for x in chart:
            if x.plan < free:
                continue
            i = self.tape.first_open(x.entry + MIN)
            if i < 0:
                continue
            t = int(self.tape.t[i])
            if not tradable(t) or t >= min(x.exit, end):
                continue
            pct = stop_at(plan, x.plan)
            y = resolve(self.tape, x.id, x.plan, i, pct, mode)
            result.append(y)
            free = ready(y, mode)
        return result


def stop_at(plan, signal):
    if isinstance(plan, (int, float)):
        return plan
    return next(pct for a, b, pct in plan if a <= signal < b)


def risk_path(values, times):
    """Price-to-price drawdown including open P&L. Recovery is censored at the data end."""
    tops = np.maximum.accumulate(values)
    dd = values / tops - 1
    trough = int(dd.argmin())
    peak = int(np.flatnonzero(values[:trough + 1] == tops[trough])[-1])
    back = np.flatnonzero(values[trough:] >= tops[trough])
    recovered = bool(back.size)
    end = trough + int(back[0]) if recovered else len(values) - 1
    return dict(
        peak_kst=kst(times[peak]), bottom_kst=kst(times[trough]),
        recovered_kst=kst(times[end]) if recovered else "",
        recovery_hours=(times[end] - times[trough]) / (60 * MIN),
        underwater_hours=(times[end] - times[peak]) / (60 * MIN),
        unrecovered=not recovered, end_dd=dd[-1], path_mdd=dd[trough],
    )


def summarize(trades, tape, start, end, *, detailed=False):
    stats = numbers(trades, tape, start, end)
    complete = [x for x in trades if x.exit <= end]
    stops = [x for x in complete if x.why in ("stop", "late_stop")]
    worst_run = streak = 0
    for x in complete:
        streak = streak + 1 if x.sold < x.paid else 0
        worst_run = max(worst_run, streak)
    stats.update(stops=len(stops), tp=sum(x.why == "target" for x in complete),
                 streak=worst_run, ties=sum(x.tie for x in complete),
                 out_kst_stops=sum(not tradable(x.exit) for x in stops),
                 outside_stops=sum(not tape.rth_at(x.exit if x.why == "late_stop" else x.exit - MIN)
                                   for x in stops))
    if detailed:
        # The peak immediately preceding a decline is the last flat minute (even across holidays).
        times, values = [np.array([start])], [np.array([1.])]
        cash = 1.
        for x in trades:
            t = min(x.exit, end)
            i, j = tape.ends.searchsorted(x.entry, "right"), tape.ends.searchsorted(t)
            times.extend(([x.entry], tape.ends[i:j], [t]))
            cash2 = cash * (1. + x.ret(tape, end))
            values.extend(([cash], cash * (tape.c[i:j] / x.paid), [cash2]))
            cash = cash2
        times.append([end])
        values.append([cash])
        details = risk_path(np.concatenate(values), np.concatenate(times))
        assert abs(details.pop("path_mdd") - stats["mdd"]) < 1e-9
        stats.update(details)
    return stats
