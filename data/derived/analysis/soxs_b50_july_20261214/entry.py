"""Use the first ask observed after each eligible signal. Rebuild thresholds and exits."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cohort import SPEC, HERE, ROOT, RESULTS, timeline
from market import venue
from july import bench, account, WINDOW_MAP
from exits import MIN, Position, kst, days
from outputs import write
from quotes import History, scale_at
from gbrc import manifest
from compare_exits import diagnostics, json_save
from sensitivity import compact


LISTING = "entry_manifest.json"
SUBSET = ("F0", "F7p8", "F8", "F8p1", "T8a180", "T8a60", "T12b30")


def first_asks(sim, source, folder, collect):
    folder = folder.resolve()
    if folder.is_relative_to(ROOT):
        raise ValueError("원시 호가는 작업 폴더 밖에 보관")
    manifest.verify(HERE / "market_manifest.json", folder)
    locked = HERE / LISTING
    if locked.exists():
        manifest.verify(locked, folder)
    source_quotes = source / "quotes"
    first = pd.read_csv(source_quotes / "first.csv", float_precision="round_trip").set_index("t")
    assert first.index.is_unique
    times = np.array([s.entry for s in sim.signals], dtype=np.int64)
    tape = sim.tape
    feed = tape.feed[tape.t.searchsorted(times)]
    missing = [(int(t), str(f)) for t, f in zip(times, feed, strict=True) if t not in first.index]
    files = [folder / "quotes" / f"{t}_{f}.json" for t, f in missing]
    need = [job for job, p in zip(missing, files, strict=True) if not p.exists()]
    if need:
        if not collect or locked.exists():
            raise manifest.ManifestMismatch("진입 호가 파일이 없습니다")
        api = History(folder)
        with ThreadPoolExecutor(max_workers=3) as workers:
            list(workers.map(api.first, need))
    quotes = {}
    audit = []
    factors = scale_at(folder / "factors.csv", times)
    for s, t, f, scale in zip(sim.signals, times, feed, factors, strict=True):
        if t in first.index:
            row = first.loc[t]
            assert f == row.feed
            point = [int(row["at"]), row.bid, row.ask] if row["at"] else None
        else:
            point = json.loads((folder / "quotes" / f"{t}_{f}.json").read_text("utf8"))
        open_px = tape.o[tape.t.searchsorted(t)]
        record = dict(id=s.id, entry=kst(t), feed=f, opening=open_px, observed=bool(point))
        if point:
            at, bid, ask = point
            assert t <= at < t + MIN and 0 < bid <= ask and abs(ask * scale / open_px - 1) < 0.2
            quotes[s.id] = (int(at), float(ask * scale))
            record.update(
                seconds=(at - t) / 1e9,
                bid=bid * scale,
                ask=ask * scale,
                ask_vs_open_bp=1e4 * (ask * scale / open_px - 1),
            )
        audit.append(record)
    return quotes, audit, files


def reprice(pos, at, paid, hi):
    """For either price, ignore the entire entry minute. Never round a stop change earlier."""
    assert pos.start <= at < pos.start + MIN and pos.j == pos.i + 1
    pos.paid = paid
    pos.target = paid * 1.02
    pos.touch = pos.target * 1.0002
    pos.elapsed = (pos.m.t[pos.sl] - at) // MIN
    pos.tp = pos.m.h[pos.sl] >= pos.touch
    if hi is not None:
        pos.tp &= hi[pos.sl] >= pos.target
    return pos


def variant(sim, quotes, use_ask, lo, hi):
    alt = copy(sim)
    m = copy(sim.tape)
    if lo is not None:
        m.l = np.maximum(m.l, lo)
    positions = {}
    for event in sim.signals:
        if event.id not in quotes:
            continue
        at, ask = quotes[event.id]
        i = int(m.t.searchsorted(event.entry))
        pos = Position(m, sim.rev, event, i, "entry1")
        positions[event.id] = reprice(pos, at, ask if use_ask else m.o[i], hi)
    alt.positions = {"main": positions}
    alt.pool = {}
    return alt


def main(source, folder, out, collect=False):
    with timeline(source) as (sim, _, cal, checks):
        quotes, log, files = first_asks(sim, source, folder, collect)
        factories = [partial(variant, sim, quotes, flag) for flag in (False, True)]
        stops = [SPEC[name].stop for name in SUBSET]
        lo, hi, bars, sha = venue(
            sim,
            source,
            folder,
            collect=collect,
            builders=factories,
            stops=stops,
            listing=LISTING,
            additional=files,
        )
        write(out, "entry_quotes", log)
        write(out, "entry_bars", bars)
        sessions, ix = days(cal)
        accounts, ledger, daily = [], [], {}
        for label, make in zip(("opening", "ask"), factories, strict=True):
            for trigger, lows, high in (
                ("price", None, None),
                ("bid_stop", lo, None),
                ("bid_both", lo, hi),
            ):
                same = make(lows, high)
                for w in ("h2", "q4"):
                    a, b = WINDOW_MAP[w]
                    base, eight = [account(same, k, a, b) for k in ("F0", "F8")]
                    for code in SUBSET:
                        result = account(same, code, a, b)
                        accounts.append(
                            dict(
                                window=w,
                                entry=label,
                                trigger=trigger,
                                code=code,
                                **compact(result),
                                **bench(result, base, eight),
                            )
                        )
                        if w != "h2":
                            continue
                        book = same.run(code)
                        curve = same.clock.curve(book)[0]
                        daily[f"{label}_{trigger}_{code}"] = curve[ix[1:]] / curve[ix[:-1]] - 1
                        for q in book:
                            at = quotes[q.id][0]
                            assert q.exit > at and q.exit >= q.entry + MIN
                            if q.bar >= 0:
                                assert sim.tape.t[q.bar] > at
                            if trigger != "price" and q.why == "stop":
                                assert np.isfinite(lo[q.bar]) and lo[q.bar] <= q.paid * (
                                    1 - q.width / 100
                                )
                            if high is not None and q.why == "target":
                                assert np.isfinite(high[q.bar]) and high[q.bar] >= q.sold
                            ledger.append(
                                dict(
                                    entry=label,
                                    trigger=trigger,
                                    code=code,
                                    id=q.id,
                                    minute=kst(q.entry),
                                    delay_s=(at - q.entry) / 1e9,
                                    price=q.paid,
                                    end=kst(q.exit),
                                    reason=q.why,
                                    width=q.width,
                                    sold=q.sold,
                                    ret=q.ret(sim.tape),
                                )
                            )
        write(out, "entry_sensitivity", accounts)
        write(out, "entry_ledger", ledger)
        extra = pd.DataFrame(daily, index=sessions.strftime("%Y-%m-%d"))
        extra.to_csv(
            out / "entry_daily.csv",
            index_label="session",
            lineterminator="\n",
            float_format="%.17g",
        )
        previous = [
            pd.read_csv(out / (name + ".csv"), index_col=0, float_precision="round_trip")
            for name in ("daily", "bid_daily", "stress_daily")
        ]
        frame = pd.concat([*previous, extra], axis=1)
        assert not frame.isna().any().any()
        checks.update(
            entry_inputs=sha,
            eligible_quotes=len(quotes),
            extra_files=len(files),
            bid_bars=len(bars),
            all_diagnostics=diagnostics(frame, "T8a180", 11),
        )
        json_save(out, "entry", checks)
        print(
            "매도호가",
            len(quotes),
            "/",
            len(sim.signals),
            sha,
            checks["all_diagnostics"]["summary"],
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--market", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()
    main(args.source, args.market, args.out, args.collect)
