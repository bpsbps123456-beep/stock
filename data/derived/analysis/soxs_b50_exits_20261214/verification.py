"""Independent input, time-causality and scalar fill checks for the B50 exit study."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from exits import (
    EPS,
    HERE,
    PRIOR,
    ROOT,
    RULE,
    WINDOWS,
    Experiment,
    Tape,
    confirmed,
    from_bars,
    inputs,
    pin,
    summarize,
)
from audit import HERE as DOWN
from gbrc import manifest


def freeze(scratch, files, listing, provider):
    if not listing.exists():
        old = manifest.ROOT
        try:
            manifest.ROOT = scratch
            manifest.write(listing, files, provider=provider)
        finally:
            manifest.ROOT = old
    doc = manifest.verify(listing, scratch)
    body = "\n".join(f"{r['path']} {r['sha256']}" for r in doc["files"])
    if {r["path"] for r in doc["files"]} != {
        f.relative_to(scratch).as_posix() for f in files
    } or hashlib.sha256(body.encode()).hexdigest() != doc["combined_sha256"]:
        raise manifest.ManifestMismatch("입력 경로 또는 합산 해시 변경")
    return manifest.sha12(doc)


def pin_data(scratch):
    pin(scratch)
    prev = manifest.verify(DOWN / "inputs_manifest.json", scratch)
    files = [scratch / f["path"] for f in prev["files"]]
    for name in ("chart", "touches"):
        path = DOWN / "results" / (name + ".csv")
        dst = scratch / path.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
        files.append(dst)
    return freeze(
        scratch,
        files,
        HERE / "inputs_manifest.json",
        "Alpaca SIP·BOATS SOXS·SOXX 1분, XNYS, B50 v2 원장·고정 손절·호가 대조(LF)",
    )


def legacy(sim, scratch):
    previous = scratch / (PRIOR / "results/soxx").relative_to(ROOT)
    control = scratch / (DOWN / "results").relative_to(ROOT)
    old = pd.read_csv(previous / "ledger.csv")
    summary = pd.read_csv(control / "chart.csv")
    rows = cells = 0
    for name in ("F0", "F6", "F8", "F8p1", "F10", "F12"):
        pct = RULE[name].stop.initial
        if pct != 8.1:
            prior = old.loc[old.pct == pct]
            book = sim.run(name)
            assert [(r.id, r.entry, r.exit, r.reason) for r in prior.itertuples()] == [
                (z.id, z.entry, z.exit, z.why) for z in book
            ]
            np.testing.assert_allclose(prior.ret, [z.ret(sim.tape) for z in book], rtol=0, atol=EPS)
            rows += len(book)
        for r in summary.loc[summary.pct == pct].itertuples():
            a, b = WINDOWS[r.window]
            stats = summarize(sim.run(name, start=a, end=b), sim.tape, a, b)
            for key in (
                "n",
                "pending",
                "cum",
                "mdd",
                "worst",
                "win",
                "cost10",
                "cost25",
                "tp",
                "stops",
            ):
                assert abs(stats[key] - getattr(r, key)) < EPS, (name, r.window, key)
                cells += 1
    # Anchor the boundary-trade diagnostic to the previous independent tick study.
    hits = pd.read_csv(control / "touches.csv")
    probe = hits[(hits.pct == 8) & (hits.bar_kst == "2026-11-24 18:06")].iloc[0]
    q = sim.candidates("main", "F8")[int(probe.id)]
    assert q.why == "stop" and abs(q.sold - probe.line) < EPS and probe.prints_le == 1
    return dict(control_rows=rows, control_cells=cells, probe_id=int(probe.id))


@contextmanager
def study(source):
    with inputs(Path(source), compare_soxx=True) as (scratch, m, raw, calendar):
        fingerprint = pin_data(scratch)
        x = Tape("SOXX", scratch, calendar)
        signals = confirmed(x, raw, scratch)
        accepted, stale = from_bars(m, x, raw, signals, scratch / "soxx.csv")
        assert len(signals) == 127 and len(accepted) == len(signals)
        sim = Experiment(m, x, signals)
        counts = dict(
            inputs=fingerprint,
            events=len(raw),
            eligible=len(accepted),
            stale=stale,
            not_down=len(raw) - len(accepted) - stale,
            **legacy(sim, scratch),
        )
        print("원장·분봉 대조", counts, flush=True)
        yield sim, x, accepted, calendar, counts
