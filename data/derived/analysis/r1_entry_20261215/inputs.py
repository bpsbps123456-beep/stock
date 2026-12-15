"""Rebuild the SOXL tape alongside the frozen prior SOXS inputs, outside the repo."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "r1_open_20261215"
sys.path.insert(0, str(PREV))
import prepare as p  # noqa: E402
import study as engine  # noqa: E402,F401

m = p.m
LOCK = HERE / "inputs_manifest.json"
TAPE = p.CACHE / "entry_soxl.csv"


def build():
    p.build()
    if LOCK.exists() and TAPE.exists():
        return verify()
    p.manifest.verify(
        p.A / "raw_rescan_20261211/cands/soxs-r1-red-run/inputs_manifest.json", p.ROOT
    )
    d = p.delta()
    tail = d[(d.symbol == "SOXL") & (d.start >= pd.Timestamp(m.SIGNAL_END, tz="UTC"))]
    base = m.read_minutes("SOXL").copy()
    base.start = pd.to_datetime(base.start, utc=True).dt.tz_convert("UTC").dt.as_unit("ns")
    df = pd.concat(
        [base, tail.assign(start=tail.start.dt.tz_convert("UTC"))], ignore_index=True
    ).sort_values("start")
    assert df.start.is_unique and df.start.max().value == p.END - m.MIN
    m.read_minutes = {"SOXL": df}.__getitem__
    m.SIGNAL_END = p.END
    x = pd.DataFrame(m.base_five("SOXL", True, True))
    x = x[(x.t >= m.ns("2026-06-15")) & (x.t < p.END)].copy()
    assert x.t.is_monotonic_increasing and x.t.is_unique
    x["session"] = m.DAYS[x.sd.to_numpy()]
    x["market_open"] = m.OPENS[x.sd.to_numpy()]
    x["market_close"] = m.CLOSES[x.sd.to_numpy()]
    assert np.isfinite(x[["o", "h", "l", "c"]]).all().all()
    x.to_csv(TAPE, index=False, lineterminator="\n")
    if not LOCK.exists():
        p.manifest.ROOT = p.CACHE
        try:
            p.manifest.write(
                LOCK,
                [TAPE]
                + [
                    p.CACHE / (name + ".csv")
                    for name in ("signals", "bars", "reference", "raw", "delta")
                ],
                provider="Alpaca BOATS and SIP SOXL/SOXS, R1 v2 SOXX gate and reference ledgers, 2026",
            )
        finally:
            p.manifest.ROOT = p.ROOT
    verify()


def verify():
    print(p.manifest.sha12(p.manifest.verify(LOCK, p.CACHE)))


if __name__ == "__main__":
    build()
