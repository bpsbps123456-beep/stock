"""Frozen inputs and shared labels for the frequency experiment."""

# ruff: noqa: E402
from __future__ import annotations

from pathlib import Path
import argparse
import sys
import tempfile
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PREV = HERE.parent / "desk_profit_20261214"
ASTRA = HERE.parent / "astra_20261214"
LOCK = HERE / "inputs_manifest.json"
sys.dont_write_bytecode = True
sys.path[:0] = [str(PREV), str(ROOT)]
import source23 as src
from gbrc import manifest
from rules23 import RULES

assert ROOT == src.h.ROOT
GEN = 27
MODELS = ("sector5", "pair5")
MODES = ("open", "quote")
CORE = ("K8", "V2")
NATIVE = ("R2", "V1")
FIXED = ("hold", "K8", "V2", "L8", "V1", "R2")
POOLS = {"dual": CORE, "special": NATIVE, "six": FIXED, "all": tuple(RULES)}
GROUPS = tuple((m, s) for m in MODELS for s in POOLS if s != "special" or m == "pair5")
KEYS = tuple(k for k in GROUPS if k[1] in ("dual", "special"))
CAL = ("week", "fortnight", "month", "confirm")
N_PHASES = dict(zip(CAL, (5, 10, 28, 5), strict=True))
STEPS = (5, 10, 20)
BACK = (5, 10, 21, 42, 63)
RANGES = ("H2", "Sep+", "Q4", "Oct", "Nov+", "Nov", "Dec")
LEAD = "sector5.dual.cal.month"
assert len(GROUPS) == 7 and len(RULES) == 149


def prepare(write=False):
    if not write and not LOCK.exists():
        raise FileNotFoundError(LOCK)
    tables = (
        "rules calendar walk forward training grid_open grid_quote defense_open defense_quote "
        "fresh_open fresh_quote control_defense_open lag_windows levels bid_replay bids touches"
    ).split()
    files = [PREV / (k + ".csv") for k in tables]
    files += [
        PREV / k
        for k in (
            "choices.json BRIEF.md overlay23.py sweep23.py rules23.py audit23.py proof23.py "
            "review23.py controls23.py bias23.py range23.py bias25.json source23.py"
        ).split()
    ]
    for label, code in [
        ("inputs", "7497e87e67a8"),
        ("controls", "b813db1f723d"),
        ("range", "1a88af02a810"),
        ("bid", "1a9e5b5f2574"),
        ("resample", "f1ac5011d46c"),
    ]:
        ref = PREV / (label + "_manifest.json")
        m = manifest.verify(ref)
        assert manifest.sha12(m) == code
        files += [ref, *[ROOT / x["path"] for x in m["files"]]]
    files += [
        HERE / "BRIEF.md",
        src.PREV / "uncertainty20.py",
        src.DEF / "lag.csv",
        ASTRA / "large_daily.csv",
        ASTRA / "large.py",
        ROOT / "gbrc/overfit.py",
    ]
    for t in files:
        assert t.is_file() and t.resolve().is_relative_to(ROOT), t
    return src.h.seal(
        LOCK,
        set(files),
        "Generation 27. Same pre-close S&P 500 selection panels, daily USD and FX, SIP quotes and post-activation minute statistics, prior fixed and monthly results and search history. No live orders.",
    )


def sealed():
    if not __debug__:
        raise RuntimeError("Checks need enabled assertions")
    m = manifest.verify(LOCK)
    if len(m["files"]) < 436 or any(Path(z["path"]).is_absolute() for z in m["files"]):
        raise ValueError("Invalid source set")
    return manifest.sha12(m)


def read(name):
    return src.read(name, HERE)


def save(root, name, items):
    return src.save(root, name, items)


def run(build):
    parser = argparse.ArgumentParser(description=build.__doc__)
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    t = perf_counter()
    print("Verified", sealed(), flush=True)
    with tempfile.TemporaryDirectory(prefix="exit_frequency27_") as tmp:
        stage = Path(tmp)
        build(stage)
        paths = sorted(stage.iterdir())
        assert paths and all(f.stat().st_size < 10_000_000 for f in paths)
        for f in paths:
            path = HERE / f.name
            if a.write:
                path.write_bytes(f.read_bytes())
            else:
                assert path.read_bytes() == f.read_bytes(), path.name
        print(
            "Saved" if a.write else "Byte matches",
            len(paths),
            [f.name for f in paths],
            round(perf_counter() - t, 1),
            "s",
            flush=True,
        )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seal", action="store_true")
    print(prepare(a.parse_args().seal))
