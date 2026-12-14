"""py -B data/derived/analysis/astra_20261214/run.py"""

from pathlib import Path
import sys
import hashlib
import json

HERE = Path(__file__).resolve().parent
A = HERE.parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from gbrc import manifest
from large import BASE, OLD

PREV = A / "soxs_execution_20261212"
LOCK = HERE / "inputs_manifest.json"


def lock():
    files = {ROOT / x["path"] for x in manifest.verify(BASE / "inputs_manifest.json")["files"]}
    files.update(BASE / k for k in ["inputs_manifest.json", "engine.py", "scores.py"])
    files.update(
        OLD / k for k in ["daily.csv", "grid_open.csv", "defense/daily.csv", "defense/open.csv"]
    )
    files.update(
        HERE / k for k in ["h.csv", "l.csv", "warm.csv", "sip.csv", "xnys.csv", "BRIEF.md"]
    )
    files.update(
        PREV / k
        for k in [
            "sources.py",
            "replay.py",
            "account.py",
            "inputs_manifest.json",
            "results/ledger.csv",
            "results/execution.csv",
        ]
    )
    files.add(A / "soxs_five_20261212/inputs.py")
    inherited = json.loads((PREV / "inputs_manifest.json").read_bytes())
    matched = 0
    for row in inherited["files"]:
        name = row["path"]
        if name in ("sip.csv", "xnys.csv") or name.endswith(
            ("m1_SOXS.parquet", "m1_SOXL.parquet", "m1_SOXS_delta.parquet")
        ):
            p = (ROOT if "/" in name else HERE) / name
            assert hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"], name
            matched += 1
            files.add(p)
    assert matched == 5
    if not LOCK.exists():
        manifest.write(
            LOCK, files, provider="Alpaca SIP + BOATS, frozen 2026 desk and SOXS research, XNYS, FX"
        )
    m = manifest.verify(LOCK)
    assert files == {ROOT / x["path"] for x in m["files"]}
    assert m["combined_sha256"] == manifest.build(files)["combined_sha256"]
    print(manifest.sha12(m), flush=True)


def save(tables):
    for k, d in tables.items():
        b = d.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
        assert len(b) < 10_000_000
        (HERE / (k + ".csv")).write_bytes(b)
        print(k, len(d), flush=True)


if __name__ == "__main__":
    lock()
    if "minute" not in sys.argv:
        import large

        save(large.study())
    if "large" not in sys.argv:
        import minute

        save(minute.study())
