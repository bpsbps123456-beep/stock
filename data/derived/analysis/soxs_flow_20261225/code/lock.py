"""입력 자료 목록. 처음 한 번 쓰고, 그 뒤에는 다르면 멈춘다. (engine.py가 시작할 때 부른다)"""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent
A, ROOT = OUT.parent, OUT.parents[3]
sys.path.insert(0, str(ROOT))
from gbrc import manifest  # noqa: E402

LOCK = OUT / "inputs_manifest.json"


def check():
    keep = set()
    for f in ("soxs_step_20261216", "soxs_slot_20261216", "astra_vol_20261216"):
        for e in json.loads((A / f / "inputs_manifest.json").read_text(encoding="utf-8"))["files"]:
            if e["path"].endswith((".csv", ".parquet")):
                keep.add(ROOT / e["path"])
    keep |= {OUT / "tail.csv", A / "astra_vol_20261216/grid.csv", A / "soxs_step_20261216/ledger.csv"}
    if not LOCK.exists():
        manifest.write(LOCK, keep, provider="Alpaca SIP·BOATS 1분봉(분할만 반영) SOXS·SOXL·SOXX, XNYS, 앞 연구 원장")
        LOCK.write_bytes(LOCK.read_bytes().replace(b"\r\n", b"\n"))
    m = manifest.verify(LOCK)
    return manifest.sha12(m)


if __name__ == "__main__":
    print(check())
