"""입력 자료 목록. 처음 한 번 쓰고, 그 뒤에는 다르면 멈춘다. 24세대 입력과 그 거래 원장이다. 사용: py -B lock.py"""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent
ROOT, FLOW = OUT.parents[3], OUT.parent / "soxs_flow_20261225"
sys.path.insert(0, str(ROOT))
from gbrc import manifest  # noqa: E402

LOCK = OUT / "inputs_manifest.json"
if not LOCK.exists():
    keep = {ROOT / e["path"] for e in json.loads((FLOW / "inputs_manifest.json").read_text(encoding="utf-8"))["files"]}
    manifest.write(LOCK, keep | {FLOW / "results/trades.csv", FLOW / "results/closes.csv", FLOW / "results/threshold.csv"},
                   provider="soxs_flow_20261225 입력과 그 거래 원장(Alpaca SIP·BOATS 1분봉, XNYS)")
    LOCK.write_bytes(LOCK.read_bytes().replace(b"\r\n", b"\n"))
print(manifest.sha12(manifest.verify(LOCK)))
