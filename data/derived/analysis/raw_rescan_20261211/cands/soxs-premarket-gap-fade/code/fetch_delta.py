"""Restore the missing 2026-12-10 SOXL SIP session with the shared Alpaca fetcher."""
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parents[1]
ANALYSIS = FOLDER.parents[2]
sys.path.insert(0, str(ANALYSIS / "alpaca_sip"))
from fetch_alpaca import Pace, keys, one  # noqa: E402


if __name__ == "__main__":
    cache = FOLDER / "cache"
    if not (cache / "SOXL.parquet").exists():
        cache.mkdir(exist_ok=True)
        _, n = one("SOXL", "2026-12-10T09:00:00Z", "2026-12-11T01:00:00Z", keys(), Pace(), cache)
        if not n:
            raise RuntimeError("12/10 SOXL SIP 분봉을 받지 못했다")
        print(f"SOXL 1분봉 {n}개", flush=True)
