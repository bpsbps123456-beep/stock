"""Run this candidate with the shared p2_gap replay engine."""
from pathlib import Path
import sys

CANDIDATE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CANDIDATE.parent / "p2_gap_code"))
from retest import run  # noqa: E402

if __name__ == "__main__":
    run(CANDIDATE.name)
