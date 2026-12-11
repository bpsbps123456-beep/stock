"""SOXS 후보 재시험. py -B <이 파일>."""
from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    shared = Path(__file__).resolve().parents[2] / "soxs-prev-sma5-open" / "code" / "rescan.py"
    run_path(str(shared))["main"](default_candidate="soxs-premarket-negative-gap")

