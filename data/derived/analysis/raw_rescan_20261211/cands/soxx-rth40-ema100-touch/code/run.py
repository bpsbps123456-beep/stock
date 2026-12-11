"""Run the shared SOXL/SOXX EMA retest for this candidate."""
from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    code = Path(__file__).resolve().parents[2] / "soxl-rth40-ema100-touch" / "code"
    sys.dont_write_bytecode = True
    runpy.run_path(str(code / "retest.py"))["main"]("soxx-rth40-ema100-touch")
