"""Run this candidate's shared family retest from the available SIP caches."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p2_shock_code"))
from report import main

if __name__ == "__main__":
    main(["opening"])
