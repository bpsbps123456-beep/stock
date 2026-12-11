"""Run this candidate against the pinned paperlab cache."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "p2_paper_code"))

from retest import main

if __name__ == "__main__":
    main(HERE.parents[1].name)
