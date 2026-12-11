"""Regenerate the original drawdown-filtered foreign-flow rule retest."""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p2_kospi_code"))
from retest import main

if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1].name)
