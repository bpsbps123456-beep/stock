"""이 후보의 결과와 카드를 다시 계산한다."""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
candidates = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(candidates / "p2_rsi_code"))

from rescan import main  # noqa: E402

if __name__ == "__main__":
    main("soxl-day-rsi80-rebound")
