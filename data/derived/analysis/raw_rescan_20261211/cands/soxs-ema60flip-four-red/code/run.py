"""이 후보의 결과와 카드를 다시 만든다."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p2_soxs_red_code"))
from run_family import main  # noqa: E402

if __name__ == "__main__":
    main("flip")
