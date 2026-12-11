"""이 후보의 입력 해시를 검증하고 원래 수익 재시험을 재생성한다."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "p2_soxs_min_code"))
from report import main

if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1].name)

