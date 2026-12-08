"""트레이딩뷰 get_ohlcv 응답 파일(JSON)을 cache/tv_bars/<TICKER>_rth_1h.json으로 옮긴다(엔진 검증 입력).

응답이 길면 대화 도구가 원문을 세션의 tool-results 폴더에 파일로 남긴다. 그 파일을 그대로 읽어 숫자를 옮겨 적지 않는다.
트레이딩뷰 자료는 Git에 올리지 않는다(cache/는 .gitignore). 2026-12-08 호출: interval 1h, 2026-04-15~2026-12-07, columns.
사용: py code/extract_tv_bars.py <응답1.txt> <응답2.txt> ...  → 그다음 py code/check_engine_tvbars.py AMD AVGO CIEN MU
"""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "cache" / "tv_bars"


def load(path):
    raw = Path(path).read_text(encoding="utf-8")
    try:
        j = json.loads(raw)
    except json.JSONDecodeError:
        j = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    if isinstance(j, list):  # [{type: text, text: "..."}] 형태
        j = json.loads(j[0]["text"])
    return j


def main(paths):
    OUT.mkdir(parents=True, exist_ok=True)
    for path in paths:
        j = load(path)
        sym = j["symbol"].split(":", 1)[1]
        (OUT / f"{sym}_rth_1h.json").write_text(json.dumps(j["bars"]), encoding="utf-8")
        print(sym, j.get("count"), "has_more", j.get("has_more"))


if __name__ == "__main__":
    main(sys.argv[1:])
