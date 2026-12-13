"""Embed the published stop-grid rows in the offline comparison page or verify their equality."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = HERE / "compare.html"
FIELDS = ("cum", "mdd", "worst", "cost10", "cost25", "n", "stops", "outside_stops",
          "out_kst_stops", "tp", "streak", "pending")
TAG = '<script type="application/json" id="results">'


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def payload(base):
    grid = defaultdict(list)
    for switch, root in (("all", base), ("down", base / "soxx")):
        later = {(s["pct"], s["window"]): int(s["later_tp"]) for s in read(root / "stops.csv")}
        for r in read(root / "grid.csv"):
            group = grid["/".join((switch, r["mode"], r["window"]))]
            assert float(r["pct"]) == len(group) / 2
            row = [round(float(r[k])*100, 7) if r[k] else None for k in FIELDS[:5]]
            row.extend(int(r[k]) for k in FIELDS[5:])
            row.append(later.get((r["pct"], r["window"])) if r["mode"] == "chart" else None)
            group.append(row)
    assert len(grid) == 9 * 16 and all(len(v) == 41 for v in grid.values())
    # All 41 settings happen to have the same last five entries. Verify instead of assuming this.
    trades = defaultdict(list)
    for t in read(base / "ledger.csv"):
        trades[float(t["pct"])].append(t)
    tail = [trades[i/2][-5:] for i in range(41)]
    dates = [r["start_kst"][5:] for r in tail[0]]
    assert all([r["start_kst"][5:] for r in block] == dates for block in tail)
    assert all(r["reason"] != "open" for block in tail for r in block[:-1])
    rates = [[round(100 * float(r["ret"]), 7) for r in block] for block in tail]
    end_open = [block[-1]["reason"] == "open" for block in tail]
    return json.dumps({"fields": [*FIELDS, "later_tp"], "grid": grid,
                       "last": {"dates": dates, "rates": rates, "pending": end_open}},
                      allow_nan=False, separators=(",", ":"))


def render(page=PAGE, results=HERE / "results", update=False):
    html = page.read_text(encoding="utf8")
    assert html.count(TAG) == 1
    head, block = html.split(TAG)
    before, tail = block.split("</script>", 1)
    after = payload(results)
    if before != after:
        if not update:
            raise ValueError("손절 비교 화면과 CSV 차이. 결과 확인 뒤 --sync 실행")
        page.write_text(head + TAG + after + "</script>" + tail, encoding="utf8", newline="\n")
    print("손절 41개 × 기간 16개 × 설정 9개 · 5,904행 일치")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sync", action="store_true")
    args = ap.parse_args()
    render(update=args.sync)
