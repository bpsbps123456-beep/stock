"""Check or refresh the public fields embedded in the portable comparison page."""

from collections import defaultdict
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TAG = '<script type="application/json" id="points">'
WINDOWS = ("q4", "h2", "nov", "recent", "m12")
PERCENT = ("cum", "mdd", "worst", "closed_mdd", "cost10", "cost25")
COUNTS = ("n", "turns", "stops")


def load(root, name):
    with (root / (name + ".csv")).open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def data(root):
    rules, rows, impact = {}, defaultdict(dict), defaultdict(dict)
    for r in load(root, "rules"):
        rules[r["code"]] = [
            float(r[k]) for k in ("bp", "confirm", "initial", "mid", "final", "minute1", "minute2")
        ]
    for r in load(root, "impact"):
        if r["window"] in WINDOWS:
            impact[r["window"]][r["code"]] = [
                int(r[k]) for k in ("loss_back_tp", "deep_days", "same_back_tp")
            ]
    for key in ("grid", "quote_grid"):
        for r in load(root, key):
            w = r.get("window", r.get("mode"))
            if w not in (*WINDOWS, "bid_stop", "bid_both"):
                continue
            name = r["code"]
            vals = [round(100 * float(r[k]), 8) for k in PERCENT]
            vals += [int(r[k]) for k in COUNTS]
            vals += [int(r["pass_base"] == "True")]
            if name in impact[w]:
                vals += impact[w][name]
            rows[w][name] = vals
    assert len(rules) == 802 and len(rows) == len(WINDOWS) + 2
    assert all(list(v) == list(rules) for v in rows.values())
    pack = {
        "rules": rules,
        "fields": [*PERCENT, *COUNTS, "pass_base", "loss_back_tp", "deep_days", "same_back_tp"],
        "windows": {k: list(v.values()) for k, v in rows.items()},
    }
    return json.dumps(pack, separators=(",", ":"), allow_nan=False)


def check(page=ROOT / "compare.html", directory=ROOT / "results", sync=False):
    body = page.read_text(encoding="utf8")
    assert body.count(TAG) == 1
    top, rest = body.split(TAG)
    previous, end = rest.split("</script>", 1)
    payload = data(directory)
    if payload != previous:
        if not sync:
            raise ValueError("새 비교 자료가 다릅니다")
        page.write_text(top + TAG + payload + "</script>" + end, encoding="utf8", newline="\n")
    return len(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync", action="store_true")
    args = parser.parse_args()
    print("7개 비교 × 802설정", check(sync=args.sync), "bytes")
