"""Embed the minute-based account path summaries for offline inspection. No network or Python to view."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = HERE / "compare.html"
TAG = '<script id="soxx-data" type="application/json">'
FIELDS = ("cum", "mdd", "worst", "closed_mdd", "cost10", "cost25",
          "n", "stops", "back_to_tp", "stopped_better", "new", "deep_days", "common_stops")
SCOPES = ("h2", "q4", "nov", "recent", "m12")


def read(name, root):
    with (root / (name + ".csv")).open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def data(root):
    dates = defaultdict(list)
    metrics = {k: [] for k in SCOPES}
    tracks = {k: defaultdict(list) for k in SCOPES}
    for r in read("chart", root):
        key = r["window"]
        if key not in SCOPES:
            continue
        values = [round(float(r[k])*100, 7) for k in FIELDS[:6]] + [int(r[k]) for k in FIELDS[6:]]
        metrics[key].append([float(r["pct"]), *values])
    for r in read("paths", root):
        key, p = r["window"], float(r["pct"])
        path = tracks[key][p]
        if p == 0:
            dates[key].append(r["session"][5:].replace("-", "/"))
        assert dates[key][len(path)//2] == r["session"][5:].replace("-", "/")
        path.extend(round(float(r[k])*10_000) for k in ("low_dd", "cum"))
    by_range = {}
    for key, frames in metrics.items():
        assert [t[0] for t in frames] == [0.] + [i/10 for i in range(5, 201)]
        distinct = {}
        payload = []
        for p, *v in frames:
            series = tuple(tracks[key][p])
            assert len(series) == len(dates[key])*2
            assert abs(min(series[::2]) - v[1]*100) <= .50001
            assert abs(series[-1] - v[0]*100) <= .50001
            index = distinct.setdefault(series, len(distinct))
            payload.append([p, *v, index])
        by_range[key] = dict(dates=dates[key], metrics=payload, paths=list(distinct))
    return json.dumps(dict(keys=["pct", *FIELDS, "path"], groups=by_range), allow_nan=False, separators=(",", ":"))


def render(page=PAGE, results=HERE / "results", update=False):
    html = page.read_text(encoding="utf8")
    assert html.count(TAG) == 1
    start, body = html.split(TAG)
    original, end = body.split("</script>", 1)
    payload = data(results)
    if original != payload:
        if not update:
            raise ValueError("CSV와 손절 비교 화면의 값이 다릅니다")
        page.write_text(start + TAG + payload + "</script>" + end, encoding="utf8", newline="\n")
    print(f"5개 기간 × 197개 폭의 수익과 평가 낙폭 일치 · {len(payload):,} bytes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sync", action="store_true")
    render(update=ap.parse_args().sync)
