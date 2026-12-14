"""Refresh or verify the offline comparison from the tracked research tables alone."""

from collections import defaultdict
from itertools import accumulate
from operator import mul
from pathlib import Path
import argparse
import csv
import json

HERE = Path(__file__).resolve().parent
HTML = HERE / "compare.html"
START = '<script id="dataset" type="application/json">'
END = "</script>"
WINDOW = {"h2": (0, 115), "q3": (0, 64), "q4": (64, 115), "roll": (43, 115)}
FIELDS = ("n", "cum", "mdd", "worst", "closed_mdd", "tp", "stops", "turns", "cost10", "cost25")
FEEDS = (
    ("accounts", "daily", ()),
    ("bid", "bid_daily", ("mode",)),
    ("entry_sensitivity", "entry_daily", ("entry", "trigger")),
    ("cent", "cent_daily", ("target", "stop")),
    ("stress", "stress_daily", ("mode",)),
)


def read(name):
    with (HERE / "results" / (name + ".csv")).open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def describe(row):
    def hour(n):
        return f"{n // 60}시간" if n % 60 == 0 else f"{n}분"

    parts = []
    if int(row["bp"]) >= 0:
        parts.append(f"SOXX {int(row['bp']) / 100:g}% 초과 {row['confirm']}분")
    if int(row["minute1"]):
        widths = "→".join(row[k] for k in ("initial", "mid", "final"))
        durations = "·".join(hour(int(row[k])) for k in ("minute1", "minute2"))
        parts.append(f"{widths}% ({durations})")
    elif float(row["initial"]):
        parts.append(f"고정 {row['initial']}%")
    return " + ".join(parts) or "목표·기한만"


def payload():
    rules = {
        r["code"]: [describe(r), r["family"], int(r["focus"] == "True")] for r in read("rules")
    }
    assert len(rules) == 993
    data = defaultdict(dict)
    paths = {}
    nav = {}
    dates = []
    for name, tape, keys in FEEDS:
        series = list(read(tape))
        calendar = [q["session"] for q in series]
        if not dates:
            dates = calendar
        assert dates == calendar and len(dates) == 115
        for k in series[0]:
            if k == "session":
                continue
            v = list(accumulate((1 + float(q[k]) for q in series), mul, initial=1.0))
            assert k not in nav
            nav[k] = v
        for r in read(name):
            code = r["code"]
            window = r["window"]
            mode = "_".join(r[k] for k in keys) or "main"
            if name == "stress" and mode == "main":
                continue
            if name == "cent":
                mode = "cent_" + mode
            group = mode + "/" + window
            key = code if mode == "main" else mode + "_" + code
            if mode == "cent_raw_raw":
                key = "ask_bid_both_" + code
            v = nav[key]
            a, b = WINDOW[window]
            assert abs(v[b] / v[a] - 1 - float(r["cum"])) < 1e-9
            index = paths.setdefault(tuple(round(p * 1e7) for p in v), len(paths))
            values = [float(r[k]) for k in FIELDS]
            record = [*values, int(r["pass_base"] == "True"), index]
            if name == "cent":
                record.extend([float(r["without_cum"]), float(r["without_mdd"])])
            assert code not in data[group] and code in rules
            data[group][code] = record
    assert len(nav) == 3236 and sum(map(len, data.values())) == 8472
    months = defaultdict(list)
    for r in read("monthly"):
        group = months[r["code"]]
        assert int(r["month"]) == len(group) + 7
        group.append(float(r["cum"]))
    lows = defaultdict(lambda: [0.0])
    for r in read("day_path"):
        line = lows[r["code"]]
        assert dates[len(line) - 1] == r["date"]
        line.append(float(r["deepest"]))
    assert len(lows) == 22
    for k, line in lows.items():
        assert len(line) == 116 and abs(min(line) - data["main/h2"][k][2]) < 1e-9
    plans = {}
    for name in ("forward", "bid_forward"):
        for r in read(name):
            if r["minimum"] != "0":
                continue
            k = r["mode"] + "/" + r["window"]
            if k not in plans:
                plans[k] = {}
            plans[k][r["family"]] = [
                r["code"],
                float(r["cum"]),
                float(r["mdd"]),
                int(r["pass_base"] == "True"),
            ]
    return dict(
        rules=rules,
        data=data,
        days=dates,
        paths=list(paths),
        months=months,
        lows=lows,
        plans=plans,
        window=WINDOW,
    )


def main(sync):
    body = payload()
    src = HTML.read_text("utf8")
    assert src.count(START) == 1
    head, rest = src.split(START)
    before, tail = rest.split(END, 1)
    packed = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    assert "<" not in packed
    if sync:
        HTML.write_text(head + START + packed + END + tail, encoding="utf8", newline="\n")
    elif packed != before:
        raise ValueError("결과와 비교 화면이 다릅니다. 표 갱신 후 view.py --sync 를 실행하세요.")
    print(
        "대조 완료", len(body["rules"]), "개 청산 규칙,", sum(map(len, body["data"].values())), "행"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sync", action="store_true")
    main(ap.parse_args().sync)
