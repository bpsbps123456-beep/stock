"""Build the portable, no-network trade review and check its displayed records."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOWS = ("Q3", "Q4", "Dec")
RULES = ("r1", "v3", "low", "gap", "day")
NAMES = ("R1", "쉬었다 간다", "안죽었다", "속지마", "오늘도 간다")


def read(key):
    with (HERE / (key + ".csv")).open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def tag(r):
    return "/".join(r[k] for k in ("window", "case", "rule", "policy"))


def active(k):
    return (
        k["window"] in WINDOWS
        and k["case"] in ("main", "feedback", "chart")
        and k["policy"] in ("base", "slot", "double")
    )


def collect():
    stats = {}
    dates = defaultdict(list)
    for file in ("results", "sensitivity"):
        for row in read(file):
            if not active(row):
                continue
            key = tag(row)
            assert key not in stats
            stats[key] = dict(
                cum=float(row["cum"]),
                mdd=float(row["mdd"]),
                n=int(row["n"]),
                pending=int(row["pending"]),
                cost10=float(row["cost10"]),
                cost25=float(row["cost25"]),
                nav=[],
                trades=[],
            )
    for row in read("paths"):
        if active(row):
            stats[tag(row)]["nav"].append(round(float(row["nav"]) - 1, 10))
            if row["rule"] == "gap" and row["policy"] == "base" and row["case"] == "main":
                dates[row["window"]].append(row["day"][5:].replace("-", "/"))
    for row in read("ledger"):
        row["case"] = "main"
        if active(row):
            stats[tag(row)]["trades"].append(
                [
                    row["plan_kst"][5:],
                    row["entry_kst"][5:],
                    float(row["paid"]),
                    row["atr_kst"][5:],
                    round(float(row["atr"]), 6),
                    float(row["rank"]),
                    row["exit_kst"][5:],
                    row["reason"],
                    float(row["ret"]),
                ]
            )
    for row in read("sensitivity_ledger"):
        if active(row):
            stats[tag(row)]["trades"].append(
                [
                    row["plan"][5:],
                    row["entry"][5:],
                    float(row["paid"]),
                    row["atr_kst"][5:],
                    round(float(row["atr"]), 6),
                    float(row["rank"]),
                    row["exit"][5:],
                    row["why"],
                    float(row["ret"]),
                ]
            )
    for key, x in stats.items():
        assert x["n"] == len(x["trades"]) == len({s[0] for s in x["trades"]}), key
        assert len(dates[key.split("/")[0]]) == len(x["nav"])
        assert abs(x["nav"][-1] - x["cum"]) < 1e-9
        assert abs(math.prod(1 + s[-1] for s in x["trades"]) - 1 - x["cum"]) < 1e-9
        for cost, field in [(0.001, "cost10"), (0.0025, "cost25")]:
            assert abs((1 + x["cum"]) * ((1 - cost) / (1 + cost)) ** x["n"] - 1 - x[field]) < 1e-9
    assert len(stats) == 102
    return dict(names=dict(zip(RULES, NAMES)), stats=stats, dates=dates)


if __name__ == "__main__":
    data = collect()
    text = (HERE / "review.html.in").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    result = text.replace("%%PAYLOAD%%", payload).encode()
    assert len(result) < 5_000_000 and text.count("%%PAYLOAD%%") == 1
    (HERE / "compare.html").write_bytes(result)
    print("Verified", len(data["stats"]), "series", len(result), "bytes")
