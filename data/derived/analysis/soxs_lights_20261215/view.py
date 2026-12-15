"""Build the interactive, portable study page from audited results."""

import csv
import json
from pathlib import Path
from math import prod, isclose

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def build():
    data = {}
    for r in rows("results"):
        if r["test"] == "main" and r["window"] in ("Q3", "Q4"):
            win = data.setdefault(r["window"], {})
            rule = win.setdefault(r["rule"], {})
            rule[r["policy"]] = dict(
                cum=float(r["cum"]),
                mdd=float(r["mdd"]),
                n=int(r["n"]),
                changed=int(r["changed"]),
                better=int(r["better"]),
                worse=int(r["worse"]),
                series=[],
                events=[],
            )
    for r in rows("daily"):
        if r["test"] == "main":
            rec = data[r["window"]][r["rule"]][r["policy"]]
            rec["series"].append([r["date"][5:].replace("-", "/"), float(r["ret"])])
    for win in data.values():
        for rule in win.values():
            for rec in rule.values():
                assert isclose(1 + rec["cum"], prod(1 + r for _, r in rec["series"]), abs_tol=1e-9)
    lights = {r["date"]: r for r in rows("lights")}
    estimates = {
        (r["rule"], r["date"], r["plan_kst"]): r
        for r in rows("probabilities")
        if r["method"] == "rolling" and r["model"] == "light"
    }
    for r in rows("changes"):
        date = r["date"]
        f = lights[date]
        d = data[r["window"]][r["rule"]][r["policy"]]
        e = estimates.get((r["rule"], date, r["plan_kst"]))
        assert (e is None) == (r["window"] == "Q3")
        d["events"].append(
            dict(
                date=date[5:].replace("-", "/"),
                day=float(f["day"]) if f["day"] else None,
                pre=float(f["pre"]),
                c=r["color"],
                at=r["time_kst"][5:].replace("-", "/"),
                kind=r["kind"],
                weight=float(r["units"]),
                remaining=float(r["remaining"]),
                reason=r["original_reason"],
                avoided=float(r["avoided"]),
                risk=[int(e["losses"]), int(e["n"]), float(e["prob"]), e["evidence"]]
                if e
                else None,
            )
        )
    choices = {}
    for r in rows("training"):
        if r["chosen"] == "True":
            choices.setdefault(r["rule"], {}).setdefault(r["method"], []).append(r["policy"])
    payload = json.dumps(
        dict(result=data, choices=choices),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    assert "<" not in payload
    html = (HERE / "screen.html.in").read_text(encoding="utf8")
    assert html.count("__DATA__") == 1
    (HERE / "compare.html").write_text(
        html.replace("__DATA__", payload), encoding="utf8", newline="\n"
    )
    print("Rendered", len(payload), "bytes of data")


if __name__ == "__main__":
    build()
