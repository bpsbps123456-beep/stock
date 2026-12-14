"""Static offline comparison. All returns read from the locked portfolio replays."""

from __future__ import annotations
from itertools import product
import json
import numpy as np
import pandas as pd
import source27 as f
from source28 import seal
from bid27 import seal as bids
from compare27 import family, portfolios, series, span, split
from plans28 import PAIR

PERIODS = ("Nov+", "Nov", "Dec", "Q4")
FREQ = ("week", "fortnight", "month", "confirm")


def digits(x):
    if not np.isfinite(x):
        return None
    return round(float(x), 8)


def data():
    output = {}
    stats = pd.concat([f.read("results"), f.read("extra_results")], ignore_index=True)
    splits = f.read("split_models")
    splits["code"] = "joint." + splits.pool + ".mix." + splits.every
    stats = pd.concat([stats, splits, f.read("mix")], ignore_index=True).set_index(
        ["mode", "period", "code"]
    )
    assert stats.index.is_unique
    sell = f.read("bid_results").set_index(["mode", "code", "policy"])
    step = f.read("phases")
    series_data = {}
    for mode in f.MODES:
        dates, w = portfolios(mode)
        d, more = family(mode, "extra_")
        assert d.equals(dates)
        w.update(more)
        for (pool, pools), k in product(PAIR.items(), FREQ):
            w["joint." + pool + ".mix." + k] = split(
                [w[".".join([m, g, "cal", k])] for m, g in zip(f.MODELS, pools, strict=True)]
            )
        for period in PERIODS:
            h = span(dates, period)
            output[period] = dates[h].tolist()
            rows = {}
            for code, frame in w.items():
                m, g, kind, k = code.split(".")
                if k in ("AugEnd", "OctEnd", "Q3"):
                    continue
                s = stats.loc[(mode, period, code)]
                r = series(frame, h).reshape(len(dates[h]), -1, 3).mean(axis=2)
                last = r[-1]
                assert abs(last.mean() - s.ret) < 1e-9
                if kind.startswith("d"):
                    ch = (
                        s["changes"]
                        if period != "Nov"
                        else stats.loc[(mode, "Nov+", code), "changes"]
                        - stats.loc[(mode, "Dec", code), "changes"]
                    )
                    rows[code] = dict(
                        ret=digits(s.ret),
                        changes=digits(ch),
                        low=digits(last.min()),
                        high=digits(last.max()),
                    )
                    continue
                v = dict(
                    path=[digits(a) for a in r.mean(axis=1)],
                    low=digits(last.min()),
                    high=digits(last.max()),
                    first=digits(last[0]),
                    n=len(last),
                )
                for item in (
                    "dd",
                    "ret",
                    "exits",
                    "changes",
                    "visits",
                    "targets",
                    "exposure",
                    "turn",
                    "fee10",
                    "fee25",
                    "swaps",
                ):
                    if pd.notna(s[item]):
                        v[item] = digits(s[item])
                    elif period == "Nov" and item in ("changes", "visits", "targets", "swaps"):
                        n = (
                            stats.loc[(mode, "Nov+", code), item]
                            - stats.loc[(mode, "Dec", code), item]
                        )
                        if pd.notna(n):
                            v[item] = digits(n)
                if period == "Nov+" and (mode, code, "first") in sell.index:
                    v["bid"] = digits(sell.loc[(mode, code, "first")].ret)
                rows[code] = v
            series_data[mode + "_" + period] = rows
    fit = f.read("fit")
    signals = {}
    for (m, g), t in fit[fit.look.eq("cal")].groupby(["model", "pool"]):
        signals[m + "." + g] = {a.date: a.top for a in t.itertuples()}
    for g, t in f.read("cross_fit").groupby("pool"):
        signals["joint." + g] = {a.date: a.top for a in t.itertuples()}
    status = {}
    for a in step[step.every.isin(["month", "week"]) & step.phase.eq(0)].itertuples():
        status[a.code] = dict(zip(a.visits.split(), a.rules.split(), strict=True))
    for a in f.read("extra_phases").query("model=='joint' and phase==0").itertuples():
        status[a.code] = dict(zip(a.visits.split(), a.rules.split(), strict=True))
    ranges = {}
    group = f.read("paired")
    for a in group[
        (group.block.eq(5))
        & group.method.str.endswith(".week")
        & group.reference.str.endswith(".month")
    ].itertuples():
        ranges[".".join(a.method.split(".")[:2]) + "_" + a.mode + "_" + a.period] = [
            digits(a.lo05),
            digits(a.hi95),
        ]
    check = f.read("target_summary")
    targets = {
        r.model + "_" + r.period: dict(
            n=int(r.symbol_days), under=int(r.below8), median=digits(r.median), rot=int(r.rotations)
        )
        for r in check.itertuples()
    }
    return dict(
        labels=dict(zip(f.src.read("rules").rule, f.src.read("rules").label, strict=True)),
        days=output,
        results=series_data,
        picks=signals,
        calendar=status,
        blocks=ranges,
        targets=targets,
        hash=[f.sealed(), seal(), bids()],
    )


def build(root):
    """Check each plotted endpoint, then embed a network-independent dataset."""
    payload = data()
    content = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("</", "<\\/")
    template = (f.HERE / "compare.html.in").read_text(encoding="utf8")
    assert template.count("{{PAYLOAD}}") == 1
    text = template.replace("{{PAYLOAD}}", content)
    assert "{{" not in text and "http:" not in text and "https:" not in text
    (root / "compare.html").write_bytes(text.encode())
    print(
        "Points",
        sum(len(s.get("path", [])) for u in payload["results"].values() for s in u.values()),
        "bytes",
        len(text.encode()),
    )


if __name__ == "__main__":
    f.run(build)
