"""Offline comparison. Only normalized returns, descriptive trades and dates are embedded."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

from market import HERE, Market
from observations import attach, modes
from starts import enrich
from robustness import cases, quote_paths, RULES
from remainder import rules
from exits import paths
from forward import check_protocol
from hours import LOCK as HOURS, manifest

KEYS = (
    "hold",
    "L1",
    "L2",
    "L3",
    "L3h",
    "L5",
    "C3",
    "T3x1",
    "P3",
    "S3",
    "B3x1",
    "L2m",
    "L3m",
    "L3a",
    "W2",
)
SCALE = 10**10


def pack(p, plan, lo):
    out = {}
    choices = {**RULES, **{r.label: r for r in rules()}}
    for key in KEYS:
        how = choices[key]
        for method, sim in (
            ("open", paths(p, plan, how, detail=True)),
            ("quote", quote_paths(p, plan, how, True)),
        ):
            records = []
            for path in sim:
                assert not path.missing[lo:].sum()
                event = np.zeros(p.t)
                for e in path.fills:
                    event[e.date] += 1
                # Each integer is a dimensionless fraction times 10^10.
                record = [
                    np.rint(x[lo:] * SCALE).astype(np.int64).tolist()
                    for x in (path.usd, path.turn, path.exposure)
                ]
                record.append(event[lo:].astype(int).tolist())
                records.append(record)
            if records[0] == records[1] == records[2]:
                records = records[:1]
            out[method + "|" + key] = records
    return {"offset": int(lo - p.july), "series": out}


def build():
    p = enrich(attach(Market()))
    display = {}
    for tag, name, lo, plan in cases(p):
        if tag not in ("Nov", "actual", "Dec", "Dec8", "keep", "late"):
            continue
        display[tag + "|" + name] = pack(p, plan, lo)
    for tag, plan in modes(p).items():
        display["desk|" + tag] = pack(p, plan, p.july)
    rev = pd.read_csv(HERE / "reversal.csv")
    digest = manifest.sha12(manifest.verify(HOURS))
    rev = rev.merge(
        pd.read_csv(HERE / "target_times.csv"),
        on=["start", "ticker", "delay", "level"],
        validate="1:1",
    )
    assert len(rev) == 504
    kept = rev[rev.level.isin([1, 2, 3, 5, 8])][
        [
            "start",
            "ticker",
            "delay",
            "level",
            "mfe",
            "return_usd",
            "day",
            "hit",
            "confirmed",
            "edge",
            "first_kst",
            "pre_midnight",
        ]
    ]
    starts = pd.read_csv(HERE / "start_sweep.csv")
    sweep = []
    for keys, g in starts.groupby(["name", "rule", "method", "span"]):
        sweep.append(
            [
                *keys,
                round(g.ret.median(), 8),
                round(g.gain.median(), 8),
                int((g.gain > 1e-8).sum()),
                int((g.ret > 0).sum()),
            ]
        )
    data = {
        "scale": SCALE,
        "dates": list(p.days[p.july :]),
        "fx": p.fx_ret[p.july :].tolist(),
        "views": display,
        "back": json.loads(kept.to_json(orient="values")),
        "sweep": sweep,
        "clock": digest,
        "control": {
            r.start: r.hold for r in pd.read_csv(HERE / "reversal_account.csv").itertuples()
        },
        "inputs": p.final_digest,
        "paper": check_protocol(),
    }
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    body = (HERE / "layout.html.in").read_text(encoding="utf8")
    assert body.count("__PAYLOAD__") == 1 and "<" not in payload
    (HERE / "compare.html").write_bytes(body.replace("__PAYLOAD__", payload).encode())
    print("views", len(display), "data bytes", len(payload))


if __name__ == "__main__":
    build()
