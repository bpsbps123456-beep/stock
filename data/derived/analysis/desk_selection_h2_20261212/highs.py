"""Regular-session highs only after a pre-staged take-profit becomes active."""

from __future__ import annotations
from collections import defaultdict
from datetime import timedelta
import json

import numpy as np
import pandas as pd

from selection import HERE, EXIT, WORK, Features, setup, manifest, config, seal, save
from acquire import cases, TIMES, SAMPLE
from intraday_input import Get
from engine import run

PROOF = HERE / "highs_manifest.json"
LATER = {m: m + 4 for m in TIMES}
CLOCKS = (*TIMES, *LATER.values())
TARGETS = (
    "all_07",
    "all_14",
    "all_risk7",
    "all_pairRisk5",
    "all_pairRisk6",
    "all_pairRisk7",
    "all_alt7",
    "all_bq3",
    "switch_pairRisk6",
    "switch_07",
    "all_pulse_buffer5",
    "all_repeat_buffer5",
    "available",
    "desk",
    "monthly",
)


def wanted(p, plans):
    needs = defaultdict(set)
    for (tag, lo, q), plan in plans.items():
        if tag not in TARGETS:
            continue
        for i, b in run(p, plan, detail=True).holdings.items():
            if i >= p.july:
                needs[p.days[i]].update(p.tickers[j] for j in b)
    return needs


def prior(p):
    mask = manifest.verify(EXIT / "observations_manifest.json")
    manifest.verify(EXIT / "start_manifest.json")
    assert mask
    aliases = {a.raw: a.Index for a in p.roster.itertuples() if pd.notna(a.rename_date)}
    obs = defaultdict(dict)
    for name in ("intraday", "extra_minutes", "start_minutes"):
        data = pd.read_csv(EXIT / (name + ".csv"), float_precision="round_trip")
        for r in data.itertuples():
            if r.day < p.days[p.july]:
                continue
            key = r.day, aliases.get(r.symbol, r.symbol)
            z = obs[key]
            z["first"] = int(r.first)
            for m in CLOCKS:
                if hasattr(r, "high" + str(m)):
                    z["high" + str(m)] = getattr(r, "high" + str(m))
                    z["px" + str(m)] = getattr(r, "px" + str(m))
    for m in TIMES:
        for r in pd.read_csv(EXIT / f"records_{m}.csv", float_precision="round_trip").itertuples():
            pair = r.day, r.symbol
            if pair in obs:
                obs[pair]["high" + str(r.minute)] = r.high
                obs[pair]["px" + str(r.minute)] = r.first
    return {k: v for k, v in obs.items() if all("px" + str(m) in v for m in CLOCKS)}


def download(p, needs, obs):
    cal = config.market_calendar()
    jobs = [
        (day, sorted(sym for sym in names if (day, sym) not in obs))
        for day, names in sorted(needs.items())
    ]
    print("new bar summaries", sum(len(names) for _, names in jobs), flush=True)
    if not any(names for _, names in jobs):
        return {}
    api = Get()
    WORK.mkdir(exist_ok=True)
    records = {}
    for n, (day, names) in enumerate(jobs):
        if not names:
            continue
        target = WORK / f"highs-{day}.json"
        rows = json.loads(target.read_bytes()) if target.exists() else {}
        i = p.days.get_loc(day)
        ids = {p.symbol_at(p.id[k], i).replace("-", "."): k for k in names if k not in rows}
        t0 = cal.session_open(day)
        t1 = cal.session_close(day) - timedelta(seconds=1)
        if ids:
            tape = api.fetch(sorted(ids), "bars", t0, t1)
            for raw, k in ids.items():
                assert raw in tape
                v = np.array(
                    [
                        [int((pd.Timestamp(r["t"]) - t0).total_seconds() // 60), r["o"], r["h"]]
                        for r in tape[raw]
                    ]
                )
                # The first regular minute and the daily auction can differ.
                # Save both endpoint discrepancies for review. Never use this
                # minute open as an assumed fill on a profit-taking order.
                j = p.id[k]
                assert v[0, 0] >= 0 and v[-1, 0] < (t1 - t0).total_seconds() / 60
                assert np.all(np.diff(v[:, 0]) > 0)
                data = {
                    "first": int(v[0, 0]),
                    "open_gap": float(v[0, 1] * p.scale[i, j] / p.op[i, j] - 1),
                    "close_gap": float(tape[raw][-1]["c"] / p.raw[i, j] - 1),
                }
                for m in CLOCKS:
                    h = v[v[:, 0] >= m]
                    assert len(h) > 0
                    data["high" + str(m)] = float(h[:, 2].max())
                    data["px" + str(m)] = float(h[0, 1])
                rows[k] = data
            partial = target.with_suffix(".tmp")
            partial.write_bytes(json.dumps(rows, allow_nan=False).encode())
            partial.replace(target)
        records.update({(day, k): rows[k] for k in names})
        if (n + 1) % 20 == 0:
            print("bar days", n + 1, "calls", api.count, flush=True)
    return records


def main():
    if PROOF.exists():
        print(manifest.sha12(manifest.verify(PROOF)))
        return
    manifest.verify(SAMPLE)
    p = setup()
    needs = wanted(p, cases(Features(p)))
    obs = prior(p)
    new = download(p, needs, obs)
    rows = []
    for day, names in sorted(needs.items()):
        for k in sorted(names):
            pair = day, k
            val = obs.get(pair) or new[pair]
            assert all(
                np.isfinite(x) and x > 0 for c, x in val.items() if c.startswith(("high", "px"))
            )
            assert 0 <= val["first"] < 390
            if pair in new:
                assert np.isfinite(val["open_gap"]) and np.isfinite(val["close_gap"])
            rows.append(
                dict(
                    day=day,
                    symbol=k,
                    source="prior" if pair in obs else "sip",
                    open_gap=val.get("open_gap"),
                    close_gap=val.get("close_gap"),
                    **{
                        h: val[h]
                        for h in ["first", *[t + str(m) for m in CLOCKS for t in ("px", "high")]]
                    },
                )
            )
    save("highs", rows)
    print(
        len(rows),
        len(new),
        seal(
            PROOF,
            [
                SAMPLE,
                HERE / "highs.csv",
                HERE / "highs.py",
                EXIT / "start_manifest.json",
                EXIT / "observations_manifest.json",
            ],
            "Regular SIP session highs at or after open plus 5/15/25 or 9/19/29 minutes.",
        ),
    )


if __name__ == "__main__":
    main()
