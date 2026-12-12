"""Re-enter on every date after both baskets' actual publication, without preloading."""

from __future__ import annotations
from collections import defaultdict
import numpy as np
import pandas as pd

from market import Market, HERE, MINUTES, manifest
from observations import attach, fetch_quotes, LATER
from collect import Get, config
from package import save as freeze_table, write_lock
from engine import run
from exits import paths
from remainder import seal, LEDGER, rules
from robustness import quote_paths, RULES
from run_study import result, save

LOCK = HERE / "start_manifest.json"


def starts(p):
    calendar = config.market_calendar()
    first, flip = [
        p.days.get_loc(
            next(day for day in p.days if pd.Timestamp(record["captured_at"]) < calendar.session_open(day))
        )
        for record in p.capture.values()
    ]
    assert flip == p.late and p.days[first] == "2026-11-20"
    for lo in range(first, p.t - 2):
        for name in ("old", "volume"):
            plan = p.fresh("late" if name == "old" and lo < flip else name, lo)
            yield lo, name, plan


def need(p):
    minute, quotes = defaultdict(set), defaultdict(set)
    for lo, name, plan in starts(p):
        for i, w in run(p, plan, detail=True).holdings.items():
            for j in w:
                if (i, j, 29) not in p.records:
                    minute[p.days[i]].add(p.tickers[j])
                for h in range(i, min(i + 2, p.t)):
                    if any(j not in p.quotes[m][h] for m in MINUTES):
                        quotes[p.days[h]].add(p.tickers[j])
    return minute, quotes


def collect():
    seal()
    if LOCK.exists():
        print(manifest.sha12(manifest.verify(LOCK)))
        return
    p = attach(Market())
    minute, quotes = need(p)
    api = Get()
    rows = []
    calendar = config.market_calendar()
    for day, syms in sorted(minute.items()):
        i = p.days.get_loc(day)
        t0 = calendar.session_open(day)
        t1 = calendar.session_close(day) - pd.Timedelta(seconds=1)
        names = {p.symbol_at(p.id[s], i).replace("-", "."): s for s in syms}
        z = api.fetch(sorted(names), "bars", t0, t1)
        for k, v in names.items():
            x = np.array(
                [[int((pd.Timestamp(b["t"]) - t0).total_seconds() // 60), b["o"], b["h"]] for b in z[k]]
            )
            r = dict(day=day, symbol=v, first=x[0, 0])
            for m in (*MINUTES, *LATER.values()):
                y = x[x[:, 0] >= m]
                assert len(y) and x[0, 0] < 5
                r["high" + str(m)] = max(y[:, 2])
                r["px" + str(m)] = y[0, 1]
            rows.append(r)
    freeze_table(pd.DataFrame(rows), "start_minutes")
    print("additional", len(rows), "symbol-days", flush=True)
    fetch_quotes(p, quotes, add=True)
    print(
        write_lock(
            LOCK,
            [LEDGER, HERE / "start_minutes.csv", HERE / "start_quotes.csv"],
            "Sensitivity to independent start dates following the actual Nov 20 and Dec 8 captures.",
        )
    )


def enrich(p):
    seal()
    p.final_digest = manifest.sha12(manifest.verify(LOCK))
    for z in pd.read_csv(HERE / "start_quotes.csv").itertuples():
        i, j = p.days.get_loc(z.day), p.id[z.symbol]
        assert 0 <= z.delay < 240 and 0 < z.bid <= z.ask
        scale = p.scale[i, j]
        p.quotes[z.minute][i][j] = (z.bid * scale, z.ask * scale)
    for r in pd.read_csv(HERE / "start_minutes.csv").to_dict("records"):
        i, j = p.days.get_loc(r["day"]), p.id[r["symbol"]]
        p.first_trade[i, j] = r["first"]
        for m in (*MINUTES, *LATER.values()):
            for k in ("px", "high"):
                val = r[k + str(m)]
                other = p.intra[m][k][i, j]
                assert np.isnan(other) or abs(val - other) < 1e-8
                p.intra[m][k][i, j] = val
    return p


def evaluate(p):
    enrich(p)
    rows = []
    lookup = {r.label: r for r in rules()}
    lookup.update(RULES)
    for lo, name, plan in starts(p):
        for key in ("hold", "L1", "L2", "L3", "L3h", "L5", "L2m", "L3m", "L3a", "S3", "T3x1", "B3x1"):
            r = lookup[key]
            for method, sims in (("open", paths(p, plan, r)), ("quote", quote_paths(p, plan, r))):
                assert all(x.missing.sum() == 0 for x in sims)
                assert all(not x.events for x in sims)
                for span, hi in (("to_end", p.t), ("three", lo + 3)):
                    row = result(sims, lo, hi)
                    rows.append(
                        dict(start=p.days[lo], name=name, rule=key, method=method, span=span, **row)
                    )
    df = pd.DataFrame(rows)
    keys = ["start", "name", "method", "span"]
    ref = df[df.rule == "hold"][keys + ["ret", "dd"]].rename(columns={"ret": "base", "dd": "base_dd"})
    df = df.merge(ref, on=keys, validate="m:1")
    df["gain"] = df.ret - df.base
    df["drawdown_gain"] = df.dd - df.base_dd
    save(df, "start_sweep")
    print("starts", p.final_digest, len(df), flush=True)


if __name__ == "__main__":
    import sys

    if "--collect" in sys.argv:
        collect()
    evaluate(attach(Market()))
