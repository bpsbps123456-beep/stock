"""Trading-hours sensitivity for existing limits. No new signal or selection."""

from __future__ import annotations

from collections import defaultdict
import gzip
import json
import sys

import numpy as np
import pandas as pd

from collect import Get, TEMP, config
from market import Market, MINUTES, HERE, manifest
from observations import attach, modes, LATER
from package import save as freeze_table, write_lock
from robustness import cases, RULES
from exits import simulate
from run_study import result, save
from starts import LOCK as PRIOR, enrich

LOCK = HERE / "hours_manifest.json"
WINDOWS = sorted((*MINUTES, *LATER.values()))
RULE_KEYS = ("hold", "L1", "L2", "L3", "L3h", "L5")


def boundary(calendar, day):
    t0 = calendar.session_open(day).tz_convert("Asia/Seoul")
    assert str(t0.date()) == day
    minutes = 1440 - t0.hour * 60 - t0.minute
    assert minutes in (30, 90)
    return minutes


def freeze(p):
    if LOCK.exists():
        return
    required = defaultdict(set)
    for i, j, _ in p.records:
        required[i].add(j)
    cal = config.market_calendar()
    data = []
    for i in sorted(required):
        day = p.days[i]
        stop = boundary(cal, day)
        with gzip.open(TEMP / (day + ".json.gz"), "rt", encoding="utf8") as f:
            table = json.load(f)["rows"]
        for j in sorted(required[i]):
            ticker = p.tickers[j]
            name = p.symbol_at(j, i).replace("-", ".")
            if name not in table:
                assert name == "CI" and day in ("2026-11-20", "2026-11-23")
                t0 = cal.session_open(day)
                raw = Get().fetch(
                    [name], "bars", t0, cal.session_close(day) - pd.Timedelta(seconds=1)
                )[name]
                x = np.array(
                    [
                        [
                            int((pd.Timestamp(b["t"]) - t0).total_seconds() // 60),
                            b["o"],
                            b["h"],
                            b["l"],
                            b["c"],
                        ]
                        for b in raw
                    ]
                )
            else:
                x = np.array(table[name])
            assert np.all(np.diff(x[:, 0]) > 0)
            awake = x[x[:, 0] < stop]
            entry = dict(
                day=day,
                symbol=ticker,
                stop=stop,
                last_before=awake[-1, 4] if len(awake) else np.nan,
            )
            for m in WINDOWS:
                y = x[x[:, 0] >= m]
                assert abs(y[0, 1] - p.intra[m]["px"][i, j]) < 1e-7
                assert abs(max(y[:, 2]) - p.intra[m]["high"][i, j]) < 1e-7
                valid = awake[awake[:, 0] >= m, 2]
                # 0 denotes no trades before the cut-off. No fill can follow from it.
                entry["max" + str(m)] = max(valid, default=0)
            data.append(entry)
    freeze_table(pd.DataFrame(data), "before_midnight")
    print(
        write_lock(
            LOCK,
            [PRIOR, HERE / "before_midnight.csv"],
            "Existing DAY limits, split at 00:00 Korea time. Diagnostic only.",
        )
    )


def unpack(p):
    for m in WINDOWS:
        p.intra[m]["awake"] = np.full(p.cl.shape, np.nan)
    k = manifest.sha12(manifest.verify(LOCK))
    raw = pd.read_csv(HERE / "before_midnight.csv", float_precision="round_trip")
    assert not raw.duplicated(["day", "symbol"]).any()
    cal = config.market_calendar()
    cuts = {day: boundary(cal, day) for day in raw.day.unique()}
    assert len(cuts) == 115 and set(cuts.values()) == {30, 90}
    p.cut = np.full(p.cl.shape, np.nan)
    for z in raw.itertuples():
        i, j = p.days.get_loc(z.day), p.id[z.symbol]
        assert z.stop == cuts[z.day]
        p.cut[i, j] = z.last_before * p.scale[i, j]
        before = np.array([getattr(z, "max" + str(m)) for m in WINDOWS])
        assert np.all((np.diff(before) <= 0)) and before[-1] >= 0
        for m, v in zip(WINDOWS, before):
            assert v <= p.intra[m]["high"][i, j] + 1e-8
            p.intra[m]["awake"][i, j] = v
    print("hours", k, len(raw), len(cuts))


def components(p):
    rows = []
    # Fixed-share attribution, so there is no fabricated midnight transaction.
    obs = p.days.get_loc("2026-11-20")
    for lo, hi in ((p.nov, p.dec), (obs, p.t), (p.dec, p.t), (p.late, p.t)):
        weights = p.fresh("old", lo)[lo]
        fx = p.fx[hi - 1] / p.fx[lo - 1]
        for j, w in weights.items():
            qty = w / p.op[lo, j]
            prev = p.op[lo, j]
            for i in range(lo, hi):
                op, cut, cl = p.op[i, j], p.cut[i, j], p.cl[i, j]
                assert np.isfinite([op, cut, cl]).all() and min(op, cut, cl) > 0
                rows.append(
                    dict(
                        start=p.days[lo],
                        day=p.days[i],
                        symbol=p.tickers[j],
                        gap=(op - prev) * qty * fx,
                        before=(cut - op) * qty * fx,
                        after=(cl - cut) * qty * fx,
                        total=(cl - prev) * qty * fx,
                        fx=fx - 1,
                    )
                )
                prev = cl
        change = sum(v["total"] for v in rows if v["start"] == p.days[lo]) + fx - 1
        ref = simulate(p, {lo: weights})
        assert abs(change - (np.prod(1 + ref.krw[lo:hi]) - 1)) < 1e-9
    save(rows, "time_contribution")


def target_times(p):
    # For each reconstructed monthly lot, check all later eligible mornings, too.
    # First passage after midnight does not rule out a subsequent early fill.
    proof = pd.read_csv(HERE / "limit_proof.csv")
    cal = config.market_calendar()
    rows = []
    for z in proof.itertuples():
        lo = p.days.get_loc(z.start)
        hi = p.dec if lo == p.nov else p.t
        j = p.id[z.symbol]
        high = p.intra[z.delay]["awake"][lo:hi, j]
        assert np.isfinite(high).all()
        hits = np.flatnonzero(high >= z.limit_px + 0.01 - 1e-9)
        first = p.days[lo + hits[0]] if len(hits) else ""
        stamp = ""
        if pd.notna(z.day):
            t = cal.session_open(z.day) + pd.Timedelta(minutes=int(z.minute))
            stamp = t.tz_convert("Asia/Seoul").strftime("%m/%d %H:%M")
            assert not first or first >= z.day
            if z.minute < boundary(cal, z.day):
                assert first == z.day
            else:
                assert first != z.day
        else:
            assert not first
        rows.append(
            dict(
                start=z.start,
                ticker=z.symbol,
                delay=z.delay,
                level=z.level,
                first_kst=stamp,
                pre_midnight=int(bool(first)),
                us_day=first,
            )
        )
    save(rows, "target_times")


def compare(p):
    unpack(p)
    components(p)
    target_times(p)
    data = []
    jobs = [("desk", name, p.july, plan) for name, plan in modes(p).items()]
    jobs.extend(cases(p))
    for tag, name, lo, plan in jobs:
        for key in RULE_KEYS:
            for method in ("open", "quote"):
                for qualified in ("high", "awake"):
                    sims = [
                        simulate(
                            p,
                            plan,
                            RULES[key],
                            m if method == "open" else LATER[m],
                            quotes=None if method == "open" else p.quotes[m],
                            detail=True,
                            qualify=qualified,
                        )
                        for m in MINUTES
                    ]
                    assert not any(x.missing[lo:].sum() for x in sims)
                    for window in ("H2", "Q4", "Nov+", "Dec") if tag == "desk" else ("entry",):
                        a, b = (lo, p.t) if tag != "desk" else p.windows[window]
                        hit = []
                        for x in sims:
                            events = [e for e in x.fills if a <= e.date < b]
                            hit.append(len(events))
                        data.append(
                            dict(
                                tag=tag,
                                name=name,
                                window=window,
                                method=method,
                                rule=key,
                                cutoff="close" if qualified == "high" else "midnight",
                                fills=np.mean(hit),
                                **result(sims, a, b),
                            )
                        )
    f = pd.DataFrame(data)
    for tag, sub in f.groupby("tag"):
        if tag == "desk":
            ref = pd.read_csv(HERE / "stress.csv")
            keys = ["name", "rule", "window", "method"]
        else:
            ref = pd.read_csv(HERE / "fresh.csv")
            ref = ref[ref.tag == tag]
            keys = ["name", "rule", "method"]
        merged = sub[sub.cutoff == "close"].merge(ref, on=keys, how="left", validate="1:1")
        for val in ("ret", "dd", "low"):
            assert (
                np.max(np.abs(merged[val + "_x"].to_numpy() - merged[val + "_y"].to_numpy())) < 1e-8
            )
        fixed = sub[sub.rule == "hold"].pivot(index=keys, columns="cutoff", values="ret")
        assert np.allclose(fixed.close, fixed.midnight)
    save(f, "hours")
    print("time split passed", len(data))


if __name__ == "__main__":
    market = enrich(attach(Market()))
    if "--freeze" in sys.argv:
        freeze(market)
    compare(market)
