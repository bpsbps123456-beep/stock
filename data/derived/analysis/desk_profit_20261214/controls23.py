"""Secondary controls from the preceding stock-selection study. Isolated from main choices."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import json
import sys
import source23 as src
import pandas as pd
import numpy as np
from overlay23 import Environment, Window, paths
from engine import run
from rules23 import RULES
from sweep23 import command, scenarios, train, stats, forward, MODES, check_control

CONTROLS = {"rv5": "rv.A.05.main", "pair4": "pair.D.04.two"}
NAMES = {"rv5": "기존 상대거래량 5개", "pair4": "결합 4개·업종 2자리"}
LOCK = src.HERE / "controls_manifest.json"


def seal(capture=False):
    if not capture and not LOCK.exists():
        raise FileNotFoundError(LOCK)
    assert src.lock() == "7497e87e67a8"
    return src.h.seal(
        LOCK,
        {
            src.BASE,
            src.HERE / "CONTROLS.md",
            src.HERE / "control_windows.csv",
            src.HERE / "overlay23.py",
            src.HERE / "rules23.py",
            src.HERE / "sweep23.py",
        },
        "Gen 24. Frozen prior controls A5 and D4, incremental regular-minute statistics supplementing gen 23.",
    )


def missing(e):
    p = e.p
    wanted = defaultdict(set)
    for model, name in CONTROLS.items():
        e.specs[model] = src.c.Spec.parse(name)
        for scenario in ("defense", p.nov):
            path = run(p, e.plan(model, scenario), detail=True)
            for i, v in path.holdings.items():
                if i >= p.july and p.off[i]:
                    wanted[i].update(j for j in v if (i, j) not in e.first)
    return {i: v for i, v in wanted.items() if v}


def collect():
    if LOCK.exists():
        print(seal())
        return
    e = Environment()
    pull_windows(e.p, missing(e), "control_windows")
    print("additional sessions", seal(True))


def pull_windows(p, wanted, label):
    api = src.Get()
    cal = src.h.config.market_calendar()

    def job(i):
        day = p.days[i]
        symbols = {
            p.symbol_at(j, i).replace("-", "."): str(p.tickers[j]) for j in sorted(wanted[i])
        }
        start, end = cal.session_open(day), cal.session_close(day)
        bars = api.fetch(sorted(symbols), "bars", start, end - pd.Timedelta(seconds=1))
        assert set(symbols) == set(bars)
        rows = []
        for n, sym in symbols.items():
            rec = src.summarize(bars[n], start, int((end - start).total_seconds() / 60))
            for m, r in rec["stats"].items():
                rows.append(
                    dict(
                        day=day,
                        symbol=sym,
                        first=rec["first"],
                        minute=m,
                        at=r["at"],
                        px=r["px"],
                        high=r["high"],
                        settled=r["settled"],
                        records=json.dumps(r["floor"], separators=(",", ":")),
                    )
                )
        return rows

    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = [a for part in pool.map(job, sorted(wanted)) for a in part]
    src.save(src.HERE, label, rows)
    print("additional", len(rows) // 6, "sessions", flush=True)


def attach(e):
    print("controls", seal(), flush=True)
    attach_windows(e, missing(e), "control_windows")


def attach_windows(e, wanted, label):
    p = e.p
    keys = {(i, j, m) for i, v in wanted.items() for j in v for m in src.TIMES}
    for row in src.read(label).itertuples():
        i, j, m = p.days.get_loc(row.day), p.id[row.symbol], row.minute
        keys.remove((i, j, m))
        e.first[i, j] = row.first
        e.tape[i, j, m] = Window(
            row.at, row.px, row.high, row.settled, tuple(json.loads(row.records))
        )
    assert not keys


def build(root):
    e = Environment()
    attach(e)
    p = e.p
    jobs = scenarios(p)
    fits = []
    for mode in MODES:
        rows = []
        for case in ("defense", "fresh"):
            scenario, periods = jobs[case]
            start = p.july if case == "defense" else p.nov
            data = dict(day=np.tile(p.days[start:], 3), clock=np.repeat(src.CLOCKS, p.t - start))
            for model in CONTROLS:
                for rule in RULES:
                    book = paths(e, model, scenario, rule, mode)
                    if mode == "open" and case == "defense":
                        fits.extend(train(p, model, rule, book))
                    data[model + "__" + rule] = np.concatenate([z.krw[start:] for z in book])
                    for period, (lo, hi) in periods.items():
                        rows.append(
                            dict(
                                case=case,
                                model=model,
                                rule=rule,
                                period=period,
                                **stats(book, lo, hi),
                            )
                        )
            src.save(root, "control_" + case + "_" + mode, data)
        z = src.save(root, "control_grid_" + mode, rows)
        check_control(mode, z, CONTROLS)
        for model in CONTROLS:
            x = z.query("model==@model and period=='Nov+'").sort_values("ret", ascending=False)
            print(model, mode, x.iloc[0].rule, x.iloc[0].ret)
    t = src.save(root, "control_training", fits)
    forward(e, root, t, models=CONTROLS, prefix="control_")


if __name__ == "__main__":
    if sys.argv[1:] == ["--collect"]:
        collect()
    else:
        command(__doc__, build)
