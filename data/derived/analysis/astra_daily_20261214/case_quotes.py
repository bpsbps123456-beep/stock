"""Quote evidence for one already observed entry. No signal selection or new forecasts."""

from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace
import sys
import numpy as np
import pandas as pd

from market import MIN, HERE, read, save, seal, kst, INF
from carry_lock import FROZEN, START, register_carry, state
from holdout import get_tape, LAST
from carry import augmented, load_data, verify_results, source
from rules import BASE, Engine
from stops import STOPS, pair
from bid_data import summarize, FOLDER
from bid_replay import judge, METHODS
from quotes import History
from grid import TEMP
from gbrc import manifest


class Quotes:
    def __init__(self, m, suffix):
        self.m = m
        self.suffix = suffix
        self.file = HERE / f"case_{suffix}_quotes.csv"
        self.path = HERE / f"case_{suffix}_manifest.json"
        self.sealed = self.path.exists()
        self.memo, self.lines = {}, {}
        self.client = None
        if self.sealed:
            manifest.verify(self.path)
            self.lines = {int(x["t"]): x for x in read(self.file.name).to_dict("records")}
        self.first = {}
        if suffix == "end":
            manifest.verify(HERE / "case_start_manifest.json")
            self.first = {int(x["t"]): x for x in read("case_start_quotes.csv").to_dict("records")}
        self.used = set()

    def get(self, i):
        m = self.m
        t = int(m.t[i])
        assert t + MIN <= m.ends[-1]
        if t in self.memo:
            return self.memo[t]
        if t in self.first:
            r = self.first[t]
        else:
            self.used.add(t)
            if t not in self.lines:
                assert not self.sealed
                FOLDER.mkdir(parents=True, exist_ok=True)
                self.client = self.client or History(TEMP)
                self.lines[t] = summarize(self.client, t, "sip")
            r = self.lines[t]
        lows = np.array(json.loads(r["lows"]), float)
        if r["n"]:
            assert t <= r["at"] < t + MIN and 0 < r["bid"] <= r["ask"]
            assert len(lows) and lows[0] == r["bid"] and (np.diff(lows) < 0).all()
            assert m.l[i] * 0.9 < r["ask"] < m.h[i] * 1.1
            row = (float(r["ask"]), float(r["bid"]), 0.01, float(r["high"]), lows)
        else:
            row = (None, None, None, -np.inf, lows)
        self.memo[t] = row
        return row

    def freeze(self, extra):
        assert self.used == set(self.lines)
        if not self.sealed:
            save([self.lines[t] for t in sorted(self.used)], self.file.name)
        seal(
            self.path,
            [FROZEN, self.file, HERE / "bid_manifest.json", *extra],
            "SIP minute quotes for the one unresolved SOXS position. Frozen judgment not reselected.",
        )
        return sum(r["n"] for r in self.lines.values())


def check(suffix):
    assert suffix in ("start", "end")
    register_carry()
    initial = get_tape(True)
    tx, _, _ = state(initial)
    links = []
    if suffix == "start":
        m, stop = initial, LAST
    else:
        assert verify_results()["graded"]
        tail, inputs = load_data()
        links = [HERE / "case_start_manifest.json", source(len(inputs) - 1)[1]]
        m = augmented(initial, tail)
        stop = m.ends[-1]
    z = Engine(m, peers=False, end=stop)
    ev = next(v for v in z.candidates(BASE) if v.t == tx.plan)
    tape = Quotes(m, suffix)
    if suffix == "start":
        for i in range(ev.i, m.n):
            tape.get(i)
    enter = tape.get(ev.i)[0]
    assert enter is not None
    tp = np.ceil((enter + BASE.tp * ev.risk) / 0.01) * 0.01
    records = []
    for key, width in STOPS.items():
        floor = np.floor((enter - width * ev.risk) / 0.01) * 0.01 if width else -np.inf
        x = replace(pair(z, ev, width), paid=enter)
        arg = SimpleNamespace(x=x, i=ev.i, j=ev.j, sl=floor, tp=tp, peer=False)
        for mode in METHODS:
            y, audit = judge(m, tape, arg, mode)
            records.append(
                dict(
                    rule=key,
                    mode=mode,
                    entry=kst(y.entry),
                    time=kst(y.exit),
                    reason=y.why,
                    paid=y.paid,
                    price=y.sold if y.exit != INF else m.mark(stop),
                    ret=y.ret(m, stop),
                    fallback=audit["fallback"],
                    skipped=audit["skipped_goal"],
                )
            )
    if suffix == "end":
        i = m.first_open(START)
        bid = tape.get(i)[1]
        if bid is not None:
            records.append(
                dict(
                    rule="early",
                    mode="first_bid",
                    entry=kst(tx.entry),
                    time=kst(m.t[i]),
                    reason="next_open",
                    paid=enter,
                    price=bid,
                    ret=bid / enter - 1,
                    fallback=0,
                    skipped=0,
                )
            )
    count = tape.freeze(links)
    out = pd.DataFrame(records)
    name = "case_" + suffix + ".csv"
    if tape.sealed:
        pd.testing.assert_frame_equal(
            read(name).fillna({"time": ""}),
            out.fillna({"time": ""}),
            check_dtype=False,
            check_exact=False,
            atol=1e-10,
            rtol=1e-9,
        )
    else:
        save(out, name)
    return out, len(tape.lines), int(count)


if __name__ == "__main__":
    results, minutes, quotes = check(sys.argv[1])
    print("Minutes", minutes, "observations", quotes)
    print(results.round(5).to_string(index=False))
