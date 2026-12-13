"""Independent checks with the archived Pine mirror and pre-existing base/5% ledgers."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from backtest import (ANALYSIS, EXEC, END, FIVE, GRID, INF, JUL, MIN, OCT, ROOT, Replay,
                      inputs, kst, ready, resolve, stamp, summarize)
from sources import read_minutes
from outputs import write


def check_edges():
    base = stamp("12-10 06:00")
    tape = SimpleNamespace(
        o=np.array([100., 85., 80., 89., 88.]), h=np.array([103., 102., 104., 91., 105.]),
        l=np.array([94., 84., 80., 64., 82.]), t=base + np.arange(5) * MIN,
        closes=base + np.array([1, 3]) * MIN, rth=np.array([False, False, True, False, False]),
        ok=np.ones(5, dtype=bool), auction_px=lambda when: 89.,
    )
    tape.ends = tape.t + MIN
    def at(sl, mode="chart"):
        return resolve(tape, 0, base, 0, sl, mode)
    assert at(5).tie and at(5).sold == 95 and at(5).exit == base + MIN
    assert at(0).sold == 102 and at(0).why == "target"
    assert at(5, "regular").sold == 80 and at(5, "regular").tie
    assert at(5, "rth_stop").sold == 102
    assert at(5, "lag1_next").sold == 80 and at(5, "lag1").sold == 85
    assert kst(ready(at(5), "pause")) == "2026-12-11 08:00"
    assert ready(at(5), "chart") == base + MIN
    tape.h[:] = 102.01  # below 102 × 1.0002
    assert at(0).sold == 89 and at(0).why == "close" and ready(at(0), "chart") == base + 3*MIN + 1
    tape.closes[1] = END + MIN
    assert at(0).exit == INF and at(0).why == "open"


def check_legacy(sim, scratch):
    def from_snapshot(path):
        return pd.read_csv(scratch / path.relative_to(ROOT), float_precision="round_trip")
    old = from_snapshot(FIVE / "ledger.csv").query("rule == 'b50' and entry >= @JUL")
    metrics = from_snapshot(FIVE / "metrics.csv").query("rule == 'b50'")
    for variant, pct in (("base", 0.), ("sl5", 5.)):
        trades = sim.run(pct)
        f = old[old.variant == variant]
        assert f.entry.tolist() == [e.entry for e in trades] and f.exit.tolist() == [e.exit for e in trades]
        assert f.reason.tolist() == [e.why for e in trades]
        np.testing.assert_allclose(f.entry_px, [e.paid for e in trades], rtol=0, atol=1e-8)
        np.testing.assert_allclose(f.mark_ret, [e.ret(sim.tape) for e in trades], rtol=0, atol=1e-9)
        for window, t in (("h2", JUL), ("q4", OCT)):
            row = metrics[(metrics.variant == variant) & (metrics.window == window)].iloc[0]
            summary = summarize([e for e in trades if e.entry >= t], sim.tape, t, END, detailed=True)
            for name in ("n", "cum", "mdd", "closed", "worst", "pending", "cost25"):
                assert abs(row[name] - summary[name]) < 1e-9, (name, row[name], summary[name])
    prior = from_snapshot(EXEC / "results/ledger.csv").query("scenario == 'lag1' and rule == 'b50'")
    lag = sim.run(0, "lag1")
    assert prior.entry.tolist() == [x.entry for x in lag] and prior.exit.tolist() == [x.exit for x in lag]
    np.testing.assert_allclose(prior.ret, [x.ret(sim.tape) for x in lag], rtol=0, atol=1e-9)
    print("기존 무손절·5%·1분 지연", len(sim.run(0)), len(sim.run(5)), len(lag), flush=True)


def check_pending(pine, frame, holidays, pct, position, last_exit):
    """The old mirror returns only closed trades. Read its pending position with a test marker."""
    assert last_exit + 30*MIN <= position.entry and int(frame.ns.iloc[-1]) + MIN == END
    tail = frame.loc[frame.ns >= last_exit, ["ns", "open", "high", "low", "close", "enter"]]
    deadline = pine.deadline_for(position.entry, 2, holidays)
    assert deadline > END
    last = float(tail.close.iloc[-1])
    # This synthetic deadline row is a unit-test fixture only. It never enters the measured series.
    marker = pd.DataFrame([[deadline, last, last, last, last, False]], columns=tail.columns)
    inspect, _ = pine.replay(pd.concat([tail, marker], ignore_index=True), holidays, stop=pct/100)
    assert len(inspect) == 1 and inspect[0].kind == 0 and inspect[0].exit_ns == deadline
    assert inspect[0].entry_ns == position.entry and abs(inspect[0].entry_px - position.paid) < 1e-9
    return last / inspect[0].entry_px


def verify_mirror(sim, scratch, destination):
    sys.path.insert(0, str(ANALYSIS / "raw_rescan_20261211/pine/verify"))
    import soxs_rest_and_go_mirror as pine
    holidays = pine.close_days(pine.PINE.read_text(encoding="utf8"))
    pine.check_calendar(holidays)
    m = sim.tape
    ix = slice(int(m.t.searchsorted(JUL - 1440*MIN)), None)
    raw = read_minutes("SOXS", scratch).iloc[ix].copy()
    raw["ns"], raw["enter"] = m.t[ix], True
    fixed = raw.assign(open=m.o[ix], high=m.h[ix], low=m.l[ix], enter=m.ok[ix])
    rows = []
    for pct in GRID:
        all_trades = sim.run(pct)
        booked = [x for x in all_trades if x.exit < INF]
        marked = np.prod([1 + x.ret(m) for x in all_trades])
        for name, frame in (("corrected", fixed), ("raw", raw)):
            actual, _ = pine.replay(frame, holidays, stop=pct / 100)
            by_entry = {x.entry_ns: x for x in actual}
            expect = {x.entry: x for x in booked}
            common = by_entry.keys() & expect.keys()
            changed = [t for t in common if by_entry[t].exit_ns != expect[t].exit]
            px_diff = [t for t in common if abs(by_entry[t].ret - expect[t].ret(m)) > 1e-10
                       or abs(by_entry[t].entry_px - expect[t].paid) > 1e-9]
            mismatched = by_entry.keys() ^ expect.keys()
            if name == "corrected":
                assert not mismatched and not changed and not px_diff, (pct, mismatched, changed, px_diff)
                assert all(by_entry[t].kind == {"target": 1, "stop": 2, "close": 0}[expect[t].why]
                           for t in common)
            # All still-open entries must be the last signal and start after the defective 04:00 bars.
            open_trades = [x for x in all_trades if x.exit == INF]
            pending = 1.
            if open_trades:
                assert len(open_trades) == 1 and open_trades[0].entry == sim.signals[-1].entry
                pending = check_pending(pine, frame, holidays, pct, open_trades[0], actual[-1].exit_ns)
                assert abs(pending - (1 + open_trades[0].ret(m))) < 1e-10
            original_nav = np.prod([1+x.ret for x in actual]) * pending
            rows.append(dict(pct=pct, input=name, closed=len(booked), mirror_closed=len(actual),
                             different_entries=len(mismatched), different_exits=len(changed),
                             different_prices=len(px_diff), ref_cum=marked-1, mirror_cum=original_nav-1,
                             time_diff_at="|".join(kst(t) for t in sorted(changed)),
                             price_diff_at="|".join(kst(t) for t in sorted(px_diff))))
    write(destination, "mirror", rows)
    print(pd.DataFrame(rows).groupby("input")[["closed", "different_entries", "different_exits",
                                              "different_prices"]].sum().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = ap.parse_args()
    check_edges()
    with inputs(args.source) as (scratch, tape, events, _):
        engine = Replay(tape, events)
        check_legacy(engine, scratch)
        args.out.mkdir(exist_ok=True, parents=True)
        verify_mirror(engine, scratch, args.out)
