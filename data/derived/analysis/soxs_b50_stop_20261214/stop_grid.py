"""Run the preregistered stop grid, mark-to-market accounting and forward tests."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import (END, ET, GRID, JUL, MIN, MODES, MONTHS, OCT, WINDOWS, Replay, inputs,
                      kst, stamp, summarize)
from forward import evaluate
from outputs import desc, write
from b50_checks import check_edges, check_legacy
from gbrc import overfit


def days(cal):
    idx = cal.loc["2026-07-01":"2026-12-11"].index
    assert len(idx) == 115
    cuts = np.r_[JUL, (idx.tz_localize(ET) + pd.Timedelta(hours=20)).as_unit("ns").asi8]
    assert cuts[-1] == END
    return idx, (cuts - JUL) // MIN


def attribution(book, plain, originals, tape, pct):
    closed = [x for x in book if x.why == "stop"]
    stops = [plain[x.id] for x in closed]
    kept = {x.id for x in book}
    return dict(
        new_signals=len(kept - originals),
        lost_signals=len(originals - kept),
        added_cum=np.prod([1+x.ret(tape) for x in book if x.id not in originals]) - 1,
        later_tp=sum(x.why == "target" for x in stops),
        later_close=sum(x.why == "close" for x in stops),
        still_open=sum(x.why == "open" for x in stops),
        worse_than_line=sum(x.ret(tape) < -pct/100-1e-9 for x in closed),
    )


def diagnose(returns, pick, generation=3):
    arr = returns.values
    pos = returns.columns.get_loc(pick)
    return dict(summary=overfit.report_line(arr, pos, generation=generation),
                chosen=pick, definition="Q3 stop, chart track. Diagnostic is based on daily Sharpe, not MDD.",
                cscv=overfit.cscv_pbo(arr), sessions=len(arr))


def diagnostic_grid(sim, cal, out, planned, modes=MODES, generation=3):
    tape = sim.tape
    index, ix = days(cal)
    daily, stats, ledger, reactions = {}, [], [], []
    last = stamp("12-11 04:04")  # same end point with the SOXX switch on or off
    assert kst(last) == "2026-12-11 18:04"
    if generation == 3:
        assert sim.signals[-1].entry == last
    scopes = dict(WINDOWS, h2_ex_last=(JUL, last), q4_ex_last=(OCT, last),
                  recent_ex_last=(WINDOWS["recent"][0], last), dec_ex_last=(MONTHS[5], last))
    plain = {e.id: e for e in sim.pool["chart", 0]}
    for mode in modes:
        for pct in GRID:
            book = sim.run(pct, mode)
            v = sim.clock.curve(book)[0]
            daily[f"{mode}_{pct:g}"] = v[ix[1:]] / v[ix[:-1]] - 1
            # Fixed comparisons and training start empty. Use the continuous forward plan for changing stops.
            for name, (a, b) in scopes.items():
                trades = book if a == JUL and b == END else sim.run(pct, mode, a, b)
                totals = summarize(trades, tape, a, b, detailed=name in ("h2", "q4", "recent", "m12"))
                if name == "h2":
                    dd = (v / np.maximum.accumulate(v) - 1).min()
                    assert abs(dd - totals["mdd"]) < 1e-9 and abs(v[-1] - 1 - totals["cum"]) < 1e-9
                stats.append(dict(mode=mode, pct=pct, window=name, **totals))
                if mode == "chart" and name in ("h2", "q4", "m12", "recent"):
                    base = {x.id for x in sim.run(0, start=a, end=b)}
                    # Attribution uses only the completed study horizon, never for ranking at a cutoff.
                    reactions.append(dict(pct=pct, window=name, stops=totals["stops"],
                                          **attribution(trades, plain, base, tape, pct)))
            if mode == "chart":
                orig = {x.id for x in sim.run(0)}
                for x in book:
                    old = plain[x.id]
                    low = np.min(tape.l[tape.t.searchsorted(x.entry):tape.t.searchsorted(old.exit)])
                    ledger.append(dict(pct=pct, **desc(x, tape, mode), newly_available=x.id not in orig,
                                       same_entry_no_stop=old.why, no_stop_ret=old.ret(tape),
                                       no_stop_exit_kst=kst(old.exit), no_stop_bar_low=low/x.paid - 1,
                                       at_stop_below_line=x.why == "stop" and x.ret(tape) < -pct/100 - 1e-9))
        print("완료", mode, flush=True)
    write(out, "grid", stats)
    write(out, "ledger", ledger)
    write(out, "stops", reactions)
    daily = pd.DataFrame(daily, index=index)
    label = f"chart_{planned:g}"
    meta = dict(chart=diagnose(daily.iloc[:, :len(GRID)], label, generation), all=diagnose(daily, label, generation))
    daily.insert(0, "session", index.strftime("%Y-%m-%d"))
    write(out, "daily", daily)
    (out / "bias.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf8", newline="\n")
    print(meta, flush=True)


def main(source, out):
    check_edges()
    with inputs(source) as (scratch, tape, signals, cal):
        sim = Replay(tape, signals)
        check_legacy(sim, scratch)
        out.mkdir(parents=True, exist_ok=True)
        plans = evaluate(sim, out)
        print("선발", {name: [p for a, b, p in plan["half"]] for name, plan in plans.items()}, flush=True)
        diagnostic_grid(sim, cal, out, plans["q4"]["half"][0][2])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = ap.parse_args()
    main(args.source, args.out)
