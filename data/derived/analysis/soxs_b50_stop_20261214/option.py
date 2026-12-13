"""Post-hoc sensitivity for B50's existing SOXX 60-minute checkbox and 20-session paths."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import (END, ET, GRID, JUL, MIN, OCT, ROOT, SOXX_FILES, Replay, Tape, inputs, kst)
from forward import evaluate
from outputs import write
from stop_grid import days, diagnose, diagnostic_grid

MODES = ("chart", "lag1", "rth_stop")


def confirmed(x, signals, out):
    kept, audit = [], []
    for s in signals:
        t = s.entry
        then = t - 60 * MIN
        a, b = [int(x.ends.searchsorted(q, "right")-1) for q in (then, t)]
        assert 0 <= a <= b and x.ends[b] <= t and x.ends[a] <= then
        fresh = max(then - x.ends[a], t - x.ends[b]) <= 5*MIN
        ret = x.c[b] / x.c[a] - 1 if fresh else np.nan
        passed = bool(ret < 0)
        if passed:
            kept.append(s)
        audit.append(dict(id=s.id, entry_kst=kst(t), then_kst=kst(x.ends[a]), now_kst=kst(x.ends[b]),
                          old=x.c[a], last=x.c[b], valid=fresh, ret60=ret, eligible=passed))
    write(out, "soxx", audit)
    return kept


def rolling(sim, cal, option):
    sessions, ix = days(cal)
    rows = []
    for pct in GRID:
        v = sim.clock.curve(sim.run(pct))[0]
        for key, boundary in (("h2", JUL), ("q4", OCT)):
            first = int(sessions.tz_localize(ET).as_unit("ns").asi8.searchsorted(boundary))
            pairs = []
            for i in range(first, len(sessions)-19):
                a = max(ix[i], sim.clock.index(boundary))
                b = ix[i+20]
                u = v[a:b+1]
                dd = (u / np.maximum.accumulate(u)).min() - 1
                pairs.append((u[-1]/u[0] - 1, dd))
            cum, dd = np.asarray(pairs).T
            rows.append(dict(soxx=option, window=key, pct=pct, n=len(pairs), mean_cum=cum.mean(),
                             median_cum=np.median(cum), worst_cum=cum.min(), negative=(cum < -1e-10).sum(),
                             median_dd=np.median(dd), mean_dd=dd.mean(), worst_dd=dd.min(),
                             worst_dd_start=sessions[first+dd.argmin()].date(),
                             worst_dd_end=sessions[first+dd.argmin()+19].date()))
    return rows


def passes(out, flag):
    df = pd.read_csv(out/"grid.csv")
    rows = []
    for (mode, key), sub in df.groupby(["mode", "window"], sort=False):
        base = sub.loc[sub.pct == 0].iloc[0]
        mask = ((sub.pct > 0) & (sub.cum > 0) & (sub.cum >= base["cum"] * .5)
                & (sub.mdd > base.mdd + 1e-10) & (sub.worst > base.worst + 1e-10))
        ok = sub.loc[mask]
        rows.append(dict(soxx=flag, mode=mode, window=key, count=len(ok),
                         pct="|".join(f"{v:g}" for v in ok.pct)))
    return rows


def main(source, out):
    out2 = out / "soxx"
    out2.mkdir(exist_ok=True, parents=True)
    with inputs(source, compare_soxx=True) as (scratch, m, events, cal):
        check = confirmed(Tape("SOXX", scratch, cal), events, out2)
        sim = Replay(m, check)
        ledger = pd.read_csv(scratch / SOXX_FILES[-1].relative_to(ROOT))
        fixed = ledger.query("decision == 'once' and scenario == 'native' and rule == 'b50'")
        assert len(fixed) == 100 and fixed.id.tolist() == [x.id for x in sim.run(0)]
        assert fixed.exit.tolist() == [x.exit for x in sim.run(0)]
        np.testing.assert_allclose(fixed.ret, [x.ret(m) for x in sim.run(0)], atol=1e-9, rtol=0)
        plans = evaluate(sim, out2, MODES)
        print("기존 100건 일치", plans["q4"]["half"], plans["roll"]["half"], flush=True)
        diagnostic_grid(sim, cal, out2, plans["q4"]["half"][0][2], MODES, generation=4)
        unfiltered = Replay(m, events)
        write(out, "rolling20", rolling(unfiltered, cal, False)+rolling(sim, cal, True))
        write(out, "thresholds", passes(out, False) + passes(out2, True))
        plain, other = [pd.read_csv(p / "daily.csv", index_col=0) for p in (out, out2)]
        assert plain.index.equals(other.index)
        both = pd.concat([plain, other.add_prefix("down_")], axis=1)
        chosen = pd.read_csv(out / "forward.csv").query("mode=='chart' and method=='half' and window=='q4'")
        label = f"chart_{float(chosen.iloc[0].selection):g}"
        combined = diagnose(both, label, generation=4)
        print(combined)
        (out / "combined.json").write_text(json.dumps(combined, indent=2, ensure_ascii=False)+"\n",
                                            encoding="utf8", newline="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = ap.parse_args()
    main(args.source, args.out)
