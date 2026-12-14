"""Apply both bid checks to all 993 frozen policies, retaining the same training choices."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from cohort import EXITS, FOCUS, RESULTS, SPEC, table, timeline
from july import WINDOW_MAP, bench, account, checks_against_past, forward
from market import crossed_engine, venue
from compare_exits import CHECKS, diagnostics, json_save, stats
from exits import days, kst
from outputs import write
from sensitivity import compact


def plans_from(out):
    choices = pd.read_csv(out / "choices.csv")
    plans = {}
    for key, g in choices.groupby(["window", "family", "minimum"], sort=False):
        spans = CHECKS[key[0]]
        assert [(z.start, z.until, z.test_until) for z in g.itertuples()] == [
            (kst(a), kst(b), kst(c)) for a, b, c in spans
        ]
        plans[key] = [(b, c, name) for (_, b, c), name in zip(spans, g.code, strict=True)]
    return plans


def replay(sim, engine, mode, lo, hi, calendar):
    dates, ix = days(calendar)
    rows, actions, daily = [], [], {}
    m = sim.tape
    windows = ["h2", "q4"]
    bases = {w: [account(engine, code, *WINDOW_MAP[w]) for code in ("F0", "F8")] for w in windows}
    for code, spec in SPEC.items():
        for window in windows:
            a, b = WINDOW_MAP[window]
            book = engine.run(code, start=a, end=b)
            s = stats(book, m, a, b)
            clashes = 0
            positions = engine.positions["main"]
            for q in book:
                if code in positions[q.id].open_conflicts:
                    clashes += 1
                    assert q.at_open and q.why in ("target", "stop")
                elif q.why == "stop":
                    assert np.isfinite(lo[q.bar]) and lo[q.bar] <= q.paid * (1 - q.width / 100)
                elif mode == "bid_both" and q.why == "target":
                    assert np.isfinite(hi[q.bar]) and hi[q.bar] >= q.sold
            rows.append(
                dict(
                    mode=mode,
                    window=window,
                    code=code,
                    family=spec.family,
                    clashes=clashes,
                    **compact(s),
                    **bench(s, *bases[window]),
                )
            )
            if window != "h2":
                continue
            v = engine.clock.curve(book)[0]
            daily[f"{mode}_{code}"] = v[ix[1:]] / v[ix[:-1]] - 1
            if code in FOCUS:
                old = {q.id: q for q in sim.run(code)}
                after = {q.id: q for q in book}
                for label in sorted(set(old) | set(after)):
                    prev, cur = old.get(label), after.get(label)
                    if (
                        not prev
                        or not cur
                        or (prev.exit, prev.sold, prev.why) != (cur.exit, cur.sold, cur.why)
                    ):
                        actions.append(
                            dict(
                                mode=mode,
                                code=code,
                                id=label,
                                entry=kst((prev or cur).entry),
                                original=prev.why if prev else "skipped",
                                new=cur.why if cur else "skipped",
                                was=kst(prev.exit) if prev else None,
                                now=kst(cur.exit) if cur else None,
                                ret_was=prev.ret(m) if prev else None,
                                ret_now=cur.ret(m) if cur else None,
                            )
                        )
    return pd.DataFrame(rows), actions, pd.DataFrame(daily, index=dates)


def main(source, market, out):
    with timeline(source) as (sim, _, calendar, checks):
        lo, hi, evidence, sha = venue(sim, source, market)
        write(out, "quotes", evidence)
        plans = plans_from(out)
        rows, changed, alternate, series = [], [], [], []
        for mode, upper in (("bid_stop", None), ("bid_both", hi)):
            engine = crossed_engine(sim, lo, upper)
            df, log, v = replay(sim, engine, mode, lo, hi, calendar)
            rows.append(df)
            changed.extend(log)
            series.append(v)
            alternate.append(forward(engine, plans).assign(mode=mode))
            print(
                mode,
                "전체 기간 통과",
                df[(df.window == "h2") & df.pass_base].code.tolist(),
                flush=True,
            )
        frame = pd.concat(rows, ignore_index=True)
        prior = table(EXITS, "quote_grid")
        prior = prior[prior["mode"] != "main"].copy()
        cells = checks_against_past(frame[frame.window == "q4"], prior, ["mode", "code"])
        write(out, "bid", frame)
        write(out, "bid_changes", changed)
        write(out, "bid_forward", pd.concat(alternate, ignore_index=True))
        days_extra = pd.concat(series, axis=1)
        days_extra.to_csv(
            out / "bid_daily.csv", index_label="session", lineterminator="\n", float_format="%.17g"
        )
        past = [
            pd.read_csv(out / name, index_col=0, float_precision="round_trip")
            for name in ("daily.csv", "stress_daily.csv")
        ]
        for data in past:
            assert list(data.index) == days_extra.index.strftime("%Y-%m-%d").tolist()
            data.index = days_extra.index
        core = pd.concat([past[0], days_extra], axis=1)
        all_modes = pd.concat([core, past[1]], axis=1)
        assert len(core.columns) == 3 * len(SPEC) and not all_modes.isna().any().any()
        checks.update(
            quote_inputs=sha,
            previous_bid_cells=cells,
            minutes=len(evidence),
            missing=sum(r["quotes"] == 0 for r in evidence),
            cross=diagnostics(core, "T8a180", 10),
            full=diagnostics(all_modes, "T8a180", 10),
        )
        json_save(out, "crosscheck", checks)
        print(
            "호가 검산",
            checks["previous_bid_cells"],
            checks["cross"]["summary"],
            checks["full"]["summary"],
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--market", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()
    main(args.source, args.market, args.out)
