"""One-cent boundary check for the paired first-ask study. No re-selection."""

from __future__ import annotations

import argparse
from dataclasses import replace
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from cohort import SPEC, RESULTS, timeline
from entry import SUBSET, first_asks, variant
from market import venue
from july import WINDOW_MAP, bench, account, checks_against_past
from exits import EPS, days, kst
from compare_exits import diagnostics, json_save, stats
from protection import leave_one
from sensitivity import compact
from outputs import write

ROUND = {"raw": None, "down": ROUND_FLOOR, "near": ROUND_HALF_UP, "up": ROUND_CEILING}
PAIRS = tuple(product(ROUND, repeat=2))
PROBE = 275


def price(paid, pct, how):
    """Interpret the quoted decimal price and nominal rate exactly at a half-cent."""
    if how == "raw":
        return paid * (1 + pct / 100)
    base = Decimal(str(paid)) * (1 + Decimal(str(pct)) / 100)
    return float(base.quantize(Decimal("0.01"), rounding=ROUND[how]))


def adjusted_width(paid, width, how):
    if not width or how == "raw":
        return width
    level = price(paid, -width, how)
    fraction = 1 - level / paid
    effective = fraction * 100
    # The original engine multiplies the stop back out. Preserve exact-cent equality
    # when conversion to percentages would otherwise place the trigger one ULP too low.
    if paid * (1 - effective / 100) < level:
        effective = 100 * (1 - np.nextafter(level / paid, np.inf))
    assert level <= paid * (1 - effective / 100) < level + 1e-10
    return effective


class Rounded:
    """Use the original stop timing and tie order, changing only submitted prices."""

    def __init__(self, pos, hi, target_mode, stop_mode):
        self.p = pos
        self.how = stop_mode
        if target_mode != "raw":
            pos.target = price(pos.paid, 2, target_mode)
            pos.touch = pos.target * 1.0002
            pos.tp = pos.m.h[pos.sl] >= pos.touch
            if hi is not None:
                pos.tp &= hi[pos.sl] >= pos.target

    def price_exit(self, stop):
        if not stop.initial or self.how == "raw":
            return self.p.price_exit(stop)
        widths = {
            k: adjusted_width(self.p.paid, getattr(stop, k), self.how)
            for k in ("initial", "mid", "final")
        }
        deal = self.p.price_exit(replace(stop, **widths))
        if deal.why == "stop":
            line = price(deal.paid, -stop.width(deal.level), self.how)
            fill = min(line, self.p.m.o[deal.bar])
            assert abs(fill - deal.sold) < EPS and self.p.m.l[deal.bar] <= line
            deal = replace(deal, sold=fill)
        return deal

    def resolve(self, rule):
        assert rule.bp < 0
        return self.price_exit(rule.stop)


def make(sim, quotes, pair, lo, hi):
    engine = variant(sim, quotes, True, lo, hi)
    engine.positions["main"] = {
        k: Rounded(p, hi, *pair) for k, p in engine.positions["main"].items()
    }
    return engine


def main(source, folder, out, collect=False):
    with timeline(source) as (sim, _, cal, checks):
        quotes, _, files = first_asks(sim, source, folder, False)
        factories = [partial(make, sim, quotes, pair) for pair in PAIRS]
        stops = [SPEC[name].stop for name in SUBSET]
        lo, hi, bars, sha = venue(
            sim,
            source,
            folder,
            collect=collect,
            builders=factories,
            stops=stops,
            listing="cent_manifest.json",
            additional=files,
        )
        write(out, "cent_bars", bars)
        sessions, ix = days(cal)
        rows, log, daily = [], [], {}
        for (target, stop), build in zip(PAIRS, factories, strict=True):
            engine = build(lo, hi)
            for window in ("h2", "q4"):
                a, b = WINDOW_MAP[window]
                base, eight = [account(engine, k, a, b) for k in ("F0", "F8")]
                for name in SUBSET:
                    info = dict(window=window, target=target, stop=stop, code=name)
                    result = account(engine, name, a, b)
                    pool = [
                        q
                        for q in engine.candidates("main", name).values()
                        if a <= q.plan < b and q.entry < b
                    ]
                    without = stats(leave_one(pool, PROBE), sim.tape, a, b)
                    rows.append(
                        dict(
                            **info,
                            **compact(result),
                            **bench(result, base, eight),
                            without_n=without["n"],
                            without_cum=without["cum"],
                            without_mdd=without["mdd"],
                        )
                    )
                    if window != "h2":
                        continue
                    book = engine.run(name)
                    nav = sim.clock.curve(book)[0]
                    assert abs(nav[-1] - 1 - result["cum"]) < EPS
                    if (target, stop) != ("raw", "raw"):
                        daily[f"cent_{target}_{stop}_{name}"] = nav[ix[1:]] / nav[ix[:-1]] - 1
                    ident = {q.id: q for q in book}
                    for q in book:
                        if q.why == "stop":
                            level = price(q.paid, -SPEC[name].stop.width(q.level), stop)
                            assert lo[q.bar] <= level and sim.tape.l[q.bar] <= level
                        if q.why == "target":
                            assert q.sold == price(q.paid, 2, target) and hi[q.bar] >= q.sold
                    if PROBE in ident:
                        q = ident[PROBE]
                        log.append(
                            dict(
                                **info,
                                id=q.id,
                                entry=kst(q.entry),
                                paid=q.paid,
                                initial_level=price(q.paid, -SPEC[name].stop.initial, stop)
                                if SPEC[name].stop.initial
                                else None,
                                end=kst(q.exit),
                                reason=q.why,
                                sold=q.sold,
                                ret=q.ret(sim.tape),
                            )
                        )
        body = pd.DataFrame(rows)
        ref = pd.read_csv(out / "entry_sensitivity.csv", float_precision="round_trip")
        matched = checks_against_past(
            body[(body.target == "raw") & (body.stop == "raw")],
            ref[(ref.entry == "ask") & (ref.trigger == "bid_both")],
            ["window", "code"],
        )
        write(out, "cent", body)
        write(out, "cent_probe", log)
        extra = pd.DataFrame(daily, index=sessions.strftime("%Y-%m-%d"))
        extra.to_csv(
            out / "cent_daily.csv", index_label="session", lineterminator="\n", float_format="%.17g"
        )
        previous = [
            pd.read_csv(out / (name + ".csv"), index_col=0, float_precision="round_trip")
            for name in ("daily", "bid_daily", "stress_daily", "entry_daily")
        ]
        frame = pd.concat([*previous, extra], axis=1)
        assert not frame.isna().any().any() and len(frame.columns) == 3236
        checks.update(
            cent_inputs=sha,
            probe_trade=PROBE,
            bid_bars=len(bars),
            previous_ask_cells=matched,
            all_diagnostics=diagnostics(frame, "T8a180", 12),
        )
        json_save(out, "cent", checks)
        print("센트", sha, len(bars), checks["all_diagnostics"]["summary"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--market", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()
    main(args.source, args.market, args.out, args.collect)
