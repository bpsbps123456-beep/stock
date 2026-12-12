"""9th generation. Choose families on the stock sleeve, independently of TIME."""
from itertools import product

import numpy as np
import pandas as pd

from engine import HERE, Panel, run, stats
from scores import BROAD, FAMILIES, Signals, avg, rank_order, make_plan
from gbrc import overfit


def save(df, name):
    df.to_csv(HERE / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n")


def windows(p):
    return {"h2": (p.july, p.t), "q3": (p.july, p.oct), "q4": (p.oct, p.t),
            "oct_nov": (p.oct, p.dec), "oct": (p.oct, p.nov), "nov": (p.nov, p.dec),
            "recent": (p.nov, p.t), "dec": (p.dec, p.t)}


def training(p):
    return {"fixed": (p.july, p.oct), **{f"roll{m}": (p.first[m-2], p.first[m]) for m in range(9, 13)}}


def run_grid(p, sig, *, train_only=False):
    specs, daily, rows, counts = [], [], [], {}
    periods = training(p)
    if train_only:
        periods = {k: v for k, v in periods.items() if v[1] <= p.oct}
    for k, pool in product(FAMILIES, ["large", BROAD]):
        s = sig.ranks[pool][k]
        order = rank_order(s)
        for cap, interval in product([1, 2], ["monthly", "five", "daily"]):
            spec = dict(family=k, pool=pool, cap=cap, interval=interval)
            specs.append(spec)
            phases = [0] if interval == "daily" else range(5)
            runs = []
            for shift in phases:
                plan = make_plan(p, s, cap, interval, shift, order=order)
                path = run(p, plan)
                runs.append(path)
                for i, j, reason in path.events:
                    if not train_only:
                        key = (p.days[i], p.tickers[j], reason)
                        counts[key] = counts.get(key, 0)+1
            panel = np.column_stack([r.krw for r in runs])
            nav = np.cumprod(1+panel[p.july:], axis=0).mean(axis=1)
            daily.append(nav/np.r_[1, nav[:-1]]-1)
            row = {**spec, "phases": len(phases)}
            for tag, (lo, hi) in periods.items():
                rm = np.array([stats(r.krw[lo:hi]) for r in runs])
                joint = rm.sum(axis=1)
                row[tag] = (joint.mean()+joint.min())/2
            if not train_only:
                for tag, (lo, hi) in windows(p).items():
                    rm = np.array([stats(r.krw[lo:hi]) for r in runs])
                    row.update({tag+"_mean": rm[:, 0].mean(), tag+"_worst": rm[:, 0].min(),
                                tag+"_dd": rm[:, 1].mean(), tag+"_dd_worst": rm[:, 1].min()})
                row["turn"] = np.mean([r.turn.sum() for r in runs])
                row["min_slots"] = min(r.count[p.july:].min() for r in runs)
            rows.append(row)
    frame = pd.DataFrame(rows)
    assert len(frame) == 144 and frame.phases.sum() == 528
    ranking = frame.groupby("family")[list(periods)].median().sort_values("fixed", ascending=False)
    chosen = {k: tuple(ranking[k].sort_values(ascending=False).index[:3]) for k in periods}
    assert chosen["fixed"] == ("rebound", "flow", "volume")
    assert chosen["roll10"] == ("momentum", "volume", "residual")
    if train_only:
        print(ranking.round(4).to_string())
        print(chosen)
        return chosen
    save(frame, "grid")
    save(ranking.reset_index(), "selection")
    save(pd.DataFrame([(*k, v) for k, v in sorted(counts.items())],
                      columns=["day", "ticker", "event", "path_count"]), "events")
    returns = np.column_stack(daily)
    # DSR proxy for the most robust Q3 family in the pre-specified implementation.
    anchor = frame.loc[(frame.family == chosen["fixed"][0]) & frame.pool.eq(BROAD)
                       & frame.cap.eq(2) & frame.interval.eq("daily")].index.item()
    bias = overfit.report_line(returns, chosen=anchor, generation=9)
    print(bias)
    return chosen, bias, returns


def combinations(p, sig, chosen):
    ranks = sig.ranks[BROAD]
    combo = {name: avg(*(ranks[k] for k in keys)) for name, keys in chosen.items()}
    rolling = np.full_like(combo["fixed"], np.nan)
    for m in range(9, 13):
        start = p.first[m]-1
        end = p.first[m+1]-1 if m < 12 else p.t
        rolling[start:end] = combo[f"roll{m}"][start:end]
    return combo["fixed"], rolling


def combo_plan(p, s, mode, switched=False, start=None, **kw):
    """Set the first effective model day explicitly; the Q3 fit is never counted as holdout."""
    if start is None:
        start = p.oct if mode != "roll" else p.first[9]
    reset = tuple(p.first[m] for m in range(9, 13)) if mode == "roll" else ()
    plan = make_plan(p, s, switched=switched, start=start, reset=reset, **kw)
    if switched:
        plan.update({i: w for i, w in p.control("20s", True).items() if i < start})
    return plan


if __name__ == "__main__":
    p = Panel()
    sig = Signals(p)
    run_grid(p, sig, train_only=True)
