"""Change one timing decision at a time or use a combined model and exit decision."""

from __future__ import annotations
from itertools import product
import numpy as np
import pandas as pd
import source27 as f
from source28 import setup
from plans28 import PAIR
from overlay23 import paths
from sweep23 import stats
from replay27 import FIELDS, summary
from compare27 import family, split, outcome, span


def label(pl):
    return pl.decisions, tuple((i, tuple(sorted(x.items()))) for i, x in pl.targets.items())


def catalogue(schedules, p, root):
    rows = []
    paths_by_id = {}
    assigned = {}
    for b in schedules:
        k = label(b)
        name = assigned.setdefault(k, f"u{len(assigned):04}")
        paths_by_id[name] = b
        rec = b.config.record(p)
        rec["targets"] = " ".join(p.days[i] for i in b.targets if p.off[i])
        rec["model_swaps"] = (
            " ".join(p.days[i] for i in b.changes) if b.config.model == "joint" else ""
        )
        for period, tag in (("Q4", "q4"), ("Nov+", "nov"), ("Dec", "dec")):
            lo, hi = p.windows[period]
            rec[tag + "_targets"] = sum(lo <= i < hi and p.off[i] for i in b.targets)
            rec[tag + "_swaps"] = (
                sum(lo <= i < hi for i in b.changes) if b.config.model == "joint" else 0
            )
        rows.append(dict(path=name, **rec))
    phases = f.save(root, "extra_phases", rows)
    assert not phases.duplicated(["code", "phase"]).any()
    return paths_by_id, phases


def split_models(root):
    out = []
    for mode in f.MODES:
        days, funds = family(mode)
        for (pool, parts), every in product(PAIR.items(), f.CAL):
            arms = [
                funds[".".join([model, g, "cal", every])]
                for model, g in zip(f.MODELS, parts, strict=True)
            ]
            combined = split(arms)
            for period in f.RANGES:
                h = span(days, period)
                r, dd = outcome(combined, h)
                out.append(
                    dict(
                        pool=pool,
                        every=every,
                        period=period,
                        mode=mode,
                        ret=r.mean(),
                        dd=dd.mean(),
                        low=r.reshape(-1, 3).mean(axis=1).min(),
                        high=r.reshape(-1, 3).mean(axis=1).max(),
                    )
                )
    return f.save(root, "split_models", out)


def score(rows, phases):
    z = phases.merge(rows, on="path", sort=False)
    assert len(z) == len(phases) * len(f.RANGES)
    keys = ["code", "model", "pool", "look", "every", "mode", "period"]
    for values, panel in z.groupby(keys, sort=False):
        meta = {}
        tag = {"Q4": "q4", "Nov+": "nov", "Dec": "dec"}.get(values[-1])
        if tag:
            for k in ("targets", "visits", "changes", "swaps"):
                meta[k] = panel[tag + "_" + k].mean()
        for k in ("missed", "settled", "positions"):
            meta[k] = panel[k].mean()
        yield dict(**dict(zip(keys, values, strict=True)), **summary(panel), **meta)


def run_book(e, b, key, mode):
    e.lookup[key, "defense"] = b.targets
    assert all(f.RULES[s].kind in ("H", "V", "K", "R") for i, s in b.decisions)
    return paths(e, key, "defense", "hold", mode, schedule=dict(b.decisions), audit=True)


def build(root):
    """Replay both mechanisms without combining portfolio returns at model changes."""
    e, schedules, signal = setup()
    p = e.p
    f.save(root, "cross_fit", signal)
    split_models(root)
    bypath, phases = catalogue(schedules, p, root)
    print(len(schedules), len(bypath), flush=True)
    out = []
    issues = []
    for mode in f.MODES:
        data = {}
        values = []
        for j, (name, b) in enumerate(bypath.items()):
            book = run_book(e, b, name, mode)
            events = []
            for k, x in zip(f.src.CLOCKS, book, strict=True):
                data[name + "_" + str(k)] = x.krw[p.july :]
                assert len(x.fills) == sum(x.exits) and all(p.off[u.date] for u in x.fills)
                assert x.exposure.min() > -1e-9 and x.exposure.max() <= 1 + 1e-9
                for i, u, cause in x.events:
                    events.append((i, cause))
                    issues.append(
                        dict(
                            mode=mode,
                            path=name,
                            clock=k,
                            date=p.days[i],
                            symbol=p.tickers[u],
                            cause=cause,
                        )
                    )
            for period in f.RANGES:
                lo, hi = p.windows[period]
                r = stats(book, lo, hi)
                values.append(
                    dict(
                        path=name,
                        period=period,
                        mode=mode,
                        **{k: r[k] for k in FIELDS},
                        positions=np.mean(
                            [len(x.holdings[i]) for x in book for i in range(lo, hi)]
                        ),
                        missed=sum(lo <= i < hi and cause != "settled" for i, cause in events) / 3,
                        settled=sum(lo <= i < hi and cause == "settled" for i, cause in events) / 3,
                    )
                )
            if j % 200 == 0:
                print(mode, j, flush=True)
        frame = f.save(root, "extra_numbers_" + mode, values)
        f.save(root, "extra_daily_" + mode, dict(day=p.days[p.july :], **data))
        out.extend(score(frame, phases))
    f.save(
        root,
        "extra_events",
        pd.DataFrame(issues, columns="mode path clock date symbol cause".split()),
    )
    z = f.save(root, "extra_results", out)
    print(
        z[z.period.eq("Nov+") & z.pool.isin(["retain", "native", "common"])]
        .pivot(
            index=["model", "pool", "look", "every"],
            columns="mode",
            values=["ret", "dd", "targets"],
        )
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    f.run(build)
