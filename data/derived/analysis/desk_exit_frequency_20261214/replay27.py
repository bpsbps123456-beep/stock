"""Recompute complete wallets across decision boundaries. Pool timing only after replay."""

from __future__ import annotations

import source27 as f
import pandas as pd
import numpy as np
from clock27 import Calendar
from overlay23 import Environment, paths
from sweep23 import stats

FIELDS = "ret dd usd trades turn exits atloss exposure fee10 fee25 low worst best m5 m15 m25 d5 d15 d25".split()


def summary(items):
    return {
        **{k: float(items[k].mean()) for k in FIELDS if k in items},
        "phase_low": float(items.ret.min()),
        "phase_high": float(items.ret.max()),
        "phase_dd": float(items.dd.min()),
        "phase_median": float(items.ret.median()),
        "any_low": float(items.low.min()),
        "any_dd": float(items.worst.min()),
        "sd": float(items.ret.std(ddof=0)),
        "n": len(items),
    }


def summarize(z):
    out = []
    ks = ["code", "model", "pool", "look", "every", "mode", "period"]
    for ks0, a in z.groupby(ks, sort=False):
        tag = {"Q4": "q4", "Nov+": "nov", "Dec": "dec"}.get(ks0[-1])
        burden = {}
        if tag:
            for k in ("visits", "changes"):
                v = a[tag + "_" + k]
                burden[k] = v.mean()
                burden[k + "_low"] = v.min()
                burden[k + "_high"] = v.max()
        out.append(dict(**dict(zip(ks, ks0, strict=True)), **summary(a), **burden))
    return pd.DataFrame(out)


def join(phases, b):
    z = phases.merge(b, on="path", validate="many_to_many", sort=False)
    assert len(z) == len(phases) * len(f.RANGES)
    return z


def check_prior(results):
    prev = f.src.read("forward")
    count = 0
    fields = [
        "ret",
        "dd",
        "usd",
        "turn",
        "exits",
        "trades",
        "exposure",
        "fee10",
        "fee25",
        "m5",
        "m15",
        "m25",
    ]
    for mode in f.MODES:
        z = results[results["mode"].eq(mode)]
        old = f.src.read("grid_" + mode)
        for m in f.MODELS:
            for key in f.RANGES:
                if key == "Sep+":
                    continue
                for r in f.FIXED:
                    value = z[
                        (z.model == m) & (z.pool == "fixed") & (z.every == r) & (z.period == key)
                    ]
                    target = old[
                        (old.model == m)
                        & (old.case == "defense")
                        & (old.rule == r)
                        & (old.period == key)
                    ]
                    assert len(value) == len(target) == 1
                    np.testing.assert_allclose(
                        value[fields].values, target[fields].values, atol=2e-11, rtol=1e-11
                    )
                    count += len(fields)
            for freq, met in [("month", "walk"), ("Q3", "q4"), ("OctEnd", "nov")]:
                part = z[z.model.eq(m) & z.pool.eq("all") & z.every.eq(freq) & z.phase.eq(0)]
                ref = prev[
                    (prev.model == m)
                    & (~prev.baseline)
                    & (prev.method == met)
                    & prev["mode"].eq(mode)
                ]
                for t in ref.itertuples():
                    v = part[part.period == t.period]
                    if t.period not in f.RANGES:
                        continue
                    assert len(v) == 1
                    np.testing.assert_allclose(
                        v[fields].values[0], [getattr(t, k) for k in fields], atol=2e-11, rtol=1e-11
                    )
                    count += len(fields)
    return count


def build(root):
    """Self-financing open and quote replays with the same decisions in both arms."""
    e = Environment()
    p = e.p
    c = Calendar(p)
    plans = list(c.all())
    assert len(plans) == sum(f.N_PHASES.values()) * 7 + 7 * sum(f.STEPS) * len(f.BACK) + 12 + 21
    unique = {}
    rows = []
    for a in plans:
        rec = a.record(p)
        path = unique.setdefault((a.model, a.program), f"b{len(unique):04}")
        rows.append(dict(path=path, **rec))
    print("Plans", len(plans), "wallets", len(unique), flush=True)
    phases = f.save(root, "phases", rows)
    assert not phases.duplicated(["code", "phase"]).any()
    assert phases.code.nunique() == 145 + 21
    frames = []
    out = []
    for mode in f.MODES:
        points = []
        curves = {}
        for j, ((model, program), path) in enumerate(unique.items()):
            book = paths(e, model, "defense", "hold", mode, schedule=dict(program), audit=True)
            for x, m in zip(book, f.src.CLOCKS, strict=True):
                curves[path + "_" + str(m)] = x.krw[p.july :]
                assert len(x.fills) == sum(x.exits)
                assert all(p.off[v.date] for v in x.fills)
                assert np.all(x.exposure[p.july :] >= -1e-9) and np.all(
                    x.exposure[p.july :] <= 1 + 1e-9
                )
            for key in f.RANGES:
                value = stats(book, *p.windows[key])
                points.append(
                    dict(path=path, mode=mode, period=key, **{k: value[k] for k in FIELDS})
                )
            if j % 200 == 0:
                print(mode, j, flush=True)
        t = f.save(root, "numbers_" + mode, points)
        f.save(root, "daily_" + mode, dict(day=p.days[p.july :], **curves))
        z = join(phases, t)
        frames.append(z)
        out.append(summarize(z))
    count = check_prior(pd.concat(frames))
    print("Prior matches", count)
    result = f.save(root, "results", pd.concat(out, ignore_index=True))
    f.src.dump(
        root,
        "checks",
        dict(
            sha=f.sealed(),
            phases=len(plans),
            schedules=len(unique),
            clocks=len(unique) * 6,
            validations=count,
            periods=len(f.RANGES),
            year=2026,
        ),
    )
    print(
        result[(result.period == "Nov+") & ((result.look == "cal") | (result.pool == "fixed"))][
            ["model", "pool", "every", "mode", "ret", "dd", "phase_low", "phase_high", "changes"]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    f.run(build)
