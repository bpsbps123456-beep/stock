"""CSCV across candidate schedules and the cumulative comparable H2 desk library."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
import pandas as pd
import source27 as f
from compare27 import family
from bias23 import measure, base, prior_union
from controls23 import CONTROLS
from range23 import RATIOS, CENTERS
from overlay23 import Environment, paths
from review23 import daily, mixed
from rules23 import RULES


def past():
    """Rebuild generation 25 from the locked centers, preserving gen 14–24 order."""
    idx = f.src.read("calendar").set_index("day").index
    old = prior_union(base(), mixed(daily("defense", "open")), f.src.SPECS)
    old = prior_union(old, mixed(daily("defense", "open", True)), CONTROLS)
    assert old.shape == (115, 9896)
    e = Environment()
    p = e.p
    registered = set(RULES)
    extra = {}
    try:
        for m, centers in CENTERS.items():
            for center in centers:
                seed = RULES[center]
                for ratio in RATIOS:
                    r = replace(seed, level=ratio * seed.level)
                    assert RULES.setdefault(r.name, r) == r
                    name = m + "__" + r.name
                    book = paths(e, m, "defense", r.name, "open")
                    v = f.src.reg.g.rp.l.mixed(book, p.july, p.t)
                    if r.name in registered:
                        np.testing.assert_allclose(old[name], v, rtol=1e-10, atol=1e-10)
                    else:
                        extra[name] = v
    finally:
        for k in set(RULES) - registered:
            del RULES[k]
    assert len(extra) == f.src.load("bias25")["new"] == 43
    desk = f.src.read("large_daily", f.ASTRA)
    columns = ["70", "65", "75", "70high", "ema", "volume", "original", "nextday"]
    gen26 = pd.concat(
        [
            desk[desk["mode"] == mode].set_index("day")[columns].add_prefix("astra." + mode + ".")
            for mode in ("switch", "always")
        ],
        axis=1,
    )
    check = measure(gen26, "astra.switch.70", 26)
    print("gen26", check["line"], flush=True)
    assert check["eff"] == 6 and abs(check["pbo"] - 16 / 70) < 1e-9
    all_old = pd.concat([old, pd.DataFrame(extra, index=idx), gen26], axis=1)
    assert all_old.shape == (115, 9955) and all_old.columns.is_unique
    return all_old


def pooled(logs):
    nav = np.exp(np.cumsum(logs, axis=0)).mean(axis=1)
    return nav / np.r_[1, nav[:-1]] - 1


def samples(mode, ext=False):
    days, w = family(mode, "extra_" if ext else "")
    primary = {}
    one_time = {}
    raw = {}
    for name, logs in w.items():
        if name.split(".")[-1] in ("AugEnd", "OctEnd", "Q3"):
            one_time[name] = pooled(logs)
            continue
        primary[name] = pooled(logs)
        for j in range(logs.shape[1] // 3):
            raw[name + "@" + str(j)] = pooled(logs[:, 3 * j : 3 * j + 3])
    assert len(primary) == (56 if ext else 145) and len(raw) == (784 if ext else 1573)
    return tuple(pd.DataFrame(data, index=days) for data in (primary, one_time, raw))


def collapse(a):
    # A tolerance check in addition to comparing the predeclared labels.
    keep = []
    for name in a:
        if (
            not keep
            or (
                np.max(np.abs(a[keep].to_numpy() - a[name].to_numpy()[:, None]), axis=0) > 2e-11
            ).all()
        ):
            keep.append(name)
    return a[keep]


def evaluations(z, q, once, raw, gen, lead):
    cal = f.src.read("calendar").set_index("day")
    assert z.index.equals(cal.index)
    distinct = collapse(z)
    top = next(k for k in distinct if np.max(np.abs(distinct[k] - z[lead])) < 2e-11)
    report = {}
    for k, m, t in [
        ("this", z, lead),
        ("distinct_here", distinct, top),
        ("defense", z.loc[cal.defense], lead),
        ("q4", z.loc["2026-10-01":], lead),
        ("nov", z.loc["2026-11-02":], lead),
        ("quote", q, lead),
        ("quote_q4", q.loc["2026-10-01":], lead),
        ("quote_nov", q.loc["2026-11-02":], lead),
        ("all_phases", raw, lead + "@0"),
    ]:
        report[k] = measure(m, t, gen)
    if len(once.columns):
        report["plus_frozen"] = measure(pd.concat([z, once], axis=1), lead, gen)
    for t in (0.90, 0.95):
        report["corr" + str(round(t * 100))] = measure(z, lead, gen, t)
    print(gen, report["this"]["line"], flush=True)
    return report


def union(frame, gen, lead, others):
    # The public describe() reports the nominated DSR for both full and unique columns.
    assert frame.columns.is_unique and len(frame) == 115
    v = f.src.reg.g.sw.describe(frame, frame, gen, lead, {n: frame[n] for n in (lead, *others)})
    return {k: v[k] for k in ("combined", "distinct")}


def primary():
    before = past()
    z, once, raw = samples("open")
    q = samples("quote")[0]
    extra = z.filter(regex=r"^((?!\.fixed\.).)*$")
    assert extra.shape == (115, 133)
    for name in z.columns.difference(extra.columns):
        m, _, _, rule = name.split(".")
        previous = "switch." + f.src.SPECS[m] if rule == "hold" else m + "__" + rule
        np.testing.assert_allclose(z[name], before[previous], rtol=1e-10, atol=1e-10)
    full = pd.concat([before, extra], axis=1)
    return full, z, q, once, raw


def build(root):
    """Gen 27, including all 133 new frequency combinations."""
    full, z, q, once, raw = primary()
    report = evaluations(z, q, once, raw, f.GEN, f.LEAD)
    report.update(
        union(full, f.GEN, f.LEAD, ["sector5.dual.cal.week", "sector5__K8", "sector5__V2"])
    )
    f.src.dump(root, "bias27", report)


if __name__ == "__main__":
    f.run(build)
