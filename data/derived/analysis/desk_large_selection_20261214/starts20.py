"""All November or later starts, for every main design. Diagnostic only, no reselection."""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pandas as pd

import grid20 as g
import largecap as c
import history as h
from verify import close


WIDTHS = (5, 10, 20)
NAMES = [a.name for a in g.CANDIDATES]
LOC = {n: j for j, n in enumerate(NAMES)}
MODES = ("open", "quote")


def run():
    p = h.market()
    s = c.Research(p)
    buffers = {
        (m, w): np.empty((p.t - p.nov - w + 1, 2, len(NAMES))) for w in WIDTHS for m in MODES
    }
    for j, a in enumerate(g.CANDIDATES):
        for first in range(p.nov, p.t - 4):
            end = min(first + 20, p.t)
            plan = s.plan(a, first, end)
            for mode in MODES:
                paths = g.rp.results(s, plan, mode)
                nav = np.array([np.cumprod(1 + r.krw[first:end]) for r in paths])
                dd = np.minimum.accumulate(
                    nav / np.maximum(1, np.maximum.accumulate(nav, axis=1)) - 1, axis=1
                )
                for width in WIDTHS:
                    if width <= end - first:
                        buffers[mode, width][first - p.nov, :, j] = (
                            nav[:, width - 1].mean() - 1,
                            dd[:, width - 1].mean(),
                        )
        if (j + 1) % 126 == 0:
            print("all starts", j + 1, "of", len(NAMES), flush=True)
    for mode in MODES:
        rows = []
        for w in WIDTHS:
            block = buffers[mode, w]
            assert np.isfinite(block).all()
            labels = [
                (w, p.days[i], p.days[i + w - 1], metric)
                for i in range(p.nov, p.t - w + 1)
                for metric in ("ret", "dd")
            ]
            z = pd.DataFrame(block.reshape(-1, len(NAMES)), columns=NAMES)
            rows.append(
                pd.concat(
                    [pd.DataFrame(labels, columns=["width", "start", "end", "field"]), z], axis=1
                )
            )
        h.save("windows_" + mode, pd.concat(rows, ignore_index=True))
    summarize()


def describe(ret, dd, sub, ref):
    # Equal weight per date, then compare the cross-section. Overlapping windows are not iid.
    base = ret[:, ref]
    x = ret[:, sub]
    delta = x - base
    draw = dd[:, sub] - dd[:, ref]
    within = np.median(delta, axis=1)
    return dict(
        starts=len(x),
        designs=len(sub),
        pairs=x.size,
        positive=int((x > 0).sum()),
        ahead=int((delta > 1e-10).sum()),
        both=int(((delta > 1e-10) & (draw >= -1e-10)).sum()),
        median_return=np.median(np.median(x, axis=1)),
        median_dd=np.median(np.median(dd[:, sub], axis=1)),
        median_edge=np.median(within),
        median_draw_change=np.median(np.median(draw, axis=1)),
        best=within.max(),
        worst=within.min(),
        ahead_starts=int((within > 1e-10).sum()),
    )


def slices():
    for generation in (0, 20, 21):
        for rule in ("all", "A", "B", "D"):
            for n in c.SIZES:
                sub = [
                    j
                    for j, a in enumerate(g.CANDIDATES)
                    if a.n == n
                    and (not generation or a.generation == generation)
                    and (a.rule == rule or rule == "all")
                ]
                ref = [LOC[replace(g.CANDIDATES[j], n=5).name] for j in sub]
                yield dict(generation=generation, rule=rule, n=n), sub, ref


def summarize():
    cases = list(slices())
    groups = []
    output = []
    methods = []
    ref = LOC[c.A.name]
    for mode in MODES:
        source = h.read("windows_" + mode)
        for width in WIDTHS:
            sub = source[source.width == width]
            data = {m: sub[sub.field == m][NAMES].to_numpy() for m in ("ret", "dd")}
            x, y = data["ret"], data["dd"]
            assert x.shape == y.shape == (30 - width, len(NAMES))
            for j, name in enumerate(NAMES):
                diff = x[:, j] - x[:, ref]
                draw = y[:, j] - y[:, ref]
                output.append(
                    dict(
                        method=mode,
                        width=width,
                        name=name,
                        starts=len(x),
                        positive=int((x[:, j] > 0).sum()),
                        ahead=int((diff > 1e-10).sum()),
                        both=int(((diff > 1e-10) & (draw >= -1e-10)).sum()),
                        median=np.median(x[:, j]),
                        median_dd=np.median(y[:, j]),
                        median_edge=np.median(diff),
                        mean_edge=diff.mean(),
                        worst=x[:, j].min(),
                        worst_edge=diff.min(),
                    )
                )
            for meta, js, five in cases:
                groups.append(dict(method=mode, width=width, **meta, **describe(x, y, js, five)))
            for signal in c.ALL:
                which = [j for j, a in enumerate(g.CANDIDATES) if a.signal == signal]
                other = [LOC[replace(g.CANDIDATES[j], signal="rv").name] for j in which]
                methods.append(
                    dict(method=mode, width=width, signal=signal, **describe(x, y, which, other))
                )
    h.save("all_starts", output)
    h.save("size_starts", groups)
    h.save("signal_starts", methods)


def verify(p):
    z = h.read("starts")
    # The independent all-starts matrix excludes the 456 secondary controls.
    z = z[z.name.isin(NAMES)]
    z = z[(z["first"] >= p.days[p.nov]) & z.width.isin(WIDTHS)]
    checks = 0
    for m in MODES:
        frame = h.read("windows_" + m).set_index(["width", "start", "field"])
        for row in z[z.method == m].itertuples():
            for metric in ("ret", "dd"):
                close(frame.loc[(row.width, row.first, metric), row.name], getattr(row, metric))
                checks += 1
    assert checks == len(z) * 2
    return checks


if __name__ == "__main__":
    run()
