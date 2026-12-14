"""Independent arithmetic, calendar and information-cutoff checks on the frozen account data."""

from __future__ import annotations
from datetime import date, timedelta
from bisect import bisect_left
from functools import lru_cache
import numpy as np
import pandas as pd
import source27 as f
from source28 import seal as seal28
from compare27 import span
from sweep23 import TOL


def scalar(a):
    nav = peak = 1.0
    dd = 0.0
    for x in a:
        nav *= 1 + x
        peak = max(peak, nav)
        dd = min(dd, nav / peak - 1)
    return nav - 1, dd


def accounts(prefix, mode):
    raw = f.read(prefix + "daily_" + mode).set_index("day")
    assert (
        raw.index.is_unique
        and raw.index.is_monotonic_increasing
        and raw.index.equals(pd.Index(f.src.read("calendar").day))
    )
    assert np.isfinite(raw.values).all() and np.min(raw.values) > -1
    summaries = f.read(prefix + "numbers_" + mode)
    table = f.read(prefix + "results")
    phases = f.read(prefix + "phases")
    paths = raw.columns[::3].str[:-2]
    assert list(raw.columns) == [k + "_" + str(n) for k in paths for n in (5, 15, 25)]
    assert not phases.duplicated(["code", "phase"]).any() and set(paths) == set(phases.path)
    checks = 0
    for period in f.RANGES:
        sub = raw.iloc[span(raw.index, period)].to_numpy()
        if period in ("Q4", "Nov+", "Dec"):
            assert len(sub) == {"Q4": 51, "Nov+": 29, "Dec": 9}[period]
        counts = np.array([scalar(t) for t in sub.T]).reshape(-1, 3, 2)
        v = summaries[summaries.period == period].set_index("path").loc[paths]
        for n, k in enumerate(["m", "d"]):
            np.testing.assert_allclose(
                counts[:, :, n],
                v[[k + str(i) for i in (5, 15, 25)]].to_numpy(),
                atol=1e-10,
                rtol=1e-10,
            )
        np.testing.assert_allclose(
            counts.mean(axis=1), v[["ret", "dd"]].to_numpy(), atol=1e-10, rtol=1e-10
        )
        a = phases.merge(v.rename_axis("path"), on="path", validate="many_to_one")
        g = a.groupby("code")
        z = table[(table["mode"] == mode) & (table.period == period)].set_index("code").sort_index()
        assert z.index.equals(g.size().index)
        np.testing.assert_allclose(
            z[["ret", "dd", "exposure", "turn", "fee10", "fee25"]],
            g[["ret", "dd", "exposure", "turn", "fee10", "fee25"]].mean(),
            atol=1e-10,
            rtol=1e-10,
        )
        assert (g.size() == z.n).all()
        checks += len(paths) * 3
    return checks


def rankcheck():
    fit = f.read("fit")
    panel = f.src.read("defense_open")
    days = f.src.read("calendar").day.tolist()
    dayset = [date.fromisoformat(s) for s in days]
    assert len(panel) == len(days) * 3
    data = panel.iloc[:, 2:].to_numpy().reshape(3, len(days), -1)
    ix = {s: j for j, s in enumerate(panel.columns[2:])}
    scores = {}
    n = 0

    def check(a, b):
        assert np.max(np.abs(a - b)) < 1e-9

    for z in fit.itertuples():
        start, end = days.index(z.start), days.index(z.date)
        assert z.last == days[end - 1] and end - start == z.days and z.last < z.date
        if z.look == "cal":
            d = dayset[end]
            boundary = 1 if d.month != dayset[end - 1].month else d.day
            assert start == bisect_left(dayset, date(2026, d.month - 2, boundary))
        elif z.look.startswith("d"):
            assert z.days == int(z.look[1:])
        else:
            assert z.look == "quarter" and start == 0 and dayset[end] == date(2026, 10, 1)
        key = (z.model, z.look, z.date)
        if key not in scores:
            sample = np.array([ix[z.model + "__" + label] for label in f.RULES])
            wealth = np.ones((3, len(sample)))
            worst = np.zeros_like(wealth)
            peak = wealth.copy()
            for j in range(start, end):
                wealth *= 1 + data[:, j, :][:, sample]
                peak = np.maximum(peak, wealth)
                worst = np.minimum(worst, wealth / peak - 1)
            quality = wealth - 1 + worst
            score = (
                quality.sum(axis=0) / 3 + np.minimum(np.minimum(quality[0], quality[1]), quality[2])
            ) / 2
            scores[key] = dict(zip(f.RULES, score, strict=True))
            n += len(score)
        vals = scores[key]
        check(vals[z.top], z.score)
        best = max(vals[r] for r in f.POOLS[z.pool])
        assert best - vals[z.top] <= TOL + 1e-10
        check(max(vals[r] for r in f.POOLS[z.pool] if r != z.top), z.runner)
    return n


def dates():
    days = f.src.read("calendar").day.tolist()
    first = [date.fromisoformat(s) for s in days]
    table = {(a.model, a.pool, a.look, a.date): (a.top, a.off) for a in f.read("fit").itertuples()}

    @lru_cache(None)
    def schedule(start, k, phase):
        ix = days.index(start)
        out = [days[ix]]
        if k.startswith("s"):
            return out + [
                days[j] for j in range(ix + 1, len(days)) if (j - ix) % int(k[1:]) == phase
            ]
        # Each actual session is assigned any due date since the preceding exchange session.
        for i in range(ix + 1, len(days)):
            d = first[i]
            while d > first[i - 1]:
                if k == "month":
                    use = d.day == phase + 1
                elif k == "fortnight":
                    use = (
                        d.weekday() == phase % 5
                        and (d - date(2026, 8, 31)).days % 14 // 7 == phase // 5
                    )
                else:
                    use = d.weekday() == phase
                if use:
                    out.append(days[i])
                    break
                d -= timedelta(days=1)
        return out

    changes = reviews = 0
    for x in f.read("phases").itertuples():
        visits = x.visits.split()
        rules = x.rules.split()
        if x.pool == "fixed":
            continue
        if x.every in f.CAL or x.every.startswith("s"):
            anchor = "2026-09-01" if x.look == "cal" else "2026-10-01"
            assert schedule(anchor, x.every, x.phase) == visits
        else:
            assert len(visits) == 1
        active = "hold"
        previous = None
        for j, (day, chosen) in enumerate(zip(visits, rules, strict=True)):
            signal, num = table[x.model, x.pool, x.look, day]
            if num and (not j or x.every != "confirm" or previous == signal):
                changes += int(j > 0 and signal != active)
                active = signal
            assert chosen == active
            previous = signal if num else None
            reviews += 1
    result = f.read("extra_results")
    assert len(result) == 56 * 7 * 2
    assert result.loc[result.period.isin(["Nov+", "Dec", "Q4"]), "missed"].max() == 0
    return reviews, changes


def build(root):
    """Independent counts and scalar replays of all decision windows and all simulated clocks."""
    summary = dict(base=f.sealed(), extension=seal28())
    summary["review_dates"], summary["changes"] = dates()
    summary["ranked_candidates"] = rankcheck()
    summary["clock_periods"] = sum(
        accounts(prefix, mode) for prefix in ("", "extra_") for mode in f.MODES
    )
    print(summary)
    f.src.dump(root, "audit", summary)


if __name__ == "__main__":
    f.run(build)
