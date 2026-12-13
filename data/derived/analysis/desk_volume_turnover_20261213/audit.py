"""Read-only checks, including a second ledger and information cutoffs."""

from __future__ import annotations

from collections import Counter
from copy import copy

import numpy as np
import pandas as pd

import turnover as t
import ledger as l
import sweep as s
import evidence as e
from selection import volumes
from scores import Liquid
from engine import stats
from verify import close


def matrices(v):
    p = v.p
    assert (len(t.grid()), sum(a.phases for a in t.grid())) == (720, 1140)
    for target in (None, p.nov, p.dec):
        assert v.plan(t.BASE, start=target) == t.pair.cap.plan(v.x, t.pair.cap.LEAD, target)
        assert v.plan(t.Spec(weight="eq"), start=target) == v.x.plan(
            volumes(5, rule="buffer"), start=target
        )
        assert v.plan(t.Spec(band=35, weight="eq"), start=target) == v.x.plan(
            volumes(5), start=target
        )
    assert v.plan(t.BASE, switch=True) == t.pair.switched(v.x)
    assert not t.table("daily").isna().any().any()
    daily = t.table("daily").set_index("day")
    assert daily.index.equals(p.days[p.july :])
    phases = t.table("phase")
    assert len(phases) == 4 * 1140
    old = pd.read_csv(t.PAIR / "summary.csv")
    f = t.table("detail")
    matches = 0
    for mode in s.MODES:
        z = t.table(mode)
        assert len(z) == 6480 and not z.duplicated(["name", "period"]).any()
        assert (z.exposure <= 1 + 1e-10).all() and (z.exposure >= 0).all()
        close(z.trades, z.buys + z.sells)
        assert (z.resize <= z.trades).all()
        if mode == "open":
            close(
                (1 + daily).prod() - 1,
                z[z.period == "H2"].set_index("name").loc[daily.columns, "ret"],
            )
            pd.testing.assert_frame_equal(
                t.table("gate"), s.gate(z), check_dtype=False, rtol=2e-9, atol=2e-9
            )
            for key in ("Q3", "Q4", "new11", "new12"):
                g = phases[phases.period == key].groupby("name")
                view = z[z.period == key].set_index("name")
                for field in ("ret", "dd", "turn", "trades"):
                    close(g[field].mean().loc[view.index], view[field])
                close(g.ret.min().loc[view.index], view.low)
                close(g.dd.min().loc[view.index], view.worst)
        if mode == "quote":
            close(z[["m5", "m15", "m25"]].mean(axis=1), z.ret)
        y = f[(f.method == mode) & (f.name != "time5")]
        r = y.merge(z, on=["period", "name"], validate="1:1", suffixes=("_a", "_b"))
        assert len(r) == len(y)
        for field in ("ret", "dd", "turn", "active", "trades", "fee10", "fee25"):
            close(r[field + "_a"], r[field + "_b"])
        for k, (start, window) in {
            "Q4": ("carry", "Q4"),
            "Nov+": ("carry", "Nov+"),
            "Dec": ("carry", "Dec"),
            "new11": ("2026-11-02", "end"),
            "first11": ("2026-11-02", "Nov"),
            "from11": ("2026-11-02", "Dec"),
            "new12": ("2026-12-01", "end"),
        }.items():
            for model, label in (("time5", "time5"), ("volume5", t.BASE.name)):
                a = old[
                    (old.start == start)
                    & (old.window == window)
                    & (old.method == mode)
                    & (old.model == model)
                ]
                if not len(a):
                    assert mode == "lag"
                    continue
                b = f[(f.period == k) & (f.method == mode) & (f.name == label)]
                assert len(a) == len(b) == 1
                for field in ("ret", "dd", "turn", "active", "fee10", "fee25", "usd", "exposure"):
                    close(a[field].values, b[field].values)
                matches += 1
    print("Reproduced prior comparisons", matches, flush=True)


def accounting(v):
    p = v.p
    n = 0
    for a in e.focus():
        for start in (None, p.nov, p.dec):
            for mode in ("open", "quote"):
                paths = l.paths(v, l.models(v, a, start), mode, audit=True)
                n += len(paths)
                for r in paths:
                    assert r.exposure.min() >= -1e-10
                    for i, weights in r.targets.items():
                        assert (
                            max(weights.values()) <= 0.25 + 1e-10
                            and sum(weights.values()) <= 1 + 1e-10
                        )
                        if a.weight == "keep":
                            original = r.holdings.get(i - 1, {})
                            for j, d, stay in l.changes(p, r, i):
                                if stay:
                                    assert j in original and d < 0 and abs(weights[j] - 0.25) < 1e-9
                    assert np.isfinite(r.usd).all()
    # Every changed holding is a net trade, independent of how many order legs
    # the allocator considered. Reconstruct this from normalized share levels.
    z = t.table("ledger")
    for name, g in z.groupby("name"):
        last = {}
        capital = 1.0
        for rec in g.itertuples():
            i = p.days.get_loc(rec.day)
            capital *= 1 + rec.usd
            holdings = set(rec.held.split())
            assert holdings - last.keys() == (
                set(rec.entered.split()) if isinstance(rec.entered, str) else set()
            )
            assert last.keys() - holdings == (
                set(rec.left.split()) if isinstance(rec.left, str) else set()
            )
            forced = {p.tickers[j] for j in p.terminal.get(i, {})}
            assert len((last.keys() ^ holdings) - forced) + rec.resize == rec.trades
            last = dict.fromkeys(holdings)
        close(capital, (1 + g.usd).prod())
    print("Independent account replays", n, flush=True)


def timing(v):
    p = v.p
    # Rewrite all raw inputs on and after a trade. Today's signal and forecast
    # weights must be unchanged. The execution-only trim can depend on that open.
    q = copy(p)
    start = p.dec
    for field in ("cl", "op", "vol", "raw", "dollars"):
        old = getattr(p, field)
        arr = old.copy()
        arr[start:, : p.n] *= np.linspace(0.1, 2, p.n)
        setattr(q, field, arr)
    q.scores = Liquid(q).volume_scores()
    altered = t.Selector(t.pair.Features(q))
    assert v.orders[:start] == altered.orders[:start] and v.orders[start] != altered.orders[start]
    close(v.x.risk[:start], altered.x.risk[:start])
    cnt = 0
    for spec in t.grid(("inv",)):
        for phase in range(spec.phases):
            orig = v.plan(spec, phase, stop=start + 1)
            assert orig == altered.plan(spec, phase, stop=start + 1)
            held = {}
            for i, w in orig.items():
                assert i == p.july or (i - p.july) % spec.phases == phase
                assert len(w) == 5 and len({v.x.issuers[j] for j in w}) == 5
                assert max(Counter(v.x.sectors[j] for j in w).values()) <= 2
                assert all(j in v.ranks[i - 1] for j in w)
                if held:
                    invalid = set(held) - v.ranks[i - 1].keys()
                    outside = {j for j in held if v.ranks[i - 1].get(j, 1000) > spec.band}
                    drops = set(held) - w.keys()
                    assert drops <= outside
                    assert len(drops) <= max(spec.limit, len(invalid))
                    if spec.policy.startswith("batch") and not invalid:
                        assert len(outside) >= int(spec.policy[-1])
                    if spec.policy == "miss2":
                        assert all(v.ranks[i - 2].get(j, 1000) > spec.band for j in drops - invalid)
                    if spec.policy.startswith("age"):
                        assert all(i - held[j] >= int(spec.policy[-1]) for j in drops - invalid)
                    if spec.policy in ("up", "down"):
                        sign = 1 if spec.policy == "up" else -1
                        assert all(
                            sign * (p.cl[i - 1, j] - p.cl[i - 2, j]) <= 0 for j in drops - invalid
                        )
                held = {j: held.get(j, i) for j in w}
            cnt += 1
    print("Unchanged before cutoff", cnt, flush=True)


def results():
    f = t.table("detail")
    series = t.table("series")
    for (name, period), g in series.groupby(["name", "period"]):
        for k in s.MODES:
            dest = f[(f.period == period) & (f.name == name) & (f.method == k)].iloc[0]
            close(stats(g[k].values)[0], dest.ret)
        close(
            np.mean([np.prod(1 + g["m" + str(i)]) - 1 for i in t.CLOCKS]),
            stats(g["quote"].values)[0],
        )
    for (name, period, method), g in t.table("contribution").groupby(["name", "period", "method"]):
        close(
            g.contribution.sum(),
            f[(f.period == period) & (f.name == name) & (f.method == method)].ret.iloc[0],
        )
    for (name, period), g in t.table("difference").groupby(["name", "period"]):
        scores = f[(f.period == period) & (f.method == "open")].set_index("name")
        close(g["diff"].sum(), scores.loc[name, "ret"] - scores.loc[t.BASE.name, "ret"])
    paired = t.table("starts")
    for (period, h), g in paired.groupby(["period", "h"]):
        expect = {"Q4": 51, "Nov+": 29, "Dec": 9}[period] - h + 1
        assert set(g.n) == {expect}
    assert len(t.table("extra_quotes")) == 4758
    assert len(t.table("after_cancel")) == 2
    assert not t.table("extra_quotes").isna().any().any()
    case = t.table("controls")
    for mode in ("open", "quote"):
        g = case[(case.period == "Nov+") & (case.method == mode)].set_index("name")
        for spec in (t.BASE, t.MAIN, t.KEEP, e.BATCH, e.BULK):
            # By November the October defense switch has had time
            # to converge for some, but not necessarily all, replacement rules.
            assert np.isfinite(g.loc["switch_" + spec.name, "ret"])
    print("Returns, contributions and restart counts agree", flush=True)


def selection():
    fit = t.table("training")
    picks = t.read("picks")
    for key, group in fit.groupby("fit"):
        g = group.set_index("name")
        base = g.loc[t.BASE.name]
        eligible = g[
            (g.turn <= 0.7 * base.turn + 1e-9) & (g.trades <= 0.7 * base.trades + 1e-9)
        ].copy()
        choices = []
        for name, r in eligible.iterrows():
            a = t.Spec.parse(name)
            if a.band not in (25, 35, 50):
                continue
            ix = t.BANDS.index(a.band)
            letters = [name.replace(f".{a.band}.", f".{b}.") for b in t.BANDS[ix - 1 : ix + 2]]
            choices.append((-g.loc[letters].score.min(), r.turn, r.trades, name))
        assert len(choices) == picks[key]["eligible"]
        assert (min(choices)[-1] if choices else t.BASE.name) == picks[key]["name"]
    print("Neighbor and trailing-window picks agree", flush=True)


if __name__ == "__main__":
    v = t.Selector(t.pair.Features(t.panel()))
    matrices(v)
    accounting(v)
    timing(v)
    results()
    selection()
    print("PASS", t.lock())
