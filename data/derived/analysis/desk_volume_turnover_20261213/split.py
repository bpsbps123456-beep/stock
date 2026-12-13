"""Generation 18. Separate review-day and individual retention ranks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from collections import defaultdict
from itertools import product
import argparse

import numpy as np
import pandas as pd

import turnover as t
import sweep as s
import ledger as l
import evidence as e
from collect_quotes import capture


@dataclass(frozen=True)
class Dual(t.Spec):
    trigger: int = 35

    def __post_init__(self):
        super().__post_init__()
        assert self.trigger in t.BANDS and self.policy in ("batch3", "batch4") and self.limit == 5

    @property
    def name(self):
        return f"split{self.policy[-1]}.{self.trigger}.{self.band}.{self.weight}"

    @classmethod
    def parse(cls, code):
        if not code.startswith("split"):
            return t.Spec.parse(code)
        q, trigger, band, weight = code.split(".")
        return cls("batch" + q[-1], int(band), 5, weight, int(trigger))

    def baseline(self):
        return t.Spec(self.policy, self.trigger, 5, self.weight)


def grid():
    return [
        Dual(policy, band, 5, style, trigger)
        for policy, trigger, band, style in product(
            ("batch3", "batch4"), t.BANDS, t.BANDS, t.WEIGHTS
        )
    ]


LEAD = Dual("batch3", 25, trigger=35)
REVERSE = Dual("batch3", 35, trigger=25)
LOCK = t.OUT / "split_manifest.json"


def lock(create=False):
    if not LOCK.exists() and not create:
        raise FileNotFoundError(LOCK)
    assert t.lock() == "687cfaa968a0"
    files = {t.ROOT / r["path"] for r in t.manifest.verify(t.LOCK)["files"]}
    files.update(
        t.OUT / k
        for k in (
            "inputs_manifest.json",
            "SPLIT.md",
            "split_quotes.csv",
            "open.csv",
            "quote.csv",
            "lag.csv",
            "daily.csv",
            "gate.csv",
            "training.csv",
            "picks.json",
            "overfit.json",
        )
    )
    return t.seal(
        LOCK,
        files,
        "H2 2026, generation 18. Frozen 17th generation returns and new quote requirements for separate review and removal thresholds.",
    )


def additional(v):
    p = v.p
    wanted = defaultdict(set)

    def include(src):
        for m in t.CLOCKS:
            held = set()
            for i, row in sorted(src.items()):
                held = {j for j in held if np.isfinite(p.op[i, j])}
                relevant = held | set(row)
                for j in relevant:
                    if (
                        np.isfinite(p.op[i, j])
                        and j not in p.quotes[m][i]
                        and (i, j) not in p.blank[m]
                    ):
                        wanted[p.days[i]].add(p.tickers[j])
                if not any((i, j) in p.blank[m] for j in held):
                    held = {j for j in row if np.isfinite(p.op[i, j]) and (i, j) not in p.blank[m]}

    for a in [q for q in grid() if q.weight == "inv"]:
        include(v.members(a))
        include({**p.attack, **v.members(a, switch=True)})
        for start in [p.first[9], *range(p.oct, p.t - 4)]:
            end = p.t if start in (p.first[9], p.oct, p.nov, p.dec) else min(start + 20, p.t)
            src = v.members(a, start=start, stop=end)
            if start in (p.first[9], p.oct, p.nov, p.dec):
                for m in range(p.month[start] + 1, 13):
                    i = p.first[m]
                    row = src[max(j for j in src if j < i)]
                    include({i: row})
            include(src)
    return wanted


def provision(v):
    if not LOCK.exists():
        more = additional(v)
        print("Needed", len(more), sum(map(len, more.values())), flush=True)
        if not (t.OUT / "split_quotes.csv").exists():
            if more:
                capture(v.p, more, "split_quotes")
            else:
                t.save("split_quotes", t.table("extra_quotes").iloc[0:0])
        rows = t.table("split_quotes")
        assert set(zip(rows.day, rows.symbol, rows.minute)) == {
            (d, n, m) for d, names in more.items() for n in names for m in t.CLOCKS
        }
    print(lock(create=True), flush=True)


def attach(p):
    lock()
    for r in t.table("split_quotes").itertuples():
        i, j, m = p.days.get_loc(r.day), p.id[r.symbol], r.minute
        assert m in t.CLOCKS and j not in p.quotes[m][i] and (i, j) not in p.blank[m]
        if pd.isna(r.bid):
            assert pd.isna(r.ask) and pd.isna(r.delay)
            p.blank[m].add((i, j))
        else:
            assert 0 < r.bid <= r.ask and 0 <= r.delay < 240 and p.scale[i, j] > 0
            p.quotes[m][i][j] = (r.bid * p.scale[i, j], r.ask * p.scale[i, j])


def choose(fit, key):
    b = t.table("training")
    base = b[(b.name == t.BASE.name) & (b.fit == key)].iloc[0]
    scores = {a: r[key] for a, r in fit.items()}
    options = []
    for a, x in scores.items():
        if a.trigger not in t.BANDS[1:-1] or a.band not in t.BANDS[1:-1]:
            continue
        if x["turn"] > 0.7 * base.turn + 1e-10 or x["trades"] > 0.7 * base.trades + 1e-10:
            continue
        vals = [x["score"]]
        for axis in ("trigger", "band"):
            j = t.BANDS.index(getattr(a, axis))
            for k in (j - 1, j + 1):
                vals.append(scores[replace(a, **{axis: t.BANDS[k]})]["score"])
        options.append((-min(vals), x["turn"], x["trades"], a.name, vals))
    if not options:
        return dict(name=t.BASE.name, eligible=0)
    floor, turn, trades, name, vals = min(options)
    return dict(
        name=name, eligible=len(options), floor=-floor, neighbors=vals, turn=turn, trades=trades
    )


def overfit():
    new = t.table("split_daily").set_index("day")
    old, combined = s.combined()
    aliases = []
    for a in grid():
        if a.trigger == a.band:
            aliases.append(a.name)
            t.pair.close(new[a.name], old[a.baseline().name])
    assert len(aliases) == 30
    union = pd.concat([combined, new.drop(columns=aliases)], axis=1)
    assert union.shape == (115, 5223) and union.columns.is_unique
    cases = {a.name: new[a.name] for a in (LEAD, REVERSE)}
    for code in t.table("split_gate").query("passed").name:
        cases[code] = new[code]
    cases.update({a.name: old[a.name] for a in (t.BASE, t.MAIN, e.BATCH, e.BULK)})
    chosen = t.read("split_picks")["Q3"]["name"]
    if chosen in new:
        cases[chosen] = new[chosen]
    report = s.describe(new, union, 18, LEAD.name, cases)
    t.dump("split_overfit", report)


def search(v):
    p = v.p
    fit, series = {}, {}
    for mode in s.MODES:
        detail = []
        for a in grid():
            rows, _, training, daily = s.one(v, a, mode)
            detail.extend(rows)
            if mode == "open":
                series[a.name] = daily
                fit[a] = training
        z = t.save("split_" + mode, detail)
        original = t.table(mode)
        g = z.set_index(["name", "period"])
        f = original.set_index(["name", "period"])
        for a in grid():
            if a.trigger == a.band:
                x, y = g.loc[a.name], f.loc[a.baseline().name]
                t.pair.close(x, y.loc[x.index])
        print(mode, "matched 30 controls", flush=True)
        if mode == "open":
            t.save(
                "split_training",
                [
                    dict(name=a.name, fit=key, **data)
                    for a, fits in fit.items()
                    for key, data in fits.items()
                ],
            )
            t.save(
                "split_daily",
                pd.DataFrame(series, index=p.days[p.july :]).rename_axis("day").reset_index(),
            )
            picks = {k: choose(fit, k) for k in s.FITS}
            t.dump("split_picks", picks)
            result = s.gate(pd.concat([original[original.name == t.BASE.name], z]), grid())
            result.insert(2, "trigger", [a.trigger for a in grid()])
            result.insert(2, "additional", result.band != result.trigger)
            t.save("split_gate", result)
            print(
                "eligible",
                result.low.sum(),
                "pass",
                result.passed.sum(),
                [op["name"] for op in picks.values()],
                flush=True,
            )
            overfit()


def focus():
    labels = [t.BASE, e.BATCH, LEAD, REVERSE, Dual.parse(t.read("split_picks")["Q3"]["name"])]
    gate = t.table("split_gate")
    labels.extend(Dual.parse(x) for x in gate[gate.passed].name)
    return list(dict.fromkeys(labels))


def check(v):
    p = v.p
    picks = t.read("split_picks")
    plan = {"split_rolling": s.rolling(v, picks, Dual.parse)}
    for a in focus():
        plan["switch_" + a.name] = l.models(v, a, switch=True)
    detail, curves, contributions = [], [], []
    for mode in s.MODES:
        data = t.table("split_" + mode)
        for name, groups in plan.items():
            replay = l.paths(v, groups, mode, audit=True)
            for k in ("Sep+", "Q4", "Nov+", "Dec", "Sep", "Oct", "Nov"):
                detail.append(
                    dict(name=name, method=mode, period=k, **l.stat(replay, *p.windows[k]))
                )
        for a in focus():
            if not isinstance(a, Dual):
                continue
            for start, periods in s.scenarios(p).items():
                replay = l.paths(v, l.models(v, a, start), mode, audit=True)
                for k, (lo, hi) in periods.items():
                    r = l.stat(replay, lo, hi)
                    target = data[(data.name == a.name) & (data.period == k)].iloc[0]
                    for key in ("ret", "dd", "turn", "trades", "active"):
                        t.pair.close(target[key], r[key])
                    if k not in ("Q4", "new11", "new12", "Nov+", "Dec"):
                        continue
                    if mode == "open":
                        for i in range(lo, hi):
                            curves.append(
                                dict(
                                    period=k,
                                    name=a.name,
                                    day=p.days[i],
                                    open=replay[0].krw[i],
                                    **e.step_metrics(p, replay, i),
                                )
                            )
                    else:
                        entries = [c for c in curves if c["period"] == k and c["name"] == a.name]
                        assert len(entries) == hi - lo
                        for item, i, rday in zip(
                            entries, range(lo, hi), l.mixed(replay, lo, hi), strict=True
                        ):
                            item[mode] = rday
                            if mode == "quote":
                                for m, path in zip(t.CLOCKS, replay, strict=True):
                                    item[f"m{m}"] = path.krw[i]
                    if k in ("Q4", "new11", "new12") and mode != "lag":
                        for ticker, val in t.pair.attribution(p, replay, lo, hi):
                            contributions.append(
                                dict(
                                    period=k,
                                    name=a.name,
                                    method=mode,
                                    symbol=ticker,
                                    contribution=val,
                                )
                            )
    t.save("split_controls", detail)
    t.save("split_series", curves)
    totals = t.save("split_contribution", contributions)
    origin = t.table("contribution")
    cases = [a for a in focus() if isinstance(a, Dual)]
    e.paired(v, cases, "split_")
    e.exclusion(v, pd.concat([origin[origin.name == t.BASE.name], totals]), cases, "split_")
    e.restart(v, focus(), "split_")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    v = t.Selector(t.pair.Features(t.panel()))
    if args.capture:
        provision(v)
    attach(v.p)
    search(v)
    check(v)
    print("PASS", lock())
