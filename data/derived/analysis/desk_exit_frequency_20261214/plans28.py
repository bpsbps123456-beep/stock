"""Two independent diagnostics. Reconsider the model or reconsider the actual names."""

from __future__ import annotations
from collections import defaultdict
from itertools import product
from dataclasses import dataclass
import copy
import numpy as np
import source27 as f
from clock27 import Calendar, Plan, compact
from sweep23 import choose
from evaluate import executable

BASKETS = {"sector5": ("hold", *f.CORE), "pair5": ("hold", *f.CORE, *f.NATIVE)}
PAIR = {"common": ("dual", "dual"), "native": ("dual", "special")}
GEN = 28
LEAD = "sector5.retain.K8.month"


@dataclass
class Bundle:
    config: Plan
    decisions: tuple
    targets: dict
    changes: tuple


def contenders(c):
    fit = f.read("fit")
    fit = fit.loc[fit.look.eq("cal") & fit.model.eq("sector5") & fit.pool.eq("dual")].set_index(
        "date"
    )
    data = f.read("shortlist")
    data = data[data.look.eq("cal")].copy()
    data["label"] = data.model + "__" + data.rule
    for group, pools in PAIR.items():
        rules = [m + "__" + s for m, g in zip(f.MODELS, pools, strict=True) for s in f.POOLS[g]]
        for day, z in data.loc[data.label.isin(rules)].groupby("date"):
            i = c.map[day]
            prev = fit.loc[day]
            assert prev["last"] < day and len(z) == 4 and prev.off > 0
            table = z.assign(rule=z.label)
            top = choose(table, "score")
            c.table["joint", group, "cal", i] = (top, prev.off)
            yield dict(
                pool=group,
                date=day,
                start=prev.start,
                last=prev["last"],
                top=top,
                **dict(zip(z.label, z.score, strict=True)),
            )


def combine(e, plan):
    """Only targets already released at today's open are available to the selected model."""
    p = e.p
    books = {m: e.plan(m, "defense") for m in f.MODELS}
    now = {}
    active = "sector5"
    signal = dict(plan.program)
    events = []
    orders = {}
    prev = "hold"
    changes = []
    for i in range(min(p.attack), p.t):
        for m, book in books.items():
            if i in book:
                now[m] = book[i]
        turn = False
        if i in signal:
            new, r = signal[i].split("__")
            turn = active != new
            if turn:
                changes.append(i)
            if r != prev:
                events.append((i, r))
            prev = r
            active = new
        if i in books[active] or (turn and p.off[i]):
            orders[i] = now[active]
            if p.off[i]:
                assert len(orders[i]) == 5
            else:
                assert orders[i] == p.attack[i]
    assert min(books["sector5"]) == min(orders) == min(p.attack)
    return Bundle(plan, tuple(events), orders, tuple(changes))


def joint(e, c):
    for group, k in product(PAIR, f.CAL):
        for offset in range(f.N_PHASES[k]):
            visits = c.regular(k, offset, e.p.first[9])
            plan = c.choose("joint", group, "cal", k, offset, visits)
            yield combine(e, plan)


def reduced(e, m, kind, when):
    """Use the canonical selector. Between checks, an incumbent retains eligibility."""
    p = e.p
    a = e.specs[m]
    review = {
        i for i in range(p.july, p.t) if p.off[i] and (i == p.july or not p.off[i - 1] or i in when)
    }
    if kind == "retain":
        proxy = copy.copy(e.select)
        proxy.ranks = proxy.ranks.copy()
        keep = dict.fromkeys(range(p.n), 1)
        for i in range(p.july, p.t):
            if p.off[i] and i not in review:
                proxy.ranks[a.signal, i - 1] = keep
        orders = proxy.plan(a, switch=True)
    else:
        assert kind == "renew"
        orders = p.attack.copy()
        names = set()
        for i in range(p.july, p.t):
            if not p.off[i]:
                names = set()
            if i not in review:
                continue
            target = e.select.plan(a, start=i, stop=i + 1)[i]
            if set(target) != names:
                orders[i] = target
                names = set(target)
        orders = dict(sorted(orders.items()))
    assert min(orders) == min(p.attack)
    assert all(t in review if p.off[t] else p.attack[t] == v for t, v in orders.items())
    return orders, tuple(sorted(review))


def lists(e, c):
    for model, rules in BASKETS.items():
        assert reduced(e, model, "retain", set(range(e.p.july, e.p.t)))[0] == e.plan(
            model, "defense"
        )
        for kind, k in product(("retain", "renew"), f.CAL[:3]):
            for offset in range(f.N_PHASES[k]):
                when = c.regular(k, offset, e.p.july)
                orders, reviews = reduced(e, model, kind, set(when))
                changes = tuple(i for i in orders if e.p.off[i])
                for rule in rules:
                    plan = Plan(model, kind, rule, k, offset, tuple((i, rule) for i in reviews))
                    yield Bundle(plan, compact(((e.p.july, rule),)), orders, changes)


def assemble(e):
    c = Calendar(e.p)
    scores = list(contenders(c))
    schedules = [*joint(e, c), *lists(e, c)]
    assert len(scores) == 144 and len(schedules) == 2 * sum(f.N_PHASES.values()) + 2 * 8 * 43
    assert len({x.config.code for x in schedules}) == 56
    return schedules, scores


def missing(e, schedules):
    """The collection set is a union for coverage only. Eligibility is already frozen."""
    p = e.p
    need = defaultdict(set)
    seen = set()
    for bundle in schedules:
        plan = bundle.targets
        if id(plan) in seen:
            continue
        seen.add(id(plan))
        for q in (None, *f.src.CLOCKS):
            valid = executable(p, plan, q)[0] if q else plan
            held = set()
            for i in range(min(plan), p.t):
                if i in valid:
                    held = {
                        j
                        for j in valid[i]
                        if np.isfinite(p.op[i, j]) and (q is None or j in p.quotes[q][i])
                    }
                held.difference_update(p.terminal.get(i, {}))
                if p.off[i]:
                    for j in held:
                        assert np.isfinite(p.cl[i, j]) and p.scale[i, j] > 0, (
                            p.days[i],
                            p.tickers[j],
                        )
                        if (i, j) not in e.first:
                            need[i].add(j)
    return need
