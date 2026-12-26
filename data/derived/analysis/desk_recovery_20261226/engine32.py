"""Self-financed desk replay. Rebalance only when reference holdings change."""

from dataclasses import dataclass, replace
from itertools import product
from collections import Counter
import numpy as np
from freeze import HERE, OLD, LOCK, pd, manifest
from source import d


@dataclass(frozen=True)
class Rule:
    screen: str = "pair"
    n: int = 5
    keep: int = 25
    take: float = 1
    mod: str = "base"

    @property
    def key(self):
        return f"{self.screen}.{self.n}.{self.keep}.{self.take:g}.{self.mod}"


SCREENS = "pair rv pulse up1 down1 up5 down5 up20 down20 calm wild cool".split()
MODS = "equal one reset half nojump nofall cash50 weak mix cash SPY QQQ SOXX".split()
BASE = Rule()
GRID = [Rule(*v) for v in product(SCREENS, (4, 5, 7), (10, 25, 40), (0.8, 1, 1.2, 0))]
GRID += [replace(BASE, mod=m) for m in MODS]
RULES = {v.key: v for v in GRID}
assert len(RULES) == 445


def order(row, kind):
    if kind == "pair":
        return row.rank
    if kind == "rv":
        return row.rv_rank
    if kind == "pulse":
        return row.pulse_rank
    if kind == "cool":
        return (row.r1 >= 0.05, row.rank)
    if kind in ("calm", "wild"):
        return (1 if kind == "calm" else -1) * row.volatility
    return (-1 if kind.startswith("up") else 1) * getattr(row, "r" + kind.lstrip("updown"))


class Market:
    def __init__(self):
        self.digest = manifest.sha12(manifest.verify(LOCK))

        def read(s):
            return pd.read_csv(HERE / (s + ".csv"), float_precision="round_trip")

        sessions = read("sessions").set_index("day")
        self.days = list(sessions.index[1:])
        self.fx = sessions.fx.pct_change().to_dict()
        self.off = sessions.off.to_dict()
        self.weak = (sessions.soxx.pct_change().shift() > 0).eq(False).to_dict()
        self.rows = {
            t: {r.ticker: r for r in g.itertuples()} for t, g in read("ranks").groupby("day")
        }
        self.orders = {
            (t, s): sorted(g, key=lambda k: order(g[k], s))
            for t, g in self.rows.items()
            for s in SCREENS
        }
        self.attack = {
            t: dict(zip(g.ticker, g.weight))
            for t, g in pd.read_csv(OLD / "attack.csv").groupby("day")
        }
        self.px = {
            t: {r.ticker: r for r in g.itertuples()} for t, g in read("prices").groupby("day")
        }
        self.minute = {
            t: {r.ticker: r for r in g.itertuples()} for t, g in read("highs").groupby("day")
        }
        seed = read("seed")
        self.initial = {
            k: w / seed.loc[(seed.date == "2026-06-29") & (seed.symbol == k), "open"].item()
            for k, w in self.attack["2026-06-29"].items()
        }
        self.last = {r.symbol: r.close for r in seed.itertuples() if r.date == "2026-06-30"}
        assert len(self.days) == 124 and sum(self.off[t] for t in self.days) == 71
        assert all(self.off[t] for t in self.days if t >= "2026-11")

    def select(self, t, r, was):
        g = self.rows[t]
        if r.mod in ["SPY", "SOXX", "QQQ", "cash"]:
            return () if r.mod == "cash" else (r.mod,)
        new = [k for k in was if k in g and g[k].rank <= r.keep]
        firms = {g[k].cik for k in new}
        sectors = Counter(g[k].industry for k in new)
        for k in self.orders[t, r.screen]:
            if len(new) == r.n:
                break
            b = g[k]
            if b.cik in firms or sectors[b.industry] >= (1 if r.mod == "one" else 2):
                continue
            new.append(k)
            firms.add(b.cik)
            sectors[b.industry] += 1
        assert len(new) == r.n
        return tuple(sorted(new))

    def weights(self, t, r, names):
        if r.mod in ["SPY", "SOXX", "QQQ", "cash"]:
            return {k: 1.0 for k in names}
        g = self.rows[t]
        w = (
            {k: 1 / r.n for k in names}
            if r.mod == "equal"
            else d.allocate([dict(ticker=k, volatility=g[k].volatility) for k in names])
        )
        if r.mod == "blend":
            w = {k: (v + 1 / r.n) / 2 for k, v in w.items()}
        if r.mod == "nojump":
            w = {k: v for k, v in w.items() if g[k].r1 < 0.05}
        if r.mod == "nofall":
            w = {k: v for k, v in w.items() if g[k].r1 > -0.05}
        if r.mod in ("cash50", "mix") or (r.mod == "weak" and self.weak[t]):
            w = {k: v * 0.5 for k, v in w.items()}
            if r.mod == "mix":
                w["SPY"] = 0.5
        return w

    def fraction(self, t, k, basis, last, mod):
        if not mod.startswith("cut") or k not in basis or k not in self.rows[t]:
            return 1.0
        _, n, f = mod.split("+")[0].split("_")
        if last[k] / basis[k] - 1 < -float(n) * self.rows[t][k].volatility:
            return float(f)
        return 1.0

    def factor(self, r, t, k, prior, losing):
        mode = r.mod.split("+")[-1]
        if not mode.startswith("if_"):
            return r.take
        _, tag, a, b = mode.split("_")
        row = self.rows[t][k]
        flag = dict(
            day=row.r1 > 0,
            week=row.r5 > 0,
            month=row.r20 > 0,
            jump=row.r1 > row.volatility,
            fall=row.r1 < -row.volatility,
            first=row.rank <= 5,
            rank=row.rank <= 10,
            surge=row.rv_rank < row.pulse_rank,
            risk=row.volatility >= 0.03,
            weak=self.weak[t],
            prior=k in prior,
            loss=k in losing,
        )
        return float(a if flag[tag] else b)

    def run(
        self,
        rule=BASE,
        start=0,
        delay=0,
        clock=15,
        schedule=None,
        omit="",
        extra=0.01,
        quote=0,
        proof=None,
        preserve=False,
        fill_price=None,
        trace=None,
    ):
        q = {} if start else self.initial.copy()
        last = self.last
        basis = {k: last[k] for k in q}
        cash = float(not q)
        prev = cash + sum(q[k] * last[k] for k in q)
        records = []
        names = None
        half = set()
        exited = set()
        r = rule
        for i in range(start, len(self.days)):
            t = self.days[i]
            if trace is not None:
                opening, previous, filled = q.copy(), last.copy(), {}
            g = self.rows.get(t, {})
            p = self.px[t]
            tape = self.minute.get(t, {})
            off = self.off[t]
            change = schedule and i in schedule and r != schedule[i]
            if change:
                r = schedule[i]
                if preserve:
                    change = False
            if off:
                new = self.select(t, r, () if change else names or ())
                target = (
                    self.weights(t, r, new) if change or names != new or r.mod == "reset" else None
                )
                if change:
                    exited.clear()
                exited.intersection_update(new)
                if r.mod == "lock" and target is not None:
                    target = {k: v for k, v in target.items() if k not in exited}
                if r.mod == "top" and target is None and any(g[k].rank <= 5 for k in exited):
                    target = {
                        k: v
                        for k, v in self.weights(t, r, new).items()
                        if k not in exited or g[k].rank <= 5
                    }
                names = new
            else:
                names = None
                exited.clear()
                target = self.attack.get(t)

            def price(k, buy=False):
                if quote and off:
                    return self.quotes[t, k, quote][int(buy)] * p[k].factor
                if delay and off:
                    return getattr(tape[k], "px" + str(delay)) * p[k].factor
                return p[k].o

            overnight = sum(v * (price(k) - last[k]) for k, v in q.items()) / prev
            prior = set(q)
            losing = {k for k in prior if last[k] < basis[k]}
            turn = 0.0
            if off and r.mod.startswith("cut"):
                if target is not None:
                    target = {
                        k: w * self.fraction(t, k, basis, last, r.mod) for k, w in target.items()
                    }
                    target = {k: w for k, w in target.items() if w}
                else:
                    for k in list(q):
                        portion = self.fraction(t, k, basis, last, r.mod)
                        sold = q[k] * (1 - portion) * price(k)
                        cash += sold
                        turn += sold / prev
                        q[k] *= portion
                        if not q[k]:
                            del q[k], basis[k]
            if target is not None:
                target = {k: w for k, w in target.items() if k != omit and k in p}
                equity = cash + sum(v * price(k) for k, v in q.items())
                turn = sum(
                    abs(q.get(k, 0) * price(k) / equity - target.get(k, 0))
                    for k in sorted(q.keys() | target.keys())
                )
                cash = equity * (1 - sum(target.values()))
                assert cash >= -1e-9
                newq = {}
                for k, w in target.items():
                    retained = min(q.get(k, 0), equity * w / price(k))
                    newq[k] = retained + max(0.0, equity * w - retained * price(k)) / price(k, True)
                exited.difference_update(newq)
                basis = {
                    k: (
                        min(v, q.get(k, 0)) * basis.get(k, 0)
                        + max(0, v - q.get(k, 0)) * price(k, True)
                    )
                    / v
                    for k, v in newq.items()
                }
                half.intersection_update(k for k in newq if newq[k] <= q.get(k, 0))
                q = newq
            exits = []
            if trace is not None:
                after_switch = q.copy()
            if off and r.take:
                for k, v in list(q.items()):
                    if k not in g or k in half:
                        continue
                    factor = p[k].factor
                    multiple = self.factor(r, t, k, prior, losing)
                    if not multiple:
                        continue
                    limit = d.limit_price(basis[k] / factor, g[k].volatility, multiple=multiple)
                    m = max(clock, delay + 10) if delay else clock
                    if getattr(tape[k], "high" + str(m)) < limit + extra - 1e-9:
                        continue
                    if proof and not proof(t, k, m, limit):
                        continue
                    if fill_price is not None:
                        execution = fill_price(t, k, m, limit)
                        if not np.isfinite(execution) or execution < limit:
                            raise ValueError("Sell execution below the limit or missing")
                        limit = execution
                    if r.mod == "half":
                        q[k] = v = v / 2
                        half.add(k)
                    else:
                        del q[k], basis[k]
                    cash += limit * v * factor
                    if trace is not None:
                        filled[k] = (v, limit * factor)
                    turn += limit * v * factor / prev
                    exits.append(k)
                    if k not in q:
                        exited.add(k)
            last = {k: p[k].c for k in q}
            value = cash + sum(v * last[k] for k, v in q.items())
            usd = value / prev - 1
            assert np.isfinite(usd) and value > 0
            if trace is not None:
                # Quotes are valid only in this iteration. Pass independent position snapshots.
                trace(t, prev, value, previous, opening, after_switch, filled, last.copy(), price)
            records.append(
                (
                    (1 + usd) * (1 + self.fx[t]) - 1,
                    turn,
                    usd,
                    overnight,
                    len(exits),
                    1 - cash / value,
                    " ".join(names or ()),
                    " ".join(exits),
                    target is not None,
                )
            )
            prev = value
        return pd.DataFrame(
            records,
            index=self.days[start:],
            columns="krw turn usd night exits exposure names sold changed".split(),
        )
