"""Fixed inputs, schedules and controls. Uses the 32/37th-generation account, not a second trading engine."""

from dataclasses import replace
from functools import lru_cache
import pandas as pd

from lock38 import HERE, PRIOR as PRIOR, MORE, verify
from common37 import (  # noqa: E402
    BASE,
    CHOICE,
    NOV as NOV,
    FIRST as DEC,
    LIVE as LIVE,
    END as END,
    TIMES,
    PREV as PREV,
    Rule,
    Plan,
    fixed,
    switch,
    dd,
    ret as ret,
    average,
    score as score,
)
from carry37 import CarryBook  # noqa: E402

H2 = "2026-07-01"
Q4 = "2026-10-01"
NOVEND = "2026-11-30"
EARLYEND = "2026-12-11"
MAIN = ("base", "five", "four")
PAIRS = (("five", "base"), ("four", "base"), ("four", "five"))
PRICES = ("mid", "book", "open")
ANCHORS = (NOV, DEC, LIVE)
WINDOWS = {
    "H2": (H2, END),
    "Q4": (Q4, END),
    "NovPlus": (NOV, END),
    "Nov": (NOV, NOVEND),
    "Dec": (DEC, END),
    "early": (DEC, EARLYEND),
    "late": (LIVE, END),
}
RULES = {"base": BASE, "five": Rule(mod="equal"), "four": CHOICE["A"]}
RULES.update({"mix" + str(n): Rule(mod="mixpct" + str(n)) for n in (25, 50, 75)})
RULES.update({k + "_off": replace(RULES[k], take=0) for k in MAIN})
RULES["four_cash"] = Rule(n=4, mod="four_cash")
for place in range(1, 6):
    for w in (20, 25):
        label = f"drop{place}_{w}"
        RULES[label] = Rule(mod=label)
assert len(RULES) == 20


def read(name, folder=HERE, index=None):
    return pd.read_csv(folder / (name + ".csv"), float_precision="round_trip", index_col=index)


def save(x, name, index=False):
    data = x if isinstance(x, pd.DataFrame) else pd.DataFrame(x)
    assert not data.empty
    data.to_csv(HERE / (name + ".csv"), index=index, lineterminator="\n", float_format="%.13g")
    return data


def plan(k, origin="fixed", start=H2):
    rule = RULES[k]
    if origin == "fixed":
        return fixed(rule)
    if origin == "cash":
        return fixed(rule, start)
    if origin in ("keep", "reset"):
        return switch(rule, start, keep=origin == "keep")
    raise ValueError(origin)


class Desk(CarryBook):
    def __init__(self):
        print("inputs", verify(), flush=True)
        super().__init__()
        for r in pd.read_csv(MORE).itertuples():
            key = (r.day, r.ticker, r.minute)
            assert key not in self.quotes
            self.quotes[key] = (r.bid, r.ask)
        self.markets = {
            "book": self.quotes,
            "mid": {k: ((bid + ask) / 2,) * 2 for k, (bid, ask) in self.quotes.items()},
        }
        assert all(self.off[t] for t in self.days if t >= NOV)
        assert self.days[-1] == END and self.days[0] == H2

    def weights(self, t, r, names):
        if r.mod.startswith("mixpct"):
            a = int(r.mod[6:]) / 100
            w = super().weights(t, BASE, names)
            return {k: (1 - a) * w[k] + a / 5 for k in names}
        if r.mod == "four_cash":
            assert len(names) == 4
            return {k: 0.2 for k in names}
        if r.mod.startswith("drop"):
            place = int(r.mod[4])
            w = int(r.mod[-2:]) / 100
            # Ranking is observed before the session and only used on a five-name list change.
            skip = sorted(names, key=lambda k: (self.rows[t][k].rank, k))[place - 1]
            return {k: w for k in names if k != skip}
        return super().weights(t, r, names)

    def execute(self, p, mode, j, **kw):
        if mode == "open":
            assert j == 0
            return self.single(p, 0, **kw)
        self.quotes = self.markets[mode]
        try:
            return self.single(p, j, **kw)
        finally:
            self.quotes = self.markets["book"]

    @lru_cache(maxsize=720)
    def legs(self, p, mode):
        return tuple(self.execute(p, mode, j) for j in delays(mode))

    @lru_cache(maxsize=720)
    def series(self, p, mode):
        return average([x.krw for x in self.legs(p, mode)])

    def panel(self, mode, origin="fixed", start=H2, keys=MAIN):
        return pd.DataFrame({k: self.series(plan(k, origin, start), mode) for k in keys}).loc[
            start:
        ]


def delays(mode):
    return (0,) if mode == "open" else TIMES


def wealth(legs):
    return pd.concat([(1 + z.krw).cumprod() for z in legs], axis=1, ignore_index=True)


def combine(legs):
    gross = wealth(legs)
    total = gross.sum(axis=1)
    prior = gross.shift().fillna(1)

    def total_col(col, level):
        table = pd.concat([z[col] for z in legs], axis=1, ignore_index=True)
        return (level * table).sum(axis=1) / level.sum(axis=1)

    turn = total_col("turn", prior)
    x = pd.DataFrame(
        {
            "krw": total / total.shift().fillna(len(legs)) - 1,
            "held": total_col("exposure", gross),
            "turn": turn,
            "exits": sum(z.exits for z in legs) / len(legs),
            "change": legs[0].changed.astype(int),
            "names": legs[0].names,
        }
    )
    assert all(z.names.equals(legs[0].names) and z.changed.equals(legs[0].changed) for z in legs)
    return x


def stats(legs, start, end):
    x = combine(legs).loc[start:end]
    r = x.krw
    g = 1 + r
    bad = r[r < 0]
    out = {
        "days": len(r),
        "gain": ret(r),
        "dd": dd(r),
        "worst": r.min(),
        "best": r.max(),
        "negative": len(bad),
        "loss_days": ret(bad),
        "up_days": ret(r[r > 0]),
        "turn": x.turn.sum(),
        "held": x.held.mean(),
        "exits": x.exits.sum(),
        "rebalances": x.change.sum(),
        "fee10": (g * (1 - 0.001 * x.turn)).prod() - 1,
        "fee25": (g * (1 - 0.0025 * x.turn)).prod() - 1,
    }
    for j, z in zip(delays("open" if len(legs) == 1 else "mid"), legs):
        out["m" + str(j)] = ret(z.krw.loc[start:end])
    return out


def schedule(events):
    return Plan(events=tuple((t, RULES[k]) for t, k in events), preserve=True)


def chosen(hist, group, metric):
    assert len(hist) and hist.notna().all().all()
    keys = MAIN if group == "all" else MAIN[1:]
    x = hist.loc[:, list(keys)]
    a = ret(x) if metric == "gain" else score(x)
    return next(k for k in keys if a[k] >= a.max() - 1e-12), a.to_dict()
