"""Daily cross-sectional ranks. All matrices are indexed by *signal close*, not fill."""
from __future__ import annotations
from collections import Counter

import numpy as np
import pandas as pd

from engine import Panel

FAMILIES = ("volume", "quiet", "momentum", "stress", "steady", "pullback", "residual",
            "sector", "rebound", "flow", "learn", "blend")
BROAD = "both"


def row_rank(x, valid):
    # The rounding removes meaningless pre-split floating point differences.
    return pd.DataFrame(np.round(np.where(valid, x, np.nan), 11)).rank(axis=1, pct=True).to_numpy()


def industry(values, valid, groups, op="median"):
    out = np.full(valid.shape, np.nan)
    z = np.where(valid, values, np.nan)
    for j in np.unique(groups):
        use = groups == j
        f = pd.DataFrame(z[:, use])
        if op == "rank":
            out[:, use] = f.round(11).rank(axis=1, pct=True).to_numpy()
        else:
            out[:, use] = getattr(f, op)(axis=1).to_numpy()[:, None]
    return out


def avg(*xs):
    return sum(xs)/len(xs)


def arithmetic(x, lag):
    return x/x.shift(lag)-1


class Liquid:
    """Common dated liquidity screen, also usable without the other eleven models."""
    def __init__(self, p):
        self.p = p
        self.price = pd.DataFrame(p.cl[:, :p.n])
        self.ret = arithmetic(self.price, 1)
        self.volume = pd.DataFrame(p.vol[:, :p.n])
        self.med20 = pd.DataFrame(p.dollars[:, :p.n]).rolling(20).median().to_numpy()
        self.risk = self.ret.rolling(20).std().to_numpy()
        self.rv = self.relative(63)
        self.valid = ((p.raw[:, :p.n] >= 10) & (self.med20 >= 50_000_000) & (self.risk >= .006)
                      & self.ret.rolling(60).count().eq(60).to_numpy() & np.isfinite(self.rv))
        self.valid[:p.july-1] = False

    def relative(self, n):
        return (self.volume/self.volume.shift(1).rolling(n).mean()).to_numpy()

    def volume_scores(self, pool="large", n=63):
        ok = self.valid & (self.p.large if pool == "large" else True)
        return row_rank(self.rv if n == 63 else self.relative(n), ok)


class Signals(Liquid):
    def __init__(self, p):
        super().__init__(p)
        c, v, r = self.price, self.volume, self.ret
        o = pd.DataFrame(p.op[:, :p.n])
        intraday = c/o-1
        soxx = arithmetic(pd.Series(p.cl[:, p.id["SOXX"]]), 1)
        qqq = arithmetic(pd.Series(p.cl[:, p.id["QQQ"]]), 1)
        down = (soxx.lt(0) | qqq.lt(0)).astype(float)
        self.moves = {h: arithmetic(c, h).to_numpy() for h in (3, 5, 20, 60)}
        # RMS negative log-independent simple returns, including zeros on up days.
        self.down = {h: np.sqrt(r.clip(upper=0).pow(2).rolling(h).mean()).to_numpy()
                     for h in (20, 60)}
        self.worst = r.rolling(20).min().to_numpy()
        self.fall = {h: (r.mul(down, axis=0).rolling(h).sum().div(
            down.rolling(h).sum(), axis=0)).to_numpy() for h in (20, 60)}
        self.trend, self.residual = [], []
        for h in (20, 60):
            z = r.rolling(h)
            std = z.std().clip(lower=1e-8)
            self.trend += [((z.sum()-z.max())/std).to_numpy(),
                           (r.gt(0).astype(float).rolling(h).mean()).to_numpy(),
                           (c/c.rolling(h).max()).to_numpy()]
            beta = z.cov(soxx).div(soxx.rolling(h).var(), axis=0)
            self.residual.append((z.sum() - beta.mul(soxx.rolling(h).sum(), axis=0)).to_numpy())
        self.pre = [(c.shift(5)/c.shift(h)-1).to_numpy() for h in (20, 60)]
        self.flow = [(v.where(intraday > 0, 0).rolling(20).sum()/v.rolling(20).sum()).to_numpy(),
                     intraday.rolling(20).mean().to_numpy(),
                     intraday.mul(down, axis=0).rolling(60).sum().div(
                         down.rolling(60).sum(), axis=0).to_numpy()]
        self.ranks = {}
        self.weights = {}
        for name in ("large", BROAD):
            ok = self.valid & (p.large if name == "large" else True)
            self.ranks[name] = self.family(ok, name)
            for k, arr in self.ranks[name].items():
                assert np.isfinite(arr[ok]).all(), (name, k, np.sum(np.isnan(arr[ok])))

    def family(self, valid, name):
        p = self.p
        def q(x):
            return row_rank(x, valid)
        def combine(*args):
            return avg(*[q(x) for x in args])
        sector = {k: industry(v, valid, p.sector) for k, v in self.moves.items()}
        medians = [sector[k] for k in (20, 60)]
        breadth = [industry(self.moves[k] > 0, valid, p.sector, "mean") for k in (20, 60)]
        steady = combine(*self.trend)
        within = industry(steady, valid, p.sector, "rank")
        z = {
            "volume": q(self.rv),
            "quiet": combine(-self.down[20], -self.down[60], self.worst),
            "momentum": combine(self.moves[20], self.moves[60]),
            "stress": combine(self.fall[60], self.fall[20], -self.down[20]),
            "steady": steady,
            "pullback": combine(*self.pre, -self.moves[3], -self.down[20]),
            "residual": combine(*self.residual, -self.down[20]),
            "sector": avg(*[q(v) for v in medians+breadth], within),
            "rebound": combine(*medians, sector[3]-self.moves[3], sector[5]-self.moves[5], -self.risk),
            "flow": combine(*self.flow),
        }
        ranks = {k: q(x) for k, x in z.items()}
        learn, self.weights[name] = self.online(ranks, valid)
        ranks["learn"] = q(learn)
        ranks["blend"] = q(avg(*[ranks[k] for k in ("quiet", "stress", "steady", "sector", "flow")]))
        return ranks

    def online(self, ranks, valid):
        """Nonnegative trailing rank correlations. No pre-July payoff labels.

        Signal at close s -> open s+1 to open s+6. Label is first known at s+6.
        If a terminal event intervenes we keep its proceeds in USD like the ledger.
        """
        p = self.p
        r = np.stack(list(ranks.values()), axis=1)
        out = np.full_like(self.risk, np.nan)
        history = np.zeros((p.t, r.shape[1]))
        weights = np.zeros_like(history)
        for i in range(p.july-1, p.t):
            s = i-6
            if s >= p.july-1:
                perf = p.maturity[i, :p.n]/p.op[s+1, :p.n]-1
                good = valid[s] & np.isfinite(perf)
                y = pd.Series(np.round(perf[good], 11)).rank(pct=True).to_numpy()
                x = r[s][:, good]
                y = y-y.mean()
                x = x-x.mean(axis=1, keepdims=True)
                history[i] = (x*y).sum(axis=1)/np.sqrt((x*x).sum(axis=1)*(y*y).sum())
            start = max(p.july-1, i-39)
            w = np.exp2((np.arange(start, i+1)-i)/20)
            ic = np.average(history[start:i+1], axis=0, weights=w).clip(min=0)
            weights[i] = ic/ic.sum() if ic.sum() > 1e-10 else np.ones(len(ic))/len(ic)
            out[i] = (r[i]*weights[i, :, None]).sum(axis=0)
        return out, weights


def rank_order(scores):
    """Deterministic tie break by symbol, never by future performance."""
    return np.argsort(-np.round(scores, 11), axis=1, kind="stable")


def pick(p, order, scores, cap, held=(), retain=0, exclude=(), max_swap=7):
    """Retain by unconstrained rank before filling the vacancies by constrained rank."""
    selected, sectors, issuers = [], Counter(), set()
    def add(j):
        if (p.issuer[j] in issuers or sectors[p.sector[j]] >= cap or j in exclude
                or not np.isfinite(scores[j])):
            return
        selected.append(j)
        sectors[p.sector[j]] += 1
        issuers.add(p.issuer[j])
    if retain and held:
        for j in order[:retain]:
            if j in held:
                add(j)
        if len(selected) < 7-max_swap:
            for j in sorted(held, key=lambda j: (not np.isfinite(scores[j]), -scores[j], j)):
                if len(selected) >= 7-max_swap:
                    break
                add(j)
    for j in order:
        if len(selected) == 7 or not np.isfinite(scores[j]):
            break
        add(j)
    if len(selected) != 7:
        raise ValueError("Not enough eligible issuers")
    return tuple(sorted(selected))


def make_plan(p, scores, cap=2, interval="daily", phase=0, switched=False, *,
              start=None, retain=35, exclude=(), reset=(), order=None, max_swap=7):
    """Monthly/weekly phases are deliberately evaluated together. Entry is always fresh."""
    start = p.july if start is None else start
    if order is None:
        order = rank_order(scores)
    orders = p.attack.copy() if switched else {}
    held = ()
    for i in range(start, p.t):
        if not p.active(i, switched):
            held = ()
            continue
        new = not held or i in reset
        scheduled = (interval == "daily" or (interval == "monthly" and i-p.fom[i] == phase)
                     or (interval == "five" and (i-p.july) % 5 == phase))
        if not new and not scheduled:
            continue
        previous = () if new or interval != "daily" else held
        names = pick(p, order[i-1], scores[i-1], cap, previous, retain, exclude, max_swap)
        if new or names != held or interval != "daily":
            orders[i] = {j: 1/7 for j in names}
        held = names
    return orders


if __name__ == "__main__":
    from engine import run
    panel = Panel()
    sig = Signals(panel)
    for key, g in sig.ranks.items():
        n = np.isfinite(g["quiet"][panel.july-1:]).sum(axis=1)
        print(key, n.min(), n.max())
        for k, score in g.items():
            result = run(panel, make_plan(panel, score))
            print(k, result.count[panel.july:].min(), len(result.events))
