"""Dated feature tests, portfolio constraints, independent selection and return checks."""

from __future__ import annotations

from collections import Counter
from copy import copy
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import history as h
import largecap as c
import grid20 as g
import focus20 as f
import tape
import cutoff20
import starts20
from verify import close


def no_future(p, s, raw, cut):
    """Perturb every later price, including the next opening print, and every later bar."""
    clone = copy(p)
    for item in ("op", "cl", "vol", "raw", "dollars"):
        v = getattr(p, item).copy()
        v[cut + 1 :, :] = np.nan
        setattr(clone, item, v)
    altered = {}
    for k, z in raw.items():
        altered[k] = z.copy()
        altered[k].iloc[cut + 1 :] = np.nan
    other = c.Research(clone, altered)
    for k in c.ALL:
        for i in range(p.july - 1, cut + 1):
            assert other.orders[k][i] == s.orders[k][i], (i, k)
        for r in c.RULES:
            a = c.Spec(k, r, 7)
            assert other.plan(a, stop=cut + 2) == s.plan(a, stop=cut + 2)
    return len(c.ALL) * (cut + 2 - p.july)


def features(p, s, raw, dates=None):
    """Rebuild central tape and price ranks at single historical cutoffs.

    Use unadjusted records, direct windows, and an independent least-squares fit.
    No operation needs a later price or an adjusted future share count.
    """
    splits = pd.read_csv(h.B / "actions.csv").query("event=='split'")
    checked = 0
    if dates is None:
        dates = range(p.july - 1, p.t - 1)
    for i in dates:
        idx = np.flatnonzero(s.x.valid[i] & p.large)
        j = i - 20

        def take(field):
            return raw[field].to_numpy()[j : i + 1, idx].copy()

        def ordered(value, decimals=11):
            score = np.round(value, decimals)
            score[~np.isfinite(score)] = -np.inf
            return np.argsort(-score, kind="stable")

        def rel(x):
            return x[-1] / x[:-1].mean(axis=0)

        def pct(value):
            return rankdata(np.round(value, 11)) / len(value)

        def test(key, value, decimals=11):
            nonlocal checked
            ids = idx[ordered(value, decimals)]
            assert ids.tolist() == s.orders[key][i], (p.days[i], key)
            checked += 1

        shares = np.ones((21, len(idx)))
        for action in splits.itertuples():
            pos = p.days.get_loc(action.day) - j
            if 0 < pos <= 20:
                shares[:pos, idx == p.id[action.ticker]] *= action.factor
        late = take("late")
        late[take("late_n") == 0] = np.nan
        a = rel(shares * late)
        k = rel(take("prints") / take("slots"))
        v = p.vol[i - 63 : i + 1, idx]
        rv = rel(v)
        test("late", a)
        test("prints", k)
        test("regular", rel(take("regular") * shares / take("slots")))
        test("money", rel(take("regular") * take("vw") / take("slots")))
        votes = np.zeros(len(idx))
        for arr in (rv, k, a):
            votes[ordered(arr)] += 1 / np.arange(8, 8 + len(idx))
        test("confirm", votes, 12)
        px = p.cl[i - 60 : i + 1]
        ret = px[1:] / px[:-1] - 1
        y = ret[:, idx]
        spy = ret[:, p.id["SPY"]]
        q = ret[:, p.id["QQQ"]]
        down = (y - q[:, None])[q < 0].sum(axis=0)
        loss = -(np.minimum(y[spy < 0], 0) ** 2).sum(axis=0)
        test("down", down)
        test("protect", loss)
        design = np.column_stack((np.ones(len(spy)), spy))
        coef = np.linalg.lstsq(design[:40], y[:40], rcond=None)[0]
        resid = y - design @ coef
        signal = resid[-20:].sum(axis=0) / np.std(resid[:40], axis=0, ddof=1)
        test("balance", pct(down) + pct(loss) + pct(signal))
        test("night", np.log(p.op[i - 19 : i + 1, idx] / p.cl[i - 20 : i, idx]).sum(axis=0))
        test("closing", np.log1p(take("last_r")[1:]).sum(axis=0))
    return checked


def allocations(s, stop=None):
    p = s.p
    n = 0
    for a in c.designs():
        plan = s.plan(a, stop=stop)
        held = set()
        for i in range(p.july, stop or p.t):
            rank = s.ranks[a.signal, i - 1]
            trigger, remain, miss = a.limits
            change = sum(rank.get(j, 10**6) > trigger for j in held) >= miss
            keep = {j for j in held if j in rank and (not change or rank[j] <= remain)}
            # A discarded incumbent may be the first feasible name again if
            # the higher ranks are concentrated in sectors already at the cap.
            rebuilt = keep.copy()
            if len(rebuilt) < a.n:
                used = {s.issuer[j] for j in rebuilt}
                occupied = Counter(s.sector[j] for j in rebuilt)
                for j in rank:
                    if s.issuer[j] not in used and occupied[s.sector[j]] < a.cap:
                        rebuilt.add(j)
                        used.add(s.issuer[j])
                        occupied[s.sector[j]] += 1
                        if len(rebuilt) == a.n:
                            break
            if i not in plan:
                assert rebuilt == held
                continue
            w = plan[i]
            assert rebuilt == set(w)
            assert set(w) != held and len(w) == a.n and keep <= w.keys()
            held = set(w)
            assert held <= rank.keys() and len({s.issuer[j] for j in held}) == a.n
            assert max(Counter(s.sector[j] for j in held).values()) <= a.cap
            assert 0 < min(w.values()) and max(w.values()) <= 0.25 + 1e-10
            assert abs(sum(w.values()) - 1) < 1e-9
            by_sector = Counter()
            for j, weight in w.items():
                by_sector[s.sector[j]] += weight
            assert max(by_sector.values()) <= 0.5 + 1e-10
            if a.rule == "B":
                close(list(w.values()), 1 / a.n)
            else:
                bound = min(0.25, 0.5 / a.cap)
                risk = s.x.risk[i - 1]
                # Free normalized weights share one multiplier. Bound weights must bind.
                free = [risk[j] * x for j, x in w.items() if x < bound - 1e-10]
                if free:
                    check = max(abs(x - min(bound, free[0] / risk[j])) for j, x in w.items())
                    assert check < 1e-9
            n += 1
    return n


def nav_checks(p):
    totals = h.read("grid_open").set_index(["period", "name"]).sort_index()
    m = 0
    spans = g.sw.scenarios(p)
    for src, first in (("daily", None), ("fresh11", p.nov), ("fresh12", p.dec)):
        x = h.read(src).set_index("day")
        start = first or p.july
        assert list(x.index) == list(p.days[start:])
        assert x.shape[1] == 1968
        for key, (lo, hi) in spans[first].items():
            q = x.iloc[lo - start : hi - start]
            t = totals.loc[key].loc[q.columns]
            nav = (1 + q.to_numpy()).cumprod(axis=0)
            dd = (nav / np.maximum(1, np.maximum.accumulate(nav, axis=0)) - 1).min(axis=0)
            close(nav[-1] - 1, t.ret)
            close(dd, t.dd)
            m += 2 * len(t)
    return m


def picks_check():
    training = h.read("training")
    gates = h.read("gate_open")
    count = 0
    for gen in (20, 21):
        selected = g.info(gen)
        data = gates.query("generation==@gen and control=='main'").copy()
        for k in g.sw.FITS:
            z = data[["name", "signal", "rule", "n"]].merge(training[training.fit == k], on="name")
            z = z.sort_values(["signal", "rule", "n"])
            z["check"] = z.groupby(["signal", "rule"]).score.transform(
                lambda a: a.rolling(3, center=True).min()
            )
            z = z[z.n.between(5, 16)].copy()
            best = (
                z.assign(check=z.check.round(11), turn=z.turn.round(10))
                .sort_values(
                    ["check", "trades", "turn", "name"], ascending=[False, True, True, True]
                )
                .iloc[0]
            )
            assert best["name"] == selected[k]["name"] and len(z) == selected[k]["eligible"]
            count += 1
        for role, col in (("single", "floor"), ("stable", "near"), ("peak", "new11_ret")):
            best = (
                data.dropna(subset=[col])
                .sort_values(
                    [col, "new11_trades", "new11_turn", "name"], ascending=[False, True, True, True]
                )
                .iloc[0]
            )
            assert best["name"] == selected[role]["name"]
            count += 1
    return count


def follow_check(p):
    z = h.read("focus")
    checked = f.history_check(z)
    cases = {a.name for a in f.shortlist()}
    for mode in f.MODES:
        tab = h.read("grid_" + mode)
        checked += g.prior_check(tab, mode)
        new = z[
            z.group.isin(["carry", "fresh11", "fresh12"]) & z.name.isin(cases) & (z.method == mode)
        ]
        joined = tab.merge(new, on=["name", "period"], suffixes=["", "_f"], validate="one_to_one")
        assert len(joined) == len(cases) * 9
        for k in (
            "ret",
            "dd",
            "turn",
            "trades",
            "usd",
            "low",
            "fee10",
            "fee25",
            "cancelled",
            "missed",
        ):
            close(joined[k], joined[k + "_f"])
            checked += len(joined)
    curve = h.read("curves")
    for (grp, nm), tr in curve.groupby(["group", "name"]):
        window = z[(z.group == grp) & (z.name == nm)]
        for r in window.itertuples():
            selected = tr[tr.day.between(r.first, r.last)]
            cols = ["m5", "m15", "m25"] if r.method == "quote" else [r.method]
            assert len(selected) == r.n
            close((1 + selected[cols]).prod().mean() - 1, r.ret)
            checked += 1
    starts = h.read("starts")
    for month, key in ((p.nov, "new11"), (p.dec, "new12")):
        sample = starts[(starts["first"] == p.days[month]) & (starts.width == 0)]
        match = sample.merge(z[z.period == key], on=["name", "method"], validate="one_to_one")
        assert len(match) == 2 * len(cases)
        close(match.ret_x, match.ret_y)
        checked += len(match)
    return checked


def coverage(p):
    info = {}
    active = np.isfinite(p.op[p.july :, : p.n]) & p.large
    for m in h.T.CLOCKS:
        observed, absent = 0, 0
        blanks = []
        for i in range(p.july, p.t):
            for j in np.flatnonzero(active[i - p.july]):
                if j in p.quotes[m][i]:
                    bid, ask = p.quotes[m][i][j]
                    assert 0 < bid <= ask and (i, j) not in p.blank[m]
                    observed += 1
                else:
                    assert (i, j) in p.blank[m]
                    absent += 1
                    blanks.append([p.days[i], p.tickers[j]])
        assert observed + absent == int(active.sum())
        info[str(m)] = dict(observed=observed, absent=absent, missing=blanks)
    return info


def run():
    p = h.market()
    cutoff20.verify()
    tape.check(p)
    raw = c.matrix(p)
    s = c.Research(p, raw)
    checks = dict(input_hash=p.generation20, quotes=coverage(p))
    checks["prior_only"] = sum(no_future(p, s, raw, i) for i in (p.oct - 1, p.nov - 1, p.dec - 1))
    checks["independent_feature_rows"] = features(p, s, raw)
    checks["allocation_dates"] = allocations(s)
    checks["compound_metrics"] = nav_checks(p)
    checks["selections"] = picks_check()
    checks["control_and_replay"] = follow_check(p)
    checks["all_starts"] = starts20.verify(p)
    for n in (20, 21):
        result = json.loads((h.TARGET / f"bias{n}.json").read_bytes())
        assert result["this"]["days"] == 115 and 0 <= result["this"]["pbo"] <= 1
    h.dump("checks", checks)
    print({k: v for k, v in checks.items() if k != "quotes"}, flush=True)


if __name__ == "__main__":
    run()
