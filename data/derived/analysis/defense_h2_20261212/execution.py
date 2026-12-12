"""Minute-price and two-sided quote comparison, within the user's trading hours."""

import numpy as np
import pandas as pd

from engine import HERE, Panel, run, stats
from intraday_input import TIME, LOCK, books, replacements
from intraday_extra import EXTRA
from grid import save, windows
from gbrc import manifest


def observations(p):
    locks = [manifest.sha12(manifest.verify(f)) for f in [LOCK, EXTRA]]
    frame = pd.read_csv(HERE/"intraday.csv")
    extra = pd.read_csv(HERE/"delayed.csv")
    frame = frame.merge(extra, on=["day", "ticker", "delay"], how="left", validate="one_to_one")
    assert len(extra) == (frame.price.isna() | frame.bid.isna()).sum()
    frame["late_trade"] = frame.price.isna() & frame.later.notna()
    frame["late_quote"] = frame.bid.isna() & frame.b.notna()
    for k, fill in [("price", "later"), ("bid", "b"), ("ask", "a"), ("lag_s", "wait")]:
        frame[k] = frame[k].fillna(frame[fill])
    assert frame.lag_s.dropna().between(0, 300, inclusive="left").all()
    assert frame.trade_lag.dropna().between(0, 300, inclusive="left").all()
    tape = {}
    for r in frame.itertuples():
        i, j = p.days.get_loc(r.day), p.id[r.ticker]
        scale = p.cl[i, j]/p.raw[i, j]
        if not np.isfinite(scale):
            assert np.isnan(r.price)
            scale = 1
        if np.isfinite(r.bid):
            assert r.ask >= r.bid > 0
        tape[i, j, r.delay] = (r.opened, r.price*scale, r.bid*scale, r.ask*scale,
                                r.late_trade, r.late_quote, r.lag_s)
    return tape, locks


def cross(holding, cash, target, prices):
    """Solve for post-spread wealth with no external funding and no short position."""
    names = sorted(prices)
    shares = np.array([holding.get(j, 0.) for j in names])
    weights = np.array([target.get(j, 0.) for j in names])
    mid = np.array([(prices[j][0]+prices[j][1])/2 for j in names])
    half = np.array([(prices[j][1]-prices[j][0])/2 for j in names])
    assert (mid > 0).all() and (half >= 0).all() and (half < mid).all()
    net = gross = cash + (shares*mid).sum()
    for _ in range(50):
        new = weights*net/mid
        cost = (np.abs(new-shares)*half).sum()
        if abs(net-(gross-cost)) <= 1e-13*gross:
            break
        net = gross-cost
    else:
        raise ArithmeticError("Nonconvergent spread")
    money = cash-np.dot(new-shares, np.where(new > shares, mid+half, mid-half))
    assert abs(money-net*(1-weights.sum())) < 1e-10*gross
    assert net > 0 and money >= -1e-10*gross
    return {j: q for j, q in zip(names, new) if q}, money, cost/gross


def replay(p, plan, tape, delay, method, backup=None):
    cash, shares = 1., {}
    wealth = np.ones(p.t)
    cost = np.zeros(p.t)
    log = []
    for i in range(min(plan), p.t):
        for j, value in p.terminal.get(i, {}).items():
            if j in shares:
                cash += shares.pop(j)*value
        if i in plan:
            wanted = dict(plan[i])
            if backup is not None and i >= p.july:
                # What could be observed by 09:35? No eligible prints in the first five minutes.
                no_open = {j for j in wanted if not tape[i, j, 5][0]}
                if no_open:
                    s, order = backup
                    filled = replacements(p, s, order, i, wanted, no_open)
                    for j in no_open:
                        log.append((i, j, "replace"))
                    for j in set(filled)-set(wanted):
                        log.append((i, j, "substitute"))
                    wanted = {j: 1/7 for j in filled}
            prices = {}
            for j in sorted(set(wanted) | set(shares)):
                if i < p.july or not delay:
                    a = b = p.op[i, j]
                else:
                    opened, trade, b, a, trade_late, quote_late, lag = tape[i, j, delay]
                    if method == "trade":
                        if trade_late:
                            log.append((i, j, "trade_late"))
                        if not np.isfinite(trade) and np.isfinite(b):
                            log.append((i, j, "mid_for_no_print"))
                            trade = (b+a)/2
                        a = b = trade
                    else:
                        if quote_late:
                            log.append((i, j, "quote_late"))
                        if np.isfinite(trade) and not np.isfinite(b):
                            raise ValueError(("Missing live quote", p.days[i], p.tickers[j], delay))
                        if method == "mid":
                            a = b = (a+b)/2
                if not np.isfinite(a):
                    assert j not in shares, (p.days[i], p.tickers[j])
                    log.append((i, j, "miss"))
                    wanted.pop(j, None)
                    continue
                prices[j] = (b, a)
            shares, cash, cost[i] = cross(shares, cash, wanted, prices)
        wealth[i] = cash + sum(q*p.cl[i, j] for j, q in shares.items())
        assert np.isfinite(wealth[i]) and wealth[i] > 0
    usd = wealth/np.r_[1., wealth[:-1]]-1
    return (1+usd)*(1+p.fx_ret)-1, cost, log


def evaluate(p, tape, locks):
    plans, s, order = books(p)
    plans.update({f"old_{tag}": p.control("20s", start=start)
                  for tag, start in [("q4", p.oct), ("recent", p.nov), ("dec", p.dec)]})
    out, details, series = [], [], []
    for name, plan in plans.items():
        at = max(p.july, min(plan))
        ref = run(p, plan)
        baseline, _, _ = replay(p, plan, tape, 0, "trade")
        np.testing.assert_allclose(ref.krw, baseline, atol=1e-11, rtol=0)
        methods = ["trade", "mid", "cross"]
        if name in ("h2", "q4", "recent", "dec"):
            methods += ["replacement"]
        for method in methods:
            for minute in TIME:
                rep = (s, order) if method == "replacement" else None
                ret, costs, events = replay(p, plan, tape, minute, method, rep)
                details.extend(dict(case=name, method=method, delay=minute, day=p.days[i],
                                    ticker=p.tickers[j], event=ev) for i, j, ev in events)
                if name in ("old_recent", "recent", "desk", "old_desk") and method in ("cross", "trade"):
                    series.extend(dict(case=name, method=method, delay=minute, day=p.days[i],
                                       krw=ret[i], half_spread=costs[i]) for i in range(at, p.t))
                for tag, (lo, hi) in windows(p).items():
                    if lo < at:
                        continue
                    r, dd = stats(ret[lo:hi])
                    out.append(dict(case=name, method=method, delay=minute, window=tag,
                                    opened=stats(ref.krw[lo:hi])[0], krw=r, mdd=dd,
                                    spread_sum=costs[lo:hi].sum(),
                                    gaps=sum(lo <= i < hi for i, _, ev in events if ev.endswith("late")),
                                    proxies=sum(lo <= i < hi and ev == "mid_for_no_print" for i, _, ev in events),
                                    missing=sum(lo <= i < hi and ev == "miss" for i, _, ev in events)))
    frame = pd.DataFrame(out)
    save(frame, "execution")
    save(pd.DataFrame(details), "execution_events")
    save(pd.DataFrame(series), "execution_daily")
    print(locks)
    print(frame.loc[frame.case.eq("recent") & frame.window.eq("recent")].round(4).to_string(index=False))


if __name__ == "__main__":
    p = Panel()
    evaluate(p, *observations(p))
