"""Explain the change, keeping the selected stock rule fixed. No additional grid search."""
from itertools import combinations

import numpy as np
import pandas as pd

from engine import Panel, run, stats
from scores import Liquid, rank_order, make_plan, pick
from grid import windows, save
from intraday_input import TIME
from execution import observations


def stale(p, liq):
    s = liq.volume_scores()
    broad = liq.volume_scores("both")
    out, avoided = [], []
    for tag, start in [("q4", p.oct), ("recent", p.nov), ("dec", p.dec)]:
        full = make_plan(p, s, start=start)
        plans = {"first_only": {start: full[start]},
                 "first_monthly": make_plan(p, s, start=start, interval="monthly"),
                 "daily": full, "current": p.control("20s", start=start)}
        for label, plan in plans.items():
            x = run(p, plan, detail=True)
            r, dd = stats(x.krw[start:])
            out.append(dict(window=tag, rule=label, krw=r, mdd=dd, usd=stats(x.usd[start:])[0],
                            entry=" ".join(p.tickers[sorted(plan[start])]), fee10=stats(x.net(.001)[start:])[0]))
        if tag == "dec":
            daily = run(p, full, detail=True)
            def pos(arr, j):
                if j >= p.n or not np.isfinite(arr[start-1, j]):
                    return None
                return 1+int((arr[start-1] > arr[start-1, j]).sum())
            for j in plans["current"][start]:
                avoided.append(dict(ticker=p.tickers[j], usd=p.cl[-1, j]/p.op[start, j]-1,
                                    source=p.roster.source.iloc[j] if j < p.n else "outside",
                                    large_rank=pos(s, j), all_rank=pos(broad, j),
                                    held_days=sum(j in a for a in daily.holdings.values())))
    save(pd.DataFrame(out), "stale")
    save(pd.DataFrame(avoided), "december")


def episodes(p, liq, tape):
    """Separate the defense sleeve from the old TIME shares' entry-night return."""
    scores = liq.volume_scores()
    uses = np.arange(p.t)
    starts = np.flatnonzero(p.off & np.r_[False, ~p.off[:-1]] & (uses >= p.july))
    entries, open_book = [], []
    for lo in starts:
        dates = np.flatnonzero((uses > lo) & ~p.off)
        end = int(dates[0]) if len(dates) else p.t
        hi = min(end+1, p.t)
        for name in ("rv63", "20s", "keep", "30l", "USMV", "RSP", "SPY", "cash"):
            model = make_plan(p, scores, switched=True) if name == "rv63" else p.control(name, True)
            plan = {i: w for i, w in model.items() if lo <= i < end}
            assert lo in plan
            if end < p.t:
                plan[end] = {}
            path = run(p, plan, detail=True)
            krw, dd = stats(path.krw[lo:hi])
            row = dict(start=p.days[lo], last=p.days[end-1], exit=p.days[end] if end < p.t else "",
                       model=name, n=end-lo, krw=krw, mdd=dd, usd=stats(path.usd[lo:hi])[0],
                       fee10=stats(path.net(.001)[lo:hi])[0], fee25=stats(path.net(.0025)[lo:hi])[0])
            if end == p.t:
                from study import trades
                from execution import replay
                open_book.extend([dict(origin="active", model=name, **r) for r in trades(p, path, lo, hi)])
                if name in ("rv63", "20s"):
                    quotes = [stats(replay(p, plan, tape, m, "cross")[0][lo:hi])[0] for m in TIME]
                    row.update(dict(zip(["q5", "q15", "q25"], quotes)))
            entries.append(row)
    save(pd.DataFrame(entries), "episodes")
    save(pd.DataFrame(open_book), "active_daily")
    # The reconstructed December list was genuinely available at the December 8 open.
    start = p.days.get_loc("2026-12-08")
    late = []
    for name in ("20s", "rv63", "keep", "30l"):
        prior = p.control("20s", start=p.nov)[p.nov]
        after = make_plan(p, scores, start=start) if name == "rv63" else p.control(name, start=start)
        timings = {"from_dec8": after, "nov_to_dec8_change": {p.nov: prior, **after},
                   "continuous": make_plan(p, scores, start=p.nov) if name == "rv63"
                   else p.control(name, start=p.nov)}
        if name == "keep":
            timings["nov_to_dec8_change"] = {p.nov: prior}
        for tag, plan in timings.items():
            path = run(p, plan)
            late.append(dict(model=name, start=tag, last4=stats(path.krw[start:])[0],
                             from_nov=stats(path.krw[p.nov:])[0] if tag != "from_dec8" else np.nan))
    save(pd.DataFrame(late), "late")


def dispersion(p, liq):
    """Rank by relative volume at each close. Observe only the following open-to-open move.

    Rank diagnostics have no industry limit or persistence. They are not the strategy.
    The last outcome stops at the last available open, not a made-up future mark.
    """
    raw, values = [], []
    for name, mask in [("large", p.large), ("mid", ~p.large)]:
        order = rank_order(np.where(liq.valid & mask, liq.rv, np.nan))
        for i in range(p.july, p.t-1):
            at = order[i-1, :np.sum(liq.valid[i-1] & mask)]
            assert len(at) >= 150
            for band, sub in [("top7", at[:7]), ("next28", at[7:35]), ("rest", at[35:]),
                              ("all", at), ("top35", at[:35])]:
                before = p.cl[i-1, sub]/p.cl[i-2, sub]-1
                actual = np.isfinite(p.op[i, sub])
                ret = np.where(actual, p.maturity[i+1, sub]/p.op[i, sub]-1, 0.)
                day = np.where(actual, p.cl[i, sub]/p.op[i, sub]-1, 0.)
                assert np.isfinite(ret).all()
                raw.append(dict(universe=name, day=p.days[i], rank_group=band, count=len(sub),
                                misses=int((~actual).sum()), mean=ret.mean(), intraday=day.mean(),
                                overnight=(ret-day).mean(), positive=(ret > 0).mean(),
                                after_down=np.mean(ret[before < 0]) if (before < 0).any() else np.nan,
                                after_up=np.mean(ret[before >= 0]) if (before >= 0).any() else np.nan))
    df = pd.DataFrame(raw)
    save(df, "rank_effect_daily")
    for tag, (lo, hi) in windows(p).items():
        # Never use a next-month open to complete a previous month's outcome.
        part = df.loc[(df.day >= p.days[lo]) & (df.day < p.days[hi-1])]
        for (pool, band), g in part.groupby(["universe", "rank_group"]):
            universe = part[(part.universe == pool) & (part.rank_group == "all")]
            excess = g["mean"].to_numpy()-universe["mean"].to_numpy()
            values.append(dict(window=tag, universe=pool, rank_group=band, n=len(g),
                               miss=g.misses.sum(), excess=excess.mean(), excess_median=np.median(excess),
                               beat=(excess > 0).sum(), **g[["mean", "intraday", "overnight", "positive",
                                                            "after_down", "after_up"]].mean().to_dict()))
    save(pd.DataFrame(values), "rank_effect")


def no_resize(p, tape, plan, start, sell, buy):
    """Research only. Retain existing shares, distribute cash only over vacancies."""
    qty, cash, val, events = {}, 1., 1., []
    ret = np.zeros(p.t)
    changes = legs = 0
    for i in range(start, p.t):
        for j, value in p.terminal.get(i, {}).items():
            if j in qty:
                cash += qty.pop(j)*value
        if i in plan:
            wanted = set(plan[i])
            for j in sorted(set(qty)-wanted):
                px = tape[i, j, sell][2] if sell else p.op[i, j]
                assert np.isfinite(px)
                cash += qty.pop(j)*px
                legs += 1
            new = sorted(wanted-set(qty))
            money = cash/len(new) if new else 0.
            for j in new:
                px = tape[i, j, buy][3] if buy else p.op[i, j]
                if not np.isfinite(px):
                    assert np.isnan(p.op[i, j])
                    events.append((p.days[i], p.tickers[j]))
                    continue
                qty[j] = money/px
                cash -= money
                legs += 1
            changes += 1
        close = cash+sum(q*p.cl[i, j] for j, q in qty.items())
        ret[i] = (close/val)*(1+p.fx_ret[i])-1
        val = close
    return ret, changes, legs, len(events)


def disrupted(p, scores, order, start, skips):
    """Skip the entire opening rebalance. The next trading day uses the latest available
    ranks and the previous actual portfolio. No catch-up at a retrospective price."""
    plan, held = {}, ()
    for i in range(start, p.t):
        if i in skips:
            continue
        picked = pick(p, order[i-1], scores[i-1], cap=2, held=held, retain=35)
        if picked != held:
            plan[i] = {j: 1/7 for j in picked}
            held = picked
    return plan


def missed_days(p, liq):
    """Operational stress only. No rule or weekday is selected from these paths."""
    s = liq.volume_scores()
    order = rank_order(s)
    wd = pd.to_datetime(p.days).dayofweek
    results = []
    for tag, start in [("h2", p.july), ("q4", p.oct), ("recent", p.nov), ("dec", p.dec)]:
        baseline = make_plan(p, s, start=start, order=order)
        assert baseline == disrupted(p, s, order, start, ())
        original = stats(run(p, baseline).krw[start:])[0]
        def test(label, dates):
            plan = disrupted(p, s, order, start, set(dates))
            assert not set(dates).intersection(plan)
            path = run(p, plan)
            krw, dd = stats(path.krw[start:])
            results.append(dict(window=tag, test=label, missed=len(dates),
                                skipped=" ".join(p.days[dates]), base=original, krw=krw, mdd=dd,
                                change=krw-original, fee10=stats(path.net(.001)[start:])[0]))
        for size in (1, 2):
            for i in range(start, p.t-size+1):
                test("once"+str(size), list(range(i, i+size)))
        for k in range(5):
            test("weekday", [i for i in range(start, p.t) if wd[i] == k])
    save(pd.DataFrame(results), "missed_days")


def cases(p, liq, tape):
    s = liq.volume_scores()
    outcomes, legs = [], []
    for tag, start in [("h2", p.july), ("q4", p.oct), ("recent", p.nov), ("dec", p.dec)]:
        plan = make_plan(p, s, start=start)
        ref = run(p, plan, detail=True)
        trades = 0
        for i, target in plan.items():
            previous = set(ref.holdings.get(i-1, {}))-set(p.terminal.get(i, {}))
            trades += len(previous | set(ref.holdings[i]))
        for k, timings in [("open", [(0, 0)]), ("simultaneous", [(i, i) for i in TIME]),
                           ("sequential", list(combinations(TIME, 2)))]:
            for a, b in timings:
                r, changes, count, gaps = no_resize(p, tape, plan, start, a, b)
                krw, dd = stats(r[start:])
                outcomes.append(dict(window=tag, case=k, sell=a, buy=b, krw=krw, mdd=dd,
                                     rebalances=changes, trades=count, equalize_legs=trades, missed=gaps))
        for i in range(start, p.t):
            prev = ref.holdings.get(i-1, {})
            held = ref.holdings[i]
            adds = set(held)-set(prev)
            # Link at the daily wealth level. Exiting names earn only the overnight change.
            r = ref.attribution[i]
            day = sum(w*(1+ref.usd[i])*(1-p.op[i, j]/p.cl[i, j]) for j, w in held.items())
            first = sum(r[j] for j in adds)
            legs.append(dict(window=tag, day=p.days[i], usd=ref.usd[i],
                             overnight=ref.usd[i]-day, intraday=day, new_intraday=first,
                             old_intraday=day-first, enters=len(adds), leaves=len(set(prev)-set(held)),
                             slots=len(held), adjustments=len(held)-len(adds) if i in plan else 0))
    save(pd.DataFrame(outcomes), "retained")
    save(pd.DataFrame(legs), "legs")


if __name__ == "__main__":
    p = Panel()
    liq = Liquid(p)
    stale(p, liq)
    dispersion(p, liq)
    tape, _ = observations(p)
    cases(p, liq, tape)
    episodes(p, liq, tape)
    missed_days(p, liq)
