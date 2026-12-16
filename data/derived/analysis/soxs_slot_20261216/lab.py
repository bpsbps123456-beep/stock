"""SOXS five-indicator stop replay. Run from the repository with py -B .../lab.py."""

from collections import defaultdict, deque
from copy import copy
from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np
import pandas as pd

from sealed import HERE, base, astra, full, lock, LAST, END, MIN, B
from slot_signals import archive, expanded
from study_atr import JUL, OCT, DEC, MONTHS, ET, RULES, WIDTH, kst, book, numbers, tradable
from compare import changed, path_stats

MAIN = ("base", "slot", "k15", "k30", "flip")
CASES = {"main": 1, "lag0": 0, "lag5": 5, "regular": 1}
EXTRA = ("wide", "double")
PERIODS = {
    "Q3": (JUL, OCT),
    "Q4": (OCT, LAST),
    "Dec": (DEC, LAST),
    "Oct": (OCT, MONTHS[4]),
    "Nov": (MONTHS[4], DEC),
    "prior": (OCT, END),
    "tail": (END, LAST),
    "H2": (JUL, LAST),
}
FORWARD = ("fixed", "rolling")


def menu(r):
    return MAIN + (EXTRA if r in WIDTH else ())


def save(name, rows):
    content = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n", float_format="%.13g").encode()
    assert len(content) < 10_000_000
    (HERE / (name + ".csv")).write_bytes(content)


def volatility(m):
    n = base.volatility(m)
    z = astra.mk.chart(m)
    rank = astra.ranks(z)
    times = z.index.to_numpy()
    # Rebuild the 20-slot Pine buffer without rolling ranks. Read before inserting.
    prev = defaultdict(lambda: deque(maxlen=20))
    clock = pd.DatetimeIndex(times, tz="UTC").tz_convert(ET)
    pct = np.full(len(times), np.nan)
    for i, (local, f) in enumerate(zip(clock, z.atr / z.close)):
        if not np.isfinite(f):
            continue
        buf = prev[local.hour * 60 + local.minute]
        if len(buf) == 20:
            pct[i] = sum(old <= f for old in buf) / 20
        buf.append(f)
    ix = times >= JUL
    np.testing.assert_array_equal(pct[ix], rank.slot.to_numpy()[ix])
    np.testing.assert_array_equal(1.5 + 1.5 * (pct[ix] >= 0.5), astra.multipliers(rank)["slot_half"][ix])
    which = times.searchsorted(m.t, "right") - 1
    valid = m.t >= JUL
    np.testing.assert_array_equal(m.atime[valid], times[which[valid]])
    np.testing.assert_allclose(m.atr[valid], z.atr.to_numpy()[which[valid]], atol=1e-12, rtol=0)
    m.rank = pct[which]
    m.factor = np.where(m.rank >= 0.5, 2.0, 1.0)
    return dict(
        minutes=int(valid.sum()),
        bars=int(ix.sum()),
        atr_crosschecks=n,
        missing_rank_minutes=int((~np.isfinite(m.rank[valid])).sum()),
    )


def orders(m, rows, lag):
    pools = {r: [] for r in RULES}
    for no, (r, plan, expires) in enumerate(rows):
        if not tradable(plan):
            continue
        i = m.first_open(plan + lag * MIN)
        if i < 0 or not tradable(m.t[i]) or m.t[i] >= expires:
            continue
        t = m.t[i]
        if r == "gap":
            until = m.opens[m.opens.searchsorted(t)] + 15 * MIN
            # A revised chart may stop before the scheduled 09:45 liquidation.
            assert expires <= until
        else:
            until = m.closes[m.closes.searchsorted(t, "right") + int(r != "day")]
        assert m.atime[i] <= t and plan <= t < until and m.atr[i] > 0
        pools[r].append(base.Signal(no, r, int(plan), i, int(until)))
    return pools


def one(m, s, policy, case):
    high = m.rank[s.i] >= 0.5
    if policy in ("base", "wide", "double"):
        mode = {"base": "base", "wide": "wider", "double": "scale"}[policy] if high else "base"
        x = base.simulate(m, s, mode, case)
    else:
        k = {"k15": 1.5, "k30": 3, "slot": 3 if high else 1.5, "flip": 1.5 if high else 3}[policy]
        width = k * m.atr[s.i] / m.o[s.i]
        x = base.simulate(m, s, "percent", case, common=width)
        assert abs(width - x.initial) < 1e-12 and x.changes == 0
    return replace(x, policy=policy)


def history():
    m = base.prior.tape("SOXS")
    base.volatility(m)
    old = base.orders(m)
    assert old == orders(m, archive(), 1)
    pools = {
        (r, case, "base"): [base.simulate(m, s, "base", case) for s in old[r]]
        for r in RULES
        for case in ("main", "regular")
    }
    return base.match(pools)


def candidates(m, rows):
    out = {}
    for case, lag in CASES.items():
        arr = orders(m, rows, lag)
        for r in RULES:
            for p in menu(r):
                cost = "regular" if case == "regular" else "main"
                out[r, case, p] = [one(m, s, p, cost) for s in arr[r]]
    return out


def prepare():
    checks = {"hash": lock(), "original": history()}
    m = full("SOXS")
    checks["volatility"] = volatility(m)
    with patch.object(base, "END", LAST):
        rows, checks["chart"] = expanded(m)
        pools = candidates(m, rows)
    prior = base.read(B / "results.csv").query("window=='Q4' and case=='main'")
    for r in RULES:
        for policy, p0 in (("base", "base"), ("k30", "entry")):
            test = numbers(book(pools[r, "main", policy], OCT, END), m, OCT, END)
            row = prior.query("rule==@r and policy==@p0").iloc[0]
            for key in ("cum", "mdd", "n", "pending", "cost10", "cost25"):
                np.testing.assert_allclose(test[key], row[key], atol=1e-10, rtol=0)
        print(
            r,
            [
                (p, round(100 * numbers(book(pools[r, "main", p], OCT, LAST), m, OCT, LAST)["cum"], 2))
                for p in menu(r)
            ],
            flush=True,
        )
    return m, pools, checks


def cutoff_audit(m, history):
    """Rerun the original alert overlay after deleting every subsequent minute and exit."""
    records = 0
    for end in (OCT, MONTHS[4], DEC):
        tape = copy(m)
        n = int(m.t.searchsorted(end))
        tape.n = n
        for name, val in vars(m).items():
            if isinstance(val, np.ndarray) and len(val) == m.n:
                setattr(tape, name, val[:n])
        tape.available = m.available[m.available < n]
        tape.dates = m.dates[m.dates <= end]
        volatility(tape)
        ix = tape.t >= JUL
        np.testing.assert_array_equal(tape.rank[ix], m.rank[:n][ix])
        np.testing.assert_array_equal(tape.atr[ix], m.atr[:n][ix])
        rows = [(r, t, e if e <= end else base.INF) for r, t, e in archive() if t < end]
        signals = orders(tape, rows, 1)
        with patch.object(base, "END", end):
            for saved in history:
                if saved["asof_kst"] != kst(end):
                    continue
                start = pd.Timestamp(saved["from_kst"], tz="Asia/Seoul").value
                r, p = saved["rule"], saved["policy"]

                def replay(mode):
                    return book([one(tape, s, mode, "main") for s in signals[r]], start, end)

                ref, trial = replay("base"), replay(p)
                v = numbers(trial, tape, start, end)
                assert changed(ref, trial, tape, end) == saved["changed"]
                for key in ("cum", "mdd", "n", "pending"):
                    np.testing.assert_allclose(saved[key], v[key], atol=1e-11, rtol=0)
                records += 1
    assert records == len(history) == 64
    return records


def train(m, pools):
    history = []
    choices = {}

    def select(r, a, b):
        old = book(pools[r, "main", "base"], a, b)
        ref = numbers(old, m, a, b)
        top, winner = ref["cum"], "base"
        for p in ("base", "slot", *(EXTRA if r in WIDTH else ())):
            trial = book(pools[r, "main", p], a, b)
            v = numbers(trial, m, a, b)
            different = changed(old, trial, m, b)
            ok = different >= 5 and v["mdd"] >= ref["mdd"] - 1e-11 and v["cum"] > ref["cum"] + 1e-11
            if ok and v["cum"] > top + 1e-11:
                winner, top = p, v["cum"]
            history.append(
                dict(
                    rule=r,
                    from_kst=kst(a),
                    asof_kst=kst(b),
                    policy=p,
                    changed=different,
                    eligible=ok or p == "base",
                    **v,
                )
            )
        return winner

    bounds = [*MONTHS[:-1], LAST]
    for r in RULES:
        fixed = select(r, JUL, OCT)
        rolling = [select(r, bounds[i - 2], bounds[i]) for i in range(3, 6)]
        pools[r, "main", "fixed"] = pools[r, "main", fixed]
        pools[r, "main", "rolling"] = [
            x
            for i, p in enumerate(rolling, 3)
            for x in pools[r, "main", p]
            if bounds[i] <= x.plan < bounds[i + 1]
        ]
        choices[r] = dict(fixed=fixed, rolling=rolling)
    save("training", history)
    print("forward", choices)
    return choices, cutoff_audit(m, history)


def path(m, trades, start, end):
    # Continuous clock across the ET weekend and the November clock change.
    t = np.arange(start, end + MIN, MIN)
    value = np.ones(len(t))
    cash, prev = 1.0, 0
    for x in trades:
        i, j = (x.entry - start) // MIN, (min(x.exit, end) - start) // MIN
        assert prev <= i < j
        value[prev : i + 1] = cash
        value[i + 1 : j] = cash * m.mark(t[i + 1 : j]) / x.paid
        cash *= 1 + x.ret(m, end)
        prev = j
    value[prev:] = cash
    return value


def details(x, m, cut):
    i = int(m.t.searchsorted(x.entry))
    done = x.exit <= cut
    at = int(m.atime[i])
    return dict(
        id=x.id,
        plan_kst=kst(x.plan),
        entry_kst=kst(x.entry),
        atr_kst=kst(at),
        slot_et=pd.Timestamp(at, tz="UTC").tz_convert(ET).strftime("%H:%M"),
        rank=m.rank[i],
        high=bool(m.rank[i] >= 0.5),
        atr=m.atr[i],
        paid=x.paid,
        width=x.initial,
        initial_stop=x.paid * (1 - x.initial),
        last_width=x.final if done or cut == LAST else np.nan,
        exit_kst=kst(x.exit) if done else "",
        price=x.sold if done else m.mark(cut),
        reason=x.why if done else "open",
        ret=x.ret(m, cut),
        actual_policy=x.policy,
        outside=bool(done and x.afterhours),
        tie=bool(done and x.tie),
    )


def pairing(m, old, new, end, rule, p, window):
    rows = []
    ref = {t.id: t for t in old}
    alt = {t.id: t for t in new}
    for key in sorted(ref.keys() | alt.keys()):
        x, y = ref.get(key), alt.get(key)
        deal = x or y
        i = m.t.searchsorted(deal.entry)
        row = dict(
            window=window,
            rule=rule,
            policy=p,
            id=key,
            entry_kst=kst(deal.entry),
            paid=deal.paid,
            rank=m.rank[i],
            atr=m.atr[i],
            atr_kst=kst(int(m.atime[i])),
            high=bool(m.rank[i] >= 0.5),
        )
        if x and y:
            assert x.paid == y.paid and x.entry == y.entry
            a, b = x.ret(m, end), y.ret(m, end)
            condition = (
                "rescued"
                if a < 0 < b
                else "lost_win"
                if b < 0 < a
                else "better"
                if b - a > 1e-10
                else "worse"
                if a - b > 1e-10
                else "even"
            )
            row["diff"] = b - a
        else:
            condition = "skipped" if x else "added"
        for side, t in [("old", x), ("new", y)]:
            if t:
                row[side + "_ret"] = t.ret(m, end)
                row[side + "_exit"] = kst(t.exit) if t.exit <= end else ""
                row[side + "_reason"] = t.why if t.exit <= end else "open"
                row[side + "_width"] = t.initial
        rows.append(dict(row, result=condition))
    return rows


def study(m, pools):
    stats, ledger, paired = [], [], []
    panels = {}
    dayrows = []
    cal = base.read(base.AST / "xnys.csv").iloc[:, 0]
    for win, (a, b) in PERIODS.items():
        dates = [d for d in cal if a < pd.Timestamp(d + " 20:00", tz=ET).value <= b]
        ticks = np.array([pd.Timestamp(d + " 20:00", tz=ET).value for d in dates])
        ix = (ticks - a) // MIN
        daily = {}
        for (r, case, p), pool in pools.items():
            if case != "main" and win not in ("Q4", "Dec", "Q3"):
                continue
            if p in FORWARD and a < OCT:
                continue
            deals = book(pool, a, b)
            v = numbers(deals, m, a, b)
            ref = book(pools[r, case, "base"], a, b)
            row = dict(
                rule=r,
                case=case,
                policy=p,
                window=win,
                changes=changed(ref, deals, m, b),
                stops=sum(x.why == "stop" and x.exit <= b for x in deals),
                targets=sum(x.why == "target" and x.exit <= b for x in deals),
                high=sum(m.rank[m.t.searchsorted(x.entry)] >= 0.5 for x in deals),
                **v,
            )
            old = numbers(ref, m, a, b)
            row["delta"] = v["cum"] - old["cum"]
            row["delta_mdd"] = v["mdd"] - old["mdd"]
            if win in ("Q4", "Q3", "Dec"):
                curve = path(m, deals, a, b)
                assert np.isclose(curve[-1] - 1, v["cum"], atol=1e-10)
                np.testing.assert_allclose(
                    (curve / np.maximum.accumulate(curve)).min() - 1, v["mdd"], atol=1e-10
                )
                nav = curve[ix]
                if ticks[-1] < b:
                    nav[-1] = curve[-1]
                returns = nav / np.r_[1.0, nav[:-1]] - 1
                key = f"{r}_{case}_{p}"
                daily[key] = returns
                row.update(path_stats(returns, dates, daily[f"{r}_{case}_base"]))
                if case == "main":
                    for x in deals:
                        ledger.append(dict(rule=r, policy=p, window=win, **details(x, m, b)))
                    if p != "base":
                        paired.extend(pairing(m, ref, deals, b, r, p, win))
                    dayrows.extend(
                        dict(rule=r, policy=p, case=case, window=win, day=d, nav=y)
                        for d, y in zip(dates, nav)
                    )
            stats.append(row)
        if win in ("Q4", "Q3"):
            panels[win] = pd.DataFrame(daily, index=dates)
    save("results", stats)
    save("ledger", ledger)
    save("paired", paired)
    return panels, dayrows


def diagnostics(panels):
    core = [f"{r}_main_{p}" for r in RULES for p in menu(r)]
    all_cases = [f"{r}_{case}_{p}" for case in CASES for r in RULES for p in menu(r)]
    assert (len(core), len(all_cases)) == (31, 124)
    info = {}
    for win, panel in panels.items():
        assert np.isfinite(panel.values).all()
        for name, keys in (("main", core), ("stress", all_cases)):
            frame = panel[keys]
            i = int(np.argmax((frame + 1).prod().values))
            desc = base.overfit.report_line(frame, chosen=i, generation=22)
            info[win + "_" + name] = dict(
                line=desc,
                best=keys[i],
                days=len(frame),
                distinct=len(frame.T.round(10).drop_duplicates()),
                return_pbo=base.overfit.cscv_pbo(frame, metric="return"),
            )
            print(win, name, desc)
    save("daily", pd.concat(panels, names=["window", "date"]).reset_index())
    return info


def run():
    m, pools, checks = prepare()
    checks["selection"], checks["truncated_training_rows"] = train(m, pools)
    panels, dayrows = study(m, pools)
    checks["overfit"] = diagnostics(panels)
    import slot_stress as stress

    checks["post"] = stress.run(m, pools, panels, orders, one, path, save, PERIODS, dayrows)
    save("paths", dayrows)
    (HERE / "checks.json").write_bytes(
        (
            json.dumps(checks, ensure_ascii=False, indent=2, default=lambda v: v.item(), allow_nan=False)
            + "\n"
        ).encode()
    )


if __name__ == "__main__":
    run()
