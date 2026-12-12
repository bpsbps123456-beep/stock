"""신호가 없던 같은 달 같은 시각의 대조 사건. 사후 진단으로만 쓴다."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from sources import ET, END, JUL, INF, RULES, WINDOWS, tradable
from replay import resolve, book
from outputs import write


def location(t, m):
    ts = pd.Timestamp(t, tz="UTC").tz_convert(ET)
    day = ts.date() + pd.Timedelta(days=int(ts.hour >= 20))
    minute = ts.hour * 60 + ts.minute
    session = (
        "reg"
        if m.rth_at(t)
        else "night"
        if minute < 240 or minute >= 1200
        else "pre"
        if minute < 570
        else "aft"
    )
    return day, minute, session


def premise(x, t):
    j = x.dates.searchsorted(t, "left") - 1
    return bool(x.daily[j] < x.ema[j])


def deadline(m, r, t):
    i = m.closes.searchsorted(t, "right")
    return int(m.closes[i + int(r not in ("day", "gap"))])


def fake(m, rule, plan, when, j):
    if rule == "gap":
        exit_t = pd.Timestamp(when, tz="UTC").tz_convert(ET).replace(hour=9, minute=45).value
    else:
        exit_t = INF
    row = SimpleNamespace(id=-1, rule=rule, entry=plan, exit=exit_t)
    return resolve(row, m, j, m.o[j])


def same_minute(day, mm):
    # 미국 서머타임 전환일에는 현지 자정부터 24시간이 아니다. 벽시계부터 만든다.
    wall = day - pd.Timedelta(days=int(mm >= 1200))
    return (pd.Timestamp(wall) + pd.Timedelta(minutes=mm)).tz_localize(ET).value


def controls(d, pool, m, x, cal, info):
    observed = set(zip(d.rule, d.entry))
    dates = [dt.date() for dt in cal.loc["2026-07-01":"2026-12-11"].index]
    half = {dt.date() for dt, row in cal.iterrows() if row.close - row.open < pd.Timedelta(hours=6)}
    pairs = []
    for r in RULES:
        for q in book(pool, info, r)[0]:
            end = deadline(m, r, q.entry)
            if end > END:
                continue
            assert q.exit <= end
            dt, mm, session = location(q.entry, m)
            assert dt in dates, (dt, q)
            regime = premise(x, q.plan)
            week = (pd.Timestamp(dt) - pd.Timedelta(days=dt.weekday())).date().isoformat()
            for day in dates:
                if day.month != dt.month or day == dt or (r == "day" and day in half):
                    continue
                t = same_minute(day, mm)
                assert location(t, m)[:2] == (day, mm)
                plan = t - (q.entry - q.plan)
                if (
                    plan < JUL
                    or t >= END
                    or not tradable(t)
                    or not tradable(plan)
                    or (r, plan) in observed
                    or location(t, m)[2] != session
                    or premise(x, plan) != regime
                ):
                    continue
                cap = deadline(m, r, t)
                if cap > END:
                    continue
                j = m.first_open(t, wait=1)
                if j < 0:
                    continue
                other = fake(m, r, plan, t, j)
                assert other.exit <= cap and other.entry == t
                pairs.append(
                    dict(
                        id=q.id,
                        rule=r,
                        entry=q.entry,
                        week=week,
                        actual=q.ret(m),
                        control=t,
                        actual_cap=end,
                        control_cap=cap,
                        counter=other.ret(m),
                    )
                )
    return pd.DataFrame(pairs)


def test_groups(pairs, dest):
    rows, events = [], []
    for name in ("h2", "q3", "q4", "recent", "roll"):
        a, b = WINDOWS[name]
        for r in RULES:
            data = pairs.loc[
                (pairs.rule == r)
                & (pairs.entry >= a)
                & (pairs.control >= a)
                & (pairs.actual_cap <= b)
                & (pairs.control_cap <= b)
            ]
            ev = data.groupby(["id", "week"], as_index=False).agg(
                actual=("actual", "first"), comparison=("counter", "mean"), matches=("counter", "size")
            )
            ev["diff"] = ev.actual - ev.comparison
            ev["window"], ev["rule"] = name, r
            events.append(ev)
            n = len(ev)
            grouped = ev.groupby("week")["diff"].agg(["sum", "size"])
            k = len(grouped)
            lo, hi = np.nan, np.nan
            if k >= 2:
                idx = np.random.default_rng(20261212).integers(k, size=(2000, k))
                score = grouped["sum"].values[idx].sum(axis=1) / grouped["size"].values[idx].sum(axis=1)
                lo, hi = np.quantile(score, [0.025, 0.975])
            rows.append(
                dict(
                    rule=r,
                    window=name,
                    n=n,
                    comparators=len(data),
                    weeks=k,
                    avg=ev.actual.mean(),
                    control=ev.comparison.mean(),
                    excess=ev["diff"].mean(),
                    lo=lo,
                    hi=hi,
                    med=ev["diff"].median(),
                    positive=(ev["diff"] > 0).mean(),
                )
            )
    write(dest, "matched", rows)
    write(dest, "matched_events", pd.concat(events, ignore_index=True))
    write(dest, "matched_pairs", pairs)
