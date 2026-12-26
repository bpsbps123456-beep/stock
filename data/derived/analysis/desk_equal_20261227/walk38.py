"""Choice at t uses only information through t-1. Never import the chosen rule's inventory."""

from itertools import product
import pandas as pd

from core38 import (
    Desk,
    H2,
    Q4,
    NOV,
    DEC,
    LIVE,
    END,
    ret,
    dd,
    chosen,
    schedule,
    save,
    WINDOWS,
    plan,
    average,
)

DATES = ((H2, NOV), (H2, DEC), (Q4, DEC), (NOV, DEC), (DEC, LIVE))
GROUPS = ("equal", "all")
METRICS = ("gain", "score")
START = "2026-09-01"
FREQ = ("m1", "m2", "d5", "d10", "d20")


def forward(m, mode, panel):
    results = []
    base = panel.base
    for a, b in DATES:
        train = panel.loc[(panel.index >= a) & (panel.index < b)]
        assert train.index[-1] == m.days[m.days.index(b) - 1]
        cases = [("fixed", train)]
        if a in (NOV, DEC):
            cases.append(("keep", m.panel(mode, "keep", a).loc[train.index]))
        for how, t in cases:
            for group, metric in product(GROUPS, METRICS):
                key, marks = chosen(t, group, metric)
                after = m.series(plan(key, "keep", b), mode).loc[b:]
                for end in [m.days[m.days.index(DEC) - 1], END] if b == NOV else [END]:
                    y = after.loc[:end]
                    ref = base.loc[b:end]
                    after_by = m.panel(mode, "keep", b).loc[:end]
                    results.append(
                        dict(
                            mode=mode,
                            history=how,
                            start=a,
                            last=t.index[-1],
                            test=b,
                            end=end,
                            group=group,
                            metric=metric,
                            selected=key,
                            **{"train_" + s: v for s, v in marks.items()},
                            gain=ret(y),
                            drawdown=dd(y),
                            base=ret(ref),
                            delta=ret(y) - ret(ref),
                            four=ret(after_by.four),
                            five=ret(after_by.five),
                        )
                    )
    return results


def decisions(panel, group, metric, freq, phase):
    days = panel.index[panel.index >= START]
    n = int(freq[1:])
    if freq.startswith("m"):
        starts = pd.Series(days, index=days).groupby(days.str[:7]).first().to_list()
    else:
        starts = days[phase::5]
    for t in starts:
        if freq.startswith("m"):
            period = str(pd.Period(t, freq="M") - n)
            hist = panel[(panel.index >= period) & (panel.index < t)]
        else:
            i = panel.index.get_loc(t)
            hist = panel.iloc[i - n : i]
            assert len(hist) == n
        assert hist.index[-1] < t and hist.index[-1] == panel.index[panel.index.get_loc(t) - 1]
        win, values = chosen(hist, group, metric)
        yield t, win, hist.index[0], hist.index[-1], values


def walk(m, mode, panel):
    logs = []
    results = []
    series = {}
    for group, metric, freq in product(GROUPS, METRICS, FREQ):
        phases = range(1 if freq.startswith("m") else 5)
        paths = []
        for shift in phases:
            tags = dict(mode=mode, group=group, metric=metric, freq=freq, shift=shift)
            choices = list(decisions(panel, group, metric, freq, shift))
            events = []
            prev = "base"
            for t, k, first, last, score in choices:
                if k != prev:
                    events.append((t, k))
                logs.append(
                    dict(
                        **tags,
                        begin=first,
                        last=last,
                        date=t,
                        chosen=k,
                        change=int(k != prev),
                        **score,
                    )
                )
                prev = k
            p = schedule(events)
            z = m.series(p, mode)
            paths.append(z)
            series[f"{group}_{metric}_{freq}_{shift}"] = z
            for name, (a, b) in WINDOWS.items():
                seg = z.loc[a:b]
                base = panel.base.loc[a:b]
                results.append(
                    dict(
                        **tags,
                        period=name,
                        gain=ret(seg),
                        dd=dd(seg),
                        base=ret(base),
                        gap=ret(seg) - ret(base),
                        changes=sum(a <= t <= b for t, _ in events),
                    )
                )
        wealth = average(paths)
        series[f"{group}_{metric}_{freq}_pool"] = wealth
    return logs, results, pd.DataFrame(series)


def summary(out):
    a = out.groupby(["mode", "group", "metric", "freq", "period"], as_index=False).agg(
        phases=("shift", "size"),
        mean_gain=("gain", "mean"),
        base=("base", "first"),
        mean_gap=("gap", "mean"),
        worst=("gap", "min"),
        best=("gap", "max"),
        wins=("gap", lambda x: (x > 1e-10).sum()),
        dd_mean=("dd", "mean"),
        changes=("changes", "mean"),
    )
    return a


def main():
    m = Desk()
    runs = []
    logs = []
    allseries = {}
    forwards = []
    for mode in ("mid", "book"):
        panel = m.panel(mode)
        forwards.extend(forward(m, mode, panel))
        log, result, series = walk(m, mode, panel)
        logs.extend(log)
        runs.extend(result)
        allseries[mode] = series
    a = save(runs, "walk")
    s = summary(a)
    assert len(a) == 2 * 68 * len(WINDOWS)
    assert len(s) == 2 * 20 * len(WINDOWS)
    save(s, "walk_summary")
    save(logs, "selections")
    save(forwards, "forward")
    daily = pd.concat(allseries, axis=1)
    daily.columns = ["_".join(z) for z in daily.columns]
    save(daily.rename_axis("day"), "walk_daily", True)
    print(len(logs), "time-ordered decisions")
    for key in ("NovPlus", "Dec", "Q4"):
        v = s[s.period == key].groupby("mode").mean_gap
        print(key, v.agg(["min", "median", "max"]))


if __name__ == "__main__":
    main()
