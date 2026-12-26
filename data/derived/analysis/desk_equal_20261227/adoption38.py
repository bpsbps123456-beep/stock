"""Post-hoc adoption-date sensitivity. Use only prices and rankings in the frozen lists."""

import numpy as np
from core38 import Plan, RULES, MAIN, DEC, LIVE, PREV, read, save, ret, dd
from nested38 import accounts, verified

KEYS = (*MAIN, "drop5_25", "drop1_25")


def delayed(m, desk):
    original = read("account", PREV, 0).nav_krw.pct_change().loc[LIVE:]
    marks = read("desk_marks", PREV)
    known = set(zip(marks.day, marks.ticker))
    recorded = read("adoption_daily", index=0)
    basic = desk.single(Plan(start=LIVE), 0)
    overlay = (1 + original) / (1 + basic.usd)
    assert len(overlay) == 9
    records = []
    for mode in ("paper", "mid", "book"):
        base = None
        for t in original.index:
            for k in KEYS:
                p = Plan(events=((t, RULES[k]),), start=LIVE, preserve=True)
                if mode == "paper":
                    f = desk.single(p, 0)
                    assert all((date, s) in known for date, x in f.names.items() for s in x.split())
                    path = (1 + f.usd) * overlay - 1
                    if t == LIVE:
                        np.testing.assert_allclose(path, recorded["usual_" + k], rtol=0, atol=2e-11)
                else:
                    path = m.series(p, mode)
                    f = m.legs(p, mode)[0]
                    if t == LIVE:
                        np.testing.assert_allclose(
                            path,
                            m.series(Plan(initial=RULES[k], start=LIVE), mode),
                            rtol=0,
                            atol=2e-11,
                        )
                if base is None:
                    base = path
                np.testing.assert_allclose(
                    path[path.index < t], base[base.index < t], rtol=0, atol=2e-11
                )
                changes = f.loc[t:, "changed"]
                first = changes[changes].index[0] if changes.any() else ""
                for h in (0, 5):
                    if len(path.loc[t:]) < h:
                        continue
                    z = path.loc[t:].iloc[: h or None]
                    records.append(
                        dict(
                            mode=mode,
                            start=t,
                            rule=k,
                            next_adjustment=first,
                            h=h,
                            end=z.index[-1],
                            days=len(z),
                            gain=ret(z),
                            dd=dd(z),
                            base=ret(base.loc[z.index]),
                            full=ret(path),
                        )
                    )
    q = save(records, "adopt_starts")
    assert len(q) == (9 + 5) * 3 * len(KEYS)
    for (mode, h), z in q.groupby(["mode", "h"]):
        t = z.pivot(index="start", columns="rule", values="gain")
        v = t.four - t.five
        print(
            mode,
            h,
            len(t),
            "4 > 5",
            int((v > 1e-10).sum()),
            "ties",
            int((v.abs() < 1e-10).sum()),
            "median",
            round(v.median() * 100, 3),
        )


def compare_starts():
    # One day can contribute to several accounts. Differences are in a common unit of starting wealth.
    calendar = read("calendar")
    daily = read("dates")
    stocks = read("stocks")
    frames = []
    for source, index in [(daily, "day"), (stocks, "ticker")]:
        x = source[(source.pair == "four-five") & source.scope.isin(["dec", "dec_reset"])]
        cols = ["amount", "night", "hold", "exit", "spread", "left", "right"]
        w = x.pivot(index=["mode", index], columns="scope", values=cols).fillna(0)
        y = w.xs("dec", axis=1, level=1)
        z = w.xs("dec_reset", axis=1, level=1)
        d = y - z
        d["keep_gap"], d["reset_gap"] = y.amount, z.amount
        np.testing.assert_allclose(d.left - d.right, d.amount, rtol=0, atol=2e-10)
        if index == "day":
            for rule in ("five", "four"):
                u = calendar[calendar.scope.isin(["dec", "dec_reset"]) & (calendar.rule == rule)]
                names = u.pivot(index=["mode", "day"], columns="scope", values="reference")
                d["same_" + rule] = [
                    set(a.split()) == set(b.split())
                    for a, b in zip(names.loc[d.index, "dec"], names.loc[d.index, "dec_reset"])
                ]
                for mode, v in d.groupby(level=0):
                    print(rule, mode, v.index[~v["same_" + rule]][-1])
            assert d.index.get_level_values(1).min() == DEC
        frames.append(d.groupby(level=0)[cols].sum())
        save(d.reset_index(), "reset_" + index)
    np.testing.assert_allclose(frames[0], frames[1], rtol=0, atol=2e-10)


def month_bridge():
    log = read("account", PREV, 0)
    daily = read("adoption_daily", index=0)
    assert (log.index[-9:] == daily.index).all()
    assert not log.reconstructed.loc[LIVE:].any()
    nav = log.nav_krw
    month = nav.pct_change().loc[DEC:]
    before = month[month.index < LIVE]
    assert len(before) == len(daily) == 9
    output = []
    for row in read("adoption").itertuples():
        after = daily[row.fill + "_" + row.rule]
        path = month.copy()
        path.loc[LIVE:] = after
        assert abs(ret(path) - (1 + ret(before)) * (1 + row.gain) + 1) < 1e-11
        logged = row.rule == "base" and row.fill == "usual"
        if logged:
            np.testing.assert_allclose(path, month, atol=1e-11, rtol=0)
        output.append(
            dict(
                rule=row.rule,
                fill=row.fill,
                recorded_since_adoption=logged,
                early_reconstructed=int(log.loc[before.index, "reconstructed"].sum()),
                prior=ret(before),
                late=ret(after),
                dec=ret(path),
                dec_dd=dd(path),
                gap=ret(path) - ret(month),
                full=nav.loc[:"2026-11-30"].iloc[-1] / nav.iloc[0] * (1 + ret(path)) - 1,
            )
        )
    z = save(output, "account_bridge")
    print(z[(z.fill == "usual") & z.rule.isin(KEYS)].round(6).to_string(index=False))


if __name__ == "__main__":
    print(verified())
    delayed(*accounts())
    compare_starts()
    month_bridge()
