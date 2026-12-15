"""Audit R1 entry filters, concentration and post-signal direction. No parameter selection."""

from math import comb
import pandas as pd
from inputs import HERE, m, engine as e, verify
from evaluate import OCT, run, save
from features import read_x, features, directions


def hypergeom(n, losses, excluded, hit):
    # Fixed original trades only. Not the null distribution of a re-traded portfolio.
    return sum(
        comb(losses, i) * comb(n - losses, excluded - i)
        for i in range(hit, min(losses, excluded) + 1)
    ) / comb(n, excluded)


def main():
    verify()
    b = e.load()
    x = read_x()
    f = features(x, b.signals)
    d = directions(x, f)
    rows = []
    pre = []
    held = []
    for window, start, end in [("Q3", e.START, OCT), ("Q4", OCT, e.CUT)]:
        _, q, _ = run(b, f, start, end, "base")
        q = q.join(f, on="signal")
        subset = q[q.pre]
        for key in ["D", "Dopen"]:
            excl = subset[~subset[key]]
            loss = (subset.reason == "SL").sum()
            hit = (excl.reason == "SL").sum()
            pre.append(
                dict(
                    window=window,
                    key=key,
                    n=len(subset),
                    loss=loss,
                    excluded=len(excl),
                    excluded_loss=hit,
                    kept_win=(subset[subset[key]].reason == "TP").sum(),
                    kept_n=subset[key].sum(),
                    tail=hypergeom(len(subset), loss, len(excl), hit),
                )
            )
        a = d[
            (d.session >= pd.Timestamp(start, tz=m.ET).tz_localize(None))
            & (d.session < pd.Timestamp(end, tz=m.ET).tz_localize(None))
        ]
        for col in ("D", "Dopen", "pre925", "from405"):
            for passing, g in a.groupby(a[col] if col.startswith("D") else a[col] < 0):
                rows.append(
                    dict(
                        window=window,
                        key=col,
                        down=passing,
                        n=len(g),
                        down30=(g.r30 < 0).sum(),
                        down_day=(g.rday < 0).sum(),
                        mean30=g.r30.mean(),
                        mean_day=g.rday.mean(),
                    )
                )
        # At 09:25 ET the 09:20–09:25 close is known, even for overnight entries.
        for z in x[(x.wall == 560) & (x.t >= start) & (x.t < end)].itertuples():
            point = z.t + m.P5
            pos = q[(q.entry < point) & (q.exit > point)]
            if pos.empty:
                continue
            assert len(pos) == 1
            op = x.loc[(x.sd == z.sd) & (x.wall == 240), "c"].item()
            trade = pos.iloc[0]
            held.append(
                dict(
                    window=window,
                    session=z.session,
                    at_kst=e.kst(point),
                    entry_kst=e.kst(trade.entry),
                    ret405=z.c / op - 1,
                    down=z.c < op,
                    reason=trade.reason,
                    trade_ret=trade.ret,
                )
            )
    save(pd.DataFrame(rows), "direction_stats")
    save(pd.DataFrame(pre), "pre_entries")
    save(pd.DataFrame(held), "held925")
    print(pd.DataFrame(pre).to_string(index=False))
    print(pd.DataFrame(held).groupby(["window", "down", "reason"]).size())
    daily = pd.read_csv(HERE / "daily.csv")
    days = pd.to_datetime(daily.pop("session"))
    r = 1 + daily
    summary = []
    for nm, group in [("month", days.dt.strftime("%Y-%m")), ("week", days.dt.strftime("%G-%V"))]:
        for period, g in r.groupby(group):
            excluding = r.prod() / g.prod()
            for key in r:
                summary.append(
                    dict(
                        unit=nm,
                        period=period,
                        key=key,
                        gain=g[key].prod() - 1,
                        without=excluding[key] - 1,
                        diff_pp=100 * (excluding[key] - excluding["base"]),
                    )
                )
    s = pd.DataFrame(summary)
    save(s, "concentration")
    print(s.query("key=='Dopen'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
