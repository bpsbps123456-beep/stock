"""Follow-up on actual bid/ask sensitivity. Use the same ledger as the first study."""

from study import (
    save,
    verify,
    ret,
    score,
    stats,
    weeks,
    Market,
    BASE,
    pd,
    np,
    Rule,
    product,
    HERE,
)
from quotes import QLOCK, manifest

EXT = [
    Rule("pair", n, h, a, v)
    for n, h, a, v in product(
        (4, 5, 6, 7),
        range(10, 41, 5),
        (0.8, 1, 1.2, 0),
        ("base", "equal", "blend", "reset", "lock", "top"),
    )
]
OPTIONS = {r.key: r for r in EXT}
TIMES = (1, 5, 15)


def load():
    print(manifest.sha12(manifest.verify(QLOCK)), flush=True)
    m = Market()
    from transition import TRANS as FILE

    print(manifest.sha12(manifest.verify(FILE)))
    data = pd.concat(
        [pd.read_csv(HERE / f) for f in ("quotes.csv", "late_quotes.csv", "transition.csv")]
    )
    assert data.lag.max() < 540 and not data.duplicated(["day", "ticker", "minute"]).any()
    m.quotes = {(r.day, r.ticker, r.minute): (r.bid, r.ask) for r in data.itertuples()}
    return m


def average(panel):
    # Equal initial dollars at each delay, no daily transfers between paths.
    z = sum((1 + x).cumprod() for x in panel) / len(panel)
    return z / z.shift().fillna(1) - 1


def book(m, r, minute, **kw):
    return m.run(r, quote=minute, clock=25 if minute == 15 else 15, **kw)


def composite(m, r, **kw):
    return average([book(m, r, j, **kw).krw for j in TIMES])


def batch(m, i, grid):
    trials = []
    for j in TIMES:
        data = pd.DataFrame({r.key: book(m, r, j, start=i).krw for r in grid})
        trials.append(data)
    return trials


def metrics(m, grid=EXT, gen=33):
    opening = pd.DataFrame({r.key: m.run(r).krw for r in grid})
    out = stats(opening).add_prefix("open")
    print("open done", flush=True)
    panel = batch(m, 0, grid)
    x = average(panel)
    save(x, f"quotes_daily{gen}")
    out = out.join(stats(x))
    for a in ("11", "12"):
        z = pd.DataFrame({j: ret(frame.loc["2026-" + a :]) for j, frame in zip(TIMES, panel)})
        out["worst" + a] = z.min(axis=1)
        out["avg" + a] = z.mean(axis=1)
        out["minedge" + a] = z.sub(z.loc[BASE.key], axis=1).min(axis=1)
    for t in ["11-02", "12-01", "12-14"]:
        i = m.days.index("2026-" + t)
        z = average(batch(m, i, grid))
        out["cash" + t] = ret(z)
        print(t, flush=True)
    w = x.loc["2026-11":]
    logs = np.log1p(w).groupby(weeks(w)).sum()
    gap = logs.sub(logs[BASE.key], axis=0)
    out["dropweek"] = np.expm1(gap.sum() - gap.max())
    out["wins"] = (gap > 1e-10).sum()
    sums = np.array(list(product([-1, 1], repeat=len(gap)))) @ gap.to_numpy()
    out["p_max"] = (sums.max(axis=1)[:, None] >= sums[-1] - 1e-12).mean(axis=0)
    cols = "H2 Q4 NovPlus Nov Dec".split()
    cols = cols + ["open" + c for c in cols] + ["cash11-02", "cash12-01"]
    gates = out[cols].gt(out.loc[BASE.key, cols] + 1e-10)
    gates["draw"] = out.ddNovPlus >= out.at[BASE.key, "ddNovPlus"] - 0.01
    gates["week"] = out.dropweek > 0
    out["passed"] = gates.sum(axis=1)
    save(out, f"grid{gen}")
    save(gates, f"gates{gen}")
    return x, out


def walk(m, x, options=OPTIONS, gen=33):
    rows = []
    panel = {"base": x[BASE.key]}
    for name in ("JulyOct", "JulyNov", "November", "moving"):
        schedule = {}
        for i, t in enumerate(m.days):
            if name == "JulyOct" and t == "2026-11-02":
                train = x.iloc[:i]
            elif name == "JulyNov" and t == "2026-12-01":
                train = x.iloc[:i]
            elif name == "November" and t == "2026-12-01":
                train = x.iloc[:i].loc["2026-11":]
            elif name == "moving" and t >= "2026-09" and t[:7] != m.days[i - 1][:7]:
                train = x.iloc[:i].loc["2026-%02d" % (int(t[5:7]) - 2) :]
            else:
                continue
            chosen = score(train).idxmax()
            schedule[i] = options[chosen]
            rows.append((name, t, chosen))
        panel[name] = composite(m, BASE, schedule=schedule)
    save(pd.DataFrame(rows, columns=["method", "day", "rule"]), f"choices{gen}")
    save(stats(pd.DataFrame(panel)), f"forward{gen}")


def main():
    from bias import describe

    m = load()
    verify(m)
    x, out = metrics(m)
    walk(m, x)
    lead = out.sort_values(["passed", "NovPlus"], ascending=False).head(6)
    print(lead[["H2", "Q4", "NovPlus", "Nov", "Dec", "passed", "p_max"]].to_string())
    for t in ("07", "11"):
        print(describe(x.loc["2026-" + t :].values, x.columns.get_loc(lead.index[0]), 33))


if __name__ == "__main__":
    main()
