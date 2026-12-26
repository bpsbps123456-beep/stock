"""Evaluate the locked design. Run from any directory after freeze.py."""

from engine32 import Market, GRID, BASE, SCREENS, RULES, Rule, pd, np, HERE
from gbrc import overfit
from itertools import product


def save(df, name):
    df.to_csv(HERE / (name + ".csv"), index_label="id", float_format="%.12g", lineterminator="\n")


def ret(x):
    return (1 + x).prod(axis=0) - 1


def dd(x):
    z = (1 + x).cumprod(axis=0)
    return (z / z.cummax().clip(lower=1) - 1).min(axis=0)


def score(x):
    return ret(x) + dd(x)


def weeks(x):
    return pd.to_datetime(x.index).strftime("%G-%V")


def stats(x):
    fields = {}
    for k, a, b in [
        ("H2", "07", "13"),
        ("Q4", "10", "13"),
        ("NovPlus", "11", "13"),
        ("Nov", "11", "12"),
        ("Dec", "12", "13"),
        ("Live", "12-14", "13"),
    ]:
        s = x.loc["2026-" + a : "2026-" + b]
        fields[k] = ret(s)
        fields["dd" + k] = dd(s)
    return pd.DataFrame(fields)


def verify(m):
    ref = (
        pd.read_csv(HERE.parent / "desk_profit_20261214/grid_open.csv")
        .query("case=='defense' and model=='pair5' and rule=='V1'")
        .set_index("period")
    )
    for a in [5, 15, 25]:
        b = m.run(clock=a).loc[:"2026-12-11"]
        for k, p in [("07", "H2"), ("10", "Q4"), ("11", "Nov+"), ("12", "Dec")]:
            z = b.loc["2026-" + k :, "krw"]
            np.testing.assert_allclose(
                [ret(z), dd(z)],
                ref.loc[p, ["m" + str(a), "d" + str(a)]].astype(float),
                atol=1e-6 if k == "07" else 1e-10,
                rtol=0,
            )
    start = m.days.index("2026-12-14")
    b = m.run(start=start)
    freeze = pd.read_csv(HERE / "saved.csv")
    for t, g in freeze.groupby("day"):
        assert sorted(g.ticker) == b.at[t, "names"].split()
        if b.at[t, "changed"]:
            w = m.weights(t, BASE, sorted(g.ticker))
        for r in g.itertuples():
            np.testing.assert_allclose(
                [w[r.ticker], m.rows[t][r.ticker].volatility, m.minute[t][r.ticker].high15],
                [r.weight, r.volatility, r.high],
                rtol=0,
                atol=1e-10,
            )
    print("validated", m.digest, flush=True)


def trial(m):
    def panel(**kw):
        return {r.key: m.run(r, **kw) for r in GRID}

    books = panel()
    x = pd.DataFrame({k: b.krw for k, b in books.items()})
    out = stats(x)
    save(x, "returns")
    save(books[BASE.key], "baseline")
    turn = pd.DataFrame({k: b.turn for k, b in books.items()})
    out["turn"] = turn.loc["2026-11":].sum()
    for bp in (10, 25):
        adj = (1 + x) * (1 - turn * bp / 10000) - 1
        out["fee" + str(bp)] = ret(adj.loc["2026-11":])
        out["decfee" + str(bp)] = ret(adj.loc["2026-12":])
    z = x.loc["2026-11":]
    week = np.log1p(z).groupby(weeks(z)).sum()
    excess = week.sub(week[BASE.key], axis=0)
    out["won"] = (excess > 1e-12).sum()
    out["dropweek"] = np.expm1(excess.sum() - excess.max())
    flips = np.array(list(product([-1, 1], repeat=len(week))))
    sums = flips @ excess.to_numpy()
    out["p_single"] = (sums >= sums[-1] - 1e-12).mean(axis=0)
    out["p_max"] = (sums.max(axis=1)[:, None] >= sums[-1] - 1e-12).mean(axis=0)
    for key, args in [
        ("late5", dict(delay=5)),
        ("late15", dict(delay=15)),
        ("act5", dict(clock=5)),
        ("act25", dict(clock=25)),
        ("fresh11", dict(start=m.days.index("2026-11-02"))),
        ("fresh12", dict(start=m.days.index("2026-12-01"))),
        ("fresh14", dict(start=m.days.index("2026-12-14"))),
        ("extra", dict(extra=0.10)),
    ]:
        y = pd.DataFrame({k: b.krw for k, b in panel(**args).items()})
        out[key] = ret(y.loc["2026-11":])
        out[key + "dec"] = ret(y.loc["2026-12":])
        print(key, flush=True)
    for p, s in [("NovPlus", ""), ("Dec", "dec")]:
        a = out[[p, "act5" + s, "act25" + s]]
        out["avg" + p] = a.mean(axis=1)
        out["worst" + p] = a.min(axis=1)
    cols = "H2 Q4 NovPlus Nov Dec late5 late5dec late15 late15dec fresh11 fresh12".split()
    gates = out[cols].gt(out.loc[BASE.key, cols] + 1e-10)
    gates["draw"] = out.ddNovPlus >= out.at[BASE.key, "ddNovPlus"] - 0.01
    gates["week"] = out.dropweek > 0
    out["passed"] = gates.sum(axis=1)
    save(gates, "gates")
    save(out, "grid")
    return x, out


def forward(m, x):
    choices = {}
    for mode in ("individual", "family"):
        for scheme in ("JulyOct", "NovDec", "month", "week"):
            picks = {}
            for i, t in enumerate(m.days):
                if scheme == "JulyOct" and t == "2026-11-02":
                    train = x.iloc[:i]
                elif scheme == "NovDec" and t == "2026-12-01":
                    train = x.iloc[:i].loc["2026-11":]
                elif scheme == "month" and t >= "2026-09" and t[:7] != m.days[i - 1][:7]:
                    train = x.iloc[:i].loc["2026-%02d" % (int(t[5:7]) - 2) :]
                elif scheme == "week" and i >= 20 and weeks(x)[i] != weeks(x)[i - 1]:
                    train = x.iloc[i - 20 : i]
                else:
                    continue
                s = score(train)
                if mode == "individual":
                    r = RULES[s.idxmax()]
                else:
                    med = {
                        g: s[
                            [k for k, r in RULES.items() if r.screen == g and r.mod == "base"]
                        ].median()
                        for g in SCREENS
                    }
                    r = Rule(max(med, key=med.get))
                picks[i] = r
            name = scheme + "_" + mode
            # Keep the existing account up to first selection. A new screen starts at the next open.
            book = m.run(schedule=picks)
            choices[name] = book.krw
            for i, r in picks.items():
                yield name, m.days[i], r.key
    paths = pd.DataFrame(choices)
    paths["base"] = x[BASE.key]
    save(paths, "forward_daily")
    save(stats(paths), "forward")


def main():
    m = Market()
    verify(m)
    x, out = trial(m)
    rows = list(forward(m, x))
    save(pd.DataFrame(rows, columns=["method", "day", "rule"]), "choices")
    leaders = out.sort_values(["passed", "NovPlus"], ascending=False).head(5)
    print(leaders[["H2", "NovPlus", "Nov", "Dec", "passed", "p_max"]])
    for a in ["07", "11"]:
        print(
            overfit.report_line(
                x.loc["2026-" + a :].values, x.columns.get_loc(leaders.index[0]), 32
            )
        )


if __name__ == "__main__":
    main()
