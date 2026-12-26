"""Reproduce sensitivity checks with no writes outside the study directory."""

from depth import load, book, average, TIMES, BASE, Rule, pd, np, HERE, composite, verify
from study import save, weeks, ret, dd, stats
from confirm import CAND, FILE, manifest
from exits import rules
from bias import describe


def read(key):
    return pd.read_csv(HERE / (key + ".csv"), index_col=0)


def evidence(m):
    leads = {32: BASE.key, 33: Rule(n=4, take=1.2).key, 34: "SOXX10_0_SPY", 35: CAND.key}
    lines = []
    for gen, key in leads.items():
        x = read({32: "returns", 33: "quotes_daily33", 34: "risk_daily", 35: "quotes_daily35"}[gen])
        for month in ["07", "11"] if gen != 34 else ["07"]:
            y = x.loc["2026-" + month :]
            lines.append(
                (
                    gen,
                    key,
                    month,
                    len(y.T.round(9).drop_duplicates()),
                    describe(y.values, y.columns.get_loc(key), gen),
                )
            )
    save(pd.DataFrame(lines, columns=["gen", "key", "from", "unique", "bias"]), "bias")
    # Relative return series isolate selection skill from the common path.
    paths = [read("quotes_daily33"), read("quotes_daily35")]
    np.testing.assert_allclose(paths[0][BASE.key], paths[1][BASE.key], rtol=0, atol=1e-10)
    z = pd.concat(paths, axis=1)
    z = z.loc[:, ~z.columns.duplicated()]
    z = z.T.loc[~z.T.round(9).duplicated()].T
    records = []
    for month in ["07", "11"]:
        x = z.loc["2026-" + month :]
        a = x.div(1 + x[BASE.key], axis=0).sub(x[BASE.key] / (1 + x[BASE.key]), axis=0)
        a = a.loc[:, a.std() > 1e-9]
        records.append((month, len(a.columns), describe(a.values, a.columns.get_loc(CAND.key), 35)))
    save(pd.DataFrame(records, columns=["from", "nonflat", "relative_bias"]), "relative")
    details = []
    for rule in (BASE, CAND):
        for j in (0, *TIMES):
            b = book(m, rule, j)
            for tag in ["07", "10", "11", "12", "12-14"]:
                v = b.loc["2026-" + tag :]
                details.append(
                    (
                        rule.key,
                        j,
                        tag,
                        ret(v.krw),
                        dd(v.krw),
                        ret(v.usd),
                        v.exits.sum(),
                        v.turn.sum(),
                    )
                )
    save(
        pd.DataFrame(
            details, columns=["rule", "minute", "from", "krw", "dd", "usd", "exits", "turn"]
        ),
        "delays",
    )
    z = paths[1][[BASE.key, CAND.key]].loc["2026-11":]
    w = np.expm1(np.log1p(z).groupby(weeks(z)).sum())
    w["gap"] = w[CAND.key] - w[BASE.key]
    save(w, "weeks")
    p = read("baseline")
    names = sorted(set(" ".join(p.loc["2026-11":].names).split()))
    rows = []
    for name in names:
        paths = [composite(m, r, omit=name) for r in (BASE, CAND)]
        for month in ("11", "12"):
            b, c = [ret(x.loc["2026-" + month :]) for x in paths]
            rows.append((name, month, b, c, c - b))
    save(pd.DataFrame(rows, columns=["omit", "month", "base", "candidate", "gap"]), "omit")
    rows = []
    for i, t in enumerate(m.days):
        if t < "2026-11":
            continue
        a, b = [ret(m.run(r, start=i).krw) for r in (BASE, CAND)]
        rows.append((t, len(m.days) - i, a, b, b - a))
    save(pd.DataFrame(rows, columns=["day", "days", "base", "candidate", "gap"]), "restarts")
    rows = []
    for r in [BASE, CAND]:
        for cost in [0, 0.001, 0.0025]:
            for delay in [False, True]:
                panel = []
                for j in TIMES if delay else (0,):
                    b = book(m, r, j)
                    panel.append((1 + b.krw) * (1 - b.turn * cost) - 1)
                z = average(panel)
                rows.append((r.key, cost, delay, ret(z.loc["2026-11":]), ret(z.loc["2026-12":])))
    save(pd.DataFrame(rows, columns=["rule", "cost", "quotes", "NovPlus", "Dec"]), "costs")
    opts = {r.key: r for r in rules()}
    panel = {"base": composite(m, BASE), "candidate": composite(m, CAND)}
    for method, g in read("choices35").groupby("method"):
        schedule = {m.days.index(v.day): opts[v.rule] for v in g.itertuples()}
        panel[method] = composite(m, BASE, schedule=schedule, preserve=True)
    save(stats(pd.DataFrame(panel)), "preserve")
    # Causality check on a truncated path, and identical marks when bid and ask equal the opening price.
    for r in [BASE, CAND]:
        dates = m.days
        full = composite(m, r)
        m.days = dates[:-11]
        np.testing.assert_allclose(composite(m, r), full.iloc[:-11], atol=1e-12)
        m.days = dates
        quotes = m.quotes
        m.quotes = {
            (t, k, 5): (v.o / v.factor, v.o / v.factor)
            for t, h in m.px.items()
            for k, v in h.items()
        }
        np.testing.assert_allclose(book(m, r, 5).krw, m.run(r).krw, atol=1e-11)
        m.quotes = quotes
    print("audit ok")


def confirmed(m):
    print(manifest.sha12(manifest.verify(FILE)))
    proof = pd.read_csv(HERE / "confirmed.csv")
    seen = {(r.day, r.ticker, r.minute, r.cents): r.bid for r in proof.itertuples()}

    def check(t, k, j, limit):
        return t < "2026-11" or seen[t, k, j, round(limit * 100)] >= limit

    tests = {}
    for r in [BASE, CAND]:
        for key, args in [("usual", {}), ("bid", dict(proof=check)), ("plus10", dict(extra=0.10))]:
            for mode in ("open", "quotes"):
                name = f"{r.key}/{key}/{mode}"
                tests[name] = m.run(r, **args).krw if mode == "open" else composite(m, r, **args)
    save(stats(pd.DataFrame(tests)), "proof")
    save(pd.DataFrame(tests), "comparison_daily")
    print("bid checks", len(seen), int((proof.bid * 100 + 1e-8 < proof.cents).sum()))


if __name__ == "__main__":
    m = load()
    verify(m)
    evidence(m)
    if FILE.exists():
        confirmed(m)
