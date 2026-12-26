"""Weekly sleeve sensitivity. No override of the actual desk."""

from study import Market, ret, score, stats, save, product, pd, HERE
from source import TMP
from freeze import LOCK, manifest

LOCK34 = HERE / "risk_manifest.json"


def freeze():
    manifest.verify(LOCK)
    if LOCK34.exists():
        return manifest.verify(LOCK34)
    raw = pd.read_csv(TMP / "split.csv")
    sub = raw.loc[
        raw.symbol.isin(["SOXX", "QQQ"]) & (raw.date >= "2026-05-01") & (raw.date <= "2026-10-12")
    ]
    sub.pivot(index="date", columns="symbol", values="close").to_csv(
        HERE / "signals.csv", lineterminator="\n"
    )
    return manifest.write(
        LOCK34,
        [LOCK, HERE / "signals.csv", HERE / "BRIEF34.md"],
        provider="Split-adjusted daily closes up to scheduled attack dates",
    )


def main():
    print(manifest.sha12(freeze()))
    m = Market()
    dates = sorted(t for t in m.attack if t >= "2026-07")
    x = pd.read_csv(HERE / "signals.csv", index_col=0)
    gates = {"always": pd.Series(True, index=dates)}
    for symbol, n in product(["SOXX", "QQQ"], [5, 10, 20]):
        gates[symbol + str(n)] = (x[symbol] < x[symbol].rolling(n).mean()).shift().loc[dates]
    plans = {"base": m.attack}
    for k, b, dest in product(gates, [0, 0.5], ["USD", "SPY", "QQQ"]):
        p = m.attack.copy()
        for t in dates:
            if not gates[k][t]:
                continue
            w = {s: b * v for s, v in p[t].items() if b > 0}
            if dest != "USD":
                w[dest] = 1 - b
            p[t] = w
        plans[f"{k}_{b}_{dest}"] = p

    def run(p):
        m.attack = p
        return m.run().krw

    paths = pd.DataFrame({k: run(v) for k, v in plans.items()})
    out = stats(paths)
    out["SepOct"] = ret(paths.loc["2026-09":"2026-11"])
    out["Oct"] = ret(paths.loc["2026-10":"2026-11"])
    out["changes"] = [sum(p[t] != plans["base"][t] for t in dates) for p in plans.values()]
    ans = []
    for method in ("SepOct", "Oct", "rolling"):
        p = plans["base"].copy()
        for t in dates:
            if t < "2026-09" or (method == "Oct" and t < "2026-10"):
                continue
            end = "2026-09" if method == "SepOct" else t[:7]
            start = "2026-07" if method != "rolling" else "2026-%02d" % (int(t[5:7]) - 2)
            name = score(paths.loc[start:end]).idxmax()
            p[t] = plans[name][t]
            ans.append([method, t, name, p[t] != plans["base"][t]])
        path = run(p)
        row = stats(path.to_frame(method))
        row["SepOct"] = ret(path.loc["2026-09":"2026-11"])
        row["Oct"] = ret(path.loc["2026-10":"2026-11"])
        row["changes"] = sum(p[t] != plans["base"][t] for t in dates)
        out = pd.concat([out, row])
    assert out.NovPlus.max() - out.NovPlus.min() < 1e-12
    save(pd.DataFrame(ans, columns=["method", "day", "rule", "changed"]), "risk_choices")
    save(out, "risk")
    save(paths, "risk_daily")
    print(
        out.loc[
            [
                "base",
                "SepOct",
                "Oct",
                "rolling",
                "always_0_USD",
                "always_0_SPY",
                "always_0_QQQ",
                "always_0.5_USD",
            ]
        ]
        .round(4)
        .to_string()
    )
    print(out.nlargest(3, "H2"))


if __name__ == "__main__":
    main()
