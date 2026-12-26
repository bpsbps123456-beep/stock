"""Asymmetric take-profit and prior-close loss reductions."""

from depth import Rule, product, metrics, walk, load, manifest, HERE
from complete import FILE

LOCK = HERE / "exit_manifest.json"


def rules():
    factors = [0.8, 1, 1.2, 0]
    g = [Rule(take=a) for a in factors]
    tags = "day week month jump fall first rank surge risk weak prior loss".split()
    g.extend(
        Rule(mod=f"if_{tag}_{a}_{b}") for tag, a, b in product(tags, factors, factors) if a != b
    )
    g.extend(Rule(mod=f"cut_{n}_{f}") for n, f in product([1, 1.5, 2], [0, 0.5]))
    assert len(g) == 154
    return g


def main():
    from bias import describe

    m = load()
    if not LOCK.exists():
        manifest.write(
            LOCK,
            [FILE, HERE / "BRIEF35.md"],
            provider="Same SIP execution paths, conditional exits",
        )
    print(manifest.sha12(manifest.verify(LOCK)))
    g = rules()
    x, out = metrics(m, g, 35)
    walk(m, x, {r.key: r for r in g}, 35)
    lead = out.sort_values(["passed", "NovPlus"], ascending=False).head(5)
    print(lead[["H2", "Q4", "NovPlus", "Nov", "Dec", "passed", "p_max"]].to_string())
    for t in ("07", "11"):
        print(describe(x.loc["2026-" + t :].values, x.columns.get_loc(lead.index[0]), 35))


if __name__ == "__main__":
    main()
