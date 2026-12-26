"""Cross the single finalist with all six prior-close risk reductions."""

from depth import metrics, walk, load, Rule, BASE, manifest, HERE, product
from transition import TRANS
from confirm import CAND


def rules():
    return [BASE, CAND] + [
        Rule(mod=f"cut_{n}_{f}+" + CAND.mod) for n, f in product([1, 1.5, 2], [0, 0.5])
    ]


def main():
    m = load()
    lock = HERE / "combo_manifest.json"
    if not lock.exists():
        manifest.write(
            lock,
            [TRANS, HERE / "BRIEF36.md"],
            provider="Same locked SIP panels, six post hoc combinations",
        )
    print(manifest.sha12(manifest.verify(lock)))
    group = rules()
    x, out = metrics(m, group, 36)
    walk(m, x, {r.key: r for r in group}, 36)
    print(out[["H2", "NovPlus", "Nov", "Dec", "ddNovPlus", "passed"]].round(4).to_string())


if __name__ == "__main__":
    main()
