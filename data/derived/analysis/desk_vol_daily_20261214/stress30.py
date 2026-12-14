"""Post-selection sensitivity checks. No refitting, starting-day or clock selection."""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd
import study30 as s
import quotes30
import bias27

GEN29 = s.HERE.parent / "desk_daily_v1_20261214"
sys.path.append(str(GEN29))
import check29  # noqa: E402

LOCK = s.HERE / "stress_manifest.json"
TESTS = ("V0.8", "V0.9", "V0.95", "V1", "V1.05", "V1.1", "V1.2", "V2", "R2", "hold")


def seal():
    if "--write" not in sys.argv and not LOCK.exists():
        raise FileNotFoundError(LOCK)
    assert quotes30.seal() == "118dfc33f482"
    assert check29.files() == "8247117c5f22"
    inputs = {s.LOCK, quotes30.LOCK, GEN29 / "inputs_manifest.json", GEN29 / "check29.py",
              s.W / "bias28.py"}
    inputs.update(s.HERE / x for x in ("daily_open.csv", "daily_quote.csv", "grid.csv",
                                      "verified.csv", "study30.py", "quotes30.py"))
    return s.src.h.seal(LOCK, inputs, "Post-selection checks of fixed daily review profiles and prior H2 searches.")


def union():
    # Keep historical ordering. H2 union uses only the like-for-like open simulation.
    before = pd.concat([bias27.primary()[0], bias27.samples("open", True)[0]], axis=1)
    assert before.shape == (115, 10144)
    rules = check29.read(check29.P / "rules.csv").rule.tolist()
    days, x = check29.series("open", rules)
    mixed = check29.paths(days, x["mean"], rules, 7)[0].add_prefix("avg29.")
    assert mixed.shape == (115, 149)
    table = s.read("daily_open").set_index("day")
    more = {}
    same = []
    for m in s.M:
        for r in s.GRID.values():
            key = m + "__" + r
            cols = [key + "_" + str(t) for t in s.src.CLOCKS]
            z = (1 + table[cols]).cumprod().mean(axis=1)
            val = z / z.shift(fill_value=1.0) - 1
            old = "switch." + s.src.SPECS[m] if r == "hold" else key
            if old in before:
                np.testing.assert_allclose(val, before[old], rtol=0, atol=2e-10)
                same.append(old)
            else:
                more[key] = val
    sample = pd.concat([before, mixed, pd.DataFrame(more)], axis=1)
    assert len(same) + len(more) == 170 and sample.notna().all().all()
    out = bias27.union(sample, 30, "pair5__V1", ["pair5__V0.8", "pair5__V1.2", "sector5__V1"])
    print(out["combined"]["line"], out["distinct"]["line"], flush=True)
    return dict(repeated=same, new=len(more), **out)


def rolling_cash(e, root):
    """Fresh portfolios on *all* starts. Report the full horizon and fixed-length windows."""
    p = e.p
    out = []
    for i in range(p.nov, p.t):
        for r in TESTS:
            book = s.paths(e, "pair5", i, r, "quote")
            assert not any(a.events for a in book)
            for key, end in [("all", p.t), ("5d", i+5), ("10d", i+10), ("15d", i+15)]:
                if end > p.t:
                    continue
                st = s.stats(book, i, end)
                out.append(dict(first=p.days[i], last=p.days[end-1], period=key, rule=r,
                                days=end-i, **{k: st[k] for k in
                                ("ret", "dd", "low", "worst", "fee10", "fee25", "exits", "turn")}))
    df = s.src.save(root, "cash_starts", out)
    ref = s.read("grid").query("mode=='fresh' & period=='Nov+' & model=='pair5'").set_index("rule")
    key = df[(df["first"] == "2026-11-02") & (df.period == "all")].set_index("rule")
    np.testing.assert_allclose(key.ret, ref.loc[key.index, "ret"], rtol=0, atol=1e-10)
    summary = []
    for tag, days in [("all",29), ("5d",25), ("10d",20), ("15d",15), ("nov",20), ("dec",9)]:
        sel = df[df.period == (tag if tag not in ("nov", "dec") else "all")]
        if tag in ("nov", "dec"):
            sel = sel[sel["first"].str.startswith("2026-11" if tag == "nov" else "2026-12")]
        pv = sel.pivot(index="first", columns="rule", values="ret")
        assert pv.shape == (days, len(TESTS))
        for r in TESTS:
            a = pv[r]
            delta = a - pv.hold
            summary.append(dict(period=tag, rule=r, starts=days, mean=a.mean(), median=a.median(),
                                lowest=a.min(), worst_dd=sel.loc[sel.rule == r, "worst"].min(),
                                positive=sum(a > 0), gain=delta.mean(), beats_hold=sum(delta > 1e-10),
                                ties_hold=sum(abs(delta) <= 1e-10), beats_one=sum(a > pv.V1 + 1e-10),
                                ties_one=sum(abs(a - pv.V1) <= 1e-10)))
    s.src.save(root, "starts_summary", summary)


def sensitivity(root):
    """Omit a single daily mark, holding all original positions and future actions fixed."""
    df = s.read("daily_quote").set_index("day").loc["2026-11-02":]
    assert len(df) == 29
    d = {r: 1 + df[["pair5__" + r + "_" + str(k) for k in s.src.CLOCKS]].to_numpy() for r in TESTS}
    removed = {r: (a.prod(axis=0)[None, :] / a).mean(axis=1) - 1 for r, a in d.items()}
    reduced = pd.DataFrame(removed, index=df.index)
    s.src.save(root, "omit_day", reduced.reset_index())
    return {r: {q: dict(wins=int((v > 1e-10).sum()), worst=float(v.min()), mean=float(v.mean()))
                for q in ("hold", "V0.8", "V1.2", "R2") if r != q
                for v in [reduced[r] - reduced[q]]} for r in ("V1", "V0.8")}


def build(root):
    print("post-selection", seal(), flush=True)
    history = union()
    e = s.Environment()
    s.register()
    rolling_cash(e, root)
    s.src.dump(root, "stress", dict(union=history, omit=sensitivity(root)))


if __name__ == "__main__":
    s.run(build)
