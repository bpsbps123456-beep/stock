"""Eligible-name transitions, attribution bridges and one-decision sensitivities."""

import numpy as np
import pandas as pd

from common37 import (
    Book,
    FIRST,
    NOV,
    CHOICE,
    Plan,
    carry_rules,
    factors,
    freeze_checked,
    ret,
    dd,
    raw,
    switch,
    save,
)
from study37 import measure, mix, summarize_fresh, drop_best


class CarryBook(Book):
    event = None

    def select(self, t, r, was):
        if len(was) > r.n:
            g = self.rows[t]
            eligible = [k for k in was if k in g and g[k].rank <= r.keep]
            if len(eligible) > r.n:
                was = sorted(eligible, key=lambda k: (g[k].rank, k))[: r.n]
        return super().select(t, r, was)

    def factor(self, r, t, k, prior, losing):
        if self.event == (t, k):
            return 1
        return super().factor(r, t, k, prior, losing)


def transitions(m):
    baseline = mix(m, Plan())
    rows = []
    forced = []
    raw_names = m.single(Plan(), 1).names
    for i, t in enumerate(m.days):
        if t < NOV:
            continue
        old = raw_names.iloc[i - 1].split()
        g = m.rows[t]
        for h in [20, 25]:
            eligible = [k for k in old if k in g and g[k].rank <= h]
            if len(eligible) > 4:
                rejected = max(eligible, key=lambda k: (g[k].rank, k))
                forced.append((t, h, rejected))
        seq = {"0": baseline.loc[t:]}
        for k, r in carry_rules().items():
            if k == "0":
                continue
            x = mix(m, switch(r, t, keep=True))
            np.testing.assert_allclose(x.iloc[:i], baseline.iloc[:i], atol=1e-10, rtol=0)
            seq[k] = x.loc[t:]
        frame = pd.DataFrame(seq)
        for h, n in (("5d", 5), ("10d", 10), ("to_end", len(frame))):
            if n < 5 or n > len(frame):
                continue
            work = frame.iloc[:n]
            result, draw = ret(work), dd(work)
            for k in list(seq)[1:]:
                rows.append(
                    (
                        k,
                        t,
                        work.index[-1],
                        n,
                        h,
                        result[k],
                        result["0"],
                        result[k] - result["0"],
                        draw[k],
                        draw["0"],
                        draw[k] - draw["0"],
                    )
                )
    data = pd.DataFrame(
        rows, columns="rule start end days horizon own base gap drawdown base_dd ddgap".split()
    )
    save(data, "carry_starts", False)
    save(summarize_fresh(data), "carry_summary", False)
    print("five eligible", len(forced), forced, flush=True)


def detailed(m):
    results = {}
    changes = {}
    for k, r in factors().items():
        p = switch(r, keep=True)
        u, x, dp, history = measure(m, p, True)
        results[k] = u
        changes[k] = history.iloc[0]["names"]
    result = pd.DataFrame(results).T
    result["first_names"] = pd.Series(changes)
    save(result, "carry_grid")
    assert abs(result.at["5_25_0_all", "Dec"] - ret(mix(m, Plan()).loc[FIRST:])) < 1e-10
    rules = carry_rules() | {"Bfree": factors()["4_20_0_all"]}
    pairs = [
        ("equal", "0"),
        ("A", "equal"),
        ("B", "A"),
        ("Bfree", "A"),
        ("B", "Bfree"),
        ("C", "0"),
        ("D", "C"),
        ("D", "0"),
        ("Alock", "A"),
        ("AD", "A"),
        ("BD", "B"),
        ("AC", "A"),
        ("BC", "B"),
        ("Dlock", "D"),
        ("lock", "0"),
    ]
    stock = {}
    month = {}
    resilience = []
    for carry in (False, True):
        mode = "carry" if carry else "reset"
        panel = {}
        for k, r in rules.items():
            _, x, dp, _ = measure(m, switch(r, keep=carry), True)
            panel[k] = (x.loc[FIRST:], dp)
        for k, base in pairs:
            a, ak = panel[k]
            b, bk = panel[base]
            y = ak.subtract(bk, fill_value=0)
            ng = y.groupby(level="ticker")[["night", "intraday", "amount"]].sum()
            stock[mode, k, base] = ng.sort_values("amount", ascending=False)
            assert abs(ret(a) - ret(b) - ng.amount.sum()) < 1e-10
            resilience.append(
                (
                    mode,
                    k,
                    base,
                    ret(a) - ret(b),
                    *drop_best(a, b),
                    ng.amount.idxmax(),
                    ng.amount.max(),
                    ng.amount.idxmin(),
                    ng.amount.min(),
                )
            )
        for k, (x, dp) in panel.items():
            month[mode, k] = x
    save(pd.concat(stock, names=["mode", "rule", "ref", "ticker"]), "bridges")
    save(pd.DataFrame(month).T.rename_axis(["mode", "rule"]), "bridge_days")
    save(
        pd.DataFrame(
            resilience,
            columns="mode rule ref gap best_day ex_day wins losses best amount worst drag".split(),
        ),
        "bridge_check",
        False,
    )


def one_decision(m):
    # Change exactly this ticker/day to a plain 1x; subsequent positions are simulated afresh.
    rows = []
    for code in ["C", "D", "E"]:
        p = raw(code)
        _, x, dp, _ = measure(m, p, True)
        choices = dp[dp.target > 0].index
        for t, k in choices:
            lag = m.rows[t][k].r1
            original = m.factor(CHOICE[code], t, k, set(), set())
            if original == 1:
                continue
            m.event = (t, k)
            try:
                other = mix(m, p)
            finally:
                m.event = None
            edge = ret(x.loc[FIRST:]) - ret(other.loc[FIRST:])
            rows.append((code, t, k, lag, original, edge))
    df = pd.DataFrame(rows, columns="rule day ticker prior_return multiple gap_to_one".split())
    save(df, "decisions", False)


def main():
    print("data", freeze_checked())
    m = CarryBook()
    detailed(m)
    print("bridges completed", flush=True)
    one_decision(m)
    transitions(m)


if __name__ == "__main__":
    main()
