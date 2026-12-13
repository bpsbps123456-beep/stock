"""Paired sensitivity of the six fixed defense accounts to a few unusual sessions.

No retuning or reselection. In every scenario both sides and all three quote
accounts omit the *same* days' returns, keeping all holdings paths unchanged.
"""

from itertools import combinations
from math import comb

import numpy as np

import turnover as t
import ledger as l
import split as h
import robust as r
import blend
from verify import close


def cases(n):
    yield "all", np.empty((1, 0), dtype=int)
    for width in (1, 2, 3):
        ids = np.array(list(combinations(range(n), width)), dtype=int)
        assert ids.shape == (comb(n, width), width)
        yield f"omit{width}", ids
    yield "block5", np.arange(n - 4)[:, None] + np.arange(5)


def omit(daily, ids):
    # One or three independently compounded accounts, not averaged daily returns.
    gross = 1 + daily
    values = gross.prod(axis=1)[:, None] / gross[:, ids].prod(axis=2)
    return values.mean(axis=0) - 1


def compare(accounts, days, mode, period):
    names = list(accounts)
    for test, ids in cases(len(days)):
        result = {name: omit(daily, ids) for name, daily in accounts.items()}
        for ref in ("desk", t.BASE.name):
            for name in names:
                if name in (ref, "desk"):
                    continue
                gap = result[name] - result[ref]
                z = int(np.argmin(gap))
                mask = np.ones(len(days), dtype=bool)
                mask[ids[z]] = False
                for label in (ref, name):
                    direct = np.prod(1 + accounts[label][:, mask], axis=1).mean() - 1
                    close(direct, result[label][z])
                yield dict(
                    period=period,
                    method=mode,
                    ref=ref,
                    name=name,
                    test=test,
                    scenarios=len(ids),
                    ahead=int((gap > 1e-12).sum()),
                    worst_days=" ".join(days[ids[z]]),
                    ref_ret=result[ref][z],
                    trial_ret=result[name][z],
                    min_edge=gap[z],
                    median_edge=np.median(gap),
                    max_edge=gap.max(),
                )


def run():
    assert h.lock() == "7426e2d1988f"
    p = t.panel()
    h.attach(p)
    v = t.Selector(t.pair.Features(p))
    assert np.all(p.off[p.nov :]) and p.t - p.nov == 29
    # Use the same allocations as robust.controls, including the original
    # attack mode, corporate actions, and pre-November portfolio history.
    plans = {
        "desk": p.old,
        "pair6": blend.Blended(v.x).plan(blend.strategies()["switch_pairRisk6"]),
        **{a.name: v.plan(a, switch=True) for a in r.KEYS},
    }
    control = t.table("defense").set_index(["name", "method", "period"])
    out = []
    for mode in ("open", "quote"):
        daily = {}
        for name, plan in plans.items():
            paths = l.paths(v, [(plan, set())], mode, audit=True)
            daily[name] = np.stack([x.krw for x in paths])
            assert len(paths) == (3 if mode == "quote" else 1)
        for period in ("Q4", "Nov+", "Nov", "Dec"):
            lo, hi = p.windows[period]
            accounts = {k: a[:, lo:hi] for k, a in daily.items()}
            for name, x in accounts.items():
                ret = (1 + x).prod(axis=1).mean() - 1
                close(ret, control.loc[(name, mode, period), "ret"])
            out.extend(compare(accounts, p.days[lo:hi].to_numpy(), mode, period))
    assert len(out) == 2 * 4 * 5 * 9
    return t.save("defense_stress", out)


if __name__ == "__main__":
    print("Defense sensitivity, fixed holdings paths", len(run()))
