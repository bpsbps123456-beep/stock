"""Cross fixed attack controls with fixed defenses. No selection of a winning cell."""

from __future__ import annotations
import numpy as np
from itertools import product
from selection import setup, Features, save, Spec
from experiment import designs
from blend import Blended, strategies, lock
from evaluate import average, attach_quotes, realize
from engine import contrib, run


def account(p, attack, defense):
    shadow = run(p, attack, detail=True)
    out = {i: w for i, w in defense.items() if p.off[i]}
    for i in range(p.initial, p.t):
        if p.off[i]:
            continue
        if i in attack:
            out[i] = attack[i]
        elif i > p.initial and p.off[i - 1]:
            out[i] = shadow.holdings[i - 1]
    return out


def decompose(p, paths):
    # The prior day's position earns the overnight move. The morning position
    # earns the session move. Chain each USD return exactly, with FX separate.
    rows = []
    for name, plan in paths.items():
        path = run(p, plan, detail=True)
        for label in ("H2", "Q3", "Q4", "Nov+", "Dec", "Oct13"):
            lo, hi = p.windows[label]
            result = {
                f"{side}_{phase}": 0.0
                for side in ("attack", "defense")
                for phase in ("night", "day")
            }
            result["fx"] = 0.0
            wealth = 1.0
            for i in range(lo, hi):
                result["fx"] += wealth * p.fx_ret[i]
                scale = wealth * (1 + p.fx_ret[i])
                old = path.holdings.get(i - 1, {})
                gap = sum(
                    val * (p.terminal.get(i, {}).get(j, p.op[i, j]) / p.cl[i - 1, j] - 1)
                    for j, val in old.items()
                )
                result[("defense" if p.off[i - 1] else "attack") + "_night"] += scale * gap
                result[("defense" if p.off[i] else "attack") + "_day"] += scale * (
                    path.usd[i] - gap
                )
                wealth *= 1 + path.krw[i]
            assert abs(sum(result.values()) - (wealth - 1)) < 1e-10
            rows.append(
                dict(
                    name=name,
                    window=label,
                    ret=wealth - 1,
                    **result,
                    attack=result["attack_night"] + result["attack_day"],
                    defense=result["defense_night"] + result["defense_day"],
                    defensive_days=int(p.off[lo:hi].sum()),
                    sessions=hi - lo,
                )
            )
    save("segments", rows)


def attack_effects(p, x, defense):
    """Same TIME data, hold defense fixed. Average single-factor changes across contexts."""
    rows = []
    for score, n, period, style in product(
        ("res60", "down60"), (7, 5), ("weekly", "daily"), ("nav", "eq")
    ):
        spec = Spec("fund", "TIME", score, period, n, style)
        plans = [account(p, x.plan(spec, q), defense) for q in range(spec.phases)]
        states = [run(p, plan) for plan in plans]
        for per in ("H2", "Q3", "Q4", "Nov+", "Dec"):
            val = average(states, *p.windows[per])
            rows.append(
                dict(
                    name=spec.name,
                    score=score,
                    n=n,
                    period=period,
                    style=style,
                    window=per,
                    phases=spec.phases,
                    **val,
                )
            )
    data = save("time_effects", rows)
    # Average over all eight pairs where the other three settings match.
    diffs = []
    fields = {"score": "down60", "n": 5, "period": "daily", "style": "eq"}
    for per, one in data.groupby("window"):
        for k, chosen in fields.items():
            v = one.pivot(index=[z for z in fields if z != k], columns=k, values="ret")
            other = next(z for z in v if z != chosen)
            d = v[chosen] - v[other]
            diffs.append(
                dict(
                    window=per,
                    factor=k,
                    changed=chosen,
                    base=other,
                    count=len(d),
                    mean=d.mean(),
                    least=d.min(),
                    best=d.max(),
                    better=int((d > 1e-10).sum()),
                )
            )
    save("time_pairs", diffs)


def main():
    lock()
    p = setup()
    attach_quotes(p)
    x = Features(p)
    b = Blended(x)
    specs = designs()
    blends = strategies()
    controls = {
        "desk": p.old,
        "switch_07": p.volplan,
        "switch_14": x.plan(specs["switch_14"]),
        "switch_pairRisk6": b.plan(blends["switch_pairRisk6"]),
        "switch_pairRisk5": b.plan(blends["switch_pairRisk5"]),
        "switch_cash": p.control("cash", True),
    }
    decompose(p, controls)
    attack_effects(p, x, controls["switch_pairRisk6"])
    rows = []
    parts = []
    clocks = []
    for name in (
        "current",
        "TIME",
        "KoAct",
        "Union",
        "TIME_down",
        "KoAct_down",
        "Union_down",
        "fund_q3",
    ):
        for label, defense in controls.items():
            if name == "current":
                plans = [defense]
            else:
                spec = specs[name]
                plans = [account(p, x.plan(spec, q), defense) for q in range(spec.phases)]
            for method in ("open", "quote", "lag"):
                states = [r for plan in plans for r in realize(p, plan, method, detail=True)]
                prev = realize(p, defense, method)
                for k, r in enumerate(states):
                    np.testing.assert_allclose(
                        r.krw[p.nov :], prev[k % len(prev)].krw[p.nov :], atol=1e-10
                    )
                for per in ("H2", "Q3", "Q4", "Nov+", "Dec", "Jul", "Aug", "Sep", "Oct"):
                    lo, hi = p.windows[per]
                    values = average(states, lo, hi)
                    rows.append(
                        dict(
                            attack=name,
                            defense=label,
                            method=method,
                            window=per,
                            phases=len(plans),
                            **values,
                        )
                    )
                    if method == "quote":
                        for j, m in enumerate((5, 15, 25)):
                            s = states[j::3]
                            clocks.append(
                                dict(
                                    attack=name,
                                    defense=label,
                                    window=per,
                                    minute=m,
                                    **average(s, lo, hi),
                                )
                            )
                    if (
                        label == "switch_pairRisk6"
                        and name in ("current", "TIME_down", "KoAct_down", "Union_down")
                        and method != "lag"
                    ):
                        total = {}
                        for r in states:
                            for firm, v in contrib(p, r, lo, hi).items():
                                total[firm] = total.get(firm, 0) + v / len(states)
                        assert abs(sum(total.values()) - values["ret"]) < 1e-9
                        for firm, val in sorted(total.items()):
                            parts.append(
                                dict(
                                    attack=name,
                                    defense=label,
                                    window=per,
                                    method=method,
                                    symbol=firm,
                                    contribution=val,
                                )
                            )
    save("combinations", rows)
    save("combination_clock", clocks)
    save("combination_parts", parts)


if __name__ == "__main__":
    main()
