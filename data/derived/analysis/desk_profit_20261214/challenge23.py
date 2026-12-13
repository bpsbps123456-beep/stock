"""All feasible start days, matched horizons and alternative price assumptions."""

from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import source23 as src
from overlay23 import Environment, paths
from sweep23 import command, scenarios, MODES, TOL, curve
from rules23 import LIMIT, RULES
import numpy as np
import pandas as pd


def prices(e, model):
    p = e.p
    out = []
    for mode in MODES:
        prior = src.read("grid_" + mode)
        prior = prior[prior.model.eq(model)].set_index(["case", "period", "rule"])
        for case, (start, periods) in scenarios(p).items():
            if case == "always":
                continue
            for rule, item in RULES.items():
                if item.kind not in LIMIT:
                    continue
                for which in ("strict", "better"):
                    key = ("q" if mode == "quote" else "") + which
                    book = paths(e, model, start, rule, key)
                    for period, (lo, hi) in periods.items():
                        if period not in {"Q4", "Nov+", "new11", "Dec", "new12"}:
                            continue
                        ret, dd = curve(book, lo, hi)
                        base = prior.loc[(case, period, "hold")]
                        actual = prior.loc[(case, period, rule)]
                        out.append(
                            dict(
                                model=model,
                                case=case,
                                mode=mode,
                                rule=rule,
                                test=which,
                                period=period,
                                ret=ret.mean(),
                                dd=dd.mean(),
                                floor=ret.min(),
                                worst=dd.min(),
                                edge=ret.mean() - base.ret,
                                safer=dd.mean() - base.dd,
                                vs_limit=ret.mean() - actual.ret,
                                exits=np.mean([z.exits[lo:hi].sum() for z in book]),
                            )
                        )
    return out


def stress(e, model):
    p = e.p
    records = []
    lo = p.windows["Oct13"][0]
    assert p.off[lo:].all()
    for mode in MODES:
        for start in range(lo, p.t - 4):
            lengths = [0] + [k for k in (5, 10, 20) if k <= p.t - start]
            base = {}
            for rule in RULES:
                book = paths(e, model, start, rule, mode)
                for width in lengths:
                    hi = start + width if width else p.t
                    ret, dd = curve(book, start, hi)
                    if rule == "hold":
                        base[width] = (ret, dd)
                    edge = ret - base[width][0]
                    safe = dd - base[width][1]
                    records.append(
                        dict(
                            model=model,
                            mode=mode,
                            rule=rule,
                            start=p.days[start],
                            end=p.days[hi - 1],
                            horizon=width,
                            ret=ret.mean(),
                            dd=dd.mean(),
                            edge=edge.mean(),
                            safer=safe.mean(),
                            floor=edge.min(),
                        )
                    )
            if (start - lo) % 10 == 0:
                print(model, mode, p.days[start], flush=True)
    return pd.DataFrame(records)


def worker(root, model):
    e = Environment()
    records = stress(e, model)
    assert len(records) == 2 * 149 * (39 + 39 + 34 + 24)
    for mode in MODES:
        raw = records[records["mode"].eq(mode)]
        src.save(root, f"starts_{model}_{mode}", raw)
    prices_df = pd.DataFrame(prices(e, model))
    print("Price check", model, len(prices_df), flush=True)
    return prices_df


def aggregate(z):
    sub = z.assign(
        ahead=z.edge > TOL,
        behind=z.edge < -TOL,
        joint=(z.edge > TOL) & (z.safer >= -TOL),
        alls=z.floor > TOL,
    )
    records = []
    for label, mask in (
        ("Oct13", sub.start >= "2026-10-13"),
        ("early", sub.start <= "2026-11-02"),
        ("Nov+", sub.start >= "2026-11-02"),
        ("after", sub.start > "2026-11-02"),
    ):
        t = (
            sub[mask]
            .groupby(["model", "mode", "rule", "horizon"], sort=False, as_index=False)
            .agg(
                n=("edge", "size"),
                ahead=("ahead", "sum"),
                behind=("behind", "sum"),
                joint=("joint", "sum"),
                all_clocks=("alls", "sum"),
                mean_ret=("ret", "mean"),
                mean_dd=("dd", "mean"),
                mean_edge=("edge", "mean"),
                median=("edge", "median"),
                worst=("edge", "min"),
                best=("edge", "max"),
                mean_safer=("safer", "mean"),
            )
        )
        records.append(t.assign(group=label))
    return pd.concat(records, ignore_index=True)


def build(root):
    with ProcessPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(worker, root, m) for m in src.SPECS]
        prices_df = pd.concat([t.result() for t in tasks], ignore_index=True)
    src.save(root, "prices", prices_df)
    stocks = []
    for mode in MODES:
        prior = src.read("grid_" + mode)
        for model in src.SPECS:
            raw = src.read(f"starts_{model}_{mode}", root)
            for start, period in (("2026-11-02", "new11"), ("2026-12-01", "new12")):
                a = raw[(raw.start == start) & (raw.horizon == 0)].set_index("rule")
                b = prior[(prior.period == period) & (prior.model == model)].set_index("rule")
                assert len(a) == len(b) == 149
                np.testing.assert_allclose(
                    a[["ret", "dd"]], b.loc[a.index, ["ret", "dd"]], atol=2e-11, rtol=1e-11
                )
            stocks.append(aggregate(raw))
    src.save(root, "starts", pd.concat(stocks, ignore_index=True))


if __name__ == "__main__":
    command(__doc__, build)
