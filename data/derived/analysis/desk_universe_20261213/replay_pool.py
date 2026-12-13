"""Deterministic account comparisons for the fixed July to December sample."""

from __future__ import annotations

from itertools import combinations
import numpy as np
import pandas as pd

import universe as u
import fund_quotes as fq
import ledger as l
from verify import close
from evidence import exposures
from engine import stats

KEY = ["clock", "cap", "pool", "rule"]
METHODS = ("open", "quote", "lag")


def fields(key):
    return dict(zip(KEY, key, strict=True))


def results(s, plan, mode, audit=False):
    return l.paths(s, [(plan, set())], mode, audit=audit)


def metrics(paths, lo, hi):
    z = l.stat(paths, lo, hi)
    if len(paths) == 3:
        for m, path in zip(u.t.CLOCKS, paths, strict=True):
            z["m" + str(m)] = stats(path.krw[lo:hi])[0]
        close(z["ret"], np.mean([z["m" + str(m)] for m in u.t.CLOCKS]))
    return z


def anchors(s):
    """Validate the old 503-stock strategies unchanged, including the July 1 start."""
    p = s.p
    selector = u.t.Selector(u.t.pair.Features(p))
    n = 0
    for rule, spec in u.PRIOR.items():
        for start in (p.july, p.nov, p.dec):
            key = ("dated", "sector", "large", rule)
            new = s.plan(key, start)
            original = selector.plan(spec, start=start)
            assert new.keys() == original.keys()
            for k, names in original.items():
                assert names.keys() == new[k].keys()
                close(list(names.values()), list(new[k].values()))
                n += 1
    print("prior allocation dates checked", n, flush=True)


def cross_check(z):
    n = 0
    for mode in METHODS:
        old = pd.concat([u.t.table(mode), u.t.table("split_" + mode)]).set_index(["name", "period"])
        ref = z.query("clock=='dated' and cap=='sector' and pool=='large' and method==@mode")
        for r in ref.itertuples():
            k = (u.PRIOR[r.rule].name, r.period)
            if k not in old.index:
                continue
            for col in ["ret", "dd", "turn", "trades", "fee10", "fee25"]:
                close(old.loc[k, col], getattr(r, col))
                n += 1
    assert n == len(METHODS) * 3 * 9 * 6
    print("prior metrics checked", n, flush=True)


def capture_membership(s, key, plan, path, lo, hi, period, holdings, parts):
    p = s.p
    clock = key[0]
    outside = {}
    for i in range(lo, hi):
        roster = {s.issuer[j] for j in s.books[clock, i]["fund"]}
        now = path.holdings[i]
        extra = {j for j in now if s.issuer[j] not in roster}
        outside[i] = extra
        holdings.append(
            dict(
                **fields(key),
                period=period,
                day=p.days[i],
                signal=p.days[i - 1],
                eligible=len(s.groups[clock, i][key[2]]),
                stocks=" ".join(sorted(p.tickers[list(now)])),
                outside=" ".join(sorted(p.tickers[list(extra)])),
                outside_weight=sum(now[j] for j in extra),
                held=len(now),
                trade_count=path.trades[i],
                changes=i in plan,
                turn=path.turn[i],
                krw=path.krw[i],
            )
        )
    for (i, sym, leg), value in exposures(s, path, lo, hi).items():
        if leg == "currency":
            cls = "fx"
        else:
            j = p.id[sym]
            cls = "outside" if j in outside[i - int(leg == "gap")] else "held"
        parts.append(
            dict(
                **fields(key),
                period=period,
                day=p.days[i],
                symbol=sym,
                part=leg,
                status=cls,
                contribution=value,
            )
        )


def fixed(s, modes=METHODS):
    p = s.p
    lines, holdings, parts, records = [], [], [], []
    for key in u.designs():
        clock, cap, pool, rule = key
        for start, windows in fq.periods(s, key).items():
            plan = s.plan(key, start)
            for mode in modes:
                audit = (
                    clock == "known"
                    and pool in ("inside", "large", "fund", "plus")
                    and cap != "global"
                )
                paths = results(s, plan, mode, audit)
                for period, (lo, hi) in windows.items():
                    lines.append(
                        dict(
                            **fields(key),
                            method=mode,
                            period=period,
                            first=p.days[lo],
                            last=p.days[hi - 1],
                            n=hi - lo,
                            **metrics(paths, lo, hi),
                        )
                    )
                if clock != "known" or start not in (p.nov, p.dec):
                    continue
                label = "new11" if start == p.nov else "new12"
                if mode == "open":
                    capture_membership(s, key, plan, paths[0], start, p.t, label, holdings, parts)
                for idx, path in enumerate(paths):
                    m = u.t.CLOCKS[idx] if mode == "quote" else 0
                    for i in range(start, p.t):
                        records.append(
                            dict(
                                **fields(key),
                                period=label,
                                method=mode,
                                minute=m,
                                day=p.days[i],
                                krw=path.krw[i],
                                usd=path.usd[i],
                                turn=path.turn[i],
                                trades=path.trades[i],
                            )
                        )
    return tuple(map(pd.DataFrame, (lines, holdings, parts, records)))


def walk(s):
    p = s.p
    choices = []
    summary = []
    for style, left, right, info, plan in fq.past(s):
        choices.extend(dict(style=style, **item) for item in info)
        start = p.oct if style == "fixed" else p.first[9]
        controls = {"chosen": plan, "narrow": s.plan(left, start), "wide": s.plan(right, start)}
        for model, source in controls.items():
            for mode in METHODS:
                paths = results(s, source, mode)
                for period in ("Q4", "Nov+", "Dec"):
                    lo, hi = p.windows[period]
                    summary.append(
                        dict(
                            style=style,
                            cap=left[1],
                            rule=left[3],
                            side=model,
                            method=mode,
                            period=period,
                            **metrics(paths, lo, hi),
                        )
                    )
    return u.save("choices", choices), u.save("walk", summary)


def restart(s):
    p = s.p
    cases = []
    for left, right in fq.main_pairs():
        for start in range(p.nov, p.t - 4):
            end = min(start + 20, p.t)
            for mode in ("open", "quote"):
                paths = [results(s, s.plan(key, start, end), mode) for key in (left, right)]
                for width in (5, 10, 20):
                    if start + width > end:
                        continue
                    low, high = [metrics(r, start, start + width) for r in paths]
                    cases.append(
                        dict(
                            cap=left[1],
                            rule=left[3],
                            method=mode,
                            width=width,
                            first=p.days[start],
                            last=p.days[start + width - 1],
                            narrow=low["ret"],
                            wide=high["ret"],
                            gap=high["ret"] - low["ret"],
                        )
                    )
    z = u.save("starts", cases)
    a = (
        z.groupby(["cap", "rule", "method", "width"])
        .gap.agg(
            n="size", win=lambda x: (x > 1e-12).sum(), median="median", worst="min", best="max"
        )
        .reset_index()
    )
    assert all(a.n == 30 - a.width)
    return u.save("start_summary", a)


def omit(z):
    """Jointly omit dates from each account, then average compounded quote account returns."""
    rows = []
    for (period, mode), g in z.groupby(["period", "method"]):
        data = g.pivot(index=[*KEY, "minute"], columns="day", values="krw").sort_index()
        days = data.columns.to_numpy()
        n = len(days)
        assert n == {"new11": 29, "new12": 9}[period]
        leave = {f"omit{k}": np.array(list(combinations(range(n), k))) for k in (1, 3)}
        leave["block5"] = np.arange(n - 4)[:, None] + np.arange(5)
        for left, right in fq.main_pairs():
            for test, loc in leave.items():
                values = []
                for key in (left, right):
                    mat = 1 + data.loc[key].to_numpy()
                    ret = (mat.prod(axis=1)[:, None] / mat[:, loc].prod(axis=2)).mean(axis=0) - 1
                    values.append(ret)
                x, y = values
                edge = y - x
                worst = int(np.argmin(edge))
                mask = np.ones(n, dtype=bool)
                mask[loc[worst]] = False
                for key, sub in zip((left, right), values, strict=True):
                    direct = (1 + data.loc[key].to_numpy()[:, mask]).prod(axis=1).mean() - 1
                    close(direct, sub[worst])
                rows.append(
                    dict(
                        period=period,
                        method=mode,
                        cap=left[1],
                        rule=left[-1],
                        test=test,
                        n=len(edge),
                        win=int((edge > 1e-12).sum()),
                        min_gap=edge[worst],
                        dates=" ".join(days[loc[worst]]),
                        low=x[worst],
                        high=y[worst],
                    )
                )
    return u.save("omission", rows)


def selection_only(s):
    """One-session USD diagnostic, no overnight carry and no search over entry dates."""
    p = s.p
    rows = []
    for i in range(p.july + 1, p.t):
        for cap, pools in [("sector", ["inside", "large", "outside"]), ("plain", ["fund", "plus"])]:
            for pool in pools:
                for factor in ("volume", "relative"):
                    key = "known", cap, pool, ("down" if factor == "relative" else "reset")
                    ids = s.basket(*key).step(u.RULES[key[3]], i, {})
                    valid = [j for j in ids if np.isfinite(p.op[i, j])]
                    ret = sum(p.cl[i, j] / p.op[i, j] - 1 for j in valid) / 5
                    rows.append(
                        dict(
                            day=p.days[i],
                            cap=cap,
                            pool=pool,
                            signal=factor,
                            names=" ".join(sorted(p.tickers[list(ids)])),
                            filled=len(valid),
                            usd=ret,
                        )
                    )
    return u.save("intraday", rows)


def main():
    s = u.Study(quotes=True)
    u.save("timing", s.logs)
    u.save("pool_size", s.counts)
    anchors(s)
    fixed_rows, ledger, parts, z = fixed(s)
    cross_check(fixed_rows)
    for label, obj in zip(
        ["returns", "ledger", "attribution", "daily"], [fixed_rows, ledger, parts, z], strict=True
    ):
        u.save(label, obj)
    print("account rows", len(fixed_rows), flush=True)
    selection_only(s)
    omit(z)
    walk(s)
    restart(s)
    print("verified", u.lock(), flush=True)


if __name__ == "__main__":
    main()
