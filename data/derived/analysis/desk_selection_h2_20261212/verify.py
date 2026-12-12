"""Recheck run artifacts, as-of timing, account arithmetic and prospective records offline."""

from __future__ import annotations

from collections import Counter
from copy import copy
import json
import sys

import numpy as np
import pandas as pd

import forward as F
import secondary
import cap
import blend
import experiment
from acquire import SAMPLE
from cap_check import switched
from selection import (
    Features,
    HERE,
    EXIT,
    manifest,
    PERIODS,
    setup,
    table,
    load,
    volumes,
    lock,
    configs,
)
from evaluate import attach_highs, realize
from engine import run, stats
from highs import PROOF
from restarts import EXTRA
from scores import Liquid, make_plan


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-9, rtol=2e-9)


def locks():
    keys = [lock(), blend.lock(), cap.verify(), secondary.check()]
    for src in (
        SAMPLE,
        EXTRA,
        PROOF,
        cap.ADDED,
        EXIT / "start_manifest.json",
        EXIT / "observations_manifest.json",
    ):
        keys.append(manifest.sha12(manifest.verify(src)))
    print("Verified inputs", *keys, flush=True)


def prior():
    def match(old, paths, keys):
        joined = old.merge(paths, on=keys, validate="1:1", suffixes=("_old", "_new"))
        assert len(old) == len(joined)
        for key in ("ret", "dd", "low", "worst", "turn", "exposure", "usd"):
            close(joined[key + "_old"], joined[key + "_new"])
        return len(old)

    fresh = pd.read_csv(EXIT / "start_sweep.csv")
    fresh = fresh.query("rule in ['hold','L1','L3']").rename(
        columns={"rule": "exit", "span": "window"}
    )
    fresh["name"] = fresh.name.map({"old": "available", "volume": "all_07"})
    fresh["window"] = fresh.window.map({"to_end": "end", "three": "first3"})
    sales = table("exit")
    paths = pd.concat([table("starts"), sales[sales.start != "carry"]])
    first = match(fresh, paths, ["name", "method", "window", "exit", "start"])
    prev = pd.read_csv(EXIT / "stress.csv")
    prev = prev[
        prev.method.isin(["open", "quote"])
        & prev.rule.isin(["hold", "L1", "L3", "T3x1"])
        & (prev.window != "Aug+")
    ].rename(columns={"rule": "exit"})
    prev["name"] = prev.name.map(
        {"old": "desk", "volume": "switch_07", "monthly": "monthly", "daily": "all_07"}
    )
    carry = pd.concat([table("evaluation"), sales[sales.start == "carry"]])
    last = match(
        prev,
        carry,
        ["name", "method", "window", "exit", "start"]
        if "start" in prev
        else ["name", "method", "window", "exit"],
    )
    print("Prior study matches", first, last, flush=True)


def grids(p):
    a, b, c = [table(k).set_index("name", drop=False) for k in ("grid", "blend", "cap")]
    mat = cap.merged(table("cap_daily").set_index("day"))
    assert mat.shape == (115, 4386) and mat.columns.is_unique and mat.index.equals(p.days[p.july :])
    assert np.isfinite(mat.to_numpy()).all()
    for frame, expected, spec in (
        (a, 3814, configs()),
        (b, 540, blend.grid()),
        (c, 72, cap.configs()),
    ):
        assert (
            len(frame) == expected
            and frame.index.is_unique
            and set(frame.index) == {k.name for k in spec}
        )
        close((1 + mat[frame.index]).prod() - 1, frame.H2)
    phased = table("phase")
    assert len(phased) == 8894 and not phased.duplicated(["name", "phase"]).any()
    by = phased.groupby("name")
    close(by.size().reindex(a.index), a.phases)
    for k in PERIODS:
        for field, func, output in [
            (k, "mean", k),
            (k, "min", k + "_min"),
            (k + "_dd", "mean", k + "_dd"),
            (k + "_dd", "min", k + "_worst"),
        ]:
            close(by[field].agg(func).reindex(a.index), a[output])
    for role, choices in load("picks").items():
        for label, meta in choices.items():
            assert experiment.pick(a[a.role == role], label)["chosen"] == meta["chosen"]
    for role, choices in load("blend_picks").items():
        for label, meta in choices.items():
            assert blend.choose(b[b.role == role], label)["chosen"] == meta["chosen"]
    for label, meta in load("cap_picks").items():
        assert cap.choose(c, label)["chosen"] == meta["chosen"]
    print("All 4386 grids, 8894 phases and time-ordered choices agree", flush=True)
    if "--bias" in sys.argv:
        from gbrc import overfit

        for label, line in load("cap_bias").items():
            assert overfit.report_line(mat.to_numpy(), mat.columns.get_loc(label), 16) == line
        print("CSCV-PBO, DSR and effective trials agree", flush=True)


def data_checks(p):
    z = pd.concat([table(k) for k in ("quotes", "restart_quotes", "cap_quotes")])
    assert len(z) == 57570 and not z.duplicated(["day", "symbol", "minute"]).any()
    assert Counter(z.minute) == {5: 19190, 15: 19190, 25: 19190}
    assert z.bid.isna().equals(z.ask.isna()) and z.bid.isna().sum() == 7
    assert z[z.bid.isna()].day.max() < p.days[p.oct]
    cap.attach(p)
    attach_highs(p)
    for name in (
        "exit",
        "cap_exit",
        "evaluation",
        "cap_evaluation",
        "cap_starts",
        "starts",
        "cap_controls",
        "combinations",
    ):
        t = table(name)
        keys = ["attack", "defense"] if "attack" in t else ["name", "start", "exit"]
        assert not t.duplicated(keys + ["window", "method"]).any(), name
        assert np.isfinite(t[["ret", "dd", "worst", "low", "fee10", "fee25"]].to_numpy()).all()
        assert (
            (t.dd <= 1e-12).all()
            and (t.dd >= t.worst - 1e-10).all()
            and (t.ret >= t.low - 1e-10).all()
        )
        assert (t.ret >= t.fee10 - 1e-10).all() and (t.fee10 >= t.fee25 - 1e-10).all()
        assert not t.missing_high.max()
    for name in ("cap_restart_quote", "cap_restart_open", "restarts"):
        t = table(name)
        assert not t.duplicated(["name", "start", "method", "h"]).any()
        assert np.isfinite(t[["ret", "dd", "low"]]).all().all()
    z = table("effects")
    close(z.full - z.base, z[["size", "signal", "limit", "risk"]].sum(axis=1))
    d = table("segments")
    close(d.ret, d.attack + d.defense + d.fx)
    assert (d[d.window == "Nov+"].defensive_days == 29).all() and (
        d[d.window == "Q4"].defensive_days == 43
    ).all()
    print(
        "Quote windows, fixed-duration returns, execution and decomposition identities agree",
        flush=True,
    )


def timing(x, b):
    """Change every Nov-Dec input, including later labels. Earlier outputs must not move."""
    p = x.p
    k = p.nov
    q = copy(p)
    for name in ("cl", "op", "raw", "maturity", "vol", "dollars"):
        a = getattr(p, name).copy()
        a[k:] *= np.linspace(0.9, 1.2, a.shape[1])[None, :]
        setattr(q, name, a)
    q.scores = Liquid(q).volume_scores()
    y = Features(q)
    b2 = blend.Blended(y)
    assert not np.allclose(x.scores["large", "rv"][k], y.scores["large", "rv"][k], equal_nan=True)
    for key in x.orders:
        np.testing.assert_array_equal(x.orders[key][:k], y.orders[key][:k])
        close(x.scores[key][:k], y.scores[key][:k])
    for key in x.weights:
        close(x.weights[key][:k], y.weights[key][:k])
    for (method, i), order in b.orders.items():
        if i < k:
            assert order == b2.orders[method, i] and b.size[i] == b2.size[i]
    for a in (*F.CANDIDATES.values(), *secondary.CASES.values()):
        if isinstance(a, blend.Blend):
            left, right = b.plan(a), b2.plan(a)
        else:
            left, right = cap.plan(x, a), cap.plan(y, a)
        assert {i: w for i, w in left.items() if i <= k} == {
            i: w for i, w in right.items() if i <= k
        }
    assert x.plan(volumes(7)) == make_plan(p, p.scores)
    assert x.plan(volumes(7, "switch")) == p.volplan
    t = x.plan(experiment.TIME)
    original = x.attack.plan("TIME.res60.nav")
    assert x.attack.check()[0] == 504 and t.keys() == original.keys()
    for i, z in t.items():
        assert set(z) == set(original[i])
        close(list(z.values()), [original[i][j] for j in z])
    print(
        "Future perturbation, 28 rankings, adaptive coefficients, weights and 504 fund observations agree",
        flush=True,
    )


def independent_ledger(p, src, minute):
    """Revalue at every close. For nonzero spreads solve the budget by bisection."""
    qty = {}
    prev = cash = 1.0
    krw, turn = p.fx_ret.copy(), np.zeros(p.t)
    for i in range(min(src), p.t):
        for j, amount in p.terminal.get(i, {}).items():
            if j in qty:
                cash += amount * qty.pop(j)
        if i in src:
            w = {j: a for j, a in src[i].items() if np.isfinite(p.op[i, j])}
            if minute is None:
                qr = {j: (p.op[i, j], p.op[i, j]) for j in w.keys() | qty.keys()}
            else:
                qr = p.quotes[minute][i]
                absent = (set(qty) | set(w)) - set(qr)
                assert all((i, j) in p.blank[minute] for j in absent)
                if set(qty) & absent:
                    raise AssertionError("Cancellation requires separate replay")
                w = {j: a for j, a in w.items() if j in qr}
            keys = set(qty) | set(w)
            mid = {j: sum(qr[j]) / 2 for j in keys}
            value = cash + sum(qty[j] * mid[j] for j in qty)
            inv = {j: w.get(j, 0) / mid[j] for j in keys}
            left, right = 0.0, value
            for _ in range(53 if minute else 1):
                nav = (left + right) / 2 if minute else right
                change = {j: nav * inv[j] - qty.get(j, 0) for j in keys}
                signed = [d * qr[j][int(d > 0)] for j, d in change.items()]
                after = cash - sum(signed)
                if after < nav * (1 - sum(w.values())):
                    right = nav
                else:
                    left = nav
            turn[i] = sum(map(abs, signed)) / value
            cash = after
            assert cash > -1e-10
            qty = {j: nav * inv[j] for j in w}
        end = cash + sum(a * p.cl[i, j] for j, a in qty.items())
        krw[i] = end * p.fx[i] / (prev * p.fx[i - 1]) - 1
        prev = end
    return krw, turn


def accounting(x, b):
    p = x.p
    plans = {
        "desk": p.old,
        "switch_07": p.volplan,
        "switch_cap5": switched(x),
        "all_07": x.plan(volumes(7)),
        "cap5": cap.plan(x, cap.LEAD),
        "all_pairRisk6": b.plan(F.CANDIDATES["pair6"]),
        "switch_pairRisk6": b.plan(blend.strategies()["switch_pairRisk6"]),
    }
    tab = pd.concat(
        [
            table("cap_controls"),
            table("evaluation").query("name in ['switch_07','switch_pairRisk6']"),
        ]
    )
    for label, src in plans.items():
        for method in ("quote", "open"):
            paths = realize(p, src, method)
            for m, result in zip((5, 15, 25) if method == "quote" else (None,), paths, strict=True):
                y, t = independent_ledger(p, src, m)
                close(y[p.july :], result.krw[p.july :])
                close(t[p.july :], result.turn[p.july :])
            for k in PERIODS:
                lo, hi = p.windows[k]
                r = tab[(tab.name == label) & (tab.method == method) & (tab.window == k)]
                assert len(r) == 1
                z = np.mean([stats(path.krw[lo:hi]) for path in paths], axis=0)
                close(z, r[["ret", "dd"]].values[0])
    print("28 independent price and turnover ledgers agree", flush=True)


def prospective(x, b):
    p = x.p
    _, current = F.validate()
    assert current[0]["session"] == "2026-12-14" and current[0]["through_signal"] is None
    history = []
    last = None
    for i in range(p.july - 1, p.t - 1):
        last = dict(symbols=F.choose(p, x, b, i, last), signal=p.days[i], session=p.days[i + 1])
        history.append(last)
    y = F.settled(p, x, history)
    assert y["first"]["count"] == 20 and y["last"]["count"] == 115
    assert y["first"] == F.settled(p, x, history[:20])["first"]
    for key, a in F.CANDIDATES.items():
        plan = (b if isinstance(a, blend.Blend) else x).plan(a)
        r = run(p, plan)
        close(stats(r.krw[p.july :])[0], y["last"]["results"][key]["krw"])
    summary = secondary.summary(p, x, history)
    assert summary == secondary.summary(p, x, history[:20]) and summary["fixed"]
    for key, a in secondary.CASES.items():
        src = secondary.locked_plan(p, x, history, a)
        assert src == cap.plan(x, a)
        close(summary["comparisons"][key]["krw"], stats(run(p, src).krw[p.july : p.july + 20])[0])
    broken = history[:9] + history[10:]
    first = secondary.summary(p, x, broken)
    assert first["interrupted"] and first["observed"] == 9 and not first["fixed"]
    assert F.settled(p, x, broken)["pass_first20"] is None
    # Apply the extended, large-only coverage convention to the available history.
    q = copy(p)
    q.market = q.market.iloc[:-1]
    y, b2 = F.inputs(q)
    for i in range(p.july - 1, p.t):
        assert x.ordered["large", "rv"][i] == y.ordered["large", "rv"][i]
        assert b.orders["pair", i] == b2.orders["pair", i]
    print(
        "115 sessions replayed sequentially. Fixed 20-day checkpoint, gap and coverage tests agree",
        flush=True,
    )


def page():
    src = (HERE / "compare.html").read_text(encoding="utf8")
    assert "__INPUT__" not in src
    data = json.loads(src.split('id="data">', 1)[1].split("</script>", 1)[0])
    assert len(data["grid"]) == 4386 and len(data["rows"]) == len(data["sales"]) == 22
    assert sum(bool(r[-1]) for r in data["grid"]) == 6
    assert len(data["size"]) == 36 and all(len(rows) == 20 for rows in data["size"].values())
    assert len(data["sizeholds"]) == 44
    for label, rows in data["sizeholds"].items():
        window, method, h = label.split("|")
        assert len(rows) == 20 and all(
            r[5] == len(data["dates"][window]) - int(h) + 1 for r in rows
        )
        if label in data["horizons"]:
            for n in (7, 14):
                r = next(v for v in rows if v[0] == n)
                hrow = data["horizons"][label][f"all_{n:02d}"]
                np.testing.assert_allclose(r[1:], hrow, atol=1.1e-5)
    for label, rows in data["rows"].items():
        _, window, method = label.split("|")
        mode = "fresh" if label.startswith("fresh") else "all"
        for n in (7, 14):
            vals = next(z for z in data["size"]["|".join((mode, window, method))] if z[0] == n)
            row = rows[f"all_{n:02d}"]
            np.testing.assert_allclose(vals[1:], [row["ret"], row["dd"], row["low"]], atol=1.1e-5)
        for key, row in rows.items():
            assert len(row["curve"]) == 1 + len(data["dates"][window])
            assert row["curve"][0] == 0 and row["curve"][-1] == row["ret"]
            assert len(row["clocks"]) == (1 if method == "open" else 3)
            assert abs(np.mean(row["clocks"]) - row["ret"]) < 1.01e-5
        assert set(data["sales"][label]) <= set(rows)
        for k, v in data["sales"][label].items():
            assert len(v) == 5 and v["hold"][0] == rows[k]["ret"]
    print("22 comparison states, exits, chart endpoints and all size tables agree", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Do not run verification with optimization enabled.")
    locks()
    p = setup()
    prior()
    grids(p)
    data_checks(p)
    x, b = F.inputs(p)
    timing(x, b)
    accounting(x, b)
    prospective(x, b)
    page()
    print("Selection study OK")


if __name__ == "__main__":
    main()
