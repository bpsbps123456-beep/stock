"""Repeatable cross-checks for the frozen research, including cut-and-recompute causality tests."""

import copy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from market import (
    HERE,
    PRIOR,
    MONDAY,
    OCT,
    MIN,
    DAY,
    END,
    WIN,
    prior,
    read,
    write_json,
    chart,
    extend,
    tradable,
    kst,
)
from rules import Engine, BASE, metrics
from blind import snapshots, row_at
from forecasts import predictions, locked
from warning import observations, facts
from danger import review_inputs
from grid import read_picks, trial_sets, stream
from stops import alternatives, score
from holdout import CUT, OPEN, register
from gbrc import manifest


def clip(m, t):
    """Erase future price, volume and aggregate price rows, retaining the exchange calendar."""
    c = copy.copy(m)
    i = m.ends.searchsorted(t, "right")
    for k in [*"tohlcv", "ends", "wall", "rth", "auction", "ok", "feed"]:
        setattr(c, k, getattr(m, k)[:i].copy())
    c.n = i
    c.available = m.available[m.available < i]
    k = m.dates.searchsorted(t, "left")
    c.dates, c.daily, c.ema = m.dates[:k], m.daily[:k], m.ema[:k]
    assert c.ends[-1] <= t
    return c


def prefixes(m, df, warning):
    mm = extend(m, read("before_open.csv"))
    all_times = sorted(set(df.cutoff) | set(warning.cutoff))
    n = 0
    alert = {v.t: v for v in Engine(m).candidates(BASE)}
    for i, t in enumerate(all_times):
        x = clip(mm, t)
        z = chart(x)
        for row in df[df.cutoff == t].itertuples():
            result = row_at(x, z, row.kind, t)
            for key in ("id", "ready", "last_trade_min_end", "last_bar_end"):
                assert result[key] == getattr(row, key)
            assert json.loads(result["packet"]) == json.loads(row.packet), row.id
            n += 1
        for w in warning[warning.cutoff == t].itertuples():
            a = alert[w.plan]
            assert facts(x, z, a.i, w.cutoff, a.risk) == json.loads(w.packet), w.id
            n += 1
        if i % 80 == 0:
            print("prefix bars", i, len(all_times), flush=True)
    assert n == len(df) + len(warning)
    return dict(cutoffs=len(all_times), packets=n)


def locks():
    records = {}
    for path in sorted(HERE.glob("*_manifest.json")):
        m = manifest.verify(path)
        assert all(not Path(x["path"]).is_absolute() for x in m["files"])
        hashed = "\n".join(v["path"] + " " + v["sha256"] for v in m["files"])
        assert hashlib.sha256(hashed.encode()).hexdigest() == m["combined_sha256"]
        records[path.name] = manifest.sha12(m)
    return records


def indicators(e):
    m = e.m
    prepare = prior.prepare(m, e.z, "70")
    events = e.candidates(BASE)
    assert len(prepare) == len(events) == 309
    for (t, i, j, s, g), ev in zip(prepare, events):
        assert (t, i, j) == (ev.t, ev.i, ev.j)
        assert np.isclose(s, m.o[ev.i] - 1.5 * ev.risk) and np.isclose(g, m.o[ev.i] + 4.5 * ev.risk)
    official = prior.fill(m, prepare, "15m_70", False)
    trades = e.simulate(BASE)
    assert len(trades) == len(official) == 158
    assert [(x.entry, x.exit, x.sold, x.why) for x in trades] == [
        (x.entry, x.exit, x.sold, x.why) for x in official
    ]
    prev = pd.read_csv(PRIOR / "minute_daily.csv")
    np.testing.assert_allclose(e.daily(trades), prev.SOXS_lag1_15m_70, rtol=1e-9, atol=1e-11)
    reg = prior.fill(m, prepare, "15m_70", True)
    assert [(x.entry, x.exit) for x in reg] == [
        (x.entry, x.exit) for x in e.simulate(BASE, regular=True)
    ]
    assert np.all((e.long.sum(axis=1) == e.z.long) & (e.short.sum(axis=1) == e.z.short))
    filled = alternatives(e)
    out = pd.DataFrame(score(filled))
    np.testing.assert_allclose(
        out.iloc[:, 1:].values.astype(float),
        read("stop_summary.csv").iloc[:, 1:].values.astype(float),
        rtol=1e-9,
        atol=1e-10,
        equal_nan=True,
    )
    return dict(
        eligible=len(events),
        trades=len(trades),
        days=len(prev),
        stops=int((filled.why == "stop").sum()),
    )


def audit_ledger(m):
    count = 0
    files = 0
    for path in HERE.glob("*_ledger.csv"):
        if path.name.startswith("extra"):
            continue
        data = read(path.name)
        for _, g in data.groupby("book"):
            assert (
                (g.plan <= g.entry).all()
                and (g.entry < g.exit).all()
                and tradable(g.entry.to_numpy()).all()
            )
            assert np.all(g.exit.values[:-1] <= g.plan.values[1:])
            pos = g.exit <= END
            sold = np.where(pos, g.sold, m.mark(END))
            np.testing.assert_allclose(sold / g.paid - 1, g.ret, atol=1e-9)
            assert (g.plan_kst == g.plan.map(kst)).all()
            count += len(g)
        files += 1
    return dict(ledgers=files, trades=count)


def select_tests(e):
    original = read("grid.csv").set_index("tag")
    p = read_picks()
    allsets = trial_sets()
    n = 0
    assert len(original) == 6126 and original.index.is_unique
    for group, configs in allsets.items():
        g = original.loc[[s.tag for s in configs]]
        sel = p[group]
        assert g.q3_cum.round(11).idxmax() == sel["fixed"]
        assert g.floor.round(11).idxmax() == sel["robust"]
        assert (
            list(g.q3_cum.round(11).sort_values(ascending=False, kind="stable").index[:5])
            == sel["five"]
        )
        for k in (10, 11, 12):
            assert g[f"t{k}_cum"].round(11).idxmax() == sel["rolling"][k - 10]
        for mode in ("fixed", "rolling", "hindsight", "robust"):
            xs = stream(e, sel, mode)
            z = read("forward.csv")
            for win, (a, b) in WIN.items():
                if a < OCT:
                    continue
                obs = z[(z.group == group) & (z.rule == mode) & (z.window == win)].iloc[0]
                values = metrics(e.m, xs, a, b)
                for col in ("n", "cum", "cost25", "mdd", "pending"):
                    assert np.isclose(values[col], obs[col], atol=1e-9)
                    n += 1
    dd = read("adapt_selection.csv")
    assert np.all(dd.learn_end <= dd.from_t)
    if (HERE / "lookback_detail.csv").exists():
        raw = read("lookback_detail.csv")
        z = read("mean_lookback.csv")
        for x in z.itertuples():
            compare = raw[(raw.group == x.group) & (raw.window == x.window) & (raw.case == x.case)]
            assert len(compare) == 3 and abs(compare["cum"].mean() - x.cum) < 1e-9
    return dict(grid=len(original), forward_values=n, decisions=len(dd))


def check_calls(e, snap):
    daily, signals = locked()
    pred = predictions(e.m, snap)
    for col in ("logit", "freq", "training", "last_label"):
        np.testing.assert_allclose(pred[col], daily[col], atol=1e-8)
    truth = read("daily_outcomes.csv")
    assert len(truth) == 113 and (truth.exit < MONDAY).all()
    assert (truth.cutoff + 5 * MIN <= truth.entry).all() and (
        truth.cutoff + 570 * MIN == truth.exit
    ).all()
    np.testing.assert_allclose(truth.sold / truth.paid - 1, truth.ret, atol=1e-9)
    assert (signals.cutoff < END).all() and len(signals) == 311
    for trial in ("gemma_daily", "gemma_signal", "risk_calls", "warning_gemma"):
        z = read(trial + ".csv")
        assert (
            z.id.is_unique
            and z.sha256.is_unique
            and (
                pd.to_datetime(z.created, utc=True).astype("datetime64[ns, UTC]").astype("int64")
                < CUT
            ).all()
        )
    v = read("regret_calls.csv")
    assert (v.last_label < v.cutoff).all()
    d = read("ai_accounts.csv")
    for u in read("placebo.csv").itertuples():
        if u.model != "risk":
            x = d[(d.group == u.model) & (d.rule == "stop") & (d.window == u.window)].iloc[0]
            assert abs(u.cum - x.cum) < 1e-9
    a = read("ai_ledger.csv")
    assert (
        a[a.book == "trigger_gate"].entry.to_numpy() == a[a.book == "base_base"].entry.to_numpy()
    ).all()
    return dict(graded=len(truth), forecast_signals=len(signals), predictions=len(daily))


def verify_day():
    day, plan = register()
    assert plan["after"] == CUT and plan["horizon"] == OPEN
    if not (HERE / "extra_open.csv").is_file():
        return {"graded": False}
    early = read("extra_open.csv")
    assert set(early.end_et) == {"2026-12-14 09:30"}
    assert (early[early.prospective].start_et == "2026-12-14 03:00").all()
    if not (HERE / "extra_direction.csv").exists():
        return {"graded": "open"}
    y = read("extra_direction.csv")
    pd.testing.assert_frame_equal(early, y[y.end_et == "2026-12-14 09:30"].reset_index(drop=True))
    assert (read("open_prices.csv").t < read("finish_prices.csv").t.iloc[0]).all()
    explicit = read("extra_ledger.csv")
    expected = read("extra_day.csv")
    for u in expected.itertuples():
        z = explicit[explicit.rule == u.rule]
        assert len(z) == u.n and abs(np.prod(1 + z.ret) - 1 - u.cum) < 1e-9
    return {
        "graded": "complete",
        "bars": len(read("open_prices.csv")) + len(read("finish_prices.csv")),
    }


def run(complete):
    rec = {"inputs": locks()}
    snap = snapshots()
    m = prior.tape("SOXS")
    e = Engine(m)
    rec["market"] = indicators(e)
    rec["timing"] = check_calls(e, snap)
    rec["search"] = select_tests(e)
    rec["ledger"] = audit_ledger(m)
    warning = review_inputs()
    same = observations(e)
    pd.testing.assert_frame_equal(
        same, warning.sort_values("id")[same.columns].reset_index(drop=True)
    )
    assert not ((warning.cutoff + 540 * MIN) // DAY).duplicated().any()
    rec["extra"] = verify_day()
    if complete:
        rec["prefix"] = prefixes(m, snap, warning)
        write_json(rec, "checks.json")
    print(rec)


if __name__ == "__main__":
    run("--full" in sys.argv)
