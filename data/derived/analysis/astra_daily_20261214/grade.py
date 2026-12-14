"""Grade each frozen call exactly once and replay choices on the shared account clock."""

from dataclasses import replace
import numpy as np
import pandas as pd
from forecasts import MODELS, Decisions, locked, prices, classify
from market import HERE, END, MIN, WIN, Trade, save, read, prior, kst, seal
from rules import BASE, Engine, windows, rows
from stops import alternatives, regret_model, attach
from account import Clock


def daily_truth(m, d):
    out = []
    for x in d[d.cutoff < END].itertuples():
        ix = prices(m, x.cutoff)
        if ix is None:
            continue
        i, j = ix
        close = m.closes[m.closes.searchsorted(m.t[j])]
        assert close > m.t[j] and close - m.t[j] <= 390 * MIN
        out.append(
            dict(
                id=x.id,
                entry=m.t[i],
                exit=m.t[j],
                start=kst(m.t[i]),
                end=kst(m.t[j]),
                paid=m.o[i],
                sold=m.o[j],
                ret=m.o[j] / m.o[i] - 1,
                close_at=close,
                rth=m.auction_px(close) / m.o[i] - 1,
            )
        )
    z = d.drop(columns="packet").merge(pd.DataFrame(out), on="id", validate="one_to_one")
    assert (
        z.entry.is_monotonic_increasing and (z.exit.to_numpy()[:-1] < z.cutoff.to_numpy()[1:]).all()
    )
    return z


def trigger_truth(e, s):
    m = e.m
    events = {x.t: x for x in e.candidates(BASE)}
    base = {x.plan: x for x in e.simulate(BASE)}
    out = []
    for x in s.itertuples():
        ev = events.get(x.cutoff)
        if ev is None:
            continue
        i = ev.i
        horizon = m.t[i] + 240 * MIN
        j = m.ends.searchsorted(horizon, "right") - 1
        if horizon > END or horizon - m.ends[j] > 5 * MIN:
            continue
        q = base.get(x.cutoff)
        out.append(
            dict(
                id=x.id,
                entry=m.t[i],
                exit=horizon,
                start=kst(m.t[i]),
                end=kst(horizon),
                paid=m.o[i],
                sold=m.c[j],
                ret=m.c[j] / m.o[i] - 1,
                actual=q is not None,
                book_ret=q.ret(m) if q else np.nan,
                book_exit=q.why if q else "",
            )
        )
    return s.drop(columns="packet").merge(pd.DataFrame(out), on="id", validate="one_to_one")


def calls(d, s, regret):
    dec = {k: Decisions.from_table(d, k) for k in MODELS if k != "always"}
    dec["trigger"] = Decisions.from_table(s, "gemma", True)
    dec["regret"] = Decisions.from_table(regret, "logit", True)
    return dec


def direct(truth, name):
    return [
        Trade(i, name, x.cutoff, x.entry, x.exit, x.paid, x.sold, "open_0930")
        for i, x in enumerate(truth.itertuples())
        if classify(getattr(x, name)) > 0
    ]


def average(v):
    return np.mean(v) if len(v) else np.nan


def score(r, p):
    up, down = p >= 55, p <= 45
    go = r > 0
    no = r < 0
    use = (up | down) & (go | no)
    right = (up & go) | (down & no)
    return dict(
        n=len(r),
        positive=go.sum(),
        negative=no.sum(),
        flat=(r == 0).sum(),
        up=up.sum(),
        up_ok=(up & go).sum(),
        down=down.sum(),
        down_ok=(down & no).sum(),
        neutral=(~(up | down)).sum(),
        made=use.sum(),
        right=right.sum(),
        hit=average(right[use]),
        buy_hit=average(go[up & (go | no)]),
        down_hit=average(no[down & (go | no)]),
        brier=average(((p / 100) - go.astype(float)) ** 2),
        confidence=average(p / 100),
        mean_up=average(r[up]),
        mean_down=average(r[down]),
        missed=(~up & go).sum(),
        avoided=(~up & no).sum(),
        miss_sum=r[~up & go].sum(),
        avoid_sum=-r[~up & no].sum(),
    )


def permute(z, k):
    """Random equal-count timing benchmark retaining exposure count in each calendar month."""
    rng = np.random.default_rng(20261214)
    dist = np.zeros(10000)
    y = 0.0
    for _, g in z.groupby(z.et.str.slice(0, 7)):
        r = np.log1p(g.ret.values)
        buys = g[k].values >= 55
        take = int(buys.sum())
        y += r[buys].sum()
        if take == 0:
            continue
        ix = rng.random((len(dist), len(r))).argsort(axis=1)[:, :take]
        dist += r[ix].sum(1)
    v = np.expm1(dist)
    return dict(
        cum=np.expm1(y),
        median=np.median(v),
        p025=np.quantile(v, 0.025),
        p975=np.quantile(v, 0.975),
        ge=(np.count_nonzero(dist >= y - 1e-12) + 1) / (len(dist) + 1),
    )


def grading(truth, trigger):
    scores = []
    tests = []
    for win, (a, b) in WIN.items():
        z = truth[truth.entry.between(a, b, inclusive="left")]
        for key in MODELS:
            for horizon, field in (("open", "ret"), ("regular_close", "rth")):
                scores.append(
                    dict(
                        window=win,
                        model=key,
                        horizon=horizon,
                        **score(z[field].values, z[key].values),
                    )
                )
            tests.append(dict(window=win, model=key, **permute(z, key)))
        t = trigger[trigger.entry.between(a, b, inclusive="left")]
        for horizon, v, field in (
            ("signal4h", t, "ret"),
            ("traded4h", t[t.actual], "ret"),
            ("book", t[t.actual], "book_ret"),
        ):
            scores.append(
                dict(
                    window=win,
                    model="trigger",
                    horizon=horizon,
                    **score(v[field].values, v.gemma.values),
                )
            )
    return scores, tests


def label_daily(e, xs, opts):
    force = opts.get("force")
    if force is None:
        return xs
    when = set(e.m.t[force])
    return [replace(x, why="daily") if x.exit in when and x.why == "opposite" else x for x in xs]


def accounts(e, truth, dc):
    for name in MODELS:
        yield name, "direct", direct(truth, name)
    yield "base", "base", e.simulate(BASE)
    for name, dec in dc.items():
        modes = (
            ("stop", "widen")
            if name == "regret"
            else (
                ("gate", "veto", "stop", "widen")
                if dec.event
                else ("review", "gate", "veto", "exit", "stop", "widen")
            )
        )
        for mode in modes:
            opts = dec.options(BASE, mode, e.m)
            yield name, mode, label_daily(e, e.simulate(BASE, **opts), opts)


def in_position(e, d):
    """What was actually knowable at a scheduled review? Compare liquidation to the taped exit."""
    base = e.simulate(BASE)
    out = []
    for y in d.itertuples():
        for x in base:
            if not (x.entry < y.cutoff and x.exit > y.entry):
                continue
            decision = e.m.mark(y.cutoff) / x.paid - 1
            # The fill is later than the decision and never a predictor.
            out.append(
                dict(
                    id=y.id,
                    cutoff=y.cutoff,
                    entry=x.entry,
                    check=y.start,
                    start=kst(x.entry),
                    finish=kst(x.exit),
                    pnl_then=decision,
                    sell=y.paid / x.paid - 1,
                    hold=x.ret(e.m),
                    hold_why=x.why,
                    hold_advantage=x.ret(e.m) - (y.paid / x.paid - 1),
                    **{k: getattr(y, k) for k in MODELS},
                )
            )
    return pd.DataFrame(out)


def daily_protection(e, dec):
    """Review all original alerts, including those filtered by the other policy, in one account."""
    result = []
    for k in ("chat", "gemma", "logit", "trigger", "regret", "score", "hour"):
        d = dec[k]
        for mode in (
            ("stop", "widen")
            if k == "regret"
            else (("gate", "stop", "widen") if d.event else ("review", "stop", "widen"))
        ):
            for case, opt in (
                ("lag1", {}),
                ("lag5", dict(delay=5)),
                ("regular", dict(regular=True)),
            ):
                opts = d.options(BASE, mode, e.m)
                xs = e.simulate(BASE, **opts, **opt)
                for r in windows(e.m, xs, k, mode):
                    if r["window"] in ("H2", "Q3", "Q4", "M12"):
                        result.append(dict(case=case, **r))
    return result


def grade():
    day, sig = locked()
    e = Engine(prior.tape("SOXS"))
    m = e.m
    truth = daily_truth(m, day)
    trigger = trigger_truth(e, sig)
    paired = alternatives(e)
    rg = regret_model(e, paired)
    lock = HERE / "regret_manifest.json"
    seal(
        lock,
        [HERE / "forecast_inputs_manifest.json", HERE / "regret_calls.csv"],
        "Forward-only recovery classifier. Prior resolved stops only.",
    )
    np.testing.assert_allclose(read("regret_calls.csv").logit, rg.logit, rtol=1e-10)
    dec = calls(day, sig, rg)
    save(truth, "daily_outcomes.csv")
    save(trigger, "signal_outcomes.csv")
    scores, tests = grading(truth, trigger)
    save(scores, "directions.csv")
    save(tests, "timing.csv")
    save(in_position(e, truth), "review_open.csv")
    save(attach(paired, dec), "stop_calls.csv")
    save(paired, "stop_decisions.csv")
    summary = []
    ledger = []
    c = Clock(m)
    pairs = []
    origin = c.curve(e.simulate(BASE))[0]
    always = c.curve(direct(truth, "always"))[0]
    for k, mode, xs in accounts(e, truth, dec):
        summary.extend(windows(m, xs, k, mode))
        ledger.extend(rows(m, xs, k + "_" + mode))
        v = c.curve(xs)[0]
        for name, (a, b) in WIN.items():
            if name in ("Q4", "H2"):
                pairs.append(
                    dict(
                        model=k,
                        mode=mode,
                        window=name,
                        **c.paired(v, always if mode == "direct" else origin, a, b),
                    )
                )
    save(summary, "ai_accounts.csv")
    save(ledger, "ai_ledger.csv")
    save(pairs, "ai_paired.csv")
    save(daily_protection(e, dec), "ai_execution.csv")
    print("daily and trigger counts", len(truth), len(trigger), len(sig), len(rg))
    print(
        pd.DataFrame(summary)
        .query("window=='Q4' and rule in ('direct','review','stop','widen','gate')")[
            ["group", "rule", "n", "cum", "mdd", "cost25"]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    grade()
