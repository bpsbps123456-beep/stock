"""Pair each realized trade with the same entry, same target and same opposite exit.
Single-entry counterfactuals are never compounded into an 'account'."""

import numpy as np
import pandas as pd
from market import END, MIN, WIN, save, kst, prior, lock_inputs
from rules import BASE, Spec, Engine, windows
from forecasts import parameters, fit_predict
from blind import row_at

STOPS = {"tight": 0.75, "base": 1.5, "wide": 3.0, "off": 0.0}
HORIZONS = (60, 240, 1440)


def pair(e, evt, sl):
    t, i, j, risk, _ = evt
    m = e.m
    paid = m.o[i]
    stop = paid - sl * risk if sl else -np.inf
    return prior.fill(m, [(t, i, j, stop, paid + BASE.tp * risk)], "fixed", False)[0]


def parts(e, x, evt):
    m = e.m
    row = dict(
        plan=x.plan,
        entry=x.entry,
        exit=x.exit,
        start=kst(x.entry),
        finish=kst(x.exit),
        paid=x.paid,
        sold=x.sold,
        actual=x.ret(m, e.end),
        why=x.why,
        atr=evt.risk,
        tie=x.tie,
    )
    for name, sl in STOPS.items():
        y = pair(e, evt, sl)
        if name == "base":
            assert (
                x.exit == y.exit
                and x.why == y.why
                and x.paid == y.paid
                and np.isclose(x.ret(m, e.end), y.ret(m, e.end))
            )
            continue
        row.update(
            {
                name: y.ret(m, e.end),
                name + "_exit": y.exit,
                name + "_end": kst(y.exit),
                name + "_why": y.why,
                name + "_delta": y.ret(m, e.end) - x.ret(m, e.end),
                name + "_sold": y.sold,
            }
        )
    if x.why != "stop":
        return row
    assert row["off_exit"] >= x.exit
    # Do not count any high or low in the minute the actual stop executed.
    end = min(e.end, row["off_exit"])
    i, j = m.t.searchsorted([x.exit, end])
    high = np.r_[m.h[i:j], x.paid * (1 + row["off"])]
    low = np.r_[m.l[i:j], x.paid * (1 + row["off"])]
    reached = high >= x.paid
    row["first_recovery"] = kst(np.r_[m.ends[i:j], end][reached][0]) if reached.any() else ""
    row["recovered"] = bool(reached.any())
    row["peak"] = high.max() / x.paid - 1
    row["trough"] = low.min() / x.paid - 1
    row["more_loss"] = low.min() / x.sold - 1
    for n in HORIZONS:
        to = x.exit + n * MIN
        ix = m.ends.searchsorted(to, "right") - 1
        if to <= e.end and to - m.ends[ix] <= 5 * MIN:
            row[f"after{n}"] = m.c[ix] / x.paid - 1
            row[f"bounce{n}"] = m.c[ix] / x.sold - 1
    return row


def alternatives(e):
    events = {ev.t: ev for ev in e.candidates(BASE)}
    return pd.DataFrame([parts(e, x, events[x.plan]) for x in e.simulate(BASE)])


def score(df):
    out = []
    for key, (a, b) in WIN.items():
        book = df[df.entry.between(a, b, inclusive="left")]
        p = book[book.why == "stop"]
        settled = p[p.off_exit <= END]
        missed = book[(book.tight_why == "stop") & (book.tight_exit <= END)]
        row = dict(
            window=key,
            n=len(book),
            stops=len(p),
            pending=len(p) - len(settled),
            net_help=(settled.off_delta < -1e-10).sum(),
            net_hurt=(settled.off_delta > 1e-10).sum(),
            same=(abs(settled.off_delta) <= 1e-10).sum(),
            regained=settled.recovered.eq(True).sum(),
            positive=(settled.off > 0).sum(),
            target=(settled.off_why == "target").sum(),
            negative=(settled.off < 0).sum(),
            half=(settled.off_delta > 0).sum() - (settled.off > 0).sum(),
            big_loss=(settled.off < -0.1).sum(),
            worst_hold=settled.off.min(),
            best_hold=settled.off.max(),
            mean_actual=settled.actual.mean(),
            mean_off=settled.off.mean(),
            mean_wide=settled.wide.mean(),
            wide_help=(settled.wide_delta > 1e-10).sum(),
            wide_hurt=(settled.wide_delta < -1e-10).sum(),
            wide_profit=(settled.wide > 0).sum(),
            wide_worst=settled.wide.min(),
            tight_hits=len(missed),
            tight_help=(missed.tight_delta > 1e-10).sum(),
            tight_hurt=(missed.tight_delta < -1e-10).sum(),
            tight_lost_winners=(missed.actual > 0).sum(),
            tight_saved=(missed.tight_delta.where(missed.tight_delta > 0)).sum(),
            tight_cost=-missed.tight_delta.where(missed.tight_delta < 0).sum(),
        )
        for n in HORIZONS:
            k = p[f"bounce{n}"].dropna()
            row.update(
                {
                    f"n{n}": len(k),
                    f"up{n}": (k > 0).sum(),
                    f"back{n}": (p[f"after{n}"] >= 0).sum(),
                    f"mean{n}": k.mean(),
                }
            )
        out.append(row)
    return out


def alone(e):
    base = e.simulate(BASE)
    main = {x.plan for x in base}
    table = []
    books = {}
    for label, sl in {
        **STOPS,
        "one25": 1.25,
        "two75": 2.75,
        "three25": 3.25,
        "two5": 2.5,
        "three5": 3.5,
        "four": 4.0,
    }.items():
        s = Spec(sl=sl)
        books[label] = e.simulate(s)
        for name, opts in (
            ("lag1", {}),
            ("lag5", dict(delay=5)),
            ("regular", dict(regular=True)),
            ("late", dict(late=True)),
            ("anchor", dict(price=lambda t, i, c: c)),
        ):
            sub = books[label] if name == "lag1" else e.simulate(s, **opts)
            for line in windows(e.m, sub, label, name):
                a, b = WIN[line["window"]]
                same = {x.plan for x in sub if a <= x.entry < b}
                missed = {i for i in main if a <= i < b}
                table.append(
                    dict(
                        sl=sl,
                        **line,
                        extra=len(same - missed),
                        lost=len(missed - same),
                        ties=sum(x.tie for x in sub if a <= x.entry < b),
                    )
                )
    return books, table


def regret_model(e, df):
    """At every alert, estimate whether holding without a stop historically beat taking it.
    Label is revealed only on the LATER exit. Model never sees if the current trade will stop out."""
    candles = e.z
    m = e.m
    known = []
    base = {x.plan: x for x in df.itertuples() if x.why == "stop" and x.off_exit < END}
    rows = []
    for evt in e.candidates(BASE):
        t = evt.t
        snap = row_at(m, candles, "signal", t)
        if not snap["ready"]:
            continue
        vec = parameters(snap["packet"])
        past = sorted([x for x in known if x[0] < t], key=lambda s: s[0])[-60:]
        last = past[-1][0] if past else 0
        p = 0.5
        if len(past) >= 20:
            p = fit_predict([s[1] for s in past], [s[2] for s in past], vec)
        rows.append(
            dict(cutoff=t, id=snap["id"], logit=p * 100, training=len(past), last_label=last)
        )
        if t in base:
            x = base[t]
            known.append((max(x.exit, x.off_exit) + MIN, vec, float(x.off_delta > 0)))
    z = pd.DataFrame(rows)
    assert (z.last_label < z.cutoff).all()
    return z


def attach(df, decisions):
    table = []
    for label, dec in decisions.items():
        probs = np.array([p if (p := dec.at(t)) is not None else np.nan for t in df.plan])
        df[label] = probs
        for key, (a, b) in WIN.items():
            x = df[
                (df.why == "stop") & df.entry.between(a, b, inclusive="left") & (df.off_exit <= END)
            ]
            p = x[label]
            for direction, k in (
                ("up", p >= 55),
                ("down", p <= 45),
                ("wait", (p < 55) & (p > 45)),
                ("missing", p.isna()),
            ):
                u = x[k]
                table.append(
                    dict(
                        model=label,
                        window=key,
                        decision=direction,
                        n=len(u),
                        rebound=(u.off_delta > 0).sum(),
                        profit=(u.off > 0).sum(),
                        saved=(u.off_delta < 0).sum(),
                        delta=u.off_delta.mean(),
                        wide_better=(u.wide_delta > 0).sum(),
                        wide_worse=(u.wide_delta < 0).sum(),
                        wide_mean=u.wide_delta.mean(),
                        big_loss=(u.off < -0.1).sum(),
                    )
                )
    return table


def run():
    lock_inputs()
    e = Engine(prior.tape("SOXS"))
    d = alternatives(e)
    save(d, "paired.csv")
    save(score(d), "stop_summary.csv")
    save(alone(e)[1], "stop_execution.csv")
    save(regret_model(e, d), "regret_calls.csv")
    print(pd.DataFrame(score(d)).iloc[:3].T.round(4))


if __name__ == "__main__":
    run()
