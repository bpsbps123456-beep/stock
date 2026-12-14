"""Replay a single risk review per day. The stop remains live while the answer is being prepared."""

from dataclasses import replace
import numpy as np
import pandas as pd
from market import HERE, MIN, WIN, save, seal, prior, kst, tradable
from rules import BASE, Engine, join, windows, rows
from warning import snapshot, EVENT, CHAT, ANS
from gbrc import manifest
from stops import pair


def review_inputs():
    z = snapshot()
    for key, f, lock in [("chat", "warning_chat.csv", CHAT), ("gemma", "warning_gemma.csv", ANS)]:
        manifest.verify(lock)
        table = pd.read_csv(HERE / f, dtype={"id": str})
        assert set(table.id) == set(z.id)
        z[key] = table.set_index("id").action.loc[z.id].values
    seal(
        HERE / "review_manifest.json",
        [EVENT, CHAT, ANS],
        "Blind entries above the stop. Both independent votes before outcome joins.",
    )
    return z.sort_values("cutoff")


def opportunities(e, z, delay):
    m = e.m
    base = {x.plan: x for x in e.simulate(BASE)}
    ts = {v.t: v for v in e.candidates(BASE)}
    out = []
    branches = {}
    for row in z.itertuples():
        t = row.cutoff
        p = row.plan
        x = base[p]
        ev = ts[p]
        assert x.entry < t < x.exit
        i = m.first_open(t + delay * MIN)
        ready = (
            i >= 0
            and tradable(m.t[i])
            and m.t[i] < x.exit
            and x.paid - 1.5 * ev.risk < m.o[i] < x.paid + 4.5 * ev.risk * 1.0002
        )
        record = dict(
            id=row.id,
            plan=p,
            cutoff=t,
            day=kst(t)[:10],
            opening=kst(x.entry),
            warning=kst(t),
            paid=x.paid,
            price=m.mark(t),
            entry=x.entry,
            check_return=m.mark(t) / x.paid - 1,
            ready=bool(ready),
            chat=row.chat,
            gemma=row.gemma,
            original=x.ret(m),
            reason=x.why,
            original_end=kst(x.exit),
        )
        if ready:
            w = pair(e, ev, 3.0)
            short = replace(x, exit=m.t[i], sold=m.o[i], why="early")
            assert short.exit < x.exit <= w.exit
            choices = dict(EXIT=short, KEEP=x, WIDEN=w)
            branches[p] = choices
            record.update(
                executed=kst(m.t[i]),
                early=short.ret(m),
                wide=w.ret(m),
                wide_end=kst(w.exit),
                wide_why=w.why,
                wide_delta=w.ret(m) - x.ret(m),
                early_delta=short.ret(m) - x.ret(m),
                chat_value=choices[row.chat].ret(m),
                gemma_value=choices[row.gemma].ret(m),
            )
        out.append(record)
    return pd.DataFrame(out), branches


def replay(e, calls, branches):
    raw = [pair(e, evt, BASE.sl) for evt in e.candidates(BASE)]
    for name in ("KEEP", "EXIT", "WIDEN", "chat", "gemma"):
        rules = calls.set_index("plan")[name].to_dict() if name in ("chat", "gemma") else {}
        selected = [
            branches[x.plan][rules.get(x.plan, name)] if x.plan in branches else x for x in raw
        ]
        actual = join(selected)
        yield name, actual


def randomize(e, calls, branches, delay):
    """Keep action counts per month, including calls that could not reach the market in time."""
    from placebo import shuffle_index, vector_replay, TEST, COUNT
    from market import et

    table = calls.reset_index(drop=True).copy()
    table["et"] = table.cutoff.map(et)
    idx = shuffle_index(table)
    acts = table.chat.map({"EXIT": 0, "KEEP": 1, "WIDEN": 2}).to_numpy(np.int8)
    location = {p: i for i, p in enumerate(table.plan)}
    valid = []
    values = []
    exits = []
    for ev in e.candidates(BASE):
        if ev.t in branches:
            v = [branches[ev.t][key] for key in ("EXIT", "KEEP", "WIDEN")]
            pos = location[ev.t]
        else:
            v = [pair(e, ev, BASE.sl)] * 3
            pos = len(table)
        valid.append((ev.t, ev.i, pos))
        exits.append([x.exit for x in v])
        values.append([[1 + x.ret(e.m, WIN[w][1]) for x in v] for w in TEST])
    matrix = vector_replay(e, (np.asarray(values), np.asarray(exits), valid), acts[idx])
    out = []
    for win, samples in zip(TEST, matrix):
        actual = samples[0]
        simulated = samples[1:]
        out.append(
            dict(
                delay=delay,
                window=win,
                cum=actual,
                ge=(np.sum(simulated >= actual - 1e-12) + 1) / (COUNT + 1),
                median=np.median(simulated),
                p025=np.quantile(simulated, 0.025),
                p975=np.quantile(simulated, 0.975),
            )
        )
    return out


def run(e, calls):
    m = e.m
    summary = []
    inspect = []
    ledger = []
    placebo = []
    for delay in (1, 5):
        events, branches = opportunities(e, calls, delay)
        placebo.extend(randomize(e, calls, branches, delay))
        events["delay"] = delay
        inspect.append(events)
        for name, trades in replay(e, calls, branches):
            if name == "KEEP":
                assert [x.entry for x in trades] == [x.entry for x in e.simulate(BASE)]
            plans = {x.plan for x in trades}
            ledger.extend(rows(m, trades, name + "_" + str(delay)))
            for result in windows(m, trades, name, "review"):
                a, b = WIN[result["window"]]
                group = events[events.entry.between(a, b, inclusive="left")]
                on = group[group.ready]
                helped = harmed = 0
                if name in ("chat", "gemma"):
                    delta = on[name + "_value"] - on.original
                    helped = (delta > 1e-10).sum()
                    harmed = (delta < -1e-10).sum()
                summary.append(
                    dict(
                        delay=delay,
                        **result,
                        warnings=len(group),
                        possible=len(on),
                        reached=on.plan.isin(plans).sum(),
                        original_stop=(on.reason == "stop").sum(),
                        original_wins=(on.original > 0).sum(),
                        wide_help=(on.wide_delta > 1e-10).sum(),
                        wide_harm=(on.wide_delta < -1e-10).sum(),
                        early_help=(on.early_delta > 1e-10).sum(),
                        early_harm=(on.early_delta < -1e-10).sum(),
                        helped=helped,
                        harmed=harmed,
                    )
                )
    save(pd.concat(inspect), "warning_outcomes.csv")
    save(ledger, "warning_ledger.csv")
    save(summary, "warning_accounts.csv")
    for row in placebo:
        actual = next(
            x["cum"]
            for x in summary
            if x["delay"] == row["delay"] and x["window"] == row["window"] and x["group"] == "chat"
        )
        assert abs(actual - row["cum"]) < 1e-8
    save(placebo, "warning_timing.csv")
    return pd.DataFrame(summary)


if __name__ == "__main__":
    calls = review_inputs()
    data = run(Engine(prior.tape("SOXS")), calls)
    print(
        data.query('window in ("Q3","Q4","H2") and delay==1')[
            [
                "window",
                "group",
                "warnings",
                "possible",
                "reached",
                "n",
                "cum",
                "mdd",
                "original_stop",
                "original_wins",
                "wide_help",
                "wide_harm",
                "early_help",
                "early_harm",
                "helped",
                "harmed",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
