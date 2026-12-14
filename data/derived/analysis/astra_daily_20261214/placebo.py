"""Same number of narrow/ordinary/wide days in each month, 10,000 random rearrangements.
An account is replayed on each rearrangement, including all skipped trades."""

import numpy as np
import pandas as pd
from market import MIN, DAY, WIN, END, save, prior
from rules import BASE, Engine, Spec, windows, metrics, rows
from forecasts import locked, Decisions, classify
from stops import pair
from risk_vote import risk
from account import Clock

LEVELS = [0.75, 1.5, 3.0]
TEST = ["H2", "Q3", "Q4", "M12"]
COUNT = 10000


def panels(e, targets):
    ret = []
    exits = []
    valid = []
    for v in e.candidates(BASE):
        j = targets.searchsorted(v.t, side="right") - 1
        if j < 0 or (v.t - targets[j]) >= DAY:
            j = len(targets)
        trade = [pair(e, v, sl) for sl in LEVELS]
        exits.append([x.exit for x in trade])
        ret.append([[1 + x.ret(e.m, WIN[w][1]) for x in trade] for w in TEST])
        valid.append((v.t, v.i, j))
    return np.array(ret), np.array(exits), valid


def vector_replay(e, panel, values):
    ret, exits, valid = panel
    free = np.zeros(len(values), dtype=np.int64)
    nav = np.ones((len(TEST), len(values)))
    assert values.shape[1] > 0
    values = np.column_stack((values, np.ones(len(values), dtype=np.int8)))
    for k, (plan, i, pos) in enumerate(valid):
        flag = free <= plan
        act = values[flag, pos]
        free[flag] = exits[k, act]
        for a, w in enumerate(TEST):
            if WIN[w][0] <= e.m.t[i] < WIN[w][1]:
                nav[a, flag] *= ret[k, a, act]
    return nav - 1


def shuffle_index(d):
    rng = np.random.default_rng(20261214)
    ix = np.tile(np.arange(len(d)), (COUNT + 1, 1))
    for _, g in d.groupby(d.et.str.slice(0, 7)):
        ix[1:, g.index] = g.index.values[rng.random((COUNT, len(g))).argsort(axis=1)]
    return ix


def policy(e, d, states):
    dec = Decisions(d.cutoff.to_numpy() + 5 * MIN, states)

    def manage(t):
        v = dec.at(t)
        return LEVELS[int(v)] if v is not None else BASE.sl, BASE.tp

    return manage


def exact_gemma(e, d, states, panel):
    """Move the single bearish October vote to every possible October position."""
    pos = np.where(d.et.str.startswith("2026-10"))[0]
    assert sum(states[pos] == 0) == 1 and sum(states[pos] == 1) == 0
    table = np.tile(states, (len(pos), 1))
    table[:, pos] = 2
    table[np.arange(len(pos)), pos] = 0
    out = vector_replay(e, panel, table)
    return pd.DataFrame(dict(day=d.iloc[pos].et, actual=states[pos] == 0, q4=out[2]))


def placebo(e, d, models):
    panel = panels(e, d.cutoff.to_numpy() + 5 * MIN)
    ix = shuffle_index(d)
    comparison = []
    summaries = []
    ledger = []
    c = Clock(e.m)
    wide = e.simulate(Spec(sl=3))
    always = c.curve(wide)[0]
    controls = np.full(len(d), 2, dtype=np.int8)
    cover = e.simulate(BASE, manage=policy(e, d, controls))
    for key, states in models.items():
        print("shuffling", key, flush=True)
        actual = e.simulate(BASE, manage=policy(e, d, states))
        sim = vector_replay(e, panel, states[ix])
        if key == "gemma":
            save(exact_gemma(e, d, states, panel), "gemma_october.csv")
        for j, win in enumerate(TEST):
            a, b = WIN[win]
            y = metrics(e.m, actual, a, b)["cum"]
            assert np.isclose(sim[j, 0], y)
            pos = states[(d.cutoff >= a) & (d.cutoff < b)]
            vals = sim[j, 1:]
            pairwise = c.paired(c.curve(actual)[0], always, a, b)
            comparison.append(
                dict(
                    model=key,
                    window=win,
                    n=len(pos),
                    tight=(pos == 0).sum(),
                    normal=(pos == 1).sum(),
                    wide=(pos == 2).sum(),
                    cum=y,
                    always3=metrics(e.m, wide, a, b)["cum"],
                    valid3=metrics(e.m, cover, a, b)["cum"],
                    ge=(np.sum(vals >= y - 1e-12) + 1) / (COUNT + 1),
                    median=np.median(vals),
                    p025=np.quantile(vals, 0.025),
                    p975=np.quantile(vals, 0.975),
                    **pairwise,
                )
            )
        summaries.extend(windows(e.m, actual, key, "stop"))
        ledger.extend(rows(e.m, actual, key))
    summaries.extend(windows(e.m, cover, "valid3", "stop"))
    ledger.extend(rows(e.m, cover, "valid3"))
    save(ledger, "placebo_ledger.csv")
    save(summaries, "placebo_accounts.csv")
    save(comparison, "placebo.csv")
    print(
        pd.DataFrame(comparison)
        .query('window=="Q4"')[
            [
                "model",
                "tight",
                "normal",
                "wide",
                "cum",
                "always3",
                "valid3",
                "ge",
                "median",
                "p025",
                "p975",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


def settings(day, r):
    d = day[day.cutoff < END].copy().reset_index(drop=True)
    states = {
        k: np.asarray([classify(v) + 1 for v in d[k]], dtype=np.int8)
        for k in ("chat", "gemma", "logit", "score", "hour")
    }
    if r is not None:
        risk_table = r.set_index("id")
        states["risk"] = np.array([LEVELS.index(x) for x in risk_table.loc[d.id].sl], dtype=np.int8)
    return d, states


if __name__ == "__main__":
    day, _ = locked()
    e = Engine(prior.tape("SOXS"))
    d, models = settings(day, risk())
    placebo(e, d, models)
