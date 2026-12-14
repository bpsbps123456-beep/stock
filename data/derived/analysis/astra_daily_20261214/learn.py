"""Causal diagnostic for a first-warning review that learns from previous resolved choices."""

from dataclasses import dataclass
import json
import numpy as np
import pandas as pd
from market import HERE, END, MIN, WIN, PRIOR, read, save, write_json, prior, seal, et
from danger import opportunities, replay, review_inputs
from rules import BASE, Engine, join, windows, rows
from stops import pair
from grid import TEMP, diagnosis, trial_sets
from gbrc import manifest

ACTIONS = ("KEEP", "EXIT", "WIDEN")
FEATURES = ("LminusS", "H", "R", "D", "logMins", "Pnl", "worst", "Hour", "Qtr", "Tail", "Lift")
LOCK = HERE / "learn_manifest.json"


def design(x):
    v = json.loads(x.packet)
    v.update(LminusS=v["L"] - v["S"], logMins=np.log1p(v["Mins"]))
    return np.asarray([v[k] for k in FEATURES], float)


@dataclass
class Finished:
    available: int
    plan: int
    x: np.ndarray
    relative: np.ndarray


def learn(last, features):
    if len(last) < 20:
        return np.zeros(3), np.zeros(3)
    block = np.stack([q.x for q in last])
    y = np.stack([q.relative for q in last])
    avg = np.mean(y, axis=0)
    mu = np.nanmean(block, axis=0)
    raw = np.nan_to_num(block - mu)
    step = raw.std(axis=0)
    step = np.where(step > 1e-8, step, 1)
    standardized = raw / step
    coef = np.linalg.solve(
        standardized.T @ standardized + np.eye(len(mu)) * 10, standardized.T @ (y - avg)
    )
    value = avg + np.nan_to_num(features - mu) / step @ coef
    assert abs(value[0]) < 1e-12 and abs(avg[0]) < 1e-12
    return avg, value


def predict(event, history):
    prior_rows = sorted(
        (p for p in history if p.available < event.cutoff), key=lambda z: z.available
    )[-60:]
    assert all(p.plan < event.plan for p in prior_rows)
    lab = prior_rows[-1].available if prior_rows else 0
    out = dict(
        id=event.id,
        cutoff=event.cutoff,
        plan=event.plan,
        as_of=et(event.cutoff),
        last_label=lab,
        last_known=et(lab) if lab else "",
        training=len(prior_rows),
    )
    avg, ridge = learn(prior_rows, design(event))
    for name, values in (("average", avg), ("ridge", ridge)):
        out[name] = ACTIONS[np.argmax(values.round(12))]
        out[name + "_exit"] = values[1]
        out[name + "_widen"] = values[2]
    return out


def sequence(e, votes, branches):
    history = []
    predictions = []
    for r in votes.itertuples():
        # Never condition a forecast on whether there will be time to act.
        predictions.append(predict(r, history))
        options = branches.get(r.plan)
        if options and max(q.exit for q in options.values()) < END:
            time = max(q.exit for q in options.values()) + MIN
            rets = np.log([1 + options[k].ret(e.m) for k in ACTIONS])
            history.append(Finished(time, r.plan, design(r), rets - rets[0]))
    # Independent reconstruction using only rows whose final alternative was already known.
    for i, r in enumerate(votes.itertuples()):
        truncated = [q for q in history if q.available < r.cutoff]
        assert predict(r, truncated) == predictions[i]
    z = pd.DataFrame(predictions)
    assert len(z) == len(votes) == 65 and not (z.last_label >= z.cutoff).any()
    return z


def assess(e, votes, predictions):
    m = e.m
    scores = []
    outcomes = []
    dealings = []
    full = {}
    raw = [pair(e, a, BASE.sl) for a in e.candidates(BASE)]
    for delay in (1, 5):
        events, branches = opportunities(e, votes, delay)
        books = dict(replay(e, votes, branches))
        for key in ("average", "ridge"):
            calls = predictions.set_index("plan")[key].to_dict()
            books[key] = join(
                [branches[x.plan][calls[x.plan]] if x.plan in branches else x for x in raw]
            )
        for key, book in books.items():
            if delay == 1:
                full[key] = e.daily(book)
            if key in ("ridge", "average"):
                dealings.extend(rows(m, book, key + "_" + str(delay)))
            plans = {x.plan for x in book}
            observed = []
            for x in events.itertuples():
                if not x.ready:
                    continue
                act = (
                    key
                    if key in ACTIONS
                    else (
                        getattr(x, key)
                        if key in ("chat", "gemma")
                        else predictions.loc[predictions.plan == x.plan, key].iloc[0]
                    )
                )
                gains = {k: v.ret(m) for k, v in branches[x.plan].items()}
                edge = gains[act] - gains["KEEP"]
                observed.append(
                    dict(
                        delay=delay,
                        model=key,
                        entry=x.entry,
                        plan=x.plan,
                        warning=x.warning,
                        reached=x.plan in plans,
                        choice=act,
                        edge=edge,
                        best=abs(gains[act] - max(gains.values())) <= 1e-10,
                        **gains,
                    )
                )
            outcomes.extend(observed)
            detail = pd.DataFrame(observed)
            for line in windows(m, book, key, "learn"):
                w = line["window"]
                a, b = WIN[w]
                u = detail[detail.entry.between(a, b, inclusive="left")]
                scores.append(
                    dict(
                        delay=delay,
                        **line,
                        possible=len(u),
                        reached=int(u.reached.sum()),
                        early=(u.choice == "EXIT").sum(),
                        wider=(u.choice == "WIDEN").sum(),
                        keep=(u.choice == "KEEP").sum(),
                        improved=(u.edge > 1e-10).sum(),
                        worse=(u.edge < -1e-10).sum(),
                        best=int(u.best.sum()),
                    )
                )
    known = read("warning_accounts.csv")
    df = pd.DataFrame(scores)
    for r in known.itertuples():
        y = df[(df.group == r.group) & (df.delay == r.delay) & (df.window == r.window)].iloc[0]
        assert r.n == y.n and abs(y["cum"] - r.cum) < 1e-9 and abs(y.mdd - r.mdd) < 1e-9
    save(scores, "learn_accounts.csv")
    save(outcomes, "learn_cases.csv")
    save(dealings, "learn_ledger.csv")
    save(pd.DataFrame(full), "learn_daily.csv")
    return pd.DataFrame(full), df


def bias(e, d):
    from grid import grid

    saved = TEMP / "grid.npy"
    if not saved.is_file():
        grid(e, trial_sets())
    core = np.load(saved)
    np.testing.assert_allclose(np.prod(1 + core, axis=0) - 1, read("grid.csv").full_cum, atol=1e-10)
    earlier = pd.read_csv(PRIOR / "minute_daily.csv").iloc[:, 1:].to_numpy()
    extras = read("additional_daily.csv")
    assert extras.shape == (115, 191) and d.shape == (115, 7)
    combined = np.column_stack([core, extras, d])
    report = [
        diagnosis(combined[:, :-2], 16, "12_to_16"),
        diagnosis(combined, 17, "12_to_17"),
        diagnosis(np.column_stack([earlier, combined]), 17, "11_to_17"),
    ]
    write_json(report, "bias_followup.json")


def run():
    votes = review_inputs()
    inputs = [
        HERE / f
        for f in (
            "LEARN.md",
            "review_manifest.json",
            "forecast_inputs_manifest.json",
            "adapt_selection.csv",
            "additional_daily.csv",
            "grid.csv",
            "danger.py",
            "learn.py",
        )
    ]
    if LOCK.exists():
        manifest.verify(LOCK)
    e = Engine(prior.tape("SOXS"))
    _, b = opportunities(e, votes, 1)
    predictions = sequence(e, votes, b)
    save(predictions, "learn_votes.csv")
    seal(
        LOCK,
        [*inputs, HERE / "learn_votes.csv"],
        "First-alert ridge and trailing mean. Predictions see only settled alternatives.",
    )
    d, s = assess(e, votes, predictions)
    print(
        s.query('window in ("Q3","Q4","M12") and group in ("average","ridge","chat")')[
            "window delay group n cum mdd possible reached early wider keep improved worse best".split()
        ]
        .round(5)
        .to_string(index=False)
    )
    bias(e, d)


if __name__ == "__main__":
    run()
