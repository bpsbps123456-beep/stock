"""Verify 1-minute assumptions against the first contemporaneous public two-sided quote."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import pandas as pd
from market import HERE, EXEC, LOCK, OCT, END, read, prior, save, seal, lock_inputs
from rules import BASE, Spec, Engine
from forecasts import prices
from blind import snapshots
from grid import TEMP, read_picks, stream
from quotes import History, scale_at

LOCK_Q = HERE / "quote_manifest.json"


def jobs(engine, snap):
    m = engine.m
    times = set()

    def add(book):
        for x in book:
            times.add(x.entry)
            if x.exit < END:
                times.add(x.exit)

    # Include rejected alerts and full history for a realistic ask-price re-entry.
    times.update(m.t[s.i] for s in engine.candidates(BASE))
    for sl in (1.5, 3.0, 1.25, 0.75, 0.0):
        add(engine.simulate(Spec(sl=sl)))
    for key, xs in prior.references(m)["lag1"].items():
        if key in ("r1", "b50"):
            add([x for x in xs if x.plan >= OCT])
    plans = read_picks()
    for group in ("all", "candle", "atr", "overlap", "weight", "threshold"):
        for mode in ("fixed", "rolling"):
            add(stream(engine, plans[group], mode))
    for x in snap[(snap.kind == "daily") & snap.ready & (snap.cutoff < END)].itertuples():
        indices = prices(m, x.cutoff)
        if indices is not None:
            times.update(m.t[list(indices)])
    keys = sorted(t for t in times if t < END)
    pos = m.t.searchsorted(keys)
    return sorted({(int(t), str(m.feed[i])) for t, i in zip(keys, pos) if m.t[i] == t})


def collect(e, j):
    m = e.m
    api = History(TEMP)
    split, factors = api.factors()
    if os.environ.get("SOXS_QUOTE_SOURCE"):
        old = Path(os.environ["SOXS_QUOTE_SOURCE"])
        for t, feed in j:
            prev = old / f"{t}_{feed}.json"
            dest = api.folder / prev.name
            if prev.is_file() and not dest.exists():
                dest.write_bytes(prev.read_bytes())
    items = []
    print("jobs", len(j), flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(api.first, j):
            items.append(row)
            if len(items) % 100 == 0:
                print(len(items), "requests", api.n, flush=True)
    q = pd.DataFrame(items, columns=["t", "feed", "at", "bid", "ask"])
    q["ref"] = m.o[m.t.searchsorted(q.t)]
    q["seconds"] = (q["at"] - q.t).where(q["at"] > 0) / 1e9
    q["factor"] = scale_at(split, q.t.to_numpy())
    assert set(q.factor).issubset(set(factors))
    ok = q.ask.notna()
    assert (q.loc[ok, "ask"] * q.loc[ok, "factor"] / q.loc[ok, "ref"] - 1).abs().max() < 0.20
    assert q.seconds.dropna().between(0, 60, inclusive="left").all()
    q["ask_bp"] = (q.ask * q.factor / q.ref - 1) * 1e4
    q["spread_bp"] = (q.ask / q.bid - 1) * 1e4
    save(q, "first_quotes.csv")
    save(pd.read_csv(split), "splits.csv")
    print("valid", sum(ok), "of", len(q), flush=True)


def locked_quotes():
    seal(
        LOCK_Q,
        [
            LOCK,
            HERE / "first_quotes.csv",
            HERE / "splits.csv",
            EXEC / "quotes.py",
            HERE / "picks.json",
        ],
        "Alpaca SOXS SIP/BOATS first two-sided quote in arrival minute and split ratio. Execution sensitivity only.",
    )
    return read("first_quotes.csv").set_index("t")


if __name__ == "__main__":
    lock_inputs()
    if not LOCK_Q.exists():
        eng = Engine(prior.tape("SOXS"))
        collect(eng, jobs(eng, snapshots()))
    print(
        locked_quotes()
        .groupby("feed")
        .agg({"ask_bp": ["median", "mean", "count"], "spread_bp": "median"})
    )
