"""Freeze Q3 choices before the new Q4 tape is complete, with truncated price arrays."""

import argparse
import io
import json

import numpy as np
import pandas as pd

import history as h
import largecap as c
import grid20 as g


def early_files(p):
    """Only during initial extraction. Use the exact sorting and precision of tape.capture."""
    assert not h.PRE.exists() and not h.LOCK.exists()
    records = []
    for d in p.days[p.july - 26 : p.oct]:
        staged = h.TEMP / "summaries" / (d + ".json")
        if not staged.exists():
            raise FileNotFoundError(staged.name)
        records.extend(json.loads(staged.read_bytes()))
    z = pd.DataFrame(records).sort_values(["day", "symbol"])
    for label, subset in zip(h.PANELS[:2], (z.day < "2026-07", z.day >= "2026-07"), strict=True):
        dest = h.HERE / (label + ".csv")
        if not dest.exists():
            h.save(label, z[subset])
        else:
            assert (
                dest.read_bytes()
                == z[subset].to_csv(index=False, lineterminator="\n", float_format="%.12g").encode()
            )


def fit(create=False):
    p = h.T.pair.setup()
    if create:
        early_files(p)
    digest = h.training_lock(create)
    table = pd.concat([h.read(k) for k in h.PANELS[:2]], ignore_index=True)
    assert table.day.max() == "2026-09-30"
    table = table[table.day < p.days[p.oct - 1]]
    for k, v in list(vars(p).items()):
        if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == p.t:
            setattr(p, k, v[: p.oct].copy())
    p.t = p.oct
    p.days = p.days[: p.t]
    p.terminal = {i: row for i, row in p.terminal.items() if i < p.t}
    p.market = p.market.iloc[: p.t]
    # Undo later unit changes included by the shared daily loader. Even
    # pre-event ratios are tested without their common later multipliers.
    for event in pd.read_csv(h.B / "actions.csv").itertuples():
        if event.day > p.days[-1]:
            j = p.id[event.ticker]
            p.cl[:, j] *= event.factor
            p.op[:, j] *= event.factor
            if event.event == "split":
                p.vol[:, j] /= event.factor
    assert p.days[-1] == "2026-09-30" and table.day.max() == "2026-09-29"
    s = c.Research(p, raw=c.matrix(p, table))
    rows = []
    for a in g.CANDIDATES:
        paths = g.rp.results(s, s.plan(a), "open")
        for k in ("Q3", "fit9", "fit10"):
            lo, hi = g.sw.fits(p)[k]
            assert hi <= p.t
            z = g.rp.l.stat(paths, lo, hi, False)
            rows.append(
                dict(
                    name=a.name,
                    generation=a.generation,
                    fit=k,
                    **{field: z[field] for field in ("score", "trades", "turn")},
                )
            )
    data = pd.read_csv(
        io.StringIO(pd.DataFrame(rows).to_csv(index=False, float_format="%.12g")),
        float_precision="round_trip",
    )
    prior = dict(input_hash=digest, last_price=p.days[-1], last_signal=table.day.max())
    for generation in (20, 21):
        z = data[data.generation == generation]
        prior[str(generation)] = {k: g.choose(z[z.fit == k]) for k in ("Q3", "fit9", "fit10")}
    h.dump("before_q4", prior)
    print(
        "truncated",
        digest,
        [(i, k, v["name"]) for i in ("20", "21") for k, v in prior[i].items()],
        flush=True,
    )
    return prior


def verify():
    prior = json.loads((h.TARGET / "before_q4.json").read_bytes())
    assert prior["input_hash"] == h.training_lock()
    for n in (20, 21):
        generated = g.info(n)
        for k, v in prior[str(n)].items():
            assert v == generated[k], (k, v, generated[k])
    print("all six fit results independently reproduced", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="store_true")
    args = parser.parse_args()
    fit(create=args.stage)
