"""Freeze each forward decision with price arrays cut at its own month-end."""

import argparse
import hashlib
import io
import json

import numpy as np
import pandas as pd

import history as h
import largecap as c
import grid20 as g
from verify import close

RECEIPT = {9: "before_q4", 10: "before_nov", 11: "before_dec"}


def extension(p, end, create):
    """The exact prefix of the Q4 file, never a return from the test month."""
    if create:
        assert not h.LOCK.exists()
        rows = []
        for d in p.days[p.oct : end]:
            rows.extend(json.loads((h.TEMP / "summaries" / (d + ".json")).read_bytes()))
        data = pd.DataFrame(rows).sort_values(["day", "symbol"])
        prefix = data.to_csv(index=False, lineterminator="\n", float_format="%.12g").encode()
    else:
        h.lock(False)
        lines = (h.HERE / "tape_q4.csv").read_bytes().splitlines(keepends=True)
        prefix = lines[0] + b"".join(r for r in lines[1:] if r[:10] < p.days[end].encode())
    extra = pd.read_csv(io.BytesIO(prefix), float_precision="round_trip")
    assert extra.day.min() == p.days[p.oct] and extra.day.max() == p.days[end - 1]
    return extra, dict(
        path="tape_q4.csv",
        through=p.days[end - 1],
        rows=len(extra),
        sha256=hashlib.sha256(prefix).hexdigest(),
    )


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


def fit(create=False, month=9):
    p = h.T.pair.setup()
    end = p.first[month + 1]
    keys = ("Q3", "fit9", "fit10") if month == 9 else ("fit" + str(month + 1),)
    if create and month == 9:
        early_files(p)
    digest = h.training_lock(create and month == 9)
    table = pd.concat([h.read(k) for k in h.PANELS[:2]], ignore_index=True)
    assert table.day.max() == "2026-09-30"
    if month > 9:
        extra, meta = extension(p, end, create)
        table = pd.concat([table, extra], ignore_index=True)
    table = table[table.day < p.days[end - 1]]
    for k, v in list(vars(p).items()):
        if isinstance(v, np.ndarray) and v.ndim and v.shape[0] == p.t:
            setattr(p, k, v[:end].copy())
    p.t = end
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
    assert p.days[-1].startswith(f"2026-{month:02d}") and table.day.max() == p.days[-2]
    s = c.Research(p, raw=c.matrix(p, table))
    rows = []
    for a in g.CANDIDATES:
        paths = g.rp.results(s, s.plan(a), "open")
        for k in keys:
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
    if month > 9:
        prior["extension"] = meta
    for generation in (20, 21):
        z = data[data.generation == generation]
        prior[str(generation)] = {k: g.choose(z[z.fit == k]) for k in keys}
    h.dump(RECEIPT[month], prior)
    print(
        "truncated",
        digest,
        [(i, k, v["name"]) for i in ("20", "21") for k, v in prior[i].items()],
        flush=True,
    )
    return prior


def verify():
    digest = h.training_lock()
    p = h.T.pair.setup()
    found = set()
    for month, label in RECEIPT.items():
        prior = json.loads((h.TARGET / f"{label}.json").read_bytes())
        assert prior["input_hash"] == digest
        if month > 9:
            assert prior["extension"] == extension(p, p.first[month + 1], False)[1]
        for n in (20, 21):
            generated = g.info(n)
            for k, v in prior[str(n)].items():
                for field in ("name", "trades", "eligible"):
                    assert v[field] == generated[k][field], (k, v, generated[k])
                for field in ("score", "floor", "neighbors", "turn"):
                    close(v[field], generated[k][field])
                found.add((n, k))
    assert len(found) == 10
    print("all ten fit results independently reproduced", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="store_true")
    parser.add_argument("--month", type=int, choices=RECEIPT, default=9)
    args = parser.parse_args()
    fit(create=args.stage, month=args.month)
