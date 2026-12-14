"""Re-use the previous SIP minute audit for every new calendar choice in the three two-rule pools."""

from __future__ import annotations
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import sys
import pandas as pd
import source27 as f
import proof23 as proof
from overlay23 import Environment, paths
from clock27 import Calendar
from sweep23 import stats
from replay27 import summary, FIELDS

LOCK = f.HERE / "bid_manifest.json"
POLICIES = ("reported", "first", "any")


def seal(write=False):
    if not write and not LOCK.is_file():
        raise FileNotFoundError(LOCK)
    assert f.sealed() == "d65817407ff5"
    inputs = {f.ROOT / g["path"] for g in f.manifest.verify(f.LOCK)["files"]}
    inputs.update(
        [
            f.LOCK,
            *[
                f.HERE / n
                for n in (
                    "new_bids.csv",
                    "new_touches.csv",
                    "fit.csv",
                    "phases.csv",
                    "results.csv",
                    "clock27.py",
                )
            ],
        ]
    )
    return f.src.h.seal(
        LOCK,
        inputs,
        "Calendar review SIP audit. Original 23rd generation queries plus first and later confirmation checks for added limits, selected after results.",
    )


def bookset(e):
    c = Calendar(e.p)
    table = f.read("phases")
    idx = table.set_index(["code", "phase"]).path
    use = [*c.fixed(), *c.calendar(groups=f.KEYS)]
    seen = {}
    for a in use:
        name = idx.loc[(a.code, a.phase)]
        assert seen.setdefault(name, (a.model, a.program)) == (a.model, a.program)
    keep = table[table.code.isin({a.code for a in use})]
    assert len(keep) == len(use)
    return seen, keep


def read_data(prefix=""):
    read = f.read if prefix else f.src.read
    q = {(a.day, a.symbol, a.minute): a.bid for a in read(prefix + "bids").itertuples()}
    data = {}
    for r in read(prefix + "touches").itertuples():
        k = r.day, r.symbol, r.active, r.cents
        assert r.minute >= r.active and r.high >= (r.cents + 1) / 100 - 1e-9
        first = q[r.day, r.symbol, r.minute] >= r.cents / 100 - 1e-9
        assert first == r.first and k not in data
        ok = first
        if r.next_minute != -1:
            assert not first and r.next_minute > r.minute
            ok = q[r.day, r.symbol, r.next_minute] >= r.cents / 100 - 1e-9
        assert ok == r.any
        data[k] = r._asdict()
    return data


def trials(e, books, old, queries, policy, collect=False):
    p = e.p
    for name, (m, seq) in books.items():
        for mode in f.MODES:

            def callback(i, j, minute, raw):
                if i < p.nov:
                    return True
                k = p.days[i], str(p.tickers[j]), minute, int(round(raw * 100))
                if k in old:
                    return old[k].get(policy, True)
                if collect:
                    queries.setdefault(k, {})
                return queries[k].get(policy, True)

            tape = "proof" if mode == "open" else "qproof"
            book = paths(
                e, m, "defense", "hold", tape, schedule=dict(seq), audit=True, proof=callback
            )
            yield name, m, mode, book


def collect():
    if LOCK.exists():
        print(seal())
        return
    print(f.sealed(), flush=True)
    e = Environment()
    books, _ = bookset(e)
    old = read_data()

    def probe(e, queries, policy):
        for _ in trials(e, books, old, queries, policy, True):
            pass

    # The audit engine takes module-wide callbacks. Scope them to this single acquisition,
    # divert all output to the new study and keep the previous input directory read-only.
    def save(root, key, rows):
        assert root == f.HERE and key in ("bids", "touches") and rows
        return f.save(root, "new_" + key, rows)

    dst = SimpleNamespace(HERE=f.HERE, Get=f.src.Get, h=f.src.h, save=save)
    with tempfile.TemporaryDirectory(prefix="gbrc_check27_") as tmp:
        with patch.multiple(
            proof, LOCK=LOCK, src=dst, WORK=Path(tmp) / "minutes", seal=seal, trials=probe
        ):
            proof.fetch(e)


def pnl(p, x):
    nav = 1
    sectors = defaultdict(float)
    for i in range(p.nov, p.t):
        fx = p.fx_ret[i]
        sectors["FX"] += nav * fx
        for j, v in x.attribution[i].items():
            sectors[p.tickers[j]] += nav * (1 + fx) * v
        nav *= 1 + x.krw[i]
    assert abs(sum(sectors.values()) - nav + 1) < 1e-9
    return sectors


def build(root):
    """Confirm that changing the allowed sell fills really changes subsequent holdings and cash."""
    print(seal(), flush=True)
    old, new = read_data(), read_data("new_")
    assert old.keys().isdisjoint(new)
    data = {**old, **new}
    e = Environment()
    p = e.p
    books, keep = bookset(e)
    stats_list = []
    fills = []
    parts = []
    for policy in POLICIES:
        for name, m, mode, book in trials(e, books, old, new, policy):
            scores = stats(book, p.nov, p.t)
            stats_list.append(
                dict(path=name, mode=mode, policy=policy, **{k: scores[k] for k in FIELDS})
            )
            if policy != "reported":
                continue
            for minute, x in zip(f.src.CLOCKS, book, strict=True):
                meta = dict(path=name, mode=mode, clock=minute)
                for sym, value in pnl(p, x).items():
                    parts.append(dict(**meta, symbol=sym, krw_effect=value))
                for tr in x.fills:
                    if tr.date < p.nov:
                        continue
                    i, j = tr.date, tr.j
                    unit = p.scale[i, j]
                    tick = p.tickers[j]
                    price = tr.target / unit
                    k = p.days[i], tick, tr.minute, int(round(price * 100))
                    row = data[k]
                    assert (
                        tr.role == "limit" and tr.price == tr.target and row["minute"] >= tr.minute
                    )
                    fills.append(
                        dict(
                            **meta,
                            day=p.days[i],
                            symbol=tick,
                            rule=tr.rule,
                            entry=p.days[tr.entered],
                            average=tr.basis / unit,
                            limit=price,
                            gain=tr.price / tr.basis - 1,
                            volatility=e.select.x.risk[i - 1, j],
                            order=tr.minute,
                            minute=row["minute"],
                            first=row["first"],
                            later=row["any"],
                        )
                    )
    frame = f.save(root, "bid_accounts", stats_list)
    ledger = f.save(root, "calendar_sales", fills)
    contrib = pd.DataFrame(parts)
    point = keep[["path", "code", "phase"]]
    # Retain repeated schedules with their correct probabilities and zero-fill unheld tickers.
    sum_pnl = contrib.groupby(["path", "mode", "symbol"]).krw_effect.sum().div(3).reset_index()
    weighted = point.merge(sum_pnl, on="path").groupby(["code", "mode", "symbol"]).krw_effect.sum()
    counts = point.groupby("code").size()
    attribution = weighted.div(counts, level="code").rename("krw_effect").reset_index()
    f.save(root, "attribution", attribution)
    rec = []
    detailed = frame.merge(point, on="path")
    check = f.read("results")
    check = check[check.period == "Nov+"].set_index(["code", "mode"])
    prior = f.src.read("bid_replay").set_index(["model", "rule", "mode", "policy"])
    sums = attribution.groupby(["code", "mode"]).krw_effect.sum()
    for (code, mode, policy), z in detailed.groupby(["code", "mode", "policy"]):
        t = summary(z)
        if policy == "reported":
            assert (
                abs(t["ret"] - check.loc[(code, mode), "ret"]) < 1e-10
                and abs(sums[code, mode] - t["ret"]) < 1e-10
            )
        m, g, _, k = code.split(".")
        if g == "fixed" and (m, k, mode, policy) in prior.index:
            assert abs(t["ret"] - prior.loc[(m, k, mode, policy), "ret"]) < 1e-10
        rec.append(dict(code=code, mode=mode, policy=policy, **t))
    table = f.save(root, "bid_results", rec)
    t = table[
        table.code.str.startswith("sector5.dual.")
        | table.code.isin(["sector5.fixed.fixed.K8", "sector5.fixed.fixed.V2"])
    ]
    print(t.pivot(index="code", columns=["mode", "policy"], values="ret").round(5).to_string())
    print(
        "Books",
        len(books),
        "new targets",
        len(new),
        "fills",
        len(ledger),
        "unique fills",
        len(ledger.drop_duplicates(["day", "symbol", "limit", "order"])),
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--collect"]:
        collect()
    else:
        f.run(build)
