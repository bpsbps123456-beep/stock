"""Run the precommitted sweep, matched controls and lagged decisions. No network needed."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from time import perf_counter

import source23 as src
import numpy as np
from overlay23 import Environment, paths
from rules23 import RULES
from evaluate import average

MODES = ("open", "quote")
CASES = ("defense", "fresh", "december", "enable", "always")
TOL = 1e-10


def command(description, build):
    a = argparse.ArgumentParser(description=description)
    a.add_argument("--write", action="store_true", help="Write only this step's derived results.")
    args = a.parse_args()
    if not __debug__:
        raise RuntimeError("Do not disable the accounting checks.")
    begin = perf_counter()
    with tempfile.TemporaryDirectory(prefix="gbrc_profit23_") as temp:
        root = src.HERE if args.write else Path(temp)
        build(root)
        if not args.write:
            items = sorted(root.iterdir())
            assert items
            for item in items:
                assert (src.HERE / item.name).read_bytes() == item.read_bytes(), item.name
            print("Verified identical files", len(items))
    print("Seconds", round(perf_counter() - begin, 1), flush=True)


def scenarios(p):
    prior = src.reg.g.sw.scenarios(p)
    return {
        "defense": ("defense", {k: p.windows[k] for k in (*src.reg.PERIODS, "Sep")}),
        "fresh": (p.nov, prior[p.nov]),
        "december": (p.dec, prior[p.dec]),
        "enable": ("enable", {k: p.windows[k] for k in ("Nov+", "Nov", "Dec")}),
        "always": ("always", prior[None]),
    }


def curve(book, lo, hi):
    r = np.array([z.krw[lo:hi] for z in book])
    v = np.cumprod(1 + r, axis=1)
    dd = (v / np.maximum(1, np.maximum.accumulate(v, axis=1)) - 1).min(axis=1)
    return v[:, -1] - 1, dd


def stats(book, lo, hi):
    s = average(book, lo, hi)
    assert s.pop("missing_high") == 0
    for k in ("exits", "trades", "atloss", "deferred", "sold", "pnl"):
        s[k] = float(np.mean([getattr(x, k)[lo:hi].sum() for x in book]))
    del s["fills"]
    a, b = curve(book, lo, hi)
    for m, r, dd in zip(src.CLOCKS, a, b, strict=True):
        s["m" + str(m)] = float(r)
        s["d" + str(m)] = float(dd)
    score = a + b
    s["score"] = float((score.mean() + min(score)) / 2)
    return s


def train(p, model, rule, book):
    for key, (lo, hi) in src.reg.g.sw.fits(p).items():
        row = stats(book, lo, hi)
        yield dict(
            model=model,
            rule=rule,
            fit=key,
            first=p.days[lo],
            last=p.days[hi - 1],
            days=hi - lo,
            defense=int(p.off[lo:hi].sum()),
            **{k: row[k] for k in ("score", "ret", "dd", "turn", "exits")},
        )


def choose(t, score):
    assert len(t) > 0 and t.rule.is_unique
    top = t[t[score] >= t[score].max() - TOL]
    tied = top[top.turn <= top.turn.min() + TOL]
    return tied.sort_values(["exits", "rule"]).iloc[0].rule


def schedules(p, picks):
    return {
        "q4": {p.oct: picks["Q3"]},
        "nov": {p.nov: picks["fit11"]},
        "walk": {p.first[m]: picks["fit" + str(m)] for m in range(9, 13)},
    }


def forward(e, root, t, models=src.SPECS, prefix=""):
    out = []
    picks = {}
    p = e.p
    for model in models:
        z = t[t.model == model]
        chosen = {k: choose(z[z.fit == k], "score") for k in src.reg.g.sw.fits(p)}
        picks[model] = chosen
        print(model, chosen, flush=True)
        for key, schedule in schedules(p, chosen).items():
            periods = {
                "q4": ("Q4", "Nov+", "Dec"),
                "nov": ("Nov+", "Nov", "Dec"),
                "walk": ("Sep+", "Sep", "Oct", "Q4", "Nov+", "Nov", "Dec"),
            }[key]
            assert min(schedule) == p.windows[periods[0]][0]
            for mode in MODES:
                for base in (True, False):
                    book = paths(
                        e, model, "defense", "hold", mode, schedule=None if base else schedule
                    )
                    for tag in periods:
                        out.append(
                            dict(
                                model=model,
                                method=key,
                                mode=mode,
                                baseline=base,
                                period=tag,
                                **stats(book, *p.windows[tag]),
                            )
                        )
    src.dump(root, prefix + "choices", picks)
    src.save(root, prefix + "forward", out)


def check_control(mode, results, models=src.SPECS):
    base = results[results.rule.eq("hold")]
    fields = [
        "ret",
        "dd",
        "usd",
        "turn",
        "trades",
        "fee10",
        "fee25",
        "missed",
        "cancelled",
        "score",
    ]
    if mode == "quote":
        fields.extend(["m5", "m15", "m25"])
    numbers = 0
    for tag, folder, cases in (
        (mode, src.DEF, ["defense"]),
        (f"grid_{mode}", src.PREV, ["fresh", "december", "always"]),
    ):
        prior = src.read(tag, folder).set_index(["name", "period"])
        for row in base[base["case"].isin(cases)].itertuples():
            if row.period == "Sep":
                continue
            a = prior.loc[(models[row.model], row.period), fields].to_numpy(float)
            b = np.array([getattr(row, k) for k in fields])
            np.testing.assert_allclose(
                a, b, rtol=1e-10, atol=1e-10, err_msg=str((row.model, row.case, mode, row.period))
            )
            numbers += len(b)
    print(mode, "original control scalars", numbers, flush=True)


def build(root):
    e = Environment()
    p = e.p
    info = scenarios(p)
    assert tuple(info) == CASES
    print(e.digest, p.windows, flush=True)
    src.save(root, "rules", [x.describe() for x in RULES.values()])
    src.save(
        root, "calendar", dict(day=p.days[p.july :], defense=p.off[p.july :], fx=p.fx_ret[p.july :])
    )
    fits = []
    for mode in MODES:
        rows = []
        for case, (start, periods) in info.items():
            first = min(lo for lo, hi in periods.values())
            data = dict(day=np.tile(p.days[first:], 3), clock=np.repeat(src.CLOCKS, p.t - first))
            for model in src.SPECS:
                block = []
                for rule in RULES:
                    book = paths(e, model, start, rule, mode)
                    if case == "defense" and mode == "open":
                        fits.extend(train(p, model, rule, book))
                    data[model + "__" + rule] = np.concatenate([z.krw[first:] for z in book])
                    for period, (lo, hi) in periods.items():
                        item = dict(
                            case=case, model=model, rule=rule, period=period, **stats(book, lo, hi)
                        )
                        rows.append(item)
                        if period in ("Nov+", "new11", "new12"):
                            block.append(item)
                leader = max(block, key=lambda r: r["ret"])
                print(
                    mode,
                    case,
                    model,
                    "base",
                    round(block[0]["ret"], 5),
                    "best",
                    leader["rule"],
                    round(leader["ret"], 5),
                    "at 3% half",
                    round(next(x["ret"] for x in block if x["rule"] == "L3h"), 5),
                    flush=True,
                )
            src.save(root, case + "_" + mode, data)
        frame = src.save(root, "grid_" + mode, rows)
        assert not frame.isna().any().any()
        check_control(mode, frame)
    training = src.save(root, "training", fits)
    forward(e, root, training)


if __name__ == "__main__":
    command(__doc__, build)
