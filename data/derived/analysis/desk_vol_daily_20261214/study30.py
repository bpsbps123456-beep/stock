"""Daily review, all original feeds and account transitions. See BRIEF.md."""

# ruff: noqa: E402
from __future__ import annotations
import sys
from pathlib import Path
import tempfile
import argparse
from dataclasses import replace
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
W = HERE.parent / "desk_exit_frequency_20261214"
sys.dont_write_bytecode = True
sys.path.insert(0, str(W))
import source27 as f
from overlay23 import paths, Environment
from sweep23 import stats
from rules23 import RULES
from controls23 import attach_windows
from range23 import delayed
from clock27 import Plan
from plans28 import combine
from bias23 import measure

LOCK = HERE / "inputs_manifest.json"
src = f.src
M = ("pair5", "sector5")
CONTROLS = ("hold", "K8", "L8", "R2")
PERIODS = ("H2", "Q4", "Nov+", "Nov", "Dec")
LEVELS = {k: replace(RULES["V1"], level=k / 40) for k in range(20, 101)}
assert len({x.name for x in LEVELS.values()}) == 81
GRID = {k: x.name for k, x in LEVELS.items()} | {-k: r for k, r in enumerate(CONTROLS, 1)}


def register():
    for x in LEVELS.values():
        assert RULES.setdefault(x.name, x) == x


def seal(create=False):
    if not create and not LOCK.is_file():
        raise FileNotFoundError(LOCK)
    inputs = {HERE / "BRIEF.md"}
    for path, expected in [
        (f.LOCK, "d65817407ff5"),
        (W / "bid_manifest.json", "6889e9bfe94c"),
        (W / "extension_manifest.json", "70d4c6004154"),
    ]:
        data = f.manifest.verify(path)
        assert f.manifest.sha12(data) == expected
        inputs |= {path, *[f.ROOT / z["path"] for z in data["files"]]}
    inputs.update(
        W / n
        for n in (
            "bid27.py",
            "clock27.py",
            "plans28.py",
            "source27.py",
            "bias27.py",
            "bias28.json",
            "bid_results.csv",
        )
    )
    return src.h.seal(
        LOCK,
        inputs,
        "Generation 30. Existing 20-day volatility and 5-stock screens, SIP quotes, day and minute price panels and full prior calendar controls.",
    )


def read(key):
    return src.read(key, HERE)


def run(build):
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    print("inputs", seal(args.write), flush=True)
    with tempfile.TemporaryDirectory(prefix="gbrc_vol30_") as d:
        root = Path(d)
        build(root)
        files = list(root.iterdir())
        assert files
        for item in files:
            final = HERE / item.name
            assert item.stat().st_size < 10_000_000
            if args.write:
                final.write_bytes(item.read_bytes())
            else:
                assert final.read_bytes() == item.read_bytes(), item.name
        print("Saved" if args.write else "Identical", len(files), flush=True)


def fits(p):
    return {m: (p.first[m - 2], p.first[m]) for m in range(9, 13)}


def pick(panel, m, p):
    rows = []
    for model in M:
        part = panel[(panel.model == model) & (panel.month == m)].set_index("k")
        for k in range(24, 97, 4):
            span = part.loc[k - 4 : k + 4]
            assert len(span) == 9
            a = part.loc[k]
            rows.append(
                dict(
                    month=m,
                    model=model,
                    rule=GRID[k],
                    k=k,
                    level=k / 40,
                    median=span.score.median(),
                    floor=span.score.min(),
                    distance=abs(k - 40),
                    ret=a.ret,
                    dd=a.dd,
                    turn=a.turn,
                    score=a.score,
                    start=p.days[fits(p)[m][0]],
                    known=p.days[p.first[m] - 1],
                    apply=p.days[p.first[m]],
                )
            )
    t = pd.DataFrame(rows)
    t["short"] = t["median"] >= t["median"].max() - 0.005 - 1e-12
    base = t.short & (t.k == 40) & (t.model == "pair5")
    ix = (
        base.idxmax()
        if base.any()
        else t[t.short]
        .sort_values(["distance", "median", "turn", "model"], ascending=[True, False, True, True])
        .index[0]
    )
    t["picked"] = t.index == ix
    assert len(t) == 38 and t.picked.sum() == 1
    return t


def ahead(e, root, picks):
    p = e.p
    out = []
    for label, months in [("at_nov", [11]), ("at_dec", [12]), ("rolling", [9, 10, 11, 12])]:
        program = tuple((p.first[m], picks[m]) for m in months)
        b = combine(e, Plan("joint", "vol", "calendar", label, 0, program))
        e.lookup[label, "defense"] = b.targets
        for mode in ("quote", "open"):
            for base in (True, False):
                account = paths(
                    e,
                    label,
                    "defense",
                    "hold",
                    mode,
                    schedule={} if base else dict(b.decisions),
                    audit=True,
                )
                for t in ("Sep+", "Sep", "Oct", "Q4", "Nov+", "Nov", "Dec"):
                    lo, hi = p.windows[t]
                    if lo >= program[0][0]:
                        out.append(
                            dict(
                                which=label,
                                mode=mode,
                                period=t,
                                base=base,
                                **stats(account, lo, hi),
                            )
                        )
    src.save(root, "forward", out)


def build(root):
    e = Environment()
    lag, missing = delayed(e)
    attach_windows(lag, missing, "lag_windows")
    register()
    p = e.p
    train = []
    summary = []
    history = {}
    for mode in ("quote", "open", "qstrict", "lag", "fresh", "enable"):
        pricing = {"fresh": "quote", "enable": "quote", "lag": "open"}.get(mode, mode)
        scenario = {"fresh": p.nov, "enable": "enable"}.get(mode, "defense")
        active = lag if mode == "lag" else e
        fields = PERIODS if mode not in ("fresh", "enable") else PERIODS[2:]
        for m in M:
            for k, r in GRID.items():
                z = paths(active, m, scenario, r, pricing)
                if mode == "quote" and k > 0:
                    for month, (a, b) in fits(p).items():
                        train.append(dict(month=month, model=m, rule=r, k=k, **stats(z, a, b)))
                if mode in ("quote", "open"):
                    history.setdefault(mode, {})[m + "__" + r] = np.array(
                        [x.krw[p.july :] for x in z]
                    ).T
                for period in fields:
                    t = stats(z, *p.windows[period])
                    assert not t["atloss"]
                    summary.append(
                        dict(
                            mode=mode,
                            model=m,
                            rule=r,
                            k=k,
                            level=k / 40 if k > 0 else None,
                            period=period,
                            **t,
                        )
                    )
        print("done", mode, len(summary), flush=True)
    fit = src.save(root, "train", train)
    candidates = src.save(
        root, "candidates", pd.concat([pick(fit, m, p) for m in fits(p)], ignore_index=True)
    )
    picks = {x.month: x.model + "__" + x.rule for x in candidates[candidates.picked].itertuples()}
    print(picks, flush=True)
    src.dump(root, "chosen", picks)
    ahead(e, root, picks)
    result = src.save(root, "grid", summary)
    audit = {}
    for mode, log in history.items():
        old = src.read("grid_" + mode).query("case=='defense'")
        ref = result[result["mode"] == mode].merge(
            old, on=["model", "rule", "period"], suffixes=("", "_ref"), validate="1:1"
        )
        assert len(ref) >= 90
        for k in ("ret", "dd", "turn", "fee10", "fee25", "usd", "exits", "m5", "m15", "m25"):
            np.testing.assert_allclose(ref[k], ref[k + "_ref"], atol=1e-10, rtol=0)
        print(mode, "independent checks", len(ref) * 10, flush=True)
        panel = pd.DataFrame(
            {
                n + "_" + str(clock): d[:, j]
                for n, d in log.items()
                for j, clock in enumerate(src.CLOCKS)
            },
            index=p.days[p.july :],
        )
        src.save(root, "daily_" + mode, panel.rename_axis("day").reset_index())
        for key in ("H2", "Q4", "Nov+"):
            lo, hi = p.windows[key]
            paths_by_rule = {}
            for n, d in log.items():
                nav = np.cumprod(1 + d[lo - p.july : hi - p.july], axis=0).mean(axis=1)
                paths_by_rule[n] = nav / np.r_[1, nav[:-1]] - 1
            series = pd.DataFrame(paths_by_rule, index=p.days[lo:hi])
            assert series.shape[1] == 170
            audit[mode + "_" + key] = measure(series, picks[12], 30)
            print(key, audit[mode + "_" + key]["line"], flush=True)
    src.dump(root, "bias", audit)
    for tag in ("Nov+", "Dec"):
        s = result[(result["mode"] == "quote") & (result.period == tag)]
        print(tag, s.nlargest(5, "ret")[["model", "rule", "ret", "dd"]].to_string(index=False))


if __name__ == "__main__":
    run(build)
