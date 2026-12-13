"""Replay all predefined selections only while the existing desk is in defense."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import os
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCK = HERE / "inputs_manifest.json"
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
for k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[k] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import history as h  # noqa: E402
import grid20 as g  # noqa: E402
import largecap as c  # noqa: E402
from verify import close  # noqa: E402

ANCHOR = "sector.A.08.fixed"
PERIODS = ("H2", "Q3", "Q4", "Nov+", "Dec", "Nov", "Oct")
MODES = ("open", "quote", "lag")
CONTROLS = ["desk", "def_cash"]
BASE = c.A.name
SPECS = list(c.designs())
NAMES = [a.name for a in SPECS]


def lock(create=False):
    assert h.lock() == "5739f15a5ae9"
    paths = {h.ROOT / e["path"] for e in h.manifest.verify(h.LOCK)["files"]}
    paths |= {h.LOCK, HERE / "BRIEF.md"}
    paths.update(
        ROOT / k
        for k in (
            "history.py largecap.py grid20.py bias20.py focus20.py starts20.py "
            "daily.csv specs.csv focus.csv gate_open.csv eligibility.csv "
            "grid_open.csv grid_quote.csv grid_lag.csv curves.csv starts.csv"
        ).split()
    )
    if not create and not LOCK.exists():
        raise FileNotFoundError(LOCK)
    return h.seal(
        LOCK,
        paths,
        "Defense-only follow-up, generation 22. Shared June universe and H2 input tables plus prior controls and diagnostics.",
    )


def read(label, root=HERE):
    return pd.read_csv(root / (label + ".csv"), float_precision="round_trip")


def summarize(p, paths, name, periods=PERIODS):
    for period in periods:
        lo, hi = p.windows[period]
        yield dict(name=name, period=period, **g.rp.metrics(paths, lo, hi))


def selection_rows(p, paths, name):
    for tag, (lo, hi) in g.sw.fits(p).items():
        stats = g.rp.l.stat(paths, lo, hi, False)
        yield dict(
            name=name,
            fit=tag,
            last=p.days[hi - 1],
            days=hi - lo,
            defense=int(p.off[lo:hi].sum()),
            **{k: stats[k] for k in ("ret", "dd", "trades", "score", "turn")},
        )


def replay(mode, folder):
    h.TARGET = Path(folder)
    # h.market loads only the primary, separately sealed input panels.
    p = h.market(with_quotes=mode == "quote")
    s = c.Research(p)
    prior = read("focus", ROOT)
    prior = prior[(prior.group == "switch") & (prior.method == mode) & prior.period.isin(PERIODS)]
    prior = prior[prior.name.isin(NAMES + ["desk"])].set_index(["name", "period"])
    assert len(prior) == 34 * len(PERIODS)

    def plans():
        yield "desk", p.old
        yield "def_cash", p.control("cash", switched=True)
        for a in SPECS:
            yield a.name, s.plan(a, switch=True)

    rows = []
    cal = []
    daily = {}
    start_days = set(np.flatnonzero(p.off[p.july :] & ~p.off[p.july - 1 : -1]) + p.july)
    assert len(start_days) == 4
    for j, (name, plan) in enumerate(plans()):
        if name not in CONTROLS:
            assert all(plan[i] == w for i, w in p.attack.items())
            assert start_days <= plan.keys()
            assert all(p.off[i] for i in plan.keys() - p.attack.keys())
        paths = g.rp.results(s, plan, mode)
        rows.extend(summarize(p, paths, name))
        if mode == "open":
            daily[name] = paths[0].krw[p.july :]
            if name not in CONTROLS:
                cal.extend(selection_rows(p, paths, name))
        if j and j % 500 == 0:
            print("defense", mode, j, flush=True)
    z = h.save(mode, rows)
    fields = ["ret", "dd", "turn", "trades", "fee10", "fee25", "usd", "low", "missed", "cancelled"]
    if mode == "quote":
        fields.extend(["m5", "m15", "m25"])
    t = z.set_index(["name", "period"])
    assert len(t) == (1968 + 2) * len(PERIODS) and t.index.is_unique
    close(t.loc[prior.index, fields].to_numpy(float), prior[fields].to_numpy(float))
    if mode == "open":
        h.save("fit", cal)
        dy = pd.DataFrame(daily, index=p.days[p.july :]).rename_axis("day")
        h.save("daily", dy.reset_index())
    print("defense", mode, "checked", len(prior) * len(fields), flush=True)


def build(root, workers):
    print("inputs", lock(), flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = [pool.submit(replay, m, str(root)) for m in MODES]
        for task in results:
            task.result()


def compare(root, names):
    for name in names:
        a = (HERE / name).read_bytes()
        b = (root / name).read_bytes()
        assert a == b, name
    print("identical", len(names), "files", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seal", action="store_true")
    a.add_argument("--write", action="store_true")
    a.add_argument("--workers", type=int, default=2, choices=(1, 2, 3))
    args = a.parse_args()
    if not __debug__:
        raise RuntimeError("Use normal mode for the checks")
    if args.seal:
        print(lock(True), flush=True)
    if args.write:
        build(HERE, args.workers)
    elif not args.seal:
        with tempfile.TemporaryDirectory(prefix="gbrc_defense22_") as name:
            root = Path(name)
            build(root, args.workers)
            compare(root, [k + ".csv" for k in (*MODES, "fit", "daily")])
