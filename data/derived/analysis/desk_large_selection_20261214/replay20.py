"""Offline reproduction. Verify locked inputs and compare every output without modifying originals."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import os
import sys
import tempfile

sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import history as h  # noqa: E402


def job(folder, task):
    h.TARGET = Path(folder)
    print("begin", task, flush=True)
    if task in ("open", "lag", "quote"):
        import largecap as c
        import grid20 as g

        g.search(c.Research(h.market(with_quotes=task == "quote")), task)
    elif task == "windows":
        import starts20

        starts20.run()
    elif task == "truncated":
        import cutoff20

        for month in cutoff20.RECEIPT:
            cutoff20.fit(month=month)
    elif task == "render":
        import render20

        render20.build()
    elif task == "effects":
        import effects20

        effects20.analyze()
        effects20.screen()
    elif task == "bias":
        import bias20

        bias20.compute()
    elif task == "ranks":
        import ranks20

        ranks20.run()
    elif task == "focus":
        import focus20

        focus20.run()
    elif task == "stress":
        import stress20

        stress20.run()
    elif task == "peers":
        import peers20

        peers20.main()
    elif task == "bootstrap":
        import uncertainty20

        uncertainty20.run()
    elif task == "audit":
        import audit20

        audit20.run()
    else:
        raise ValueError(task)
    print("complete", task, flush=True)


def build(folder, workers):
    print("verified input", h.lock(), flush=True)
    # All model choices are computed from open accounts only.
    with ProcessPoolExecutor(max_workers=workers) as pool:

        def submit(label):
            return pool.submit(job, str(folder), label)

        primary = submit("open")
        pricing = submit("quote")
        windows = submit("windows")
        lag = submit("lag")
        ranks = submit("ranks")
        early = submit("truncated")
        primary.result()
        focus = submit("focus")
        bias = submit("bias")
        peer = submit("peers")
        boot = submit("bootstrap")
        focus.result()
        stress = submit("stress")
        pricing.result()
        lag.result()
        render = submit("render")
        effects = submit("effects")
        for work in (bias, ranks, peer, boot, stress, render, effects, early, windows):
            work.result()
        submit("audit").result()


def compare(folder):
    def output_files(base):
        inputs = {h.LOCK.name, h.SIGNAL.name, h.PRE.name, *(s + ".csv" for s in h.PANELS)}
        return {
            item.name
            for item in base.iterdir()
            if item.suffix in {".json", ".csv", ".html"} and item.name not in inputs
        }

    expected = output_files(h.HERE)
    actual = output_files(folder)
    assert expected == actual and expected, (expected - actual, actual - expected)
    changed = []
    for name in sorted(expected):
        x = (h.HERE / name).read_bytes()
        y = (folder / name).read_bytes()
        if x != y:
            changed.append(
                (name, hashlib.sha256(x).hexdigest()[:10], hashlib.sha256(y).hexdigest()[:10])
            )
    assert not changed, changed
    print("identical outputs", len(expected), "verified input", h.lock(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--write", action="store_true", help="Regenerate research outputs in this folder"
    )
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    ap.add_argument("--audit", action="store_true", help="Run executable checks only")
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Run without optimization to preserve assertions")
    if args.audit:
        job(h.HERE, "audit")
    elif args.write:
        build(h.HERE, args.workers)
    else:
        with tempfile.TemporaryDirectory(prefix="gbrc_verify_large_") as name:
            build(Path(name), args.workers)
            compare(Path(name))
