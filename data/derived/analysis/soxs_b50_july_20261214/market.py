"""Extend the existing same-minute quote check to every eligible July–December signal."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path
import shutil

import numpy as np

from cohort import HERE, ROOT, EXITS, STOPS, timeline
from quote_check import Crossed
from verification import freeze
from gbrc import manifest
from liquidity import valid_quotes
from quotes import History, scale_at
from ticks import fetch
from exits import kst


def crossed_engine(sim, lo, hi):
    """Keep the actual price tape for all valuation. Only the trigger check uses bid bounds."""
    alt = copy(sim)
    m = copy(sim.tape)
    m.l = np.maximum(m.l, lo)
    alt.positions = {
        "main": {
            s.id: Crossed(m, sim.rev, s, int(m.t.searchsorted(s.entry)), hi) for s in sim.signals
        }
    }
    alt.pool = {}
    return alt


def venue(
    sim,
    source,
    folder,
    reuse=None,
    collect=False,
    *,
    builders=None,
    stops=STOPS,
    listing="market_manifest.json",
    additional=(),
):
    folder = folder.resolve()
    if folder.is_relative_to(ROOT):
        raise ValueError("원시 호가는 공유 폴더 밖에서만 처리합니다")
    folder.mkdir(parents=True, exist_ok=True)
    manifest_file = HERE / listing
    pinned = manifest_file.is_file()
    if pinned:
        manifest.verify(manifest_file, folder)
    elif not collect:
        raise FileNotFoundError("market.py로 호가 입력 목록을 먼저 고정하세요")
    factors = folder / "factors.csv"
    original = source / "quotes/factors.csv"
    if not factors.exists():
        shutil.copyfile(original, factors)
    if factors.read_bytes() != original.read_bytes():
        raise manifest.ManifestMismatch("분할 배수 변경")
    if reuse and not pinned:
        prev = manifest.verify(EXITS / "cross_manifest.json", reuse)
        for rec in prev["files"]:
            p = Path(rec["path"])
            if p.name != str(p) or not p.name.endswith("_quotes.csv"):
                continue
            target = folder / p
            if not target.exists():
                shutil.copyfile(reuse / p, target)
            if target.read_bytes() != (reuse / p).read_bytes():
                raise manifest.ManifestMismatch("4분기 호가 불일치")
    m = sim.tape
    low, high = np.full(m.n, -np.inf), np.full(m.n, np.inf)
    if builders is None:
        builders = [lambda lo, hi: crossed_engine(sim, lo, hi)]
    remaining = None
    files, rows = [factors, *additional], {}
    api = None
    for iteration in range(1, 501):
        if remaining is not None and not remaining:
            break
        examples = [make(low, v).positions["main"] for make in builders for v in (None, high)]
        if remaining is None:
            remaining = {
                (idx, ident, stop)
                for idx, positions in enumerate(examples)
                for ident in positions
                for stop in stops
            }
        todo = {}
        for idx, ident, stop in remaining:
            q = examples[idx][ident].price_exit(stop)
            if q.why == "stop" or (idx % 2 == 1 and q.why == "target"):
                if q.bar not in rows:
                    todo.setdefault(q.bar, []).append((idx, ident, stop))
        if not todo:
            break
        bars = sorted(todo)
        paths = {j: folder / f"{m.t[j]}_{m.feed[j]}_quotes.csv" for j in bars}
        missing = [j for j in bars if not paths[j].is_file()]
        if missing and pinned:
            raise manifest.ManifestMismatch("호가가 필요한 시각 변경")
        print("호가 점검", iteration, "추가 분", len(bars), "자료 요청", len(missing), flush=True)
        if missing:
            api = api or History(folder)

            def pull(j, client=api, batch=paths):
                fetch(client, batch[j], int(m.t[j]), m.feed[j], "quotes")

            with ThreadPoolExecutor(max_workers=3) as pool:
                for done, _ in enumerate(pool.map(pull, missing), 1):
                    if done % 125 == 0:
                        print("수집", done, "/", len(missing), flush=True)
        for j, mult in zip(bars, scale_at(factors, m.t[bars]), strict=True):
            files.append(paths[j])
            quotes = valid_quotes(paths[j], m.t[j], mult)
            low[j] = quotes.bp.min() if len(quotes) else np.inf
            high[j] = quotes.bp.max() if len(quotes) else -np.inf
            rows[j] = dict(
                bar_kst=kst(m.t[j]),
                t=int(m.t[j]),
                feed=m.feed[j],
                quotes=len(quotes),
                min_bid=quotes.bp.min(),
                max_bid=quotes.bp.max(),
                low=m.l[j],
                high=m.h[j],
            )
        remaining = {job for jobs in todo.values() for job in jobs}
    else:
        raise ArithmeticError("호가 확인 횟수 초과")
    # A full final sweep must have no unconfirmed exits. Missing quotes cannot pass.
    for make, hi in [(make, h) for make in builders for h in (None, high)]:
        adjusted = make(low, hi)
        for pos in adjusted.positions["main"].values():
            for stop in stops:
                q = pos.price_exit(stop)
                if q.why == "stop":
                    assert (
                        q.bar in rows
                        and np.isfinite(low[q.bar])
                        and low[q.bar] <= q.paid * (1 - q.width / 100)
                    )
                if hi is not None and q.why == "target":
                    assert q.bar in rows and np.isfinite(high[q.bar]) and high[q.bar] >= q.sold
    extra = {
        "entry_manifest.json": " 및 진입 직후 첫 매도호가 보조 점검",
        "cent_manifest.json": " 및 첫 매도호가 진입 뒤 센트 단위 경계 점검",
    }.get(listing, "")
    sha = freeze(
        folder,
        files,
        manifest_file,
        "SOXS SIP·BOATS 7/1~12/11 목표와 손절에 닿은 분의 매수호가와 분할 배수" + extra,
    )
    return low, high, [rows[j] for j in sorted(rows)], sha


def main(source, market, reuse):
    with timeline(source) as (sim, _, _, checks):
        _, _, rows, sha = venue(sim, source, market, reuse, True)
        print(
            "분봉",
            checks["inputs"],
            "호가",
            sha,
            "확인한 분",
            len(rows),
            "호가 없음",
            sum(r["quotes"] == 0 for r in rows),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--market", type=Path, required=True)
    ap.add_argument("--reuse", type=Path)
    opts = ap.parse_args()
    main(opts.source, opts.market, opts.reuse)
