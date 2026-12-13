"""Secondary Q4 experiment. Require a contemporaneous bid beyond each price level."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from exits import END, FIXED, HERE, MIN, OCT, ROOT, RULE, TAPERS, Deal, Position, days, kst, phases
from compare_exits import base_diff, diagnostics, json_save, stats
from liquidity import valid_quotes
from verification import freeze, study
from quotes import History, scale_at
from ticks import fetch
from gbrc import manifest
from outputs import write
from sensitivity import compact


class Crossed(Position):
    """A turn at the open never consults quotes later in that same minute."""

    def __init__(self, m, rev, event, i, high):
        super().__init__(m, rev, event, i, "main")
        if high is not None:
            self.tp &= high[self.sl] >= self.target
        self.open_conflicts = set()

    def resolve(self, rule):
        q = super().resolve(rule)
        if rule.bp < 0:
            return q
        r = self.reversals[rule.bp, rule.hold]
        if r is None or not (q.why == "turn" or (q.bar == r.bar and q.at_open)):
            return q
        stage = int(phases(self.elapsed, self.can_update, rule.stop)[r.bar - self.j])
        width = rule.stop.width(stage)
        hit_stop = width > 0 and r.sold <= self.paid * (1.0 - width / 100)
        if hit_stop or r.sold >= self.touch:
            self.open_conflicts.add(rule.name)
            return Deal(
                *self.ident,
                r.exit + MIN,
                self.paid,
                r.sold if hit_stop else self.target,
                "stop" if hit_stop else "target",
                False,
                r.bar,
                True,
                stage,
                width,
            )
        return r


def account(sim, low, high):
    engine = copy(sim)
    adjusted = copy(sim.tape)
    adjusted.l = np.maximum(sim.tape.l, low)
    engine.positions = {
        "main": {
            s.id: Crossed(adjusted, sim.rev, s, int(adjusted.t.searchsorted(s.entry)), high)
            for s in sim.signals
            if s.signal >= OCT
        }
    }
    engine.pool = {}
    return engine


def prices(sim, folder):
    """Acquire only the successive possible first touches. No lookahead for earlier bars."""
    m = sim.tape
    listing = HERE / "cross_manifest.json"
    if listing.exists():
        manifest.verify(listing, folder)
    if folder.resolve().is_relative_to(ROOT):
        raise ValueError("시세는 작업 공간 밖에서만 보관")
    factors = folder / "factors.csv"
    manifest.verify(HERE / "market_manifest.json", folder)
    lo, hi = np.full(m.n, -np.inf), np.full(m.n, np.inf)
    records, files = {}, [factors]
    api = None
    for iteration in range(1, 501):
        todo = set()
        for high in (None, hi):
            example = account(sim, lo, high)
            for pos in example.positions["main"].values():
                for stop in (*FIXED, *TAPERS):
                    q = pos.price_exit(stop)
                    if q.why == "stop" or (high is not None and q.why == "target"):
                        if q.bar not in records:
                            todo.add(q.bar)
        if not todo:
            break
        js = sorted(todo)
        paths = {j: folder / f"{m.t[j]}_{m.feed[j]}_quotes.csv" for j in js}
        missing = [j for j in js if not paths[j].exists()]
        print("호가 교차", iteration, "추가 분", len(todo), "자료 요청", len(missing), flush=True)
        if missing:
            if listing.exists():
                raise manifest.ManifestMismatch("보조 점검 입력 목록 변경")
            api = api or History(folder)

            def request(j, client=api, batch=paths):
                fetch(client, batch[j], int(m.t[j]), m.feed[j], "quotes")

            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(request, missing))
        for j, mult in zip(js, scale_at(factors, m.t[js]), strict=True):
            files.append(paths[j])
            q = valid_quotes(paths[j], m.t[j], mult)
            lo[j] = q.bp.min() if len(q) else np.inf
            hi[j] = q.bp.max() if len(q) else -np.inf
            records[j] = dict(
                bar_kst=kst(m.t[j]),
                feed=m.feed[j],
                quotes=len(q),
                min_bid=q.bp.min(),
                max_bid=q.bp.max(),
                low=m.l[j],
                high=m.h[j],
            )
    else:
        raise ArithmeticError("추가 가격 도달 시각 확인 필요")
    digest = freeze(
        folder, files, listing, "SOXS 4분기 가격 도달 매수호가 검증, Alpaca SIP·BOATS와 수정 배수"
    )
    return lo, hi, [records[j] for j in sorted(records)], digest


def main(source, folder, out):
    with study(source) as (sim, _, _, cal, checks):
        m = sim.tape
        sessions, ix = days(cal)
        cuts = np.r_[sim.clock.index(OCT), ix[ix > sim.clock.index(OCT)]]
        assert len(cuts) == 52
        lo, hi, evidence, sha = prices(sim, folder.resolve())
        write(out, "quote_bars", evidence)
        rows, daily, changes = [], {}, []
        for mode, engine in (
            ("main", sim),
            ("bid_stop", account(sim, lo, None)),
            ("bid_both", account(sim, lo, hi)),
        ):
            base, eight = [stats(engine.run(k, start=OCT), m, OCT, END) for k in ("F0", "F8")]
            for code in RULE:
                book = engine.run(code, start=OCT)
                s = stats(book, m, OCT, END)
                conflicts = 0
                if mode != "main":
                    prior = {v.id: v for v in sim.run(code, start=OCT)}
                    for q in book:
                        pos = engine.positions["main"][q.id]
                        if code in pos.open_conflicts:
                            conflicts += 1
                        elif q.why == "stop":
                            assert -np.inf < lo[q.bar] <= q.paid * (1 - q.width / 100)
                        elif q.why == "target" and mode == "bid_both":
                            assert q.sold <= hi[q.bar] < np.inf
                        v = prior.pop(q.id, None)
                        if v is None or v.exit != q.exit or v.why != q.why or v.sold != q.sold:
                            changes.append(
                                dict(
                                    mode=mode,
                                    code=code,
                                    id=q.id,
                                    entry=kst(q.entry),
                                    before=v.why if v else "skipped",
                                    after=q.why,
                                    old_at=kst(v.exit) if v else "",
                                    new_at=kst(q.exit),
                                    old_ret=v.ret(m) if v else np.nan,
                                    new_ret=q.ret(m),
                                )
                            )
                    for v in prior.values():
                        changes.append(
                            dict(
                                mode=mode,
                                code=code,
                                id=v.id,
                                entry=kst(v.entry),
                                before=v.why,
                                after="skipped",
                                old_at=kst(v.exit),
                                new_at="",
                                old_ret=v.ret(m),
                                new_ret=np.nan,
                            )
                        )
                rows.append(
                    dict(
                        mode=mode,
                        code=code,
                        family=RULE[code].family,
                        clashes=conflicts,
                        **compact(s),
                        **base_diff(s, base, eight),
                    )
                )
                nav = sim.clock.curve(book)[0]
                daily[f"{mode}_{code}"] = nav[cuts[1:]] / nav[cuts[:-1]] - 1
        write(out, "quote_grid", rows)
        write(out, "quote_changes", changes)
        dates = sessions[-51:]
        frame = pd.DataFrame(daily, index=dates)
        frame.to_csv(
            out / "quote_daily.csv",
            index_label="session",
            lineterminator="\n",
            float_format="%.17g",
        )
        np.testing.assert_array_equal(
            frame, pd.read_csv(out / "quote_daily.csv", index_col=0, float_precision="round_trip")
        )
        pick = json.loads((out / "checks.json").read_text(encoding="utf8"))["daily"]["chosen"]
        result = dict(
            inputs=checks["inputs"],
            quotes=sha,
            minutes=len(evidence),
            quote_diagnostic=diagnostics(frame, f"main_{pick}", 9),
        )
        json_save(out, "quote_check", result)
        print("같은 분 호가 대조", len(evidence), result["quote_diagnostic"]["summary"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--market", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    main(args.source, args.market, args.out)
