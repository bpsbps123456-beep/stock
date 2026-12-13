"""Q4 spot checks for every reversal and stop minute, with historical read-only data."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil

import pandas as pd

from exits import END, EPS, HERE, MIN, OCT, ROOT, RULE, kst
from backtest import EXEC
from compare_exits import json_save, stats
from verification import freeze, study
from outputs import write
from quotes import History, scale_at
from ticks import fetch


def jobs_for(sim):
    m, cases, jobs = sim.tape, {}, {}
    for code in RULE:
        for q in sim.run(code, start=OCT):
            if q.why not in ("turn", "stop"):
                continue
            j = q.bar
            assert m.ok[j] and m.t[j] == q.exit - (MIN if q.why == "stop" else 0)
            jobs.setdefault((int(m.t[j]), str(m.feed[j])), set()).add(q.why)
            cases[(q.id, j, q.why, q.width)] = q
    return jobs, cases


def filenames(folder, job, kinds):
    t, feed = job
    if "stop" in kinds:
        return [folder / f"{t}_{feed}_{what}.csv" for what in ("quotes", "trades")]
    return [folder / "quotes" / f"{t}_{feed}.json"]


def collect(source, folder, jobs, reuse):
    if folder.resolve().is_relative_to(ROOT):
        raise ValueError("원시 거래 자료는 공유 폴더 밖에만 둔다")
    folder.mkdir(exist_ok=True, parents=True)
    reference = source / "quotes/factors.csv"
    if not reference.exists():
        reference, _ = History(source).factors()
    old = json.loads((EXEC / "quotes_manifest.json").read_text(encoding="utf8"))
    digest = next(v["sha256"] for v in old["files"] if v["path"] == "quotes/factors.csv")
    assert hashlib.sha256(reference.read_bytes()).hexdigest() == digest
    factors = folder / "factors.csv"
    if not factors.exists():
        shutil.copyfile(reference, factors)
    assert factors.read_bytes() == reference.read_bytes()
    files = [factors]
    pending = []
    for job in sorted(jobs):
        paths = filenames(folder, job, jobs[job])
        for p in paths:
            if (
                not p.exists()
                and reuse is not None
                and p.suffix == ".csv"
                and (reuse / p.name).exists()
            ):
                shutil.copyfile(reuse / p.name, p)
            if not p.exists():
                pending.append((job, p))
            files.append(p)
    print(
        "점검할 분", len(jobs), "시세 자료", len(files) - 1, "남은 조회", len(pending), flush=True
    )
    if pending:
        api = History(folder)

        def download(task):
            job, p = task
            if p.suffix == ".json":
                api.first(job)
            else:
                fetch(api, p, *job, p.stem.split("_")[-1])
            return p.stat().st_size

        with ThreadPoolExecutor(max_workers=3) as pool:
            for i, size in enumerate(pool.map(download, pending), 1):
                assert size
                if i % 75 == 0:
                    print("시세 대조 자료", i, "/", len(pending), flush=True)
    fingerprint = freeze(
        folder.resolve(),
        [p.resolve() for p in files],
        HERE / "market_manifest.json",
        "Alpaca SIP·BOATS SOXS 4분기 전환 시가 첫 양방향 호가, 손절 분봉 체결·호가와 분할 배수",
    )
    return factors, fingerprint


def valid_quotes(path, t, scale):
    quotes = pd.read_csv(path)
    assert quotes["at"].is_monotonic_increasing and quotes["at"].between(t, t + MIN - 1).all()
    quotes[["bp", "ap"]] *= scale
    return quotes[(quotes.bp > 0) & (quotes.ap >= quotes.bp) & (quotes.bs > 0) & (quotes["as"] > 0)]


def evidence(m, jobs, cases, factors, folder):
    by_bar = {}
    for q in cases.values():
        by_bar.setdefault(q.bar, []).append(q)
    bars = sorted(by_bar)
    scales = scale_at(factors, m.t[bars])
    evidence_rows, bid = [], {}
    for j, mult in zip(bars, scales, strict=True):
        t = int(m.t[j])
        job = (t, str(m.feed[j]))
        paths = filenames(folder, job, jobs[job])
        if len(paths) == 2:
            quotes = valid_quotes(paths[0], t, mult)
            trade = pd.read_csv(paths[1])
            assert trade["at"].is_monotonic_increasing and trade["at"].between(t, t + MIN - 1).all()
            trade["p"] *= mult
            first = (
                None
                if quotes.empty
                else (int(quotes["at"].iloc[0]), quotes.bp.iloc[0], quotes.ap.iloc[0])
            )
        else:
            row = json.loads(paths[0].read_text(encoding="utf8"))
            first = None if row is None else (row[0], row[1] * mult, row[2] * mult)
        if first:
            assert t <= first[0] < t + MIN and 0 < first[1] <= first[2]
            bid[j] = first[1]
        for q in by_bar[j]:
            info = dict(
                id=q.id,
                why=q.why,
                bar_kst=kst(t),
                start_kst=kst(q.entry),
                feed=job[1],
                open=m.o[j],
                low=m.l[j],
                sold=q.sold,
                first_bid=bid.get(j),
                first_ask=first[2] if first else None,
                delay_s=(first[0] - t) / 1e9 if first else None,
                bid_vs_open_bp=(first[1] / m.o[j] - 1) * 1e4 if first else None,
            )
            if q.why == "stop":
                line = q.paid * (1 - q.width / 100)
                assert m.l[j] <= line and abs(q.sold - min(line, m.o[j])) < EPS
                hit = trade[trade.p <= line]
                after = quotes[quotes["at"] > hit["at"].iloc[0]] if len(hit) else quotes.head(0)
                info.update(
                    width=q.width,
                    line=line,
                    gap=q.sold < line - EPS,
                    hits=len(hit),
                    volume=hit.s.sum(),
                    bid_hits=(quotes.bp <= line).sum(),
                    quotes=len(quotes),
                    min_bid=quotes.bp.min(),
                    min_trade=trade.p.min(),
                    bid_after_hit=after.bp.iloc[0] if len(after) else None,
                )
            evidence_rows.append(info)
    return pd.DataFrame(evidence_rows), bid


def main(source, folder, out, reuse=None):
    out.mkdir(exist_ok=True, parents=True)
    with study(source) as (sim, _, _, _, checks):
        jobs, cases = jobs_for(sim)
        factors, sha = collect(source, folder, jobs, reuse)
        frame, bid = evidence(sim.tape, jobs, cases, factors, folder)
        write(out, "evidence", frame)
        stops = frame[frame.why == "stop"]
        turns = frame[frame.why == "turn"]
        info = dict(
            inputs=checks["inputs"],
            market=sha,
            minutes=len(jobs),
            stop_minutes=stops.bar_kst.nunique(),
            turn_minutes=turns.bar_kst.nunique(),
            stop_events=len(stops),
            turn_events=len(turns),
            without_print=int((stops.hits == 0).sum()),
            without_bid_touch=int((stops.bid_hits == 0).sum()),
            without_quote=int(turns.first_bid.isna().sum()),
        )
        # Keep missing bids visible. Reprice only observed turn fills, without tuning a new policy.
        records = []
        for name in RULE:
            full = sim.run(name, start=OCT)
            turns = [q for q in full if q.why == "turn"]
            matched = [q for q in turns if q.bar in bid]
            adjusted = [
                replace(q, sold=bid[q.bar]) if q.why == "turn" and q.bar in bid else q for q in full
            ]
            s = stats(adjusted, sim.tape, OCT, END)
            records.append(
                dict(
                    code=name,
                    turns=len(turns),
                    matched=len(matched),
                    missing=len(turns) - len(matched),
                    **{k: s[k] for k in ("n", "cum", "mdd", "worst", "closed_mdd")},
                )
            )
        write(out, "bid_check", records)
        json_save(out, "market", info)
        print("시장 증거", info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--market", type=Path, required=True)
    ap.add_argument("--reuse", type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    main(args.source, args.market, args.out, args.reuse)
