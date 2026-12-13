"""Inspect 4Q stop bars using SOXS individual trade prints and quotes, without changing the stop rule."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

from audit import HERE, pin
from backtest import END, EXEC, MIN, OCT, ROOT, Replay, Tape, inputs, kst, resolve, summarize
from gbrc import manifest
from option import confirmed
from outputs import write
from quotes import History, iso, scale_at

FIELDS = {"trades": ("p", "s"), "quotes": ("bp", "ap", "bs", "as")}


def fetch(api, file, t, feed, topic):
    """Store the observed event time, price and size only. Intervals are left-closed, right-open."""
    fields = FIELDS[topic]
    rows, token = [], {}
    for _ in range(50):
        response = api.fetch(topic, start=iso(t), end=iso(t + MIN), feed=feed, limit=10000, **token)
        for entry in (response.get(topic) or {}).get("SOXS", []):
            at = pd.Timestamp(entry["t"]).value
            if t <= at < t + MIN:
                rows.append([at] + [entry[k] for k in fields])
        if not response.get("next_page_token"):
            break
        token = {"page_token": response["next_page_token"]}
    else:
        raise RuntimeError("시세 응답 페이지 초과")
    with file.open("x", encoding="utf8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["at", *fields])
        w.writerows(rows)


def ticks(folder, jobs, factors, ledger):
    api = None
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    market = {}
    for t, feed in sorted(set(jobs)):
        market[t] = {}
        for topic in FIELDS:
            p = folder / f"{t}_{feed}_{topic}.csv"
            if not p.exists():
                api = api or History(folder)
                fetch(api, p, t, feed, topic)
            files.append(p)
            market[t][topic] = p
    for name, source in (("factors", factors), ("changes", ledger)):
        file = folder / (name + ".csv")
        data = source.read_bytes().replace(b"\r\n", b"\n")
        if not file.exists():
            file.write_bytes(data)
        if file.read_bytes() != data:
            raise manifest.ManifestMismatch("대조용 표 불일치 " + name)
        files.append(file)
    listing = HERE / "ticks_manifest.json"
    if not listing.exists():
        old = manifest.ROOT
        try:
            manifest.ROOT = folder
            manifest.write(listing, files, provider="Alpaca SIP·BOATS SOXS 개별 체결·호가, 수정 배수와 손절 원장")
        finally:
            manifest.ROOT = old
    meta = manifest.verify(listing, folder)
    assert {p.name for p in files} == {e["path"] for e in meta["files"]}
    raw = "\n".join(f"{e['path']} {e['sha256']}" for e in meta["files"])
    assert hashlib.sha256(raw.encode()).hexdigest() == meta["combined_sha256"]
    print("체결·호가 입력", manifest.sha12(meta), "분봉", len(market), "호출", api.n if api else 0, flush=True)
    return market


def spot(m, row, t, paths, mult):
    i = m.t.searchsorted(t)
    prints, quotes = [pd.read_csv(paths[name]) for name in ("trades", "quotes")]
    for frame in (prints, quotes):
        assert frame["at"].is_monotonic_increasing and frame["at"].between(t, t+MIN-1).all()
    prints["p"] *= mult
    quotes[["bp", "ap"]] *= mult
    q = quotes[(quotes.bp > 0) & (quotes.ap >= quotes.bp) & (quotes.bs > 0) & (quotes["as"] > 0)]
    line = row.paid * (1-row.pct/100)
    assert m.l[i] <= line and abs(min(line, m.o[i])-row.sold) < 1e-8
    hit = prints[prints.p <= line]
    first = int(hit["at"].iloc[0]) if len(hit) else 0
    before = q[q["at"] <= first].tail(1)
    after = q[q["at"] > first].head(1) if first else q.head(0)
    def side(frame, col):
        return frame[col].iloc[0] if len(frame) else None
    return dict(pct=row.pct, id=row.id, bar_kst=kst(t), feed=m.feed[i], line=line,
                bar_open=m.o[i], bar_low=m.l[i], bar_close=m.c[i], prints=len(prints),
                min_print=prints.p.min(), prints_le=len(hit), shares_le=hit.s.sum(),
                first_trade_s=(first-t)/1e9 if first else None, quotes=len(quotes), valid=len(q),
                min_bid=q.bp.min(), bids_le=(q.bp <= line).sum(), asks_le=(q.ap <= line).sum(),
                prior_bid=side(before, "bp"), prior_ask=side(before, "ap"),
                next_bid=side(after, "bp"), next_ask=side(after, "ap"),
                next_delay_ms=(side(after, "at")-first)/1e6 if len(after) else None)


def leave_trade(m, cal, events, scratch, out):
    """Remove the same entry from each fixed account, with no replacement. No signal is re-optimized."""
    filtered = confirmed(Tape("SOXX", scratch, cal), events, scratch)
    sim = Replay(m, filtered)
    sim.pool["chart", 8.1] = [
        resolve(m, s.id, s.signal, int(m.t.searchsorted(s.entry)), 8.1, "chart") for s in filtered
    ]
    accounts = {p: sim.run(p, start=OCT) for p in (0., 8., 8.1)}
    assert [t.id for t in accounts[8]] == [t.id for t in accounts[8.1]]
    common = set.intersection(*({t.id for t in book} for book in accounts.values()))
    rows = []
    for p, book in accounts.items():
        for q in book:
            if q.id not in common:
                continue
            other = [t for t in book if t.id != q.id]
            s = summarize(other, m, OCT, END)
            rows.append(dict(pct=p, id=q.id, entry_kst=kst(q.entry), removed_ret=q.ret(m),
                             **{k: s[k] for k in ("n", "cum", "mdd", "worst", "stops")}))
    write(out, "omit_trade", rows)


def main(source, folder, out):
    if folder.resolve().is_relative_to(ROOT):
        raise ValueError("틱 자료는 공유 디렉터리 밖에만 저장")
    ledger = out / "changes.csv"
    records = pd.read_csv(ledger, float_precision="round_trip")
    rows = records[records.pct.isin([6., 8., 8.1]) & (records.reason == "stop")]
    factors = source / "quotes/factors.csv"
    if not factors.exists():
        if source.resolve().is_relative_to(ROOT):
            raise ValueError("원시 자료는 공유 디렉터리 밖에만 저장")
        factors, _ = History(source).factors()
    controls = json.loads((EXEC / "quotes_manifest.json").read_text(encoding="utf8"))
    assert hashlib.sha256(factors.read_bytes()).hexdigest() == next(
        x["sha256"] for x in controls["files"] if x["path"] == "quotes/factors.csv")
    with inputs(source, compare_soxx=True) as (scratch, m, events, cal):
        pin(scratch)
        refs = []
        for r in rows.itertuples():
            if pd.Timestamp(r.start_kst, tz="Asia/Seoul").value < OCT:
                continue
            t = pd.Timestamp(r.end_kst, tz="Asia/Seoul").value - MIN
            i = m.t.searchsorted(t)
            assert m.t[i] == t and m.ok[i]
            refs.append((r, t, m.feed[i]))
        jobs = [(t, feed) for _, t, feed in refs]
        assert len(jobs) == 20 and len(set(jobs)) == 15
        market = ticks(folder, jobs, factors, ledger)
        scale = scale_at(factors, [t for t, _ in jobs])
        reports = [spot(m, r, t, market[t], f) for (r, t, _), f in zip(refs, scale, strict=True)]
        write(out, "touches", reports)
        leave_trade(m, cal, events, scratch, out)
        print("개별 체결 확인", sum(z["prints_le"] > 0 for z in reports), "/", len(reports))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--ticks", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    args = ap.parse_args()
    main(args.source, args.ticks, args.out)
