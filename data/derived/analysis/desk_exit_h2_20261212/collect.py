"""Research data acquisition only. Temporary responses stay in the OS temp directory."""

from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gzip
import json
from pathlib import Path
import shutil
import sys
import tempfile

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = HERE.parent / "defense_h2_20261212"
REF = HERE.parent / "desk_recheck_20261212"
TEMP = Path(tempfile.gettempdir()) / "gbrc_exit_h2_20261212"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(ROOT))
# Imports below depend on the repository and reference study roots above.
from desk import strategies as S, config  # noqa: E402
from desk.defensive_screener import fetch_sip_bars  # noqa: E402
from intraday_input import Get  # noqa: E402
from gbrc import manifest  # noqa: E402

DATES = ("2026-06-29", "2026-12-11")
MINUTES = (5, 15, 25)
FUNDS = ["456600", "2ETFQ1"]


def verify_replay():
    """Check the original bytes even if Git normalized one older CSV to LF."""
    lock = HERE / "inputs_manifest.json"
    try:
        return manifest.verify(lock)
    except manifest.ManifestMismatch:
        ref = REF / "returns.csv"
        if not ref.exists() or b"\r" in ref.read_bytes():
            raise
        with tempfile.TemporaryDirectory(prefix="gbrc-verify-") as tmp:
            for entry in json.loads(lock.read_text(encoding="utf8"))["files"]:
                rel = (ROOT / entry["path"]).resolve().relative_to(ROOT)
                dest = Path(tmp) / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if ROOT / rel == ref:
                    dest.write_bytes(ref.read_bytes().replace(b"\n", b"\r\n"))
                else:
                    shutil.copyfile(ROOT / rel, dest)
            return manifest.verify(lock, root=Path(tmp))


def funds():
    result = {}
    for fund in FUNDS:
        snaps = sorted(
            f
            for f in (ROOT / "data/normalized/etf_holdings").glob("2026-*_*.json")
            if f.name.endswith("_" + fund + ".json") and f.name[:10] < DATES[1]
        )
        result[fund] = {f.name[:10]: json.loads(f.read_text(encoding="utf-8")) for f in snaps}
        assert all(x["as_of_date"] == d and x["fund_id"] == fund for d, x in result[fund].items())
    assert list(result[FUNDS[0]]) == list(result[FUNDS[1]])
    return result


def universe():
    names = set()
    for f in funds().values():
        for d, snap in f.items():
            if d >= "2026-06-22":
                names.update(S.yahoo_ticker(k) for k in S.us_weights(snap))
    return names


def supplement(names):
    extras = sorted(names - set(pd.read_csv(BASE / "close.csv", nrows=0)))
    print("extra daily", len(extras), extras, flush=True)
    for adj in ["raw", "split", "split,spin-off"]:
        dest = TEMP / (adj + ".csv")
        if dest.exists():
            continue
        panel = fetch_sip_bars(
            extras,
            "2026-01-02",
            DATES[1],
            datetime.fromisoformat("2026-12-11T20:00:00-05:00"),
            adjustment=adj,
            batch_size=20,
            workers=2,
        )
        frame = [(s, d, *bar) for s in sorted(panel) for d, bar in sorted(panel[s].items())]
        df = pd.DataFrame(frame, columns=["symbol", "day", "op", "cl", "vol"])
        df.to_csv(dest, index=False)
        print(adj, len(df), sorted(set(extras) - set(df.symbol)), flush=True)


def requests_by_day(names):
    from engine import Panel, run
    from scores import Liquid, make_plan

    p = Panel()
    s = Liquid(p).volume_scores()
    calendar = config.market_calendar()
    requests = {d: set(names) | {"QQQ", "SPY", "SOXX"} for d in p.days if DATES[0] <= d <= DATES[1]}
    plans = []
    for i in (p.july, p.oct, p.nov, p.dec, p.days.get_loc("2026-12-08")):
        plans.append(make_plan(p, s, start=i))
    plans.extend(
        [make_plan(p, s, switched=True), p.control("20s", True), p.control("20s"), p.control("keep")]
    )
    for plan in plans:
        path = run(p, plan, detail=True)
        for i, w in path.holdings.items():
            for j in w:
                for k in range(i, min(p.t, i + 2)):
                    requests[p.days[k]].add(p.tickers[j])
    for d, wanted in requests.items():
        i = p.days.get_loc(d)
        if d >= "2026-12-01":
            wanted.update(p.tickers[p.baskets["20s", 11]])
        vendor = sorted(
            (p.symbol_at(p.id[t], i) if t in p.id else str(t)).replace("-", ".") for t in wanted
        )
        assert len(set(vendor)) == len(wanted)
        yield d, vendor, calendar.session_open(d), calendar.session_close(d)


def collect():
    if (HERE / "inputs_manifest.json").exists():
        verify_replay()
        print("Locked. Use run_study.py for replay.")
        return
    TEMP.mkdir(exist_ok=True, parents=True)
    manifest.verify(REF / "inputs_manifest.json")
    names = universe()
    supplement(names)
    jobs = list(requests_by_day(names))
    jobs.reverse()
    print("sessions", len(jobs), "symbols x days", sum(len(j[1]) for j in jobs), flush=True)
    api = Get()

    def one(job):
        d, vendor, op, end = job
        dest = TEMP / (d + ".json.gz")
        if dest.exists():
            return d
        rows = api.fetch(vendor, "bars", op, end - pd.Timedelta(seconds=1))
        assert all(k in rows for k in ("SPY", "QQQ", "SOXX"))
        assert not set(rows) - set(vendor)
        compact = {}
        first = int(op.timestamp() // 60)
        cap = int(end.timestamp() // 60) - first
        for k, bars in rows.items():
            block = []
            for b in bars:
                m = int(datetime.fromisoformat(b["t"].replace("Z", "+00:00")).timestamp() // 60) - first
                assert 0 <= m < cap
                block.append([m, b["o"], b["h"], b["l"], b["c"], b["v"]])
            assert len(set(a[0] for a in block)) == len(block)
            compact[k] = block
        with gzip.open(dest.with_suffix(".tmp"), "wt", encoding="utf-8", compresslevel=2) as f:
            json.dump(dict(rows=compact, universe=vendor), f, separators=(",", ":"))
        dest.with_suffix(".tmp").replace(dest)
        return d

    with ThreadPoolExecutor(max_workers=5) as pool:
        for k, done in enumerate(pool.map(one, jobs)):
            if k < 3 or (k + 1) % 10 == 0:
                print(k + 1, done, api.count, flush=True)
    print("finished", api.count, flush=True)


if __name__ == "__main__":
    collect()
