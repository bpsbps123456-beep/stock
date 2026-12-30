"""Freeze only the N100 paper observations and exact SIP bars available on US Dec 30.
The study runs offline once captured. No live portfolio or credentials are stored.
"""
from pathlib import Path
import csv
import json
import sys

import pandas as pd

D = Path(__file__).resolve().parent
ROOT = D.parents[4]
sys.path.insert(0, str(ROOT))
from desk import semi_accel as sa
from gbrc import manifest

PAPER = ROOT / "data/derived/desk/semi_accel/n100"
N13 = D.parent / "nasdaq13"
INPUTS = [N13 / "input.csv", N13 / "bench.csv", D / "paper.jsonl",
          D / "locks.csv", D / "opening.csv", D / "BRIEF.md", ROOT / "watchlist.py"]
M = D / "inputs_manifest.json"
CUTOFF = "2026-12-29"


def snapshot():
    if M.exists():
        print("verified", manifest.sha12(manifest.verify(M)))
        return
    if manifest.sha12(manifest.verify(N13 / "inputs_manifest.json")) != "ac03cf5b0422":
        raise RuntimeError("N13 data mismatch")
    completed = [json.loads(x) for x in (PAPER / "paper_ledger.jsonl").read_text(encoding="utf8").splitlines()]
    completed = [x for x in completed if "2026-12-21" <= x["entry_date"] <= CUTOFF]
    assert len(completed) == 6 and len({x["entry_date"] for x in completed}) == 6
    locked, bars = [], []
    for p in sorted((PAPER / "picks").glob("2026-12-*.json")):
        if not "2026-12-18" <= p.stem <= CUTOFF:
            continue
        lock = json.loads(p.read_text(encoding="utf8"))
        e, t = lock["entry_date"], lock["decision_date"]
        assert t == p.stem and lock["rule"] == "S2|60m|W2|K3|N100"
        ready = pd.Timestamp(lock["decision_close_kst"]) + sa.MEMBERS_AFTER
        assert ready <= pd.Timestamp(lock["locked_at"]) < sa._session_open(e)
        tickers = [r["ticker"] for r in lock["picks"]]
        assert len(tickers) == 3 and tickers == [r["ticker"] for r in lock["ranking"][:3]]
        if e <= CUTOFF:
            official, = [z for z in completed if z["entry_date"] == e]
            assert official["tickers"] == tickers and official["decision_date"] == t
            assert official["exit_date"] == lock["exit_date"] and official["n_ew"] == 100
            assert all(r["exit_type"] == "open" for r in official["picks"])
        locked.append(dict(t=t, e=e, exit=lock["exit_date"], locked=lock["locked_at"],
                           r1=tickers[0], r2=tickers[1], r3=tickers[2]))
        start = sa._session_open(e)
        end = start + pd.Timedelta(minutes=24)
        b = sa._fetch_window(tickers, start, end, sa._headers(), "1Min", "split")
        for name in tickers:
            opens = {pd.Timestamp(x["t"]): x["o"] for x in b[name] if x["v"] > 0}
            bars.append(dict(e=e, ticker=name, open=opens[start], o24=opens[end]))
        print("exact minutes", e, tickers, flush=True)
    assert len(locked) == 7 and len(bars) == 21
    for name, rows in (("opening.csv", bars), ("locks.csv", locked)):
        with (D / name).open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with (D / "paper.jsonl").open("x", encoding="utf8", newline="") as f:
        for x in completed:
            row = {k: x[k] for k in ("decision_date", "entry_date", "exit_date", "tickers", "picks",
                                      "ew", "ret", "source", "recorded_at")}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    m = manifest.write(M, INPUTS, provider="N100 / nasdaq13 / desk N100 paper as of 2026-12-30 ET / Alpaca SIP 1m split / watchlist 12640fc5")
    print("frozen", manifest.sha12(m))


if __name__ == "__main__":
    snapshot()
