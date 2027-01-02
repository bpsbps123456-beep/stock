"""Freeze the 2026 daily forecasts, N100 fills and corresponding SIP daily bars."""
import csv
import io
import json
from pathlib import Path
import sys

import pandas as pd

D = Path(__file__).resolve().parent
ROOT = D.parents[4]
sys.path.insert(0, str(ROOT))
from desk import semi_accel as sa
from gbrc import manifest

A = D.parents[1] / "qqq_soxx_analog_20261231"
B, N, S = (D.parent / x for x in ("market16", "nasdaq13", "sector15"))
INPUT = D / "inputs_manifest.json"
PRICES = D / "prices.csv"
FUNDS = ("QQQ", "SOXX")


def snapshot():
    if INPUT.exists():
        return manifest.verify(INPUT)
    for path, sha in [(A / "inputs_manifest.json", "d5bef4239eac"),
                      (A / "forecast_manifest.json", "dd7bdfb59048"),
                      (B / "inputs_manifest.json", "27af9790806b"),
                      (S / "replay_manifest.json", "0968f1366739")]:
        assert manifest.sha12(manifest.verify(path)) == sha
    history = B / "history.json"
    assert manifest.build([history])["files"][0]["sha256"] == (
        "e6d69b1d34abdae780edff23b6a3a6b0b4780eda5ff42e92c40acd9acc40bcdb")
    h = json.loads(history.read_text(encoding="utf8"))["rows"]
    dates = list(sa.config.market_calendar().sessions_in_range(
        "2026-06-30", "2026-12-31").strftime("%Y-%m-%d"))
    assert [r["entry"] for r in h] == dates[1:-1]
    wanted = {(r["entry"], s) for r in h for s in r["tickers"]}
    assert len(wanted) == 381
    wanted.update((d, f) for d in dates for f in FUNDS)
    bars = sa._fetch_window(sorted({s for _, s in wanted}), pd.Timestamp(dates[0], tz=sa.NY),
                            pd.Timestamp("2027-01-01", tz=sa.NY), sa._headers(), "1Day", "split")
    found = {}
    for s, data in bars.items():
        for b in data:
            d = pd.Timestamp(b["t"]).tz_convert(sa.NY).date().isoformat()
            if (d, s) in wanted:
                assert (d, s) not in found and min(b["o"], b["c"], b["v"]) > 0
                found[d, s] = (b["o"], b["c"])
    assert wanted == found.keys(), sorted(wanted - found.keys())
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["date", "symbol", "daily_open", "close"])
    for k in sorted(found):
        writer.writerow([*k, *found[k]])
    data = out.getvalue().encode("utf8")
    if PRICES.exists():
        assert PRICES.read_bytes() == data
    else:
        PRICES.write_bytes(data)
    sources = [D / "BRIEF.md", PRICES, history, B / "inputs_manifest.json", B / "paper.json",
               N / "input.csv", N / "bench.csv", S / "replay_manifest.json",
               S / "parity.csv", S / "feed_changes.csv", A / "daily.csv", A / "model.py",
               A / "study.py", A / "inputs_manifest.json", A / "forecast_manifest.json",
               A / "forecast_1231.csv"]
    manifest.write(INPUT, sources, provider=(
        "Alpaca SIP split daily open/close, N100 fills through Dec 31 open (generation 16), "
        "four prior-day analog directions, generation 15 feed revision control"))
    INPUT.write_bytes(INPUT.read_bytes().replace(b"\r\n", b"\n"))
    return manifest.verify(INPUT)


if __name__ == "__main__":
    print(manifest.sha12(snapshot()))
