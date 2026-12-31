"""Freeze the pre-existing, independently dated signal and execution sources exactly once."""
import json
from pathlib import Path
import sys

D = Path(__file__).resolve().parent
ROOT = D.parents[4]
sys.path.insert(0, str(ROOT))
from desk import accel_early, common, semi_accel as sa
from gbrc import manifest

N13 = D.parent / "nasdaq13"
ANALOG = D.parents[1] / "qqq_soxx_analog_20261231"
PAPER = D / "paper.json"
INPUT = D / "inputs_manifest.json"


def snapshot():
    if INPUT.exists():
        return manifest.verify(INPUT)
    assert manifest.sha12(manifest.verify(N13 / "inputs_manifest.json")) == "ac03cf5b0422"
    assert manifest.build([N13 / "bench.csv"])["files"][0]["sha256"] == (
        "7a706886f6d59e88bbcfcfb7292a7596351d14023f9d60038cb47758fdbbd01d")
    assert manifest.sha12(manifest.verify(ANALOG / "inputs_manifest.json")) == "d5bef4239eac"
    assert manifest.sha12(manifest.verify(ANALOG / "forecast_manifest.json")) == "dd7bdfb59048"
    locks = sa.records(sa.N100_PICKS)
    entries = []
    for t, item in sorted(sa.ledger_rows(sa.N100_LEDGER).items()):
        if not "2026-12-21" <= item["entry_date"] <= "2026-12-30":
            continue
        rec = locks[t]
        assert item["tickers"] == accel_early.locked_order(rec)
        assert rec["rule"] == sa.N100.code
        assert all(rec[key] == item[key] for key in ("decision_date", "entry_date", "exit_date"))
        entries.append(dict(locked_at=rec["locked_at"], **item))
    assert len(entries) == 7
    if not common.write_once(PAPER, entries):
        assert json.loads(PAPER.read_text(encoding="utf8")) == entries
    sources = [D / "BRIEF.md", PAPER, N13 / "input.csv", N13 / "bench.csv",
               ANALOG / "daily.csv", ANALOG / "inputs_manifest.json",
               ANALOG / "forecast_1231.csv", ANALOG / "forecast_manifest.json"]
    manifest.write(INPUT, sources, provider="N100 N13 + seven locked N100 exits through Dec 31 open, QQQ/SOXX daily replay through Dec 30")
    INPUT.write_bytes(INPUT.read_bytes().replace(b"\r\n", b"\n"))
    return manifest.verify(INPUT)


if __name__ == "__main__":
    print(manifest.sha12(snapshot()))
