"""Rebuild the exact R1 input tape outside the repository before replay."""

from pathlib import Path
import sys
import tempfile
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
A = HERE.parent
ROOT = A.parents[2]
sys.path[:0] = [str(ROOT), str(A / "raw_rescan_20261211/cands/p2_soxs_red_code")]
import market as m  # noqa: E402
from gbrc import manifest  # noqa: E402
from desk.defensive_screener import _alpaca_credentials, ALPACA_BARS_URL  # noqa: E402

CACHE = Path(tempfile.gettempdir()) / "gbrc_r1_open_20261215"
LOCK = HERE / "inputs_manifest.json"
END = m.ns("2026-12-14 16:00")
START = m.ns("2026-07-01")
CUT = m.ns("2026-12-11 20:00")


def delta():
    file = CACHE / "delta.csv"
    if not file.exists():
        k, s = _alpaca_credentials()
        params = dict(
            symbols="SOXS,SOXL,SOXX",
            feed="sip",
            timeframe="1Min",
            adjustment="raw",
            limit=10000,
            start="2026-12-09T20:00:00-05:00",
            end="2026-12-14T15:59:00-05:00",
        )
        rows = []
        while True:
            r = requests.get(
                ALPACA_BARS_URL,
                params=params,
                timeout=45,
                headers={"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s},
            )
            r.raise_for_status()
            data = r.json()
            for sym, bars in data["bars"].items():
                rows.extend((sym, *(v[f] for f in "tohlcvn")) for v in bars)
            if not data.get("next_page_token"):
                break
            params["page_token"] = data["next_page_token"]
        pd.DataFrame(rows, columns="symbol start open high low close volume trades".split()).to_csv(
            file, index=False, lineterminator="\n"
        )
    df = pd.read_csv(file, float_precision="round_trip")
    df.start = pd.to_datetime(df.start, utc=True).dt.as_unit("ns")
    return df


def build():
    CACHE.mkdir(exist_ok=True)
    if LOCK.exists() and (CACHE / "bars.csv").exists():
        print(manifest.sha12(manifest.verify(LOCK, CACHE)))
        return
    manifest.verify(A / "raw_rescan_20261211/cands/soxs-r1-red-run/inputs_manifest.json", ROOT)
    d = delta()
    frames = {}
    for sym in ("SOXS", "SOXL", "SOXX"):
        cut = m.EXEC_END if sym == "SOXS" else m.SIGNAL_END
        tail = d[(d.symbol == sym) & (d.start >= pd.Timestamp(cut, tz="UTC"))]
        base = m.read_minutes(sym).copy()
        base.start = pd.to_datetime(base.start, utc=True).dt.tz_convert("UTC").dt.as_unit("ns")
        tail = tail.assign(start=tail.start.dt.tz_convert("UTC"))
        df = pd.concat([base, tail], ignore_index=True).sort_values("start")
        assert not df.start.duplicated().any() and df.start.max().value == END - m.MIN
        frames[sym] = df
    m.read_minutes = frames.__getitem__
    m.EXEC_END = m.SIGNAL_END = END
    b = m.base_five("SOXS", True, True)
    signals = m.signal_times("r1", 40, 2, 20, True)
    signals = signals[(signals >= START) & m.kst_open(signals)]
    tape = pd.DataFrame(b)
    tape = tape[(tape.t >= START) & (tape.t < END)].copy()
    tape["deadline"] = m.CLOSES[tape.sd + (tape.t >= m.CLOSES[tape.sd] - m.P5).astype(int) + 1]
    assert tape.t.is_monotonic_increasing and tape.t.is_unique
    original = pd.read_csv(
        A / "soxs_execution_20261212/results/raw_signals.csv", float_precision="round_trip"
    ).query("rule == 'r1'")
    old = pd.read_csv(
        A / "soxs_five_20261212/results/ledger.csv", float_precision="round_trip"
    ).query("rule == 'r1' and variant == 'base' and entry >= @START")
    for name, frame in [
        ("bars", tape),
        ("signals", pd.DataFrame({"signal": signals})),
        ("reference", old),
        ("raw", original),
    ]:
        frame.to_csv(CACHE / (name + ".csv"), index=False, lineterminator="\n")
    paths = [CACHE / (s + ".csv") for s in ("delta", "bars", "signals", "reference", "raw")]
    if not LOCK.exists():
        manifest.ROOT = CACHE
        try:
            manifest.write(
                LOCK,
                paths,
                provider="R1 base_five, BOATS + SIP, SOXX daily, Alpaca SIP 12/09–14, prior R1 ledgers",
            )
        finally:
            manifest.ROOT = ROOT
    print(manifest.sha12(manifest.verify(LOCK, CACHE)), len(tape), len(signals), len(old))


if __name__ == "__main__":
    build()
