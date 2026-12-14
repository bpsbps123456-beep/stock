"""Read-only Alpaca SIP downloads, regular-session calendar and reproducible input boundary."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import sys
import tempfile
import time

import exchange_calendars as xc
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(HERE.parent / "alpaca_sip")]
from gbrc import manifest
from fetch_alpaca import keys, Pace, one, URL, ET

PINE = HERE.parent / "soxl_escape_20261120/lines/soxl_lines.pine"
OLD = HERE.parent / "indicator_review_20261209/results/broad_leverage_per_symbol.csv"
RAW = Path(tempfile.gettempdir()) / "escape_review_20261214" / "raw"
RESULT = HERE / "results"
START, END = "2026-01-02", "2026-12-11"
BARS = RAW / "5m"
MANIFEST = HERE / "inputs_manifest.json"
FOCUS = ["SOXL", "KORU", "MU", "SOXX", "TQQQ", "QQQ", "SPY", "XLV", "NVDA"]


def members():
    old = pd.read_csv(OLD, encoding="utf-8-sig")
    base = old.loc[(old.win == "2026 전체") & (old.cost == 0)].set_index("sym")
    assert len(base) == 172 and base.index.is_unique
    long = base.loc[~base.group.str.contains("인버스"), "group"]
    assert len(long) == 161 and not set(FOCUS) - set(long.index)
    return long.sort_index()


def daily(tickers, head, pace):
    dest = RAW / "daily.parquet"
    if dest.is_file():
        return
    params = dict(symbols=",".join(tickers), timeframe="1Day", start="2025-01-01",
                  end="2026-12-12", limit=10000, adjustment="split", feed="sip", sort="asc")
    rows = []
    while True:
        for attempt in range(6):
            pace.wait()
            try:
                resp = requests.get(URL, headers=head, params=params, timeout=50)
                if resp.ok:
                    break
                if resp.status_code < 500 and resp.status_code != 429:
                    resp.raise_for_status()
            except (requests.Timeout, requests.ConnectionError):
                pass
            time.sleep(2 + 3 * attempt)
        else:
            raise RuntimeError("일봉 요청 재시도 초과")
        body = resp.json()
        for sym, chunk in body["bars"].items():
            rows.extend((sym, r["t"][:10], r["o"], r["h"], r["l"], r["c"]) for r in chunk)
        if not body.get("next_page_token"):
            break
        params["page_token"] = body["next_page_token"]
    d = pd.DataFrame(rows, columns=["sym", "date", "o", "h", "l", "c"])
    d["date"] = pd.to_datetime(d.date)
    assert not d.duplicated(["date", "sym"]).any()
    assert set(d.sym) == set(tickers), set(tickers) - set(d.sym)
    d.sort_values(["sym", "date"]).to_parquet(dest, index=False)
    print("일봉", d.shape, d.date.max(), flush=True)


def prepare():
    if MANIFEST.is_file() and RAW.is_dir():
        verify()
        return
    if RAW.resolve().is_relative_to(ROOT):
        raise ValueError("TEMP는 저장소 밖에 둔다.")
    BARS.mkdir(parents=True, exist_ok=True)
    tickers = list(members().index)
    cal = xc.get_calendar("XNYS").schedule.loc["2025-01-01":END, ["open", "close"]]
    cal.to_csv(RAW / "xnys.csv", index_label="date", lineterminator="\n")
    pace, head = Pace(2.6), keys()
    daily(tickers, head, pace)
    todo = [s for s in FOCUS + sorted(set(tickers) - set(FOCUS)) if not (BARS / f"{s}.parquet").is_file()]
    with ThreadPoolExecutor(5) as ex:
        tasks = [ex.submit(one, s, "2025-09-01T04:00:00Z", "2026-12-12T01:00:00Z",
                           head, pace, BARS, "5Min") for s in todo]
        for i, job in enumerate(as_completed(tasks), 1):
            sym, count = job.result()
            assert count > 0, sym
            if i < 10 or i % 15 == 0 or i == len(todo):
                print("5분봉", i, "/", len(todo), sym, count, flush=True)
    # Stage cross-platform text (LF) with the original market data. No machine paths in git.
    for src in (PINE, OLD):
        (RAW / src.name).write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
    files = [RAW / name for name in ("xnys.csv", "daily.parquet", PINE.name, OLD.name)]
    files += [BARS / (s + ".parquet") for s in tickers]
    if MANIFEST.is_file():  # A new PC may rebuild a missing cache, never replace a frozen hash.
        verify()
        return
    previous = manifest.ROOT
    try:
        manifest.ROOT = RAW
        manifest.write(MANIFEST, files, provider="Alpaca SIP 1Day, 5Min split · XNYS · 12/10 Pine and annual list (LF)")
    finally:
        manifest.ROOT = previous
    verify()


def verify():
    for src in (PINE, OLD):
        if src.read_bytes().replace(b"\r\n", b"\n") != (RAW / src.name).read_bytes():
            raise manifest.ManifestMismatch(src.name)
    meta = manifest.verify(MANIFEST, RAW)
    print("입력 자료 대조", manifest.sha12(meta), len(meta["files"]), flush=True)
    return manifest.sha12(meta)


if __name__ == "__main__":
    prepare()
