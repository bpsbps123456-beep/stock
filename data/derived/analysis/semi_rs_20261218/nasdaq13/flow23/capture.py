"""고정된 예측일의 두 IEX 종가만 받아 대조 자료를 만든다. 재실행은 검증만 한다."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import sys

import pandas as pd

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[5]))
from desk import semi_accel as sa
from gbrc import manifest


def capture(item):
    day, picks = item
    start = sa._session_open(day)
    names = list(picks.ticker)
    bars = sa._fetch_window(names, start + pd.Timedelta(minutes=14), start + pd.Timedelta(minutes=22),
                            sa._headers(), "1Min", feed="iex")
    rows = []
    for name in names:
        at = {pd.Timestamp(b["t"]): b["c"] for b in bars.get(name, []) if b["v"] > 0}
        rows.append([day, name] + [at.get(start + pd.Timedelta(minutes=m)) for m in (14, 22)])
    return rows


def main():
    path = D / "inputs_manifest.json"
    if path.exists():
        print(manifest.sha12(manifest.verify(path)))
        return
    manifest.verify(D.parent / "inputs_manifest.json")
    src = [D.parent / f for f in ("input.csv", "model_trades.csv", "comparison.csv")]
    picks = pd.read_csv(src[1])
    assert picks.groupby("e").size().eq(3).all()
    with ThreadPoolExecutor(max_workers=3) as pool:
        data = [r for block in pool.map(capture, picks.groupby("e")) for r in block]
    out = D / "iex.csv"
    pd.DataFrame(data, columns=["e", "ticker", "iex15", "iex23"]).to_csv(out, index=False, lineterminator="\n")
    result = manifest.write(path, src + [out], provider="Alpaca IEX split + nasdaq13 SIP",
                            fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    print(len(data), manifest.sha12(result))


if __name__ == "__main__":
    main()
