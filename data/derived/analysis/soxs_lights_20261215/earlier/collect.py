"""Collect only the additional prices used by the clock comparison, once."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
L = HERE.parent
sys.path.insert(0, str(L))
import base as b  # noqa: E402
from quotes import History, scale_at  # noqa: E402


def save(name, data):
    assert not (HERE / name).exists()
    (HERE / name).write_bytes(data.to_csv(index=False, float_format="%.13g", lineterminator="\n").encode())


def extra_bids():
    # The 09:26 and 09:45 observations and split ratios are already locked in the parent study.
    b.manifest.verify(L / "bid_manifest.json")
    after = b.read(L / "bids.csv")
    times = after.t.to_numpy()[::2] - 10 * b.MIN
    assert len(times) == 45 and all(b.stamp(t).endswith("09:16") for t in times)
    api = History(Path(tempfile.gettempdir()) / "gbrc_lights_1215")
    with ThreadPoolExecutor(max_workers=3) as pool:
        data = list(pool.map(api.first, [(int(t), "sip") for t in times]))
    bids = pd.DataFrame(data, columns=["t", "feed", "at", "bid", "ask"])
    bids["factor"] = scale_at(b.AD / "splits.csv", times)
    assert (bids.t <= bids["at"]).all() and (bids["at"] < bids.t + b.MIN).all()
    assert (bids.bid > 0).all() and (bids.ask >= bids.bid).all()
    save("bids916.csv", bids)


def snapshot():
    import yfinance as yf

    # New York morning only. Compare minutes ending on the two boundaries to five-minute bars.
    date = "2026-12-15"
    now = pd.Timestamp.now(tz="UTC")
    assert now > pd.Timestamp(date + " 09:25", tz=b.ET)
    symbol = yf.Ticker("SOXL")
    rows = []
    for size in [1, 5]:
        df = symbol.history(start=date, end="2026-12-16", interval=f"{size}m", prepost=True, auto_adjust=False)
        for clock in ("04:05", "09:15", "09:25"):
            end = pd.Timestamp(f"{date} {clock}", tz=b.ET)
            start = end - pd.Timedelta(minutes=size)
            close = df.at[start, "Close"]
            rows.append(dict(start_et=start.isoformat(), end_et=end.isoformat(), minutes=size, close=close,
                             retrieved_utc=now.floor("s").isoformat()))
    frame = pd.DataFrame(rows)
    np.testing.assert_allclose(frame.close[:3], frame.close[3:], rtol=1e-6)
    save("soxl_1215.csv", frame)


if __name__ == "__main__":
    if not (HERE / "soxl_1215.csv").exists():
        snapshot()
    if not (HERE / "bids916.csv").exists():
        extra_bids()
