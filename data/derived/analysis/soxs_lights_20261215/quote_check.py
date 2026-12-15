"""Secondary check on the two scheduled strategies. Historical SIP data only."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from base import HERE, AD, MIN, OCT, LEDGER, read, save, stamp, verify, manifest, lights
from quotes import History, scale_at


def first_bids(gaps):
    path = HERE / "bids.csv"
    lock = HERE / "bid_manifest.json"
    if not lock.exists():
        temp = Path(tempfile.gettempdir()) / "gbrc_lights_1215"
        api = History(temp)
        jobs = sorted({(int(t), "sip") for end in gaps.exit for t in (end - 19 * MIN, end)})
        with ThreadPoolExecutor(max_workers=3) as pool:
            z = pd.DataFrame(
                list(pool.map(api.first, jobs)), columns=["t", "feed", "at", "bid", "ask"]
            )
        assert z.t.is_unique and z.bid.notna().all()
        z["factor"] = scale_at(AD / "splits.csv", z.t.values)
        z["wait_seconds"] = (z["at"] - z.t) / 1e9
        assert z.wait_seconds.between(0, 60, inclusive="left").all()
        save(z, "bids")
        manifest.write(
            lock,
            [path, AD / "splits.csv"],
            provider="Alpaca historical SIP SOXS first displayed bid and ask with positive sizes at 09:26 and 09:45 ET. Raw units. Split adjustment from prior daily ratios.",
        )
    proof = manifest.verify(lock)
    print("bid inputs", manifest.sha12(proof))
    return read(path).set_index("t")


def main():
    verify()
    xs = read(LEDGER)
    ask = xs[(xs.scenario == "ask1") & xs.rule.isin(["gap", "day"])].copy()
    lag = xs[(xs.scenario == "lag1") & xs.rule.isin(["gap", "day"])]
    np.testing.assert_array_equal(ask.entry, lag.entry)
    q = first_bids(ask[ask.rule == "gap"])
    flags = lights().set_index("date")
    rows = []
    for r in ask.itertuples():
        date = stamp(r.entry)[:10]
        color = flags.at[date, "color"]
        if r.rule == "gap":
            early, end = r.exit - 19 * MIN, r.exit
            assert early == flags.at[date, "check"] + MIN
            price, final = [q.at[t, "bid"] * q.at[t, "factor"] for t in (early, end)]
            assert abs(final / r.exit_px - 1) < 0.10
        else:
            price, final = r.entry_px, r.exit_px
        a, b = final / r.entry_px - 1, price / r.entry_px - 1
        rows.append(
            dict(
                date=date,
                window="Q4" if r.entry >= OCT else "Q3",
                rule=r.rule,
                color=color,
                buy=r.entry_px,
                sell=final,
                alternative=price,
                base=a,
                red=b if color == "red" else a,
                grade=b if color == "red" else (0.5 * (a + b) if color == "yellow" else a),
            )
        )
    df = pd.DataFrame(rows)
    save(df, "quote_trades")
    summary = df.groupby(["window", "rule"])[["base", "red", "grade"]].agg(
        lambda v: (1 + v).prod() - 1
    )
    save(summary.reset_index(), "quote_returns")
    print(summary)
    print("bid observations", len(q), "max wait seconds", q.wait_seconds.max())


if __name__ == "__main__":
    main()
