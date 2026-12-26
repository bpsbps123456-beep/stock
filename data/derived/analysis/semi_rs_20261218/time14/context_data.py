"""Independent input snapshot for point-in-time features and replayable exit signals."""

from datetime import datetime, timezone
import json
import time

import pandas as pd
import numpy as np

from capture import D, SRC, TMP, sa, manifest

PATH = D / "context_manifest.json"
ROOT = D.parents[4]
PICKS = ROOT / "data/derived/desk/semi_accel/n100/picks"


def main():
    if PATH.exists():
        print(manifest.sha12(manifest.verify(PATH)))
        return
    manifest.verify(SRC / "flow23/inputs_manifest.json")
    manifest.verify(SRC / "flow23/feed/inputs_manifest.json")
    a = pd.read_csv(SRC / "input.csv", float_precision="round_trip")
    a = a[a["rank"] <= 3].copy()
    price = D.parent / "cache/adapt/bars1d.parquet"
    daily = pd.read_parquet(price)
    daily["t"] = daily.t.dt.strftime("%Y-%m-%d")
    daily["last"] = daily.sort_values("t").groupby("symbol").c.shift(1)
    a = a.merge(
        daily[["symbol", "t", "c", "last"]],
        left_on=["t", "ticker"],
        right_on=["t", "symbol"],
        how="left",
        validate="many_to_one",
    )
    np.testing.assert_allclose(np.log(a.c / a["last"]), a.ret1, atol=1e-8)
    rows, source = [], [price]
    TMP.mkdir(exist_ok=True)
    headers = sa._headers()
    for j, (day, group) in enumerate(a.groupby("e")):
        stamp = ""
        lock = PICKS / (group.t.iloc[0] + ".json")
        if day >= "2026-12-21":
            rec = json.loads(lock.read_text(encoding="utf8"))
            assert day == rec["entry_date"]
            assert group.ticker.tolist() == [z["ticker"] for z in rec["picks"]]
            stamp = rec["locked_at"]
            source.append(lock)
        file = TMP / ("iex_" + day + ".json")
        start = sa._session_open(day)
        if not file.exists():
            # This capture can share the limit with capture.py.
            time.sleep(2.3)
            x = sa._fetch_window(
                group.ticker.tolist(), start, start + pd.Timedelta(minutes=28), headers, "1Min", feed="iex"
            )
            file.write_text(json.dumps(x), encoding="utf8")
        data = json.loads(file.read_text(encoding="utf8"))
        for r in group.itertuples():
            minutes = {
                int((pd.Timestamp(b["t"]) - start).total_seconds() // 60) + 1: b["c"]
                for b in data.get(r.ticker, [])
                if b["v"] > 0 and b["c"] > 0
            }
            rows.append(
                dict(
                    e=day,
                    ticker=r.ticker,
                    prev=r.c,
                    locked=stamp,
                    **{f"iex{k}": minutes.get(k) for k in range(1, 30)},
                )
            )
        if j % 20 == 0:
            print("IEX", j, "of 123", flush=True)
    out = pd.DataFrame(rows)
    past = pd.read_csv(SRC / "flow23/iex.csv")
    comp = past.merge(out, on=["e", "ticker"], suffixes=("", "_new"), validate="one_to_one")
    for c in ("iex15", "iex23"):
        np.testing.assert_allclose(comp[c], comp[c + "_new"], atol=1e-6, equal_nan=True)
    assert len(out) == 369 and len(comp) == 246
    path = D / "context.csv"
    out.to_csv(path, index=False, lineterminator="\n", float_format="%.12g")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest.write(D / "source_manifest.json", source, provider="adapt daily and n100 dated locks")
    sources = [path, SRC / "input.csv", SRC / "flow23/iex.csv", SRC / "flow23/feed/prepared.csv"]
    print(
        manifest.sha12(
            manifest.write(PATH, sources, provider="Alpaca IEX 1m split and prior close", fetched_at=now)
        )
    )


if __name__ == "__main__":
    main()
