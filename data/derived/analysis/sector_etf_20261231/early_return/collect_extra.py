"""일회성 자료 동결. 기존 분류·수정종가에 맞춰 시가와 거래대금 근사를 붙인다."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from data.derived.analysis.sector_etf_20261231.relative_high import analyze as old
from gbrc import manifest

HERE = Path(__file__).resolve().parent
META = HERE / "inputs_manifest.json"
EXTRA = ("opens.csv", "turnover_usd.csv")


def inputs():
    m = manifest.verify(old.HERE / "inputs_manifest.json")
    previous = [manifest.ROOT / f["path"] for f in m["files"]]
    return (
        previous
        + [old.HERE / file for file in ("events.csv", "observations.csv", "recoveries.csv")]
        + [HERE / file for file in EXTRA]
    )


def freeze():
    if META.is_file():
        print("verified", manifest.sha12(manifest.verify(META)))
        return
    tag, cat, px, _, _ = old.load()
    sa = old.collect.sa
    ix = px.loc["2026-05-01":].index
    # Former studies hold every listed ETF close. Only collect the instruments actually in the three comparisons.
    relevant = cat.kind.eq("theme") | cat.sector.ne("") | cat.industry.ne("") | cat.ticker.eq("SPY")
    names = cat.loc[relevant, "ticker"].tolist()
    begin = pd.Timestamp(ix[0], tz=sa.NY)
    end = pd.Timestamp(ix[-1] + " 23:59", tz=sa.NY)
    headers = sa._headers()
    target = px.loc[ix, names]

    def adjusted(batch):
        return sa._fetch_window(batch, begin, end, headers, "1Day", "all")

    parts = [names[i : i + 50] for i in range(0, len(names), 50)]
    items = []
    with ThreadPoolExecutor(4) as pool:
        for group in pool.map(adjusted, parts):
            for s, bars in group.items():
                for q in bars:
                    day = pd.Timestamp(q["t"]).tz_convert(sa.NY).date().isoformat()
                    items.append((day, s, q["o"], q["c"]))
    seen = pd.DataFrame(items, columns=["date", "symbol", "open", "close"])

    def frame(table, field):
        return (
            table.pivot(index="date", columns="symbol", values=field)
            .reindex_like(target)
            .where(target.notna())
            .rename_axis("date")
            .rename_axis(None, axis=1)
        )

    op = frame(seen, "open")
    refreshed = frame(seen, "close")
    diff = (refreshed / target - 1).abs() * 100
    print(
        "adjusted close coverage",
        refreshed.count().sum(),
        target.count().sum(),
        "max diff %",
        diff.max().max(),
        flush=True,
    )
    if not np.allclose(target, refreshed, equal_nan=True, rtol=1e-7, atol=1e-8):
        print(diff.stack().nlargest(8))
        raise ValueError("기존 수정종가와 일치하지 않음")
    raw = sa.fetch_daily(names, ix[0], ix[-1])
    usd = frame(raw.assign(usd=raw.vwap * raw.volume), "usd")
    invalid = raw[(raw.vwap <= 0) | (raw.volume <= 0)]
    if len(invalid):
        print(
            "No valid VWAP/volume, omit",
            len(invalid),
            invalid[["symbol", "date", "volume", "vwap"]].head(5).to_dict("records"),
        )
        usd = usd.where(usd > 0)
    for name, data in zip(EXTRA, [op, usd]):
        if ((data <= 0) | np.isinf(data)).any().any():
            raise ValueError("가격 또는 거래대금 확인 " + name)
        print(
            name,
            data.shape,
            "usable",
            data.count().sum(),
            "missing where close exists",
            (target.notna() & data.isna()).sum().sum(),
            flush=True,
        )
        data.to_csv(HERE / name, lineterminator="\n")
    m = manifest.write(
        META,
        inputs(),
        provider=f"GBRC prior {tag}, ETFIQ 2026-12-30 groups, Alpaca SIP adjusted open and raw volume times VWAP, 2026-05-01 to 2026-12-31",
        fetched_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    print("frozen", manifest.sha12(m))


if __name__ == "__main__":
    freeze()
