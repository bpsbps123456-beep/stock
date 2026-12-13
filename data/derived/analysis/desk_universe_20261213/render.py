"""Render the two fresh-start periods as a standalone Korean comparison."""

import json
import numpy as np
import universe as u
from verify import close


def data():
    digest = u.lock()
    k = ["cap", "pool", "rule", "period", "method"]
    base = u.read("returns").query("clock=='known'").set_index(k)
    daily = u.read("daily").query("clock=='known' and cap!='global'")
    out = {}
    dates = {}
    for key, g in daily.groupby(k):
        by = [z.sort_values("day") for _, z in g.groupby("minute")]
        lines = []
        for z in by:
            assert not z.day.duplicated().any()
            ticks = z.day.str.slice(5).str.replace("-", "/").tolist()
            assert dates.setdefault(key[3], ticks) == ticks
            lines.append(z[["krw", "turn", "trades"]].to_numpy(float))
        paths = np.stack(lines)
        ref = base.loc[key]
        for cost, field in [(0, "ret"), (0.001, "fee10"), (0.0025, "fee25")]:
            cum = np.cumprod((1 + paths[:, :, 0]) * (1 - cost * paths[:, :, 1]), axis=1)
            close(cum[:, -1].mean() - 1, ref[field])
            if cost == 0:
                close(
                    (cum / np.maximum(np.maximum.accumulate(cum, axis=1), 1) - 1)
                    .min(axis=1)
                    .mean(),
                    ref.dd,
                )
                close(paths[:, :, 2].sum(axis=1).mean(), ref.trades)
        out["|".join(key)] = paths.tolist()
    assert len(out) == 44 * 2 * 3
    info = u.read("pool_size").query("clock=='known'")
    counts = {
        key: info[info.day.str.slice(5).str.replace("-", "/").isin(ticks)]
        .groupby("pool")
        .companies.mean()
        .round(1)
        .to_dict()
        for key, ticks in dates.items()
    }
    return dict(paths=out, dates=dates, counts=counts, digest=digest)


if __name__ == "__main__":
    src = (u.OUT / "chart.html.in").read_text(encoding="utf-8")
    assert src.count("__ACCOUNTS__") == 1
    result = src.replace("__ACCOUNTS__", json.dumps(data(), allow_nan=False, separators=(",", ":")))
    (u.OUT / "compare.html").write_bytes(result.encode())
    print("verified chart", len(result))
