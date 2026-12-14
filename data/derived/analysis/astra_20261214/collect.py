"""Rebuild compact daily range and EWMA warmup inputs from Alpaca SIP."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "defense_h2_20261212"
sys.path.insert(0, str(HERE.parents[3]))
from desk.defensive_screener import _alpaca_credentials, ALPACA_BARS_URL


def get(task):
    syms, warm = task
    key, secret = _alpaca_credentials()
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    alias = {t.replace("-", "."): t for t in syms}
    params = dict(
        symbols=",".join(alias),
        timeframe="1Day",
        asof="-",
        feed="sip",
        limit=10000,
        start="2025-01-02" if warm else "2026-01-02",
        end="2026-01-02T18:00:00-05:00" if warm else "2026-12-11T18:00:00-05:00",
        adjustment="split,spin-off" if warm else "raw",
    )
    with requests.Session() as s:
        s.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504]
                )
            ),
        )
        r = s.get(ALPACA_BARS_URL, params=params, headers=headers, timeout=60)
        r.raise_for_status()
        data = r.json()
        assert not data.get("next_page_token")
        return {
            alias[k]: pd.DataFrame(b).set_index(pd.Index([x["t"][:10] for x in b]))
            for k, b in data["bars"].items()
        }


def collect():
    roster = pd.read_csv(BASE / "stocks.csv", index_col=0).query("source=='sp500'")
    names = sorted(set(roster.index) | set(roster.raw))
    main = pd.read_csv(BASE / "close.csv", index_col=0)[roster.index]
    outputs = {}
    for warm in (False, True):
        with ThreadPoolExecutor(4) as pool:
            bars = {
                k: v
                for part in pool.map(
                    get, [(names[i : i + 36], warm) for i in range(0, len(names), 36)]
                )
                for k, v in part.items()
            }
        if warm:
            # Ratio to Jan 2 cancels adjustments from later corporate actions.
            vals = {}
            for t, row in roster.iterrows():
                d = bars.get(row.raw)
                if d is not None and "2026-01-02" in d.index and np.isfinite(main[t].iloc[0]):
                    vals[t] = d.c.iloc[:-1] * main[t].iloc[0] / d.c.iloc[-1]
            outputs["warm"] = pd.DataFrame(vals).sort_index().reindex(columns=main.columns)
            assert outputs["warm"].index.max() == "2025-12-31"
        else:
            for field in ("c", "h", "l"):
                vals = {}
                for t, row in roster.iterrows():
                    s = bars[t][field]
                    if t != row.raw:
                        old = bars[row.raw][field]
                        s = pd.concat(
                            [old[old.index < row.rename_date], s[s.index >= row.rename_date]]
                        )
                    vals[t] = s
                q = pd.DataFrame(vals).reindex_like(main)
                if field == "c":
                    print("SIP", q.shape, "diff", ((q - main).abs() > 1e-6).sum().sum(), flush=True)
                    print(
                        [
                            (main.index[i], main.columns[j], q.iloc[i, j], main.iloc[i, j])
                            for i, j in np.argwhere((q.isna() != main.isna()).values)
                        ][:12]
                    )
                    np.testing.assert_allclose(q.where(main.notna()), main, rtol=1e-8)
                else:
                    outputs[field] = q.where(main.notna())
    for f, x in outputs.items():
        path = HERE / (f + ".csv")
        data = x.to_csv(float_format="%.12g", lineterminator="\n").encode()
        if path.exists():
            assert path.read_bytes() == data
        else:
            path.write_bytes(data)
        print(f, x.shape)


if __name__ == "__main__":
    collect()
