"""Point-in-time scope: monthly S&P 500 (prior study + Dec 2026 snapshot), fixed midcap 401, fixed S&P 600.

Precedence per trade month (same as seven_sleeves market.freeze_finviz):
large monthly roster > fixed midcap roster > fixed S&P 600 roster, dedup on canonical symbol and issuer CIK.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
ANALYSIS = STUDY.parent
ROT = ANALYSIS / "finviz_rotation_20261119"
SEVEN = ANALYSIS / "seven_sleeves_20261120"
sys.path[:0] = [str(ROT)]
import add_midcaps as M  # noqa: E402

CACHE = STUDY / "cache" / "build"
RESULTS = STUDY / "results" / "build"
ALIASES = dict(M.ALIASES)
MONTHS = [f"2026-{m:02}" for m in range(1, 13)]


def canon(s):
    return ALIASES.get(s, s)


def large_rows():
    """month, raw, symbol, cik, sector for S&P 500 Jan..Dec 2026 (trade months)."""
    classes = pd.read_csv(SEVEN / "classifications.csv", dtype=str).fillna("")
    big = classes[classes.pool.eq("large")][["month", "raw", "symbol", "cik", "sector"]]
    dec = pd.read_csv(CACHE / "broad_2026-12.csv", dtype=str)
    nov = big[big.month.eq("2026-11")].set_index("raw")
    sectors = sector_map_dec()
    rows = [("2026-12", r.symbol, canon(r.symbol), str(int(r.cik)),
             nov.sector.get(r.symbol, sectors.get(r.symbol, ""))) for r in dec.itertuples()]
    big = pd.concat([big, pd.DataFrame(rows, columns=big.columns)], ignore_index=True)
    return big


def sector_map_dec():
    path = CACHE / "broad_2026-12_sectors.csv"
    if not path.exists():
        import json
        sys.path.insert(0, str(SEVEN))
        import market  # noqa: E402
        rev = json.loads((CACHE / "broad_2026-12_source.json").read_text())["revision"]
        pd.Series(market.revision_sectors(rev)).rename("sector").to_csv(path, index_label="symbol")
    return pd.read_csv(path, index_col=0).sector.to_dict()


def mid_rows():
    classes = pd.read_csv(SEVEN / "classifications.csv", dtype=str).fillna("")
    return classes[classes.pool.eq("mid")][["raw", "symbol", "cik", "sector"]].reset_index(drop=True)


def small_rows():
    """Frozen S&P 600 roster; every security keeps its roster label (renamed histories are stored under it)."""
    r = pd.read_csv(CACHE / "roster_raw.csv", dtype=str).fillna("")
    r = r.rename(columns={"symbol": "raw"})
    r["symbol"] = r.raw
    return r


def scope():
    """DataFrame month x raw with source, symbol (canonical label), cik, sector."""
    big, mid, small = large_rows(), mid_rows(), small_rows()
    out = []
    for month in MONTHS:
        b = big[big.month.eq(month)]
        taken_sym, taken_cik = set(b.symbol), set(b.cik) - {""}
        out += [(month, "sp500", r.raw, r.symbol, r.cik, r.sector) for r in b.itertuples()]
        for r in mid.itertuples():
            if r.symbol in taken_sym:
                continue
            out.append((month, "midcap", r.raw, r.symbol, r.cik, r.sector))
        taken_sym |= set(mid.symbol)
        taken_cik |= set(mid.cik) - {""}
        for r in small.itertuples():
            if r.raw in taken_sym or r.symbol in taken_sym or (r.cik and r.cik in taken_cik):
                continue
            out.append((month, "smallcap", r.raw, r.symbol, r.cik, r.sector))
    return pd.DataFrame(out, columns=["month", "source", "raw", "symbol", "cik", "sector"])


def all_fetch_symbols():
    big, mid, small = large_rows(), mid_rows(), small_rows()
    return sorted(set(big.symbol) | set(big.raw) | set(mid.symbol) | set(small.symbol) | {"SPY"})


if __name__ == "__main__":
    s = scope()
    print(s.groupby(["month", "source"]).size().unstack())
    print(len(all_fetch_symbols()))
