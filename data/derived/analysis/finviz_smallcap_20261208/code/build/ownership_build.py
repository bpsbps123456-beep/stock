"""13F + N-PORT institutional-ownership proxy for the S&P 600 roster (prior method, separate cohort run).

Reuses finviz_rotation_20261119/ownership.py functions (cusips, count_shares, archive) on the prior
study's cached SEC bulk archives (read-only). Denominator, validity and multi-class rules are copied
from ownership.run/publish. Large and midcap quarterly ratios are taken unchanged from the prior
study's ownership_quarters.csv files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
ROT = STUDY.parent / "finviz_rotation_20261119"
sys.path[:0] = [str(ROT), str(HERE)]
import ownership as O  # noqa: E402

CACHE = STUDY / "cache" / "build"
# Accepted same-security renames (inputs._bars_sources, price-continuity test).
RENAMED = {"AHH": "AHRT", "ATGE": "CVSA", "AXL": "DCH", "EXPI": "AGNT", "FDP": "DMC", "HLX": "HOS", "IAC": "PPLI",
           "KAR": "OPLN", "MODG": "CALY", "MPW": "MPT", "VSCO": "VSXY"}
# Multi-class issuers in the S&P 600 roster: issuer-wide SEC share counts cannot be split by class.
SMALL_MULTI = {"CENT", "CENTA", "CWEN", "CWEN-A", "UA", "UAA"}


def counts(names):
    out = []
    for period, cutoff, nport, form in O.PERIODS:
        cache = CACHE / f"ownership_small_{period}.csv"
        if not cache.exists():
            print("Mapping", period, flush=True)
            with O.archive(nport + "_nport.zip", "dera/data/form-n-port-data-sets") as z:
                mapping = O.cusips(z, names)
            print("Counting", period, len(mapping), flush=True)
            with O.archive(form + "_form13f.zip", "datastandardsinnovation/data/form-13f-data-sets") as z:
                O.count_shares(z, period, mapping).to_csv(cache, index=False)
        table = pd.read_csv(cache, dtype={"ISSUER_CUSIP": str})
        # Renamed S&P 600 tickers: N-PORT filings after the rename carry the new ticker. A separate
        # vote on the new labels (so old/new votes cannot cancel each other in cusips()) fills only
        # roster names absent from the first pass; mapped back to the roster label.
        extra = CACHE / f"ownership_small_renamed_{period}.csv"
        if not extra.exists():
            new = {v: k for k, v in RENAMED.items() if k not in set(table.ticker)}
            with O.archive(nport + "_nport.zip", "dera/data/form-n-port-data-sets") as z:
                mapping = O.cusips(z, set(new))
            mapping["ticker"] = mapping.ticker.map(new)
            mapping = mapping[~mapping.ISSUER_CUSIP.isin(set(table.ISSUER_CUSIP))]
            with O.archive(form + "_form13f.zip", "datastandardsinnovation/data/form-13f-data-sets") as z:
                O.count_shares(z, period, mapping).to_csv(extra, index=False)
        add = pd.read_csv(extra, dtype={"ISSUER_CUSIP": str})
        out.append(pd.concat([table, add[~add.ticker.isin(set(table.ticker))]], ignore_index=True))
    return out


def small_quarters(splits: pd.DataFrame):
    facts = pd.read_csv(CACHE / "as_filed.csv")
    facts = facts[facts.pool.eq("small")]
    roster = pd.read_csv(CACHE / "roster_raw.csv", dtype=str)
    names = set(roster.symbol)
    rows = []
    for (period, cutoff, _, _), table in zip(O.PERIODS, counts(names)):
        known = facts[(facts.filed <= cutoff) & (facts.share_date <= period) & (facts.shares > 0)].copy()
        known = known.sort_values(["share_date", "filed", "accession"]).groupby("ticker").tail(1).set_index("ticker")
        table = table.join(known[["share_date", "filed", "shares"]].rename(columns={"shares": "denominator"}), on="ticker")
        for i, r in table.dropna(subset=["denominator"]).iterrows():
            ev = splits[(splits.ticker == r.ticker) & (splits.date > r.share_date) & (splits.date <= period)]
            table.at[i, "denominator"] *= ev.ratio.prod()
        table["quarter"], table["filings_through"] = period, cutoff
        table["lower_fraction"] = table.lower / table.denominator
        table["upper_fraction"] = table.shares / table.denominator
        age = pd.Timestamp(period) - pd.to_datetime(table.share_date)
        valid = ~table.ticker.isin(SMALL_MULTI) & age.dt.days.between(0, 180) & table.upper_fraction.between(0, 1.25)
        valid &= (table.lower_fraction > .4) | (table.upper_fraction <= .4)
        table["ratio"] = table.lower_fraction.where(valid)
        rows.append(table)
    audit = pd.concat(rows, ignore_index=True)
    pop = audit.dropna(subset=["ratio"])
    assert (pop.filed <= pop.filings_through).all() and (pop.share_date <= pop.quarter).all()
    assert (pop.lower_fraction <= pop.upper_fraction).all() and pop.ratio.between(0, 1.25).all()
    audit.to_csv(CACHE / "ownership_quarters_small.csv", index=False)
    return audit


def all_quarters():
    """Quarterly ratios with pool precedence large > mid > small per ticker."""
    parts = [("large", pd.read_csv(ROT / "ownership_quarters.csv")),
             ("mid", pd.read_csv(ROT / "midcaps" / "ownership_quarters.csv")),
             ("small", pd.read_csv(CACHE / "ownership_quarters_small.csv"))]
    frames = [t.assign(own_pool=p)[["ticker", "ISSUER_CUSIP", "quarter", "filings_through", "ratio",
                                     "lower_fraction", "upper_fraction", "own_pool"]] for p, t in parts]
    return frames


def ownership_on(signal: str, frames) -> pd.DataFrame:
    """Latest quarter whose filing window closed strictly before the signal close (prior publish rule)."""
    out = {}
    for frame in frames:  # precedence: first frame that lists the ticker wins
        usable = frame[frame.filings_through < signal]
        if usable.empty:
            continue
        q = usable[usable.filings_through.eq(usable.filings_through.max())]
        for r in q.itertuples():
            if r.ticker not in out:
                out[r.ticker] = (r.ratio, r.quarter, r.own_pool, r.ISSUER_CUSIP)
    return pd.DataFrame.from_dict(out, orient="index", columns=["inst_own", "own_quarter", "own_pool", "cusip"])


if __name__ == "__main__":
    import inputs
    a = small_quarters(inputs.split_events())
    print(a.groupby("quarter").ratio.agg(["count", "size"]))
