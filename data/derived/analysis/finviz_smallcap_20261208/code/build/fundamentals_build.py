"""SEC companyfacts as-filed snapshots (current ratio, debt/equity, shares) extended to 2026-12-07.

Definitions are the prior study's (finviz_rotation_20261119/fundamentals.py): collect_cik,
debt_ratio and the load_fund_pass timing rules. Reuse:
- prior statement cache (filed <= 2026-11-17) read-only for issuers with no later periodic filing;
- re-fetch companyfacts into cache/build/statements/ for every S&P 600 issuer and for any
  sample issuer with a 10-Q/10-K/20-F (or amendment) filed 2026-11-12..2026-12-07 (SEC full-index Q4).
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
ANALYSIS = STUDY.parent
ROT = ANALYSIS / "finviz_rotation_20261119"
sys.path[:0] = [str(ROT), str(HERE)]
import fundamentals as F  # noqa: E402
import universe_build as U  # noqa: E402

CACHE = STUDY / "cache" / "build"
PRIOR_STATEMENTS = ROT / "cache" / "statements"
MY_STATEMENTS = CACHE / "statements"
END = "2026-12-07"
LATE_FROM = "2026-11-12"
TICKER_TRANSFERS = {"SUPN"}  # Supernus delisted 2026-10-30; ticker now Indivior (CIK 1625297)


def late_filers():
    path = CACHE / "form_2026q4.idx"
    lines = path.read_text(encoding="latin-1").splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("----")) + 1
    ciks = set()
    for line in lines[start:]:
        form = line[:12].strip()
        parts = line[12:].split()
        if form not in F.PERIODIC or len(parts) < 3:
            continue
        filed, cik = parts[-2], parts[-3]
        if LATE_FROM <= filed <= END:
            ciks.add(int(cik))
    return ciks


def issuer_table():
    """symbol (as used for prices) -> set of CIKs, per pool, following the prior mapping rules."""
    big, mid, small = U.large_rows(), U.mid_rows(), U.small_rows()
    rows = []
    hist = F.historical_map()           # prior large mapping (point-in-time roster CIKs, else current SEC)
    for raw in sorted(set(big.raw)):
        ciks = set(hist.get(raw, set())) | {int(c) for c in big.loc[big.raw.eq(raw), "cik"] if c}
        rows += [("large", raw, c) for c in sorted(ciks)]
    mapping = {name: {cik} for name, cik in F.ticker_map().items()}
    mapping.update({name: {cik} for name, cik in F.MIDCAP_FORMER.items()})
    roster = pd.read_csv(ROT / "midcaps" / "membership.csv")
    mapping.update({r.symbol: {int(r.cik)} for r in roster.dropna(subset=["cik"]).itertuples()})
    for raw in sorted(roster.symbol):
        rows += [("mid", raw, c) for c in sorted(mapping.get(raw, ()))]
    # S&P 600: roster CIK plus the issuer currently registered under the same ticker (holding-company
    # reorganisations / stale Wikipedia CIKs: NE, WEN, NAVI, NVRI). The latest filing among them is used.
    # Excluded: tickers transferred to a different acquirer (SUPN now Indivior's CIK).
    import prices as P
    current = {t: int(c) for t, c in P.sec_tickers()[1].items()}  # SEC company_tickers.json fetched 2026-12-08
    for r in small.itertuples():
        if r.cik:
            rows.append(("small", r.raw, int(r.cik)))
        if r.raw in current and str(current[r.raw]) != r.cik and r.raw not in TICKER_TRANSFERS:
            rows.append(("small", r.raw, current[r.raw]))
    return pd.DataFrame(rows, columns=["pool", "ticker", "cik"]).drop_duplicates()


def collect(cik):
    """Prior collect_cik with this study's cache and END."""
    path = MY_STATEMENTS / f"{cik}.json"
    if path.exists():
        return
    F.collect_cik(cik)


def build():
    MY_STATEMENTS.mkdir(parents=True, exist_ok=True)
    table = issuer_table()
    late = late_filers()
    small_ciks = set(table.loc[table.pool.eq("small"), "cik"])
    sample_ciks = set(table.loc[table.pool.ne("small"), "cik"])
    refetch = sorted(small_ciks | (sample_ciks & late) | {c for c in sample_ciks
                                                         if not (PRIOR_STATEMENTS / f"{c}.json").exists()})
    # Point the prior collector at this study's cache and end date (module globals; prior files untouched).
    F.CACHE, F.END = CACHE, END
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(collect, refetch))
    F.CACHE = ROT / "cache"
    countries = F.country_rows()       # reads the prior 2025q3..2026q3 SUB archives (read-only)
    filing_rows, geo_rows = [], []
    for r in table.itertuples():
        own = MY_STATEMENTS / f"{r.cik}.json"
        src = own if own.exists() else PRIOR_STATEMENTS / f"{r.cik}.json"
        if not src.exists():
            continue
        prev = None
        for filed, country in countries.get(r.cik, []):
            if country != prev:
                geo_rows.append((r.pool, r.ticker, r.cik, filed, country))
                prev = country
        for s in json.loads(src.read_text()):
            v = s["facts"]
            eq = v.get("StockholdersEquity")
            ca, cl = v.get("AssetsCurrent"), v.get("LiabilitiesCurrent")
            ratio, method = F.debt_ratio(v)
            filing_rows.append(dict(pool=r.pool, ticker=r.ticker, cik=r.cik, filed=s["filed"],
                                    accession=s["accession"], period=s["period"], share_date=s["share_date"],
                                    shares=s["shares"],
                                    current_ratio=ca / cl if ca is not None and cl and cl > 0 else None,
                                    debt_equity=ratio, debt_method=method,
                                    statement_source="build" if src == own else "prior_cache"))
    facts = pd.DataFrame(filing_rows)
    geo = pd.DataFrame(geo_rows, columns=["pool", "ticker", "cik", "filed", "country"])
    facts.to_csv(CACHE / "as_filed.csv", index=False)
    geo.to_csv(CACHE / "business_country.csv", index=False)
    meta = dict(refetched_ciks=len(refetch), late_filer_sample_ciks=len(sample_ciks & late),
                issuers=len(table), statements=len(facts),
                no_statement=sorted(set(table.ticker) - set(facts.ticker)),
                no_country=sorted(set(table.ticker) - set(geo.ticker)),
                end=END, late_window=[LATE_FROM, END])
    (CACHE / "fundamentals_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
