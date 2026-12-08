"""Point-in-time FINVIZ screen inputs at every 2026 month-end signal close, large+mid+S&P 600.

Loader functions for the test stream:
    load_daily()          -> long DataFrame (date, symbol, open, high, low, close, volume, split_mult, feed)
    load_daily_wide(f)    -> wide DataFrame date x symbol for one field
    load_inputs_monthly() -> results/build/inputs_monthly.csv as DataFrame
    screen(df, size, fin) -> boolean pass mask for a size band (S0..S3) and financial level
    basket(df, signal, size, fin, n=7) -> top-n symbols by relative volume (prior tie rule)

Definitions are the prior studies' (finviz_rotation_20261119 technicals/fundamentals/ownership,
seven_sleeves_20261120 market.screen_score/locations). Missing inputs fail their condition.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
ANALYSIS = STUDY.parent
ROT = ANALYSIS / "finviz_rotation_20261119"
sys.path[:0] = [str(ROT), str(HERE)]

CACHE = STUDY / "cache" / "build"
RESULTS = STUDY / "results" / "build"
DAILY = CACHE / "daily_prices.parquet"
INPUTS = RESULTS / "inputs_monthly.csv"
SIGNALS = ["2025-12-31", "2026-01-30", "2026-02-27", "2026-03-31", "2026-04-30", "2026-05-29",
           "2026-06-30", "2026-07-31", "2026-08-31", "2026-09-30", "2026-10-30", "2026-11-30"]
SIZES = {"S0": (2e9, np.inf), "S1": (3e8, np.inf), "S2": (3e8, 2e9), "S3": (3e8, 1e10)}
FINS = {"tight": "fin_tight", "original": "fin_original"}


# ---------------------------------------------------------------- loaders (no network)
def load_daily() -> pd.DataFrame:
    return pd.read_parquet(DAILY)


def load_daily_wide(field: str = "close") -> pd.DataFrame:
    d = load_daily()
    return d.pivot(index="date", columns="symbol", values=field).sort_index()


def load_inputs_monthly() -> pd.DataFrame:
    return pd.read_csv(INPUTS, dtype={"cik": str}, float_precision="round_trip")


def screen(df: pd.DataFrame, size: str = "S0", fin: str = "tight") -> pd.Series:
    """FINVIZ pass: technical + financial level + inst. ownership > 40% + size band (cap > low, cap <= high).

    S0: cap > 2B (cap_midover, as the prior studies); S1: cap > 300M; S2: 300M < cap <= 2B;
    S3: 300M < cap < 10B (mid band upper bound exclusive like finviz_size_20261120 mid2to10b).
    """
    lo, hi = SIZES[size]
    cap = df.cap_usd
    band = (cap > lo) & ((cap < hi) if size == "S3" else (cap <= hi))
    return (df.technical_pass.astype(bool) & df[FINS[fin]].astype(bool) & df.own_pass.astype(bool) & band.fillna(False))


def basket(df: pd.DataFrame, signal: str, size: str = "S0", fin: str = "tight", n: int = 7) -> list[str]:
    """Top-n by relative volume; exact ties resolved alphabetically by symbol (market.locations)."""
    day = df[df.signal_date.eq(signal)]
    day = day[screen(day, size, fin)].sort_values("symbol")
    order = np.argsort(-day.relvol.to_numpy(), kind="stable")
    return day.symbol.to_numpy()[order][:n].tolist()


# ---------------------------------------------------------------- build
def _bars_sources():
    import add_midcaps as M
    import technicals as T
    import prices as P
    import universe_build as U
    terminated = {**T.MERGERS, **M.DEALS}
    syms = U.all_fetch_symbols()
    status = json.loads((CACHE / "yahoo_status.json").read_text())
    by_cik, tick_cik = P.sec_tickers()
    small = U.small_rows()
    out, notes = {}, {}
    for s in syms:
        if s in terminated:
            b = P.prior_sip(s)
            feed = "prior_sip"
        elif s == "SNDK":
            b = P.fetch_sip("SNDK")
            feed = "sip"
        else:
            b = P.read_yahoo(s)
            feed = "yahoo"
            if b is None or len(b) < 20:
                b = P.fetch_sip(s)
                feed = "sip"
        if b is None or b.empty:
            notes[s] = f"no_bars ({feed})"
            continue
        out[s] = (b, feed)
    # S&P 600 names whose Yahoo history stops early: try the issuer's current SEC ticker (rename).
    # Accepted only if the same-security test holds: >= 20 overlapping sessions with as-traded closes
    # within 0.5% (old series from Yahoo, or SIP when Yahoo keeps only a stub), and the new label
    # is not a separate roster security (e.g. CWEN class C vs CWEN-A class A).
    renames, rejected = {}, {}
    roster_syms = set(small.raw)
    for r in small.itertuples():
        if r.raw not in out:
            continue
        b, feed = out[r.raw]
        if b.index[-1] >= pd.Timestamp("2026-12-04"):
            continue
        old = b if len(b) >= 20 else P.fetch_sip(r.raw)
        current = [t for t in by_cik.get(r.cik, []) if t != r.raw and t not in roster_syms]
        for t in current:
            if P.fetch_yahoo(t) not in ("ok", "cached") or old is None:
                continue
            nb = P.read_yahoo(t)
            if nb is None or nb.index[-1] <= b.index[-1]:
                continue
            common = old.index.intersection(nb.index)
            diff = ((old.close * old.split_mult)[common] / (nb.close * nb.split_mult)[common] - 1).abs()
            if len(common) >= 20 and diff.max() < .005:
                renames[r.raw] = t
                if len(b) < 20:
                    out[r.raw] = (old, "sip")
                break
            rejected[r.raw] = (t, int(len(common)), float(diff.max()) if len(common) else None)
        if r.raw not in renames and len(b) < 20:
            sip = P.fetch_sip(r.raw)
            if sip is not None and len(sip) > len(b):
                out[r.raw] = (sip, "sip")
    notes["rename_rejected"] = rejected
    # Ticker transfer: Supernus (SUPN) last independent close 2026-10-30; from 2026-11-03 the SUPN
    # ticker quotes Indivior (Yahoo SUPN history = SIP INDV history, 460 identical closes).
    sip = P.fetch_sip("SUPN")
    out["SUPN"] = (sip.loc[:"2026-10-30"], "sip_until_transfer")
    renames["INDV"] = "SUPN"
    notes["ticker_transfer"] = {"SUPN": "Supernus SIP bars to 2026-10-30; INDV continues on Yahoo SUPN"}
    return out, notes, renames, status


def split_events(bars=None) -> pd.DataFrame:
    path = CACHE / "split_events.csv"
    if bars is None and path.exists():
        return pd.read_csv(path)
    rows = []
    for s, (b, feed) in bars.items():
        diff = (b.split_mult.shift() / b.split_mult).dropna()
        # Yahoo split events are exact (prior rule: ratio != 1). SIP raw/split close ratios carry
        # ~1e-4 float noise, so SIP-fed labels need a 1% change to count as a split.
        tol = 1e-9 if feed.startswith("yahoo") else 0.01
        rows += [(i.date().isoformat(), s, x) for i, x in diff.items() if abs(x - 1) > tol]
    ev = pd.DataFrame(sorted(rows), columns=["date", "ticker", "ratio"])
    ev.to_csv(path, index=False)
    return ev


def technical_frame(b: pd.DataFrame, dates) -> pd.DataFrame:
    """technicals.indicators plus the underlying values (same formulas)."""
    import technicals as T
    f = T.indicators(b[["open", "close", "volume", "split_mult"]])
    c, v, factor = b.close, b.volume, b.split_mult
    a20, a50, a200 = [c.rolling(n).mean() for n in (20, 50, 200)]
    typical = v.shift(1).rolling(63).mean()
    f["rsi14"] = T.rsi(c)
    f["sma20"], f["sma50"], f["sma200"] = a20 * factor, a50 * factor, a200 * factor  # then-traded units
    f["avg_volume"] = typical / factor
    f["dollar_volume_20d"] = (c * v).rolling(20).median()
    f["ma_pass"] = ((a20 > a50) & (c > a50) & (c > a200)).astype(int)
    return f.reindex(dates)


def build():
    import universe_build as U
    import ownership_build as OB
    bars, notes, renames, status = _bars_sources()
    for old, new in renames.items():
        import prices as P
        bars[old] = (P.read_yahoo(new), f"yahoo:{new}")
    spy = bars["SPY"][0]
    dates = spy.loc["2025-01-02":"2026-12-07"].index
    # ---- daily panel
    long = []
    for s, (b, feed) in bars.items():
        x = b.reindex(columns=["open", "high", "low", "close", "volume", "split_mult"]).loc["2025-01-01":"2026-12-07"].copy()
        x["symbol"], x["feed"] = s, feed
        long.append(x.rename_axis("date").reset_index())
    daily = pd.concat(long, ignore_index=True)
    daily.to_parquet(DAILY, index=False)
    events = split_events(bars)
    # ---- technical values at signal closes
    sig = pd.DatetimeIndex(SIGNALS)
    assert all(d in dates for d in sig), "signal date not a session"
    trade_open = {d: dates[dates.get_loc(pd.Timestamp(d)) + 1].date().isoformat() for d in SIGNALS}
    tech = {s: technical_frame(b, sig) for s, (b, _) in bars.items()}
    # ---- scope
    scope = U.scope()
    month_of = {d: trade_open[d][:7] for d in SIGNALS}
    rows = []
    for d in SIGNALS:
        part = scope[scope.month.eq(month_of[d])].copy()
        part.insert(0, "signal_date", d)
        part.insert(1, "trade_open", trade_open[d])
        rows.append(part)
    df = pd.concat(rows, ignore_index=True)
    tcols = ["close", "price", "rsi14", "sma20", "sma50", "sma200", "avg_volume", "relvol",
             "dollar_volume_20d", "ma_pass", "non_ma_pass", "technical_pass", "split_mult"]
    vals = []
    for r in df.itertuples():
        t = tech.get(r.symbol)
        vals.append(t.loc[pd.Timestamp(r.signal_date), tcols].to_numpy(float) if t is not None else [np.nan] * len(tcols))
    df[tcols] = np.array(vals, dtype=float)
    df = df.rename(columns={"close": "close_adj", "price": "close_usd"})
    for k in ("ma_pass", "non_ma_pass", "technical_pass"):
        df[k] = df[k].fillna(0).astype(bool)
    df["rsi_pass"] = df.rsi14 > 40
    df["price_pass"] = df.close_usd > 10
    df["avgvol_pass"] = df.avg_volume > 500_000
    df["relvol_pass"] = df.relvol > 1
    df["sma_pass"] = df.ma_pass
    # ---- fundamentals (prior load_fund_pass timing)
    facts = pd.read_csv(CACHE / "as_filed.csv", dtype={"cik": str})
    geo = pd.read_csv(CACHE / "business_country.csv", dtype={"cik": str})
    pool_of = {"sp500": "large", "midcap": "mid", "smallcap": "small"}
    large_cik = {(m, raw): c for m, raw, c in U.large_rows()[["month", "raw", "cik"]].itertuples(index=False)}
    ftab = {k: g.sort_values(["filed", "period", "accession"]) for k, g in facts.groupby(["pool", "ticker"])}
    gtab = {k: g.sort_values("filed") for k, g in geo.groupby(["pool", "ticker"])}
    fcols = ["cik_used", "filed", "period", "accession", "share_date", "filed_shares", "share_factor",
             "current_ratio", "debt_equity", "debt_method", "country", "recent", "multi_cik"]
    fvals = []
    for r in df.itertuples():
        key = (pool_of[r.source], r.raw)
        g = ftab.get(key)
        if g is None:
            # A raw label whose own pool has no row (e.g. new December S&P 500 name) uses another pool's link.
            g = next((ftab[(p, r.raw)] for p in ("large", "mid", "small") if (p, r.raw) in ftab), None)
        res = [np.nan] * len(fcols)
        if g is not None:
            ciks = g.cik.unique()
            multi = len(ciks) > 1
            if multi and key[0] == "large":
                # Prior load_fund_pass rule: a large label whose roster CIK changes uses the roster CIK of
                # the SIGNAL month (max(2026-01, signal month)), e.g. XOM's new holding company.
                want = large_cik.get((max("2026-01", r.signal_date[:7]), r.raw), r.cik)
                if want in set(ciks):
                    g = g[g.cik.eq(want)]
            seen = g[g.filed < r.signal_date]
            if len(seen):
                seen = seen.drop_duplicates("filed", keep="last")
                last = seen.iloc[-1]
                ev = events[(events.ticker.eq(r.symbol)) & (events.date > last.share_date) & (events.date <= r.signal_date)]
                if r.symbol == "BDX":
                    # WAT share distribution recorded by the vendor as a split (finviz_size_20261120/size_inputs.py).
                    ev = ev[~ev.date.eq("2026-02-10")]
                factor = float(ev.ratio.prod()) if len(ev) else 1.0
                gg = gtab.get((key[0], r.raw))
                if gg is None:
                    gg = next((gtab[(p, r.raw)] for p in ("large", "mid", "small") if (p, r.raw) in gtab), None)
                country = np.nan
                if gg is not None:
                    gg = gg[gg.cik.eq(last.cik) & (gg.filed < r.signal_date)]
                    if len(gg):
                        country = gg.country.iloc[-1]
                age = (pd.Timestamp(r.signal_date) - pd.Timestamp(last.period)).days
                res = [last.cik, last.filed, last.period, last.accession, last.share_date, last.shares, factor,
                       last.current_ratio, last.debt_equity, last.debt_method, country, 0 <= age <= 170, multi]
        fvals.append(res)
    fdf = pd.DataFrame(fvals, columns=fcols, index=df.index)
    df = pd.concat([df, fdf], axis=1)
    df["cap_usd"] = df.filed_shares * df.share_factor * df.close_usd
    known = df.country.notna() & df.recent.eq(True) & df.current_ratio.notna() & df.debt_equity.notna() & df.cap_usd.notna()
    df["fin_known"] = known
    df["us_pass"] = known & df.country.eq("US")
    base = df.us_pass & df.debt_equity.ge(0)
    df["fin_original"] = base & (df.current_ratio > 1) & (df.debt_equity < 1)
    df["fin_tight"] = base & (df.current_ratio > 1.5) & (df.debt_equity < .5)
    df["curratio_pass_tight"] = known & (df.current_ratio > 1.5)
    df["debteq_pass_tight"] = known & df.debt_equity.ge(0) & (df.debt_equity < .5)
    # ---- ownership (prior quarterly table, cutoff strictly before signal)
    frames = OB.all_quarters()
    pools = ["large", "mid", "small"]
    own_rows = []
    for d in SIGNALS:
        per = {p: OB.ownership_on(d, [f]) for p, f in zip(pools, frames)}
        sub = df[df.signal_date.eq(d)]
        for i, r in sub.iterrows():
            order = [pool_of[r.source]] + [p for p in pools if p != pool_of[r.source]]
            hit = next(((p, per[p].loc[r.raw]) for p in order if r.raw in per[p].index), None)
            own_rows.append((i, *(hit[1][["inst_own", "own_quarter", "cusip"]].tolist() + [hit[0]] if hit else [np.nan] * 3 + [""])))
    own = pd.DataFrame(own_rows, columns=["i", "inst_own", "own_quarter", "cusip", "own_pool"]).set_index("i")
    df = df.join(own)
    df["own_pass"] = df.inst_own > .4
    df["cap_known"] = df.cap_usd.notna()
    df["inputs_complete"] = (df[["close_usd", "rsi14", "sma200", "avg_volume", "relvol", "inst_own", "cap_usd"]].notna().all(axis=1)
                             & df.fin_known)
    for size in SIZES:
        for fin in FINS:
            df[f"pass_{size}_{fin}"] = screen(df, size, fin)
    df = df.sort_values(["signal_date", "symbol", "raw"]).reset_index(drop=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(INPUTS, index=False, float_format="%.10g")
    meta = dict(symbols_with_bars=len(bars), no_bars=notes, small_renames=renames,
                yahoo_status_counts=pd.Series(status).value_counts().to_dict(),
                sessions=len(dates), first=str(dates[0].date()), last=str(dates[-1].date()),
                split_events=len(events), trade_open=trade_open)
    (CACHE / "inputs_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return df, meta


if __name__ == "__main__":
    frame, meta = build()
    print(json.dumps({k: v for k, v in meta.items() if k != "trade_open"}, indent=1)[:3000])
