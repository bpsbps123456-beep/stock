"""Reproduction check, coverage statistics, December baskets and roster export (JSON/CSV)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import inputs as I  # noqa: E402

STUDY = HERE.parents[1]
ANALYSIS = STUDY.parent
RESULTS = STUDY / "results" / "build"
CACHE = STUDY / "cache" / "build"


def reproduce(df):
    ref = pd.read_csv(ANALYSIS / "finviz_size_20261120" / "monthly_baskets.csv")
    ref = ref[ref["size"].eq("published")]
    rows = []
    sample = df[df.source.ne("smallcap")]
    for r in ref.itertuples():
        fin = "tight" if r.recipe == "balance" else "original"
        mine = I.basket(sample, r.signal_date, "S0", fin)
        passed = int(I.screen(sample[sample.signal_date.eq(r.signal_date)], "S0", fin).sum())
        expected = r.selected.split("|") if isinstance(r.selected, str) else []
        rows.append(dict(recipe=r.recipe, signal_date=r.signal_date, trade_open=r.trade_open,
                         expected_passed=r.passed, rebuilt_passed=passed, expected=r.selected,
                         rebuilt="|".join(mine), same_order=mine == expected,
                         same_set=set(mine) == set(expected),
                         missing="|".join(s for s in expected if s not in mine),
                         extra="|".join(s for s in mine if s not in expected)))
    out = pd.DataFrame(rows)
    live = json.loads((ANALYSIS.parents[1] / "normalized" / "desk_finviz" / "2026-11.json").read_text(encoding="utf-8"))
    nov = I.basket(sample, live["signal_date"], "S0", "tight")
    return out, dict(live_signal=live["signal_date"], live=live["ranked_symbols"], rebuilt=nov,
                     same_order=nov == live["ranked_symbols"])


def diagnose(df, rep):
    """For mismatching months, show each disputed name's rebuilt condition values."""
    notes = []
    cols = ["symbol", "source", "relvol", "technical_pass", "ma_pass", "rsi14", "close_usd", "avg_volume",
            "current_ratio", "debt_equity", "fin_tight", "fin_original", "country", "recent", "inst_own", "cap_usd"]
    for r in rep[~rep.same_order].itertuples():
        names = set(filter(None, (r.missing + "|" + r.extra).split("|")))
        day = df[df.signal_date.eq(r.signal_date) & df.symbol.isin(names)][cols]
        notes.append(dict(recipe=r.recipe, signal_date=r.signal_date,
                          rows=json.loads(day.to_json(orient="records"))))
    return notes


def coverage(df):
    out = {}
    for d, g in df.groupby("signal_date"):
        s = g[g.source.eq("smallcap")]
        c = {"rows_all_sources": int(len(g)), "smallcap_rows": int(len(s)),
             "smallcap_with_price": int(s.close_usd.notna().sum()),
             "smallcap_inputs_complete": int(s.inputs_complete.sum()),
             "smallcap_missing": {k: int(s[col].isna().sum()) for k, col in
                                  [("price", "close_usd"), ("sma200", "sma200"), ("sec_filing", "filed"),
                                   ("current_ratio", "current_ratio"), ("debt_equity", "debt_equity"),
                                   ("country", "country"), ("cap", "cap_usd"), ("inst_own", "inst_own")]},
             "smallcap_stale_filing_over_170d": int((s.filed.notna() & ~s.recent.eq(True)).sum()),
             "smallcap_pass": {k: int(s[k].sum()) for k in
                               ["sma_pass", "rsi_pass", "price_pass", "avgvol_pass", "relvol_pass",
                                "technical_pass", "us_pass", "curratio_pass_tight", "debteq_pass_tight",
                                "fin_tight", "fin_original", "own_pass"]},
             "smallcap_cap_bands": {"le_300m": int((s.cap_usd <= 3e8).sum()),
                                    "300m_2b": int(((s.cap_usd > 3e8) & (s.cap_usd <= 2e9)).sum()),
                                    "2b_10b": int(((s.cap_usd > 2e9) & (s.cap_usd < 1e10)).sum()),
                                    "ge_10b": int((s.cap_usd >= 1e10).sum())},
             "full_screen": {}}
        for size in I.SIZES:
            for fin in I.FINS:
                m = g[f"pass_{size}_{fin}"]
                top = I.basket(g, d, size, fin)
                src = g.set_index("symbol").source
                c["full_screen"][f"{size}_{fin}"] = {
                    "pass_all": int(m.sum()), "pass_smallcap": int((m & g.source.eq("smallcap")).sum()),
                    "basket": top, "basket_smallcap": [x for x in top if src.get(x) == "smallcap"]}
        out[d] = c
    return out


def december(df):
    d = "2026-11-30"
    g = df[df.signal_date.eq(d)]
    res = {}
    for size in I.SIZES:
        for fin in I.FINS:
            top = I.basket(g, d, size, fin)
            info = g.set_index("symbol").loc[top, ["source", "cap_usd", "relvol", "inst_own", "current_ratio",
                                                    "debt_equity", "dollar_volume_20d"]]
            res[f"{size}{'' if fin == 'tight' else 'o'}"] = json.loads(info.reset_index().to_json(orient="records"))
    # Continuity: the current live screen on the original sample only (S&P 500 + fixed midcap).
    for fin in I.FINS:
        sample = g[g.source.ne("smallcap")]
        res[f"S0{'' if fin == 'tight' else 'o'}_original_sample_only"] = I.basket(sample, d, "S0", fin)
    return res


def roster(df):
    r = pd.read_csv(CACHE / "roster_raw.csv", dtype=str).fillna("")
    meta = json.loads((CACHE / "inputs_meta.json").read_text())
    small = df[df.source.eq("smallcap")]
    first = df.drop_duplicates("raw").set_index("raw")
    r["in_scope_as_smallcap"] = r.symbol.isin(set(small.raw))
    r["excluded_reason"] = np.where(r.in_scope_as_smallcap, "",
                                    "already in fixed midcap roster (precedence midcap)")
    r["fetch_symbol"] = r.symbol.map(lambda s: meta["small_renames"].get(s, s))
    cus = df.dropna(subset=["cusip"]).sort_values("signal_date").drop_duplicates("raw", keep="last").set_index("raw").cusip
    r["cusip_nport_vote"] = r.symbol.map(cus).fillna("")
    daily = I.load_daily()
    last = daily.dropna(subset=["close"]).groupby("symbol").date.max().dt.date.astype(str)
    # The daily panel stores every roster security under its roster label (renamed history included).
    r["last_bar"] = r.symbol.map(last).fillna("")
    r["first_bar"] = r.symbol.map(daily.dropna(subset=["close"]).groupby("symbol").date.min().dt.date.astype(str)).fillna("")
    r["feed"] = r.symbol.map(daily.drop_duplicates("symbol").set_index("symbol").feed).fillna("")
    r.to_csv(RESULTS / "roster_sp600.csv", index=False)
    return r


def missing_lists(df, r):
    s = df[df.source.eq("smallcap")]
    nov = s[s.signal_date.eq("2026-11-30")]
    by = lambda m: sorted(set(s.loc[m, "raw"]))  # noqa: E731
    return {
        "no_price_bars": sorted(set(r.loc[r.last_bar.eq(""), "symbol"])),
        "bars_end_before_2026-12-04": r.loc[r.last_bar.ne("") & (r.last_bar < "2026-12-04"), ["symbol", "last_bar"]].values.tolist(),
        "never_any_sec_filing_row": sorted(set(s.raw) - set(s.dropna(subset=["filed"]).raw)),
        "no_business_country": sorted(set(s.raw) - set(s.dropna(subset=["country"]).raw)),
        "non_us_country_any_month": by(s.country.notna() & s.country.ne("US")),
        "no_current_ratio_any_month": sorted(set(s.raw) - set(s.dropna(subset=["current_ratio"]).raw)),
        "no_debt_equity_any_month": sorted(set(s.raw) - set(s.dropna(subset=["debt_equity"]).raw)),
        "no_ownership_any_month": sorted(set(s.raw) - set(s.dropna(subset=["inst_own"]).raw)),
        "nov30_missing_counts": {"filing": int(nov.filed.isna().sum()), "current_ratio": int(nov.current_ratio.isna().sum()),
                                 "debt_equity": int(nov.debt_equity.isna().sum()), "country": int(nov.country.isna().sum()),
                                 "inst_own": int(nov.inst_own.isna().sum()), "cap": int(nov.cap_usd.isna().sum()),
                                 "stale_over_170d": int((nov.filed.notna() & ~nov.recent.eq(True)).sum())},
        "debt_method_counts_smallcap_rows": s.debt_method.value_counts(dropna=False).to_dict(),
    }


def terminal_status(df):
    """In-scope labels whose bars stop before 2026-12-04, with the prior study's settlement terms if any."""
    sys.path.insert(0, str(ANALYSIS / "finviz_rotation_20261119"))
    import technicals as T
    import add_midcaps as M
    terms = {**T.MERGERS, **M.DEALS}
    daily = I.load_daily().dropna(subset=["close"])
    span = daily.groupby("symbol").date.agg(["min", "max"])
    rows = []
    for (sym, src), g in df.groupby(["symbol", "source"]):
        if sym not in span.index:
            rows.append((sym, src, "", "", "no bars", "", "", ""))
            continue
        last = span.at[sym, "max"].date().isoformat()
        if last >= "2026-12-04":
            continue
        t = terms.get(sym) or terms.get(g.raw.iat[0])
        rows.append((sym, src, g.signal_date.min(), last,
                     "prior study settlement" if t else "no settlement terms built (price series simply ends)",
                     t[0] if t else "", (f"cash {t[1]} + {t[3]} x {t[2]}" if t[2] else f"cash {t[1]}") if t else "",
                     t[4] if t else ""))
    out = pd.DataFrame(rows, columns=["symbol", "source", "first_signal_in_scope", "last_bar", "status",
                                      "settlement_open", "consideration", "settlement_source"])
    out.to_csv(RESULTS / "terminal_status.csv", index=False)
    return out


def method():
    meta = json.loads((CACHE / "inputs_meta.json").read_text())
    fmeta = json.loads((CACHE / "fundamentals_meta.json").read_text())
    src = json.loads((RESULTS / "roster_source.json").read_text())
    dec = json.loads((CACHE / "broad_2026-12_source.json").read_text())
    return {
        "roster_sp600": src, "sp500_december_snapshot": dec,
        "scope": "Trade month t uses S&P 500 roster of month t (prior broad_membership 2026-01..11 + Dec snapshot), "
                 "then fixed midcap 401 (names not in that month's S&P 500), then fixed S&P 600 (names not in either; "
                 "7 S&P 600 names already in the midcap roster keep source=midcap: IRDM NSP POWI PRGO UA UAA VAC).",
        "signal_dates": I.SIGNALS, "trade_open": meta["trade_open"],
        "technical": "finviz_rotation_20261119/technicals.indicators unchanged: SMA20>SMA50, close>SMA50, close>SMA200, "
                     "Wilder RSI14>40, then-traded price>10, mean volume of prior 63 sessions /split_mult>500k, "
                     "relvol=volume/that mean>1. sma*/avg_volume columns are in then-traded units.",
        "financial": "SEC companyfacts as filed (prior collect_cik/debt_ratio), filing visible if filed < signal date, "
                     "period <=170 days old, SEC SUB business country = US. original: CR>1, 0<=D/E<1; tight: CR>1.5, 0<=D/E<0.5. "
                     "Large labels with a changing roster CIK use the signal month's CIK (prior load_fund_pass). "
                     "S&P 600: roster CIK plus current SEC ticker CIK (NE, WEN, NAVI, NVRI), latest filing wins.",
        "market_cap": "latest filed share count x split factor since share date x then-traded close (BDX 2026-02-10 "
                      "distribution excluded as in finviz_size_20261120).",
        "ownership": "prior 13F+N-PORT quarterly proxy; quarter usable for signals strictly after filings_through "
                     "(Nov 30 signal uses 2026-06-30 holdings). Large/mid ratios from prior ownership_quarters.csv; "
                     "S&P 600 computed with the same functions; multi-class CENT/CENTA/CWEN/CWEN-A unknown.",
        "size_bands": {"S0": "cap > 2e9", "S1": "cap > 3e8", "S2": "3e8 < cap <= 2e9", "S3": "3e8 < cap < 1e10"},
        "ranking": "relvol descending, exact ties alphabetical by symbol, top 7 (seven_sleeves market.locations).",
        "missing": "Any missing input fails its condition; nothing imputed.",
        "prices": {"feeds": "Yahoo chart v8 (split-adjusted + split events); Alpaca SIP daily raw+split for labels Yahoo "
                             "no longer serves; prior study's frozen SIP files for its 21 terminated labels.",
                   "renamed_same_security": meta["small_renames"], "notes": meta["no_bars"],
                   "sessions": meta["sessions"], "first": meta["first"], "last": meta["last"]},
        "fundamentals": fmeta,
    }


if __name__ == "__main__":
    df = I.load_inputs_monthly()
    rep, live = reproduce(df)
    rep.to_csv(RESULTS / "reproduction_s0.csv", index=False)
    r = roster(df)
    summary = {
        "reproduction": {"months_checked": int(len(rep)), "same_order": int(rep.same_order.sum()),
                         "same_set": int(rep.same_set.sum()), "passed_count_equal": int((rep.expected_passed == rep.rebuilt_passed).sum()),
                         "live_november": live, "mismatch_detail": diagnose(df, rep)},
        "coverage": coverage(df),
        "december_baskets_signal_2026-11-30": december(df),
        "missing_smallcap": missing_lists(df, r),
        "roster": {"securities": int(len(r)), "in_scope": int(r.in_scope_as_smallcap.sum())},
        "terminal_status_rows": int(len(terminal_status(df))),
        "method": method(),
    }
    (RESULTS / "coverage.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(rep[["recipe", "signal_date", "expected_passed", "rebuilt_passed", "same_order", "missing", "extra"]].to_string())
    print(json.dumps(live))
