"""Stream V task (a): recompute FINVIZ screen inputs for a sample of S&P 600 names from raw sources.

Sources (independent of the build stream's caches): Alpaca SIP daily bars (build used Yahoo chart v8),
SEC companyfacts JSON and SEC submissions JSON (fetched fresh). Formulas re-implemented from the
definitions in BRIEF.md / prior study documentation:
  SMA20/50/200 on split-adjusted closes, Wilder RSI14 seeded with the mean of the first 14 changes
  (data from 2025-01-02), relvol = volume / mean(prior 63 sessions), avg volume in then-traded shares,
  current ratio = AssetsCurrent/LiabilitiesCurrent, D/E = reported borrowings / parent equity
  (liabilities upper bound only when below equity), filing visible when filed < signal date,
  balance sheet <= 170 days old, cap = cover-page shares x splits since share date x as-traded close.
Ownership is compared separately (v_own.py). Output: results/verify/screen_fieldcheck.csv, screen_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v_sources as V  # noqa: E402

STUDY = HERE.parents[1]
OUT = STUDY / "results" / "verify"
DATES = ["2026-02-27", "2026-08-31", "2026-11-30"]
PERIODIC = {"10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "20-F/A", "10-KT", "10-QT"}
# Old roster label -> current ticker (each checked below by comparing SIP closes on overlapping days is not
# possible for Alpaca because asof mapping returns one continuous series; we use the current ticker and
# record the SEC entity name for audit).
RENAMED = {"AHH": "AHRT", "ATGE": "CVSA", "AXL": "DCH", "EXPI": "AGNT", "FDP": "DMC", "HLX": "HOS",
           "IAC": "PPLI", "KAR": "OPLN", "MODG": "CALY", "MPW": "MPT", "VSCO": "VSXY"}


def sample():
    d = pd.read_csv(STUDY / "results/build/inputs_monthly.csv", dtype={"cik": str, "cik_used": str},
                    float_precision="round_trip")
    b = pd.read_csv(STUDY / "results/test/baskets.csv")
    rng = np.random.default_rng(20261208)
    rows = []
    for s in DATES:
        x = d[d.signal_date.eq(s) & d.source.eq("smallcap")]
        a = set(x[x.pass_S1_tight].symbol)
        held = set(n for v in b[b.signal.eq(s)].held_smallcap_names.dropna() for n in v.split("|"))
        near = x[x.technical_pass & ~x.pass_S1_tight & ~x.symbol.isin(a | held)].symbol.tolist()
        other = x[~x.technical_pass & ~x.symbol.isin(a | held)].symbol.tolist()
        extra = list(rng.choice(sorted(near), min(4, len(near)), replace=False)) + \
            list(rng.choice(sorted(other), 4, replace=False))
        for sym in sorted(a | held) + sorted(extra):
            why = "S1_pass" if sym in a else ("held_any_variant" if sym in held else
                                              ("near_miss_tech_pass" if sym in near else "random_other"))
            rows.append((s, sym, why))
    smp = pd.DataFrame(rows, columns=["signal_date", "symbol", "why"]).drop_duplicates(["signal_date", "symbol"])
    return d, smp


def rsi_wilder(c: pd.Series, n=14):
    ch = c.diff().iloc[1:]
    up, dn = ch.clip(lower=0).to_numpy(), (-ch).clip(lower=0).to_numpy()
    ag, al = np.full(len(ch), np.nan), np.full(len(ch), np.nan)
    ag[n - 1], al[n - 1] = up[:n].mean(), dn[:n].mean()
    for i in range(n, len(ch)):
        ag[i] = (ag[i - 1] * (n - 1) + up[i]) / n
        al[i] = (al[i - 1] * (n - 1) + dn[i]) / n
    return pd.Series(np.r_[np.nan, 100 * ag / (ag + al)], index=c.index)


def technicals(bars: pd.DataFrame, day: str):
    t = pd.Timestamp(day)
    if bars is None or t not in bars.index:
        return None
    c, v = bars.close, bars.volume
    i = bars.index.get_loc(t)
    f = float(bars.raw_close.iloc[i] / c.iloc[i])
    sma = {n: c.iloc[i - n + 1:i + 1].mean() if i + 1 >= n else np.nan for n in (20, 50, 200)}
    prior = v.iloc[i - 63:i] if i >= 63 else None
    typ = prior.mean() if prior is not None else np.nan
    out = dict(v_close_usd=float(bars.raw_close.iloc[i]), v_split_mult=f, v_rsi14=float(rsi_wilder(c).iloc[i]),
               v_sma20=sma[20] * f, v_sma50=sma[50] * f, v_sma200=sma[200] * f,
               v_avg_volume=typ / f, v_relvol=float(v.iloc[i] / typ) if typ > 0 else np.nan,
               v_dollar_volume_20d=float((bars.raw_close * bars.raw_volume).iloc[i - 19:i + 1].median()))
    adj_c = c.iloc[i]
    out["v_ma_pass"] = bool(sma[20] > sma[50] and adj_c > sma[50] and adj_c > sma[200])
    out["v_technical_pass"] = bool(out["v_ma_pass"] and out["v_rsi14"] > 40 and out["v_close_usd"] > 10
                                   and out["v_avg_volume"] > 5e5 and out["v_relvol"] > 1)
    return out


def filings(cik: int):
    """Per accession: filed, balance-sheet period, facts at that period, cover shares (end >= period)."""
    facts = V.companyfacts(cik).get("facts", {})
    tags = {"AssetsCurrent", "LiabilitiesCurrent", "StockholdersEquity", "Assets", "Liabilities",
            "LongTermDebt", "LongTermDebtCurrent", "LongTermDebtNoncurrent", "ShortTermBorrowings", "DebtCurrent",
            "CommercialPaper", "ShortTermBankLoansAndNotesPayable", "FinanceLeaseLiability",
            "LongTermDebtAndCapitalLeaseObligations", "LongTermDebtAndCapitalLeaseObligationsCurrent",
            "LongTermDebtAndCapitalLeaseObligationsNoncurrent", "DebtLongtermAndShorttermCombinedAmount",
            "EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding"}
    acc = {}
    for ns in ("us-gaap", "dei"):
        for tag, body in facts.get(ns, {}).items():
            if tag not in tags:
                continue
            for unit, obs in body.get("units", {}).items():
                for o in obs:
                    if o.get("form") not in PERIODIC or "start" in o or o["end"] > o["filed"]:
                        continue
                    if not ("2025-06-01" <= o["filed"] <= "2026-12-07") or o["end"] < "2025-02":
                        continue
                    a = acc.setdefault(o["accn"], {"filed": o["filed"], "form": o["form"], "v": {}})
                    a["filed"] = min(a["filed"], o["filed"])
                    a["v"].setdefault(o["end"], {}).setdefault(tag, []).append(o["val"])
    rows = []
    for accn, a in acc.items():
        ends = [e for e, x in a["v"].items() if "Assets" in x or "AssetsCurrent" in x]
        if not ends:
            continue
        bs = max(ends)
        if (pd.Timestamp(a["filed"]) - pd.Timestamp(bs)).days > 170:
            continue
        x = {k: vals[-1] for k, vals in a["v"][bs].items()}
        share_ends = [e for e, y in a["v"].items() if e >= bs and "EntityCommonStockSharesOutstanding" in y]
        if share_ends:
            se = max(share_ends)
            sv = a["v"][se]["EntityCommonStockSharesOutstanding"]
            shares, n_share_vals = float(sv[-1]), len(set(sv))
        else:
            se, shares, n_share_vals = bs, x.get("CommonStockSharesOutstanding"), 0
        rows.append(dict(accn=accn, filed=a["filed"], form=a["form"], period=bs, share_date=se, shares=shares,
                         n_share_vals=n_share_vals, **{f"f_{k}": v for k, v in x.items()}))
    return pd.DataFrame(rows)


def debt_equity(x: dict):
    """Reported borrowings / parent equity, re-implemented from the documented rule."""
    g = lambda k: x.get(f"f_{k}") if pd.notna(x.get(f"f_{k}", np.nan)) else None  # noqa: E731
    eq = g("StockholdersEquity")
    if not eq or eq <= 0:
        return None, "missing_equity"
    comb = g("DebtLongtermAndShorttermCombinedAmount")
    lt_total = g("LongTermDebtAndCapitalLeaseObligations")
    if lt_total is None:
        lt_total = g("LongTermDebt")
    nonc = g("LongTermDebtAndCapitalLeaseObligationsNoncurrent")
    if nonc is None:
        nonc = g("LongTermDebtNoncurrent")
    due = g("LongTermDebtAndCapitalLeaseObligationsCurrent")
    if due is None:
        due = g("LongTermDebtCurrent")
    stb = g("ShortTermBorrowings")
    short = stb if stb is not None else sum(v for v in (g("CommercialPaper"), g("ShortTermBankLoansAndNotesPayable")) if v is not None)
    dc = g("DebtCurrent") or 0
    if comb is not None:
        debt = comb
    elif lt_total is not None:
        debt = lt_total + max(short, dc - (due or 0))
    elif nonc is not None:
        debt = nonc + max((due or 0) + short, dc)
    else:
        liab = g("Liabilities")
        if liab is not None and 0 <= liab < eq:
            return liab / eq, "liabilities_upper_bound"
        return None, "missing_debt"
    if not any(pd.notna(x.get(k)) for k in ("f_LongTermDebtAndCapitalLeaseObligations",
                                             "f_LongTermDebtAndCapitalLeaseObligationsCurrent",
                                             "f_LongTermDebtAndCapitalLeaseObligationsNoncurrent")):
        debt += g("FinanceLeaseLiability") or 0
    return debt / eq, "reported_borrowings"


def country_now(cik: int):
    s = V.submissions(cik)
    bus = (s.get("addresses") or {}).get("business") or {}
    if not bus:
        return None
    return "non-US" if bus.get("isForeignLocation") == 1 else "US"


def main():
    d, smp = sample()
    key = d.set_index(["signal_date", "symbol"])
    tickers = json.loads(V._sec_get("https://www.sec.gov/files/company_tickers.json"))
    by_tic = {r["ticker"].replace(".", "-"): int(r["cik_str"]) for r in tickers.values()}
    bars_cache, fil_cache, rows = {}, {}, []
    for r in smp.itertuples():
        b = key.loc[(r.signal_date, r.symbol)]
        sym = r.symbol
        if sym not in bars_cache:
            if sym == "SUPN":
                bars = V.sip_daily("SUPN", asof="2026-10-30")
            elif sym in RENAMED:
                bars = V.sip_daily(RENAMED[sym])
            else:
                bars = V.sip_daily(sym)
            bars_cache[sym] = bars
        tech = technicals(bars_cache[sym], r.signal_date) or {}
        roster_cik = int(b.cik) if isinstance(b.cik, str) and b.cik else None
        cur_cik = by_tic.get(RENAMED.get(sym, sym))
        cands = [c for c in dict.fromkeys([roster_cik, cur_cik]) if c]
        if sym == "SUPN":
            cands = [roster_cik]
        best, used = None, None
        for c in cands:
            if c not in fil_cache:
                fil_cache[c] = filings(c)
            f = fil_cache[c]
            if f.empty:
                continue
            seen = f[f.filed < r.signal_date].sort_values(["filed", "period", "accn"])
            if len(seen) and (best is None or seen.iloc[-1].filed > best.filed):
                best, used = seen.iloc[-1], c
        rec = dict(signal_date=r.signal_date, symbol=sym, why=r.why, roster_cik=roster_cik, v_cik=used, **tech)
        if best is not None:
            de, method = debt_equity(best.to_dict())
            ca, cl = best.get("f_AssetsCurrent"), best.get("f_LiabilitiesCurrent")
            cr = ca / cl if pd.notna(ca) and pd.notna(cl) and cl > 0 else np.nan
            age = (pd.Timestamp(r.signal_date) - pd.Timestamp(best.period)).days
            # splits since the share date: ratio of split-adjusted to raw closes at share date vs signal
            fac = 1.0
            bb = bars_cache[sym]
            if bb is not None and len(bb):
                sm = bb.raw_close / bb.close
                sd = sm.loc[:pd.Timestamp(best.share_date)]
                s0 = sd.iloc[-1] if len(sd) else sm.iloc[0]
                s1 = sm.loc[:pd.Timestamp(r.signal_date)].iloc[-1]
                fac = float(s0 / s1)
                fac = 1.0 if abs(fac - 1) < 0.01 else fac
            rec.update(v_filed=best.filed, v_period=best.period, v_accession=best.accn, v_share_date=best.share_date,
                       v_filed_shares=best.shares, v_share_factor=fac, v_n_share_vals=best.n_share_vals,
                       v_current_ratio=cr, v_debt_equity=de, v_debt_method=method, v_recent=0 <= age <= 170,
                       v_country_now=country_now(used))
            rec["v_cap_usd"] = (best.shares * fac * tech["v_close_usd"]) if tech and pd.notna(best.shares) else np.nan
        rows.append(rec)
    v = pd.DataFrame(rows)
    m = v.merge(d, on=["signal_date", "symbol"], how="left")
    known = m.v_country_now.notna() & m.v_recent.eq(True) & m.v_current_ratio.notna() & m.v_debt_equity.notna() & m.v_cap_usd.notna()
    base = known & m.v_country_now.eq("US") & (m.v_debt_equity >= 0)
    m["v_fin_tight"] = base & (m.v_current_ratio > 1.5) & (m.v_debt_equity < .5)
    m["v_fin_original"] = base & (m.v_current_ratio > 1) & (m.v_debt_equity < 1)
    # Ownership from the build (checked separately in v_own.py) so the pass check isolates price/SEC inputs.
    m["v_pass_S1_tight"] = m.v_technical_pass.fillna(False).astype(bool) & m.v_fin_tight & m.own_pass.astype(bool) & (m.v_cap_usd > 3e8)
    m["v_pass_S1_original"] = m.v_technical_pass.fillna(False).astype(bool) & m.v_fin_original & m.own_pass.astype(bool) & (m.v_cap_usd > 3e8)
    m["v_pass_S2_tight"] = m.v_pass_S1_tight & (m.v_cap_usd <= 2e9)
    m["v_pass_S3_tight"] = m.v_pass_S1_tight & (m.v_cap_usd < 1e10)
    OUT.mkdir(parents=True, exist_ok=True)
    num = {"close_usd": "v_close_usd", "rsi14": "v_rsi14", "sma20": "v_sma20", "sma50": "v_sma50", "sma200": "v_sma200",
           "avg_volume": "v_avg_volume", "relvol": "v_relvol", "dollar_volume_20d": "v_dollar_volume_20d",
           "current_ratio": "v_current_ratio", "debt_equity": "v_debt_equity", "filed_shares": "v_filed_shares",
           "share_factor": "v_share_factor", "cap_usd": "v_cap_usd"}
    summ = {"rows": int(len(m)), "unique_names": int(m.symbol.nunique()),
            "by_date": m.groupby("signal_date").size().to_dict(), "why": m.why.value_counts().to_dict(),
            "numeric_rel_diff": {}, "flag_mismatch": {}}
    for a, b in num.items():
        x, y = pd.to_numeric(m[a], errors="coerce"), pd.to_numeric(m[b], errors="coerce")
        rel = (y / x - 1).abs()
        both = x.notna() & y.notna()
        m[f"rd_{a}"] = rel
        summ["numeric_rel_diff"][a] = {"both_known": int(both.sum()), "only_build": int((x.notna() & y.isna()).sum()),
                                       "only_verify": int((x.isna() & y.notna()).sum()),
                                       "median": float(rel[both].median()) if both.any() else None,
                                       "max": float(rel[both].max()) if both.any() else None,
                                       "n_gt_1pct": int((rel[both] > .01).sum()),
                                       "worst": (m.loc[rel[both].idxmax(), ["signal_date", "symbol"]].tolist() if both.any() else None)}
    flags = {"technical_pass": "v_technical_pass", "ma_pass": "v_ma_pass", "recent": "v_recent",
             "fin_tight": "v_fin_tight", "fin_original": "v_fin_original", "pass_S1_tight": "v_pass_S1_tight",
             "pass_S1_original": "v_pass_S1_original", "pass_S2_tight": "v_pass_S2_tight", "pass_S3_tight": "v_pass_S3_tight"}
    for a, b in flags.items():
        x = m[a].astype(str).str.lower().isin(["true", "1", "1.0"])
        y = m[b].astype(str).str.lower().isin(["true", "1", "1.0"])
        bad = m.loc[x != y, ["signal_date", "symbol"]].apply(lambda r: f"{r.signal_date}:{r.symbol}", axis=1).tolist()
        summ["flag_mismatch"][a] = {"n": len(bad), "rows": bad}
    m["filed_match"] = m.filed.astype(str).eq(m.v_filed.astype(str))
    m["period_match"] = m.period.astype(str).eq(m.v_period.astype(str))
    m["country_match"] = m.country.astype(str).eq(m.v_country_now.astype(str))
    summ["filed_mismatch"] = m.loc[~m.filed_match, ["signal_date", "symbol", "filed", "v_filed", "cik_used", "v_cik"]].astype(str).values.tolist()
    summ["period_mismatch_n"] = int((~m.period_match).sum())
    summ["country_mismatch"] = m.loc[~m.country_match, ["signal_date", "symbol", "country", "v_country_now"]].astype(str).values.tolist()
    summ["debt_method_mismatch"] = m.loc[m.debt_method.astype(str) != m.v_debt_method.astype(str),
                                         ["signal_date", "symbol", "debt_method", "v_debt_method"]].astype(str).values.tolist()
    summ["multi_share_values"] = m.loc[m.v_n_share_vals.fillna(0) > 1, ["signal_date", "symbol"]].astype(str).values.tolist()
    keep = ["signal_date", "symbol", "why", "cik_used", "v_cik", "filed", "v_filed", "period", "v_period",
            "country", "v_country_now", "debt_method", "v_debt_method", "own_pass", "inst_own"] + \
        [c for a, b in num.items() for c in (a, b, f"rd_{a}")] + [c for a, b in flags.items() for c in (a, b)]
    m[keep].to_csv(OUT / "screen_fieldcheck.csv", index=False, float_format="%.8g")
    (OUT / "screen_summary.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summ, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
