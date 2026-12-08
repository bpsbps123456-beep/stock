"""Stream V task (a, ownership part): independent 13F share totals for the sampled S&P 600 names.

Reads the SEC 13F bulk archives already cached by finviz_rotation_20261119 (read-only). Own simplified
rule: per filer CIK keep the last 13F-HR or RESTATEMENT for the quarter plus later NEW HOLDINGS amendments,
sum SH positions (no PUT/CALL) by CUSIP. No overlap removal, no price filter -> an UPPER total that should be
>= the build's 'lower' and close to its 'shares'. Denominator: my SEC cover-page share count
(share date <= quarter end, filed <= filing cutoff). CUSIP comes from the build (checked by issuer name).
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v_screen as VS  # noqa: E402

STUDY = HERE.parents[1]
ROT = STUDY.parent / "finviz_rotation_20261119" / "cache"
OUT = STUDY / "results" / "verify"
ARCH = {"2025-09-30": ("01sep2025-30nov2025_form13f.zip", "2025-11-30"),
        "2026-03-31": ("01mar2026-31may2026_form13f.zip", "2026-05-31"),
        "2026-06-30": ("01jun2026-31aug2026_form13f.zip", "2026-08-31")}


def totals(quarter, cusips):
    name, cutoff = ARCH[quarter]
    with zipfile.ZipFile(ROT / name) as z:
        sub = pd.read_csv(z.open("SUBMISSION.tsv"), sep="\t", dtype=str, keep_default_na=False)
        cov = pd.read_csv(z.open("COVERPAGE.tsv"), sep="\t", dtype=str, keep_default_na=False,
                          usecols=["ACCESSION_NUMBER", "AMENDMENTTYPE"])
        s = sub.merge(cov, on="ACCESSION_NUMBER")
        s = s[s.PERIODOFREPORT.eq(pd.Timestamp(quarter).strftime("%d-%b-%Y").upper())
              & s.SUBMISSIONTYPE.isin(["13F-HR", "13F-HR/A"])].copy()
        s["filed"] = pd.to_datetime(s.FILING_DATE, format="%d-%b-%Y")
        s = s[s.filed <= pd.Timestamp(cutoff)].sort_values(["filed", "ACCESSION_NUMBER"])
        base = s[s.SUBMISSIONTYPE.eq("13F-HR") | s.AMENDMENTTYPE.eq("RESTATEMENT")].groupby("CIK").tail(1)
        bmap = base.set_index("CIK").ACCESSION_NUMBER
        s["rank"] = range(len(s))
        brank = s.set_index("ACCESSION_NUMBER")["rank"]
        keep = set(base.ACCESSION_NUMBER)
        for r in s[s.AMENDMENTTYPE.eq("NEW HOLDINGS")].itertuples():
            if r.CIK in bmap.index and r.rank > brank[bmap[r.CIK]]:
                keep.add(r.ACCESSION_NUMBER)
        parts = []
        for df in pd.read_csv(z.open("INFOTABLE.tsv"), sep="\t", dtype=str, keep_default_na=False, chunksize=400000,
                              usecols=["ACCESSION_NUMBER", "NAMEOFISSUER", "CUSIP", "SSHPRNAMT", "SSHPRNAMTTYPE", "PUTCALL"]):
            t = df[df.CUSIP.isin(cusips) & df.ACCESSION_NUMBER.isin(keep) & df.PUTCALL.eq("") & df.SSHPRNAMTTYPE.eq("SH")]
            parts.append(t)
    h = pd.concat(parts)
    h["sh"] = pd.to_numeric(h.SSHPRNAMT, errors="coerce")
    agg = h.groupby("CUSIP").agg(v_13f_shares=("sh", "sum"), v_filers=("ACCESSION_NUMBER", "nunique"),
                                 v_issuer_name=("NAMEOFISSUER", lambda x: x.mode().iloc[0]))
    return agg


def main():
    fc = pd.read_csv(OUT / "screen_fieldcheck.csv")
    d = pd.read_csv(STUDY / "results/build/inputs_monthly.csv", dtype={"cusip": str, "cik": str}, float_precision="round_trip")
    q = pd.read_csv(STUDY / "cache/build/ownership_quarters_small.csv", dtype={"ISSUER_CUSIP": str})
    x = fc[["signal_date", "symbol", "v_cik"]].merge(
        d[["signal_date", "symbol", "inst_own", "own_quarter", "cusip", "own_pool", "own_pass", "pass_S1_tight"]],
        on=["signal_date", "symbol"])
    rows = []
    for quarter, g in x.groupby("own_quarter"):
        agg = totals(quarter, set(g.cusip.dropna()))
        cutoff = ARCH[quarter][1]
        for r in g.itertuples():
            rec = dict(signal_date=r.signal_date, symbol=r.symbol, own_quarter=quarter, cusip=r.cusip, own_pool=r.own_pool,
                       build_inst_own=r.inst_own, build_own_pass=r.own_pass, pass_S1_tight=r.pass_S1_tight)
            bq = q[q.ticker.eq(r.symbol) & q.quarter.eq(quarter)]
            if len(bq):
                rec.update(build_upper_shares=float(bq.shares.iloc[0]), build_lower_shares=float(bq.lower.iloc[0]),
                           build_denominator=float(bq.denominator.iloc[0]))
            if isinstance(r.cusip, str) and r.cusip in agg.index:
                a = agg.loc[r.cusip]
                rec.update(v_13f_shares=float(a.v_13f_shares), v_filers=int(a.v_filers), v_issuer_name=a.v_issuer_name)
            if pd.notna(r.v_cik):
                f = VS.filings(int(r.v_cik))
                f = f[(f.share_date <= quarter) & (f.filed <= cutoff) & f.shares.notna() & (f.shares > 0)]
                if len(f):
                    f = f.sort_values(["share_date", "filed", "accn"]).iloc[-1]
                    rec.update(v_denominator=float(f.shares), v_den_share_date=f.share_date)
            rows.append(rec)
    o = pd.DataFrame(rows)
    o["v_upper_fraction"] = o.v_13f_shares / o.v_denominator
    o["rd_upper_shares"] = (o.v_13f_shares / o.build_upper_shares - 1).abs()
    o["rd_denominator"] = (o.v_denominator / o.build_denominator - 1).abs()
    o["v_pass_upper"] = o.v_upper_fraction > .4
    o.to_csv(OUT / "ownership_check.csv", index=False, float_format="%.8g")
    both = o.rd_upper_shares.notna()
    summ = {"rows": int(len(o)), "with_cusip": int(o.cusip.notna().sum()),
            "own_pool_counts": o.own_pool.value_counts(dropna=False).to_dict(),
            "upper_shares_compared": int(both.sum()),
            "upper_shares_rel_diff_median": float(o.rd_upper_shares[both].median()) if both.any() else None,
            "upper_shares_rel_diff_max": float(o.rd_upper_shares[both].max()) if both.any() else None,
            "upper_shares_gt_2pct": o.loc[both & (o.rd_upper_shares > .02), ["signal_date", "symbol", "rd_upper_shares"]].values.tolist(),
            "denominator_rel_diff_max": float(o.rd_denominator.max()) if o.rd_denominator.notna().any() else None,
            "build_pass_but_upper_le_40": o.loc[o.build_own_pass.astype(bool) & ~o.v_pass_upper.fillna(False), ["signal_date", "symbol"]].values.tolist(),
            "build_fail_but_upper_gt_40": o.loc[~o.build_own_pass.astype(bool) & o.v_pass_upper.fillna(False),
                                                ["signal_date", "symbol", "build_inst_own", "v_upper_fraction"]].values.tolist(),
            "issuer_names": o.dropna(subset=["v_issuer_name"]).drop_duplicates("symbol").set_index("symbol").v_issuer_name.to_dict()}
    (OUT / "ownership_summary.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
