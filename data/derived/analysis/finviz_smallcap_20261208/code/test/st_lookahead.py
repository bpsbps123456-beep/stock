"""Lookahead check: multiply every price/volume after 2026-09-01 by random factors (0.7..1.3) and confirm
every signal before 2026-09-01 is unchanged (FINVIZ technicals, passes, baskets for all variants,
weekly desk decisions, SOXX gate). Fundamentals/ownership are checked by their timestamps.

py -X utf8 data/derived/analysis/finviz_smallcap_20261208/code/test/st_lookahead.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import st_engine as G  # noqa: E402

I, SP, E = G.I, G.SP, G.E
CUT = "2026-09-01"
TCOLS = ["close_usd", "rsi14", "sma20", "sma50", "sma200", "avg_volume", "relvol", "dollar_volume_20d",
         "technical_pass"]


def main():
    rng = np.random.default_rng(7)
    df = I.load_inputs_monthly()
    daily = I.load_daily()
    daily["date"] = pd.to_datetime(daily.date)
    early = [s for s in I.SIGNALS if s < CUT]
    sig = pd.DatetimeIndex(early)
    out = {"cut": CUT, "signals_checked": early}
    # (1) technicals recomputed on original and perturbed bars
    recomputed, worst_vs_inputs, worst_perturbed, n_sym = [], 0.0, 0.0, 0
    for s, b in daily.groupby("symbol"):
        b = b.set_index("date").sort_index()
        p = b.copy()
        m = p.index >= CUT
        for col in ("open", "high", "low", "close", "volume"):
            p.loc[m, col] = p.loc[m, col].to_numpy() * rng.uniform(0.7, 1.3, m.sum())
        f0 = I.technical_frame(b, sig)
        f1 = I.technical_frame(p, sig)
        f0 = f0.rename(columns={"price": "close_usd"})
        f1 = f1.rename(columns={"price": "close_usd"})
        a, c = f0[TCOLS].to_numpy(float), f1[TCOLS].to_numpy(float)
        same = np.isclose(a, c, rtol=0, atol=0, equal_nan=True)
        worst_perturbed = max(worst_perturbed, float(np.nanmax(np.abs(a - c))) if np.isfinite(a - c).any() else 0.0)
        assert same.all(), (s, f0[TCOLS][~same.all(axis=1)])
        n_sym += 1
        f1 = f1[TCOLS].copy()
        f1["symbol"] = s
        recomputed.append(f1.rename_axis("signal_date").reset_index())
    rec = pd.concat(recomputed)
    rec["signal_date"] = rec.signal_date.dt.strftime("%Y-%m-%d")
    sub = df[df.signal_date.isin(early)].merge(rec, on=["signal_date", "symbol"], how="left", suffixes=("", "_re"))
    diffs = {}
    for col in TCOLS:
        x, y = sub[col].astype(float).to_numpy(), sub[col + "_re"].astype(float).to_numpy()
        if col == "technical_pass":  # the build stores a missing technical frame as False
            y = np.nan_to_num(y)
        ok = np.isclose(x, y, rtol=1e-8, atol=1e-9, equal_nan=True)
        diffs[col] = int((~ok).sum())
    out["technicals"] = {"symbols": n_sym, "max_abs_change_after_perturbation_before_cut": worst_perturbed,
                         "rows_compared_with_inputs_csv": int(len(sub)), "mismatch_rows_vs_inputs_csv": diffs}
    # (2) passes and baskets with the perturbed technicals
    pert = df.copy()
    pert["technical_pass"] = pert.technical_pass.astype(float)
    key = sub.set_index(["signal_date", "symbol"])
    for col in TCOLS:
        vals = key[col + "_re"]
        idx = pd.MultiIndex.from_frame(pert[["signal_date", "symbol"]])
        m = pert.signal_date.isin(early).to_numpy()
        pert.loc[m, col] = vals.reindex(idx[m]).to_numpy()
    pert["technical_pass"] = pert.technical_pass.fillna(0).astype(bool)
    for size in I.SIZES:
        for fin in I.FINS:
            pert[f"pass_{size}_{fin}"] = I.screen(pert, size, fin)
    changed = []
    for v in G.VARIANTS:
        size, fin = G.SPEC[v]
        for s in early:
            for live in (False, True):
                a = I.basket(df[df.source.ne("smallcap")] if live else df, s, size, fin, n=10 ** 6)
                b = I.basket(pert[pert.source.ne("smallcap")] if live else pert, s, size, fin, n=10 ** 6)
                if a != b:
                    changed.append((v, s, live))
    out["baskets_changed_before_cut"] = changed
    # (3) timestamps of fundamentals and ownership
    f = df[df.filed.notna()]
    out["fundamentals_filed_not_before_signal"] = int((f.filed >= f.signal_date).sum())
    o = df[df.own_quarter.notna()]
    qend = pd.to_datetime(o.own_quarter)
    out["ownership_quarter_end_plus_45d_not_before_signal"] = int((qend + pd.Timedelta(days=45) >= pd.to_datetime(o.signal_date)).sum())
    out["fundamental_period_older_than_170d_used"] = int(((pd.to_datetime(df.signal_date) - pd.to_datetime(df.period)).dt.days > 170)[df.fin_known.astype(bool)].sum())
    # (4) weekly desk decisions and (5) SOXX gate
    book = E.load_book()
    k0 = E.decision_days(book)
    base = E.rule_walk(book, k0, E.rankings(book, k0))
    pb = E.perturbed_book(book, after=CUT, seed=3)
    pert_dec = E.rule_walk(pb, k0, E.rankings(pb, k0))
    before = [k for k in base if book.days[k] < CUT]
    same = [k in pert_dec and base[k]["target"] == pert_dec[k]["target"] for k in before]
    after = [k for k in base if book.days[k] >= CUT]
    diff_after = sum(not (k in pert_dec and base[k]["target"] == pert_dec[k]["target"]) for k in after)
    out["desk_decisions_before_cut"] = {"count": len(before), "unchanged": int(sum(same)),
                                        "decisions_after_cut_that_changed (sanity: perturbation bites)": int(diff_after)}
    xc = pd.read_csv(os.path.join(SP.EXTRA, "close.csv"), index_col=0)["SOXX"]
    xc.index = pd.to_datetime(xc.index).strftime("%Y-%m-%d")
    close = xc.reindex(book.days)
    pc = close.copy()
    m = np.asarray(book.days) >= CUT
    pc[m] = pc[m] * rng.uniform(0.7, 1.3, m.sum())
    g0 = (close >= close.rolling(100).mean()).shift(1)
    g1 = (pc >= pc.rolling(100).mean()).shift(1)
    d = [x for x in book.days[k0:] if x < CUT]
    out["gate_days_before_cut"] = len(d)
    out["gate_changed_before_cut"] = int((g0.loc[d] != g1.loc[d]).sum())
    out["gate_changed_after_cut (sanity)"] = int((g0.loc[[x for x in book.days[k0:] if x >= CUT]] != g1.loc[[x for x in book.days[k0:] if x >= CUT]]).sum())
    out["pass"] = (not changed and all(v == 0 for v in diffs.values()) and all(same)
                   and out["gate_changed_before_cut"] == 0 and out["fundamentals_filed_not_before_signal"] == 0
                   and out["ownership_quarter_end_plus_45d_not_before_signal"] == 0)
    G.RESULTS.mkdir(parents=True, exist_ok=True)
    (G.RESULTS / "lookahead.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
