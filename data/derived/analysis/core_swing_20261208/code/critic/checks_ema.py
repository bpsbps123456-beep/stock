"""Stream V2 critic: extra checks on A3/A4/A5 40-min EMA claims.
- user rule CONF trades split by sub-period (Sep..Oct4 / OCTNOV / REB), week-clustered t
- X1 realism: share of entry/exit signals while the user is asleep (KST 00-08) and how fills were done
- multiple testing in the U_T grid: distinct configs with SEL t above thresholds vs. Bonferroni
- combo sleeve trades (N4R_S2reg/ext): CONF sample, week-clustered t of trade net
py -X utf8 data/derived/analysis/core_swing_20261208/code/critic/checks_ema.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as C  # noqa: E402

RES = C.RESULTS
OUT = os.path.join(RES, "verify")


def clustered(df, val="net", key="entry_fill"):
    """mean, naive t, week-clustered t (sum by entry ISO week, t over weeks of mean-per-trade contribution)."""
    if len(df) < 3:
        return {"n": int(len(df))}
    x = df[val].to_numpy()
    wk = pd.DatetimeIndex(df[key]).tz_convert(C.ET).tz_localize(None).to_period("W")
    g = pd.Series(x).groupby(np.asarray(wk.astype(str))).agg(["sum", "count"])
    # cluster-robust SE of the mean
    m = x.mean()
    resid = pd.Series(x - m).groupby(np.asarray(wk.astype(str))).sum().to_numpy()
    G = len(resid)
    se_cl = np.sqrt(G / max(G - 1, 1) * (resid ** 2).sum()) / len(x)
    return {"n": int(len(x)), "weeks": int(G), "mean": float(m), "median": float(np.median(x)),
            "t_naive": float(m / (x.std(ddof=1) / np.sqrt(len(x)))), "t_week_clustered": float(m / se_cl) if se_cl > 0 else None}


def win(df, name, col="entry_fill"):
    a, b = C.WINDOWS[name]
    d = pd.DatetimeIndex(df[col]).tz_convert(C.ET).tz_localize(None).normalize()
    return df[(d >= pd.Timestamp(a)) & (d <= pd.Timestamp(b))]


def main():
    out = {}
    t = pd.read_parquet(os.path.join(RES, "ema40", "trades_shortlist.parquet"))
    users = ["reg_L60_F10S25_B_d0.005_sNone_mhNone_X0", "reg_L60_F10S25_B_d0.005_sNone_mhNone_X1",
             "ext_L60_F10S25_B_d0.005_sNone_mhNone_X0", "ext_L60_F10S25_B_d0.005_sNone_mhNone_X1"]
    ur = {}
    for cid in users:
        d = t[t.config_id == cid]
        rec = {}
        for w in ("SEL", "CONF", "Q", "Y26", "OCTNOV", "REB"):
            rec[w] = clustered(win(d, w))
        conf = win(d, "CONF")
        dd = pd.DatetimeIndex(conf["entry_fill"]).tz_convert(C.ET).tz_localize(None).normalize()
        rec["CONF_sep_to_oct04"] = clustered(conf[dd < pd.Timestamp("2026-10-05")])
        rec["CONF_ex_OCTNOV"] = clustered(conf[(dd < pd.Timestamp("2026-10-05")) | (dd > pd.Timestamp("2026-11-20"))])
        sig_asleep = ~C.awake(pd.DatetimeIndex(d["entry_sig"]))
        ex_asleep = ~C.awake(pd.DatetimeIndex(d["exit_sig"].dropna()))
        rec["entry_signal_while_asleep_share"] = float(sig_asleep.mean())
        rec["exit_signal_while_asleep_share"] = float(ex_asleep.mean())
        rec["entry_fill_ext_share"] = float(d["entry_ext"].mean())
        rec["entry_delayed_share"] = float(d["delayed"].mean())
        if d["delayed"].any():
            lag = (pd.DatetimeIndex(d["entry_fill"]) - pd.DatetimeIndex(d["entry_sig"])).total_seconds() / 3600
            rec["entry_lag_hours_median_when_delayed"] = float(np.median(lag[d["delayed"].to_numpy()]))
        ur[cid] = rec
    out["user_rule_trade_stats"] = ur

    # multiple testing on the grid (U_T, SEL)
    g = pd.read_parquet(os.path.join(RES, "ema40", "grid.parquet"))
    gs = g[(g.universe == "U_T") & (g.window == "SEL") & (g.n >= 60)]
    # distinct trade sets: dedupe by (n, mean, median)
    gs = gs.drop_duplicates(subset=["n", "mean", "median"])
    M = len(gs)
    bonf_t = float(stats.norm.ppf(1 - 0.05 / M))
    gc = g[(g.universe == "U_T") & (g.window == "CONF")].set_index("config_id")
    out["grid_multiple_testing_U_T_SEL"] = {
        "distinct_configs_n_ge_60": int(M),
        "bonferroni_t_5pct_one_sided": bonf_t,
        "max_sel_t": float(gs.t.max()),
        "count_sel_t_ge_2": int((gs.t >= 2).sum()),
        "count_sel_t_ge_bonf": int((gs.t >= bonf_t).sum()),
        "share_sel_t_ge_2": float((gs.t >= 2).mean()),
    }
    # among configs with SEL t >= 2, CONF mean distribution
    top = gs[gs.t >= 2]
    cm = gc.reindex(top.config_id)["mean"].dropna()
    out["grid_multiple_testing_U_T_SEL"]["conf_mean_of_sel_t_ge_2"] = {
        "n": int(len(cm)), "share_positive": float((cm > 0).mean()), "median": float(cm.median())}

    # combo sleeve trades
    cs = {}
    for nm in ("N4R_S2reg", "N4R_S2ext"):
        p = os.path.join(RES, "combo", f"trades_{nm}.csv")
        d = pd.read_csv(p)
        cols = list(d.columns)
        tcol = "entry_fill" if "entry_fill" in cols else cols[1]
        d[tcol] = pd.to_datetime(d[tcol], utc=True)
        netcol = "net" if "net" in cols else None
        if netcol is None:
            cs[nm] = {"columns": cols}
            continue
        cs[nm] = {w: clustered(win(d, w, tcol), "net", tcol) for w in ("SEL", "CONF", "Q", "Y26")}
        cs[nm]["columns"] = cols
    out["combo_sleeve_trades"] = cs
    with open(os.path.join(OUT, "critic_ema_checks.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float)[:9000])


if __name__ == "__main__":
    main()
