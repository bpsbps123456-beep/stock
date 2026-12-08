"""(f, found while doing d) SNDK minute data stitch: parts before 2026-10-29 are unadjusted for the 8:1 split.
- price check of every book (TIME US) symbol: last regular 1-min close vs desk daily Close;
- split-like jumps (>80% in one minute) across all 442 minute files;
- user-rule trades (4 configs, U_T) recomputed with SNDK pre-10-29 prices /8; differences vs unfixed;
- A3 shortlist trades of SNDK that span the stitch or start in the EMA-distorted weeks after it."""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vlib as V  # noqa: E402
import task_a as TA  # noqa: E402
import task_c as TC  # noqa: E402

C = V.C
WINS = ("SEL", "CONF", "Q", "Y26", "JUL", "OCTNOV", "REB")


def win_stats(df):
    d = V.ns_to_et(df["entry_fill"].to_numpy()).dt.strftime("%Y-%m-%d").to_numpy()
    out = {}
    for w in WINS:
        a, b = C.WINDOWS[w]
        k = (d >= a) & (d <= b)
        out[w] = {"n": int(k.sum()), "mean_net_pct": round(float(df["net"][k].mean() * 100), 3) if k.any() else None}
    return out


def main():
    res = {}
    book = TC.load("a1")
    syms = sorted({book.ticker[k] for k in book.keys})
    bad = {}
    for s in syms:
        M = V.load_minutes(s)
        if M is None:
            continue
        reg = V.masks(M)["reg"]
        d, c = M["day"][reg], M["c"][reg]
        last = np.r_[d[1:] != d[:-1], True]
        ser = pd.Series(c[last], index=[V.day_str(x) for x in d[last]])
        ser = ser[ser.index >= C.FIRST]
        r = (ser / book.cls[s].reindex(ser.index)).dropna()
        off = r[(r - 1).abs() > 0.02]
        if len(off):
            bad[s] = {"days_off_2pct": int(len(off)), "of": int(len(r)), "ratio_min": round(float(r.min()), 4),
                      "ratio_max": round(float(r.max()), 4), "first": off.index[0], "last": off.index[-1]}
    res["minute_vs_daily_close_book_symbols"] = {"checked": len(syms), "off_by_more_than_2pct": bad}
    # split-like jumps in every minute file
    jumps = []
    allsyms = set()
    for p in C.PARTS:
        allsyms |= {os.path.basename(f)[:-8] for f in glob.glob(os.path.join(C.ALP, p, "*.parquet"))}
    for s in sorted(allsyms):
        M = V.load_minutes(s)
        if M is None or len(M["c"]) < 2:
            continue
        r = np.abs(np.log(M["c"][1:] / M["c"][:-1]))
        for k in np.flatnonzero(r > np.log(1.8))[:3]:
            jumps.append({"symbol": s, "from_et": str(V.ns_to_et([M["ts"][k]]).iloc[0]),
                          "to_et": str(V.ns_to_et([M["ts"][k + 1]]).iloc[0]),
                          "px": [round(float(M["c"][k]), 3), round(float(M["c"][k + 1]), 3)]})
        if V.load_minutes.cache_info().currsize > 200:
            V.load_minutes.cache_clear()
    days = TA.sessions()
    ut = TA.ut_symbols(days)
    res["split_like_jumps_all_files"] = {"files": len(allsyms), "jumps": jumps,
                                         "in_U_T": sorted({j["symbol"] for j in jumps} & set(ut))}
    # user-rule trades with the SNDK fix
    base = pd.read_parquet(os.path.join(V.OUT, "my_trades_user_rule.parquet"))
    fixed_rows = []
    res["user_rule_sndk_fix"] = {}
    M = V.load_minutes("SNDK", True)
    for cid, (sess, exe) in TA.CFGS.items():
        B = V.build_bars(M, sess)
        tr = V.trades_frame(V.run_rule("SNDK", M, B, exe=exe, sess=sess, member=V.time_member))
        b0 = base[(base["config_id"] == cid) & (base["symbol"] == "SNDK")]
        new_all = pd.concat([base[(base["config_id"] == cid) & (base["symbol"] != "SNDK")].drop(columns="config_id"),
                             tr], ignore_index=True)
        fixed_rows.append(new_all.assign(config_id=cid))
        k_old = set(b0["entry_fill"].astype(np.int64))
        k_new = set(tr["entry_fill"].astype(np.int64))
        cut = V.et_naive_to_utc("2026-10-29", 0)
        same_before = (sorted(x for x in k_old if x < cut) == sorted(x for x in k_new if x < cut))
        res["user_rule_sndk_fix"][cid] = {
            "sndk_trades_unfixed": int(len(b0)), "sndk_trades_fixed": int(len(tr)),
            "entries_before_10_29_identical": bool(same_before),
            "unfixed_after_10_28": [{"entry": str(V.ns_to_et([r.entry_fill]).iloc[0]), "exit": str(V.ns_to_et([r.exit_fill]).iloc[0]),
                                     "net_pct": round(r.net * 100, 2)} for r in b0.itertuples() if r.exit_fill >= cut],
            "fixed_after_10_28": [{"entry": str(V.ns_to_et([r.entry_fill]).iloc[0]), "exit": str(V.ns_to_et([r.exit_fill]).iloc[0]),
                                   "net_pct": round(r.net * 100, 2)} for r in tr.itertuples() if r.exit_fill >= cut],
            "U_T_window_stats_unfixed": win_stats(base[base["config_id"] == cid]),
            "U_T_window_stats_fixed": win_stats(new_all)}
    pd.concat(fixed_rows, ignore_index=True).to_parquet(os.path.join(V.OUT, "my_trades_user_rule_sndkfix.parquet"))
    # A3 shortlist SNDK trades touching the stitch / distorted period
    t = pd.read_parquet(os.path.join(C.RESULTS, "ema40", "trades_shortlist.parquet"))
    s = t[t["symbol"] == "SNDK"]
    ef = pd.DatetimeIndex(s["entry_fill"])
    xf = pd.DatetimeIndex(s["exit_fill"])
    b = pd.Timestamp("2026-10-29", tz=C.ET)
    span = s[(ef < b) & (xf >= b)]
    after = s[(ef >= b) & (ef < pd.Timestamp("2026-12-01", tz=C.ET))]
    res["a3_shortlist_sndk"] = {"configs": int(t["config_id"].nunique()), "sndk_trades": int(len(s)),
                                "spanning_stitch": int(len(span)),
                                "spanning_examples": span[["config_id", "entry_fill", "exit_fill", "net"]].head(5).astype(str).to_dict("records"),
                                "entries_10_29_to_11_30": int(len(after)),
                                "entries_10_29_to_11_30_mean_net_pct": round(float(after["net"].mean() * 100), 3) if len(after) else None,
                                "shortlist_total_trades_10_29_to_11_30": int(((pd.DatetimeIndex(t["entry_fill"]) >= b)
                                                                              & (pd.DatetimeIndex(t["entry_fill"]) < pd.Timestamp("2026-12-01", tz=C.ET))).sum())}
    with open(os.path.join(V.OUT, "task_f.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
