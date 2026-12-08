"""(a) user-rule trades recomputed independently vs A3 trades_shortlist (+ bar check vs common.bars cache)
and (e) lookahead truncation. Writes results/verify/task_a.json, task_e.json, my_trades_user_rule.parquet."""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vlib as V  # noqa: E402

C = V.C
T0 = time.time()
FOCUS = ["NVDA", "MU", "DELL", "PLTR", "SNDK", "AAOI", "LITE"]
CFGS = {f"{s}_L60_F10S25_B_d0.005_sNone_mhNone_{x}": (s, x) for s in ("reg", "ext") for x in ("X0", "X1")}
A3 = os.path.join(C.RESULTS, "ema40", "trades_shortlist.parquet")


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def sessions() -> list[str]:
    M = V.load_minutes("QQQ")
    reg = V.masks(M)["reg"]
    days = sorted({V.day_str(x) for x in np.unique(M["day"][reg])})
    return [d for d in days if C.FIRST <= d <= C.END]


def ut_symbols(days):
    s = set()
    for d in days:
        s |= set(C.time_members(d))
    return sorted(s)


def bar_check(sym, sess):
    """compare my bars with the common.bars disk cache (read only)."""
    p = os.path.join(C.CACHE, f"bars40_{sess}", f"{sym}.parquet")
    if not os.path.exists(p):
        return {"cache": "missing"}
    ref = pd.read_parquet(p)
    M = V.load_minutes(sym)
    B = V.build_bars(M, sess)
    rs = pd.DatetimeIndex(ref.index).tz_convert("UTC").as_unit("ns").asi8
    re_ = pd.DatetimeIndex(ref["end"]).tz_convert("UTC").as_unit("ns").asi8
    out = {"n_mine": int(len(B["start"])), "n_ref": int(len(rs))}
    common_start = np.intersect1d(B["start"], rs)
    out["only_mine"] = int(len(np.setdiff1d(B["start"], rs)))
    out["only_ref"] = int(len(np.setdiff1d(rs, B["start"])))
    im = np.searchsorted(B["start"], common_start)
    ir = np.searchsorted(rs, common_start)
    for f, g in (("o", "Open"), ("h", "High"), ("l", "Low"), ("c", "Close"), ("v", "Volume")):
        out[f"max_abs_diff_{g}"] = float(np.nanmax(np.abs(B[f][im] - ref[g].to_numpy(float)[ir]))) if len(im) else None
    dend = (B["end"][im] - re_[ir]) // V.NS_MIN
    out["end_mismatch"] = int((dend != 0).sum())
    if (dend != 0).any():
        bad = np.flatnonzero(dend != 0)[:5]
        out["end_mismatch_examples"] = [
            {"start_et": str(V.ns_to_et([common_start[b]]).iloc[0]), "end_mine_minus_ref_min": int(dend[b])}
            for b in bad]
    return out


def compare(mine: pd.DataFrame, ref: pd.DataFrame) -> dict:
    """match on (symbol, entry_fill)."""
    a = mine.copy()
    b = ref.copy()
    a["k_in"] = a["entry_fill"].astype(np.int64)
    b["k_in"] = pd.DatetimeIndex(b["entry_fill"]).tz_convert("UTC").as_unit("ns").asi8
    b["k_out"] = pd.DatetimeIndex(b["exit_fill"]).tz_convert("UTC").as_unit("ns").asi8
    m = a.merge(b, on=["symbol", "k_in"], how="outer", suffixes=("_m", "_r"), indicator=True)
    both = m[m["_merge"] == "both"]
    res = {"n_mine": int(len(a)), "n_ref": int(len(b)), "matched_entry": int(len(both)),
           "only_mine": int((m["_merge"] == "left_only").sum()), "only_ref": int((m["_merge"] == "right_only").sum())}
    if len(both):
        same_exit = both["exit_fill_m"].astype(np.int64).to_numpy() == both["k_out"].to_numpy()
        res["exit_fill_mismatch"] = int((~same_exit).sum())
        res["reason_mismatch"] = int((both["reason_m"] != both["reason_r"]).sum())
        res["max_abs_entry_px"] = float(np.abs(both["entry_px_m"] - both["entry_px_r"]).max())
        res["max_abs_exit_px"] = float(np.abs(both["exit_px_m"] - both["exit_px_r"]).max())
        res["max_abs_net"] = float(np.abs(both["net_m"] - both["net_r"]).max())
        res["delayed_mismatch"] = int((both["delayed_m"].astype(bool) != both["delayed_r"].astype(bool)).sum())
        res["bars_held_mismatch"] = int((both["bars_held_m"].astype(int) != both["bars_held_r"].astype(int)).sum())
        res["fully_identical"] = int((same_exit & (both["reason_m"] == both["reason_r"]).to_numpy()
                                      & (np.abs(both["net_m"] - both["net_r"]) < 1e-9).to_numpy()).sum())
    ex = m[m["_merge"] != "both"].head(8).rename(columns={"_merge": "mg"})
    res["unmatched_examples"] = [
        {"symbol": r.symbol, "side": str(r.mg), "entry_fill_et": str(V.ns_to_et([r.k_in]).iloc[0])} for r in ex.itertuples()]
    return res


def as_ref(df):
    r = df.copy()
    r["entry_fill"] = V.ns_to_et(r["entry_fill"].to_numpy()).to_numpy()
    r["exit_fill"] = V.ns_to_et(r["exit_fill"].to_numpy()).to_numpy()
    return r


def run_all(syms, halfday=False, minutes=None):
    out = {}
    for cid, (sess, exe) in CFGS.items():
        rows = []
        for s in syms:
            M = minutes[s] if minutes else V.load_minutes(s)
            if M is None or len(M["ts"]) == 0:
                continue
            B = V.build_bars(M, sess, halfday=halfday)
            if len(B["end"]) < 3:
                continue
            rows += V.run_rule(s, M, B, exe=exe, sess=sess, member=V.time_member, halfday=halfday)
        out[cid] = V.trades_frame(rows)
    return out


def main():
    os.makedirs(V.OUT, exist_ok=True)
    days = sessions()
    syms = ut_symbols(days)
    log("sessions", len(days), "U_T symbols", len(syms))
    ref_all = pd.read_parquet(A3)
    ref_all = ref_all[ref_all["config_id"].isin(CFGS)]
    res = {"sessions": len(days), "u_t_symbols": len(syms), "focus": FOCUS, "configs": list(CFGS)}
    # bars
    res["bar_check"] = {f"{s}_{sess}": bar_check(s, sess) for s in FOCUS for sess in ("reg", "ext")}
    dups = {s: V.load_minutes(s)["n_dup"] for s in FOCUS}
    res["minute_duplicates_across_parts"] = dups
    log("bars checked")
    mine = run_all(syms)
    allm = pd.concat([df.assign(config_id=c) for c, df in mine.items()], ignore_index=True)
    allm.to_parquet(os.path.join(V.OUT, "my_trades_user_rule.parquet"))
    res["focus_compare"], res["all_compare"] = {}, {}
    for cid in CFGS:
        ref = ref_all[ref_all["config_id"] == cid]
        mf = mine[cid][mine[cid]["symbol"].isin(FOCUS)]
        rf = ref[ref["symbol"].isin(FOCUS)]
        res["focus_compare"][cid] = compare(mf, rf)
        res["focus_compare"][cid]["per_symbol_n_mine"] = mf.groupby("symbol").size().to_dict()
        res["all_compare"][cid] = compare(mine[cid], ref)
        # window stats like A3 (mean net per trade by entry-signal day window)
        st = {}
        d = V.ns_to_et(mine[cid]["entry_fill"].to_numpy()).dt.strftime("%Y-%m-%d").to_numpy()
        for w in ("SEL", "CONF", "Q", "Y26", "JUL", "OCTNOV", "REB"):
            a, b = C.WINDOWS[w]
            k = (d >= a) & (d <= b)
            st[w] = {"n": int(k.sum()), "mean_net_pct": round(float(mine[cid]["net"][k].mean()) * 100, 3) if k.any() else None}
        res["all_compare"][cid]["my_window_stats"] = st
        log(cid, res["all_compare"][cid]["n_mine"], res["all_compare"][cid]["n_ref"])
    # MU membership
    res["MU_time_member_days"] = int(sum("MU" in C.time_members(d) for d in days))
    # half-day sensitivity: rebuild reg bars ending 13:00 on 2026-11-27
    hd = run_all(syms, halfday=True)
    res["halfday_fix"] = {}
    for cid in CFGS:
        cmp_ = compare(hd[cid], as_ref(mine[cid]))
        d = V.ns_to_et(hd[cid]["entry_fill"].to_numpy()).dt.strftime("%Y-%m-%d").to_numpy()
        cmp_["window_mean_net_pct_halfday_fixed"] = {
            w: round(float(hd[cid]["net"][(d >= C.WINDOWS[w][0]) & (d <= C.WINDOWS[w][1])].mean() * 100), 3)
            for w in ("SEL", "CONF", "Q", "Y26", "OCTNOV", "REB")}
        res["halfday_fix"][cid] = cmp_
    with open(os.path.join(V.OUT, "task_a.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    log("done")


if __name__ == "__main__":
    main()
