"""(b) timezone / awake handling around the 2026-11-01 DST change and the 2026-11-27 half day."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vlib as V  # noqa: E402

C = V.C
A3 = os.path.join(C.RESULTS, "ema40", "trades_shortlist.parquet")


def awake_window(day: str) -> list[str]:
    """ET minutes in 04:00-20:00 that are awake (KST 08-24) on that ET day, as ranges."""
    out, start = [], None
    prev = None
    for m in range(240, 1200):
        u = V.et_naive_to_utc(day, m)
        ok = bool(V.kst_hour(np.array([u]))[0] >= 8)
        if ok and start is None:
            start = m
        if not ok and start is not None:
            out.append(f"{start // 60:02d}:{start % 60:02d}-{m // 60:02d}:{m % 60:02d}")
            start = None
        prev = m
    if start is not None:
        out.append(f"{start // 60:02d}:{start % 60:02d}-{(prev + 1) // 60:02d}:{(prev + 1) % 60:02d}")
    return out


def main():
    res = {}
    # 1) my clock vs zoneinfo (common.awake / pandas ET index) on every minute of QQQ and NVDA
    for sym in ("QQQ", "NVDA"):
        M = V.load_minutes(sym)
        idx = pd.DatetimeIndex(pd.to_datetime(M["ts"], unit="ns", utc=True)).tz_convert(C.ET)
        mod_zi = np.asarray(idx.hour * 60 + idx.minute)
        aw_zi = C.awake(idx)
        aw_me = M["kst_h"] >= 8
        res[f"clock_{sym}"] = {"minutes": int(len(idx)), "et_minute_of_day_mismatch": int((mod_zi != M["mod"]).sum()),
                               "awake_mismatch_vs_common.awake": int((aw_zi != aw_me).sum())}
    # 2) awake windows (ET) on both sides of the DST change and on the half day
    res["awake_windows_et"] = {d: awake_window(d) for d in ("2026-10-29", "2026-10-30", "2026-11-02", "2026-11-03",
                                                              "2026-11-27")}
    # 3) A3 X1 fills: all awake, all inside 04:00-20:00, time-of-day distribution before/after DST end
    t = pd.read_parquet(A3)
    x1 = t[t["config_id"].str.endswith("_X1")]
    chk = {}
    for col in ("entry_fill", "exit_fill"):
        u = pd.DatetimeIndex(x1[col]).tz_convert("UTC").as_unit("ns").asi8
        et = u + V.et_offset_ns(u)
        mod = (et % V.NS_DAY) // V.NS_MIN
        nonmtm = (x1["reason"] != "mtm").to_numpy() if col == "exit_fill" else np.ones(len(x1), bool)
        aw = V.kst_hour(u) >= 8
        chk[col] = {"n": int(nonmtm.sum()), "not_awake": int((~aw & nonmtm).sum()),
                    "not_awake_by_reason": x1.loc[~aw & nonmtm, "reason"].value_counts().to_dict(),
                    "outside_0400_2000": int((((mod < 240) | (mod >= 1200)) & nonmtm).sum())}
        days = (et // V.NS_DAY)
        pre = days < pd.Timestamp("2026-11-01").value // V.NS_DAY
        reg = (mod >= 570) & (mod < 960)
        for lab, k in (("before_11_01", pre & nonmtm), ("after_11_01", ~pre & nonmtm)):
            if k.any():
                chk[col][lab] = {"n": int(k.sum()), "regular_hours_fills": int((k & reg).sum()),
                                 "latest_regular_fill_et": (lambda z: f"{z // 60:02d}:{z % 60:02d}")(int(mod[k & reg].max()))
                                 if (k & reg).any() else None}
    res["a3_x1_fill_checks_all_shortlist_configs"] = chk
    # 4) trades spanning the DST weekend (entry before 11/01, exit after) for the user rule
    ur = t[t["config_id"].str.contains("L60_F10S25_B_d0.005_sNone_mhNone")]
    span = ur[(pd.DatetimeIndex(ur["entry_fill"]) < pd.Timestamp("2026-11-01", tz=C.ET))
              & (pd.DatetimeIndex(ur["exit_fill"]) >= pd.Timestamp("2026-11-01", tz=C.ET))]
    res["user_rule_trades_spanning_dst_end"] = int(len(span))
    # 5) half day 2026-11-27: minutes 13:00-16:00 labelled regular by the clock rule
    hd = {}
    for sym in ("QQQ", "NVDA", "SNDK", "DELL"):
        M = V.load_minutes(sym)
        dd = pd.Timestamp("2026-11-27").value // V.NS_DAY
        k = M["day"] == dd
        mod = M["mod"][k]
        hd[sym] = {"last_minute_et": f"{mod.max() // 60:02d}:{mod.max() % 60:02d}",
                   "minutes_13_00_to_15_59": int(((mod >= 780) & (mod < 960)).sum()),
                   "vol_per_min_regular_0930_1259": float(M["v"][k][(mod >= 570) & (mod < 779)].mean()),
                   "vol_per_min_1301_1559": float(M["v"][k][(mod >= 781) & (mod < 960)].mean())}
    res["halfday_2026_11_27"] = hd
    # reg bars on 11/27 under the clock rule (common) vs exchange hours
    M = V.load_minutes("NVDA")
    B = V.build_bars(M, "reg")
    Bf = V.build_bars(M, "reg", halfday=True)
    dd = pd.Timestamp("2026-11-27").value // V.NS_DAY
    res["halfday_reg_bars_NVDA"] = {"clock_rule": int((B["day"] == dd).sum()), "exchange_hours": int((Bf["day"] == dd).sum())}
    # shortlist trades that filled 13:00-16:00 on 11/27 (charged regular-hours cost 0.10% instead of 0.25%)
    n_ah = {}
    for col, ext_col in (("entry_fill", "entry_ext"), ("exit_fill", "exit_ext")):
        f = pd.DatetimeIndex(t[col]).tz_convert(C.ET)
        m = (f.normalize() == pd.Timestamp("2026-11-27", tz=C.ET)) & (f.hour * 60 + f.minute >= 780) & (f.hour < 16)
        n_ah[col] = {"fills": int(m.sum()), "charged_regular_cost": int((m & ~t[ext_col].to_numpy(bool)).sum()),
                     "configs": sorted(t.loc[m, "config_id"].unique().tolist())[:10]}
    res["shortlist_fills_in_1127_afterhours"] = n_ah
    # 6) other early closes inside the data: days where QQQ per-minute volume 13:01-15:59 < 20% of 09:30-12:59
    M = V.load_minutes("QQQ")
    sus = []
    for d in np.unique(M["day"]):
        k = M["day"] == d
        mod, v = M["mod"][k], M["v"][k]
        a = v[(mod >= 570) & (mod < 779)]
        b = v[(mod >= 781) & (mod < 960)]
        if len(a) and len(b) and b.mean() < 0.2 * a.mean():
            sus.append(V.day_str(d))
    res["detected_early_close_days"] = sus
    with open(os.path.join(V.OUT, "task_b.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
