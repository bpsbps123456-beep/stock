"""Collect task_a..task_g outputs into results/verify/summary.json (numbers copied from the task files only)."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vlib as V  # noqa: E402


def load(name):
    with open(os.path.join(V.OUT, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)


def main():
    a, b, c, d, e, f, g = (load(f"task_{x}") for x in "abcdefg")
    ac = a["all_compare"]
    trades_total = sum(v["n_ref"] for v in ac.values())
    identical = sum(v["fully_identical"] for v in ac.values())
    cs = c["a1"]
    summary = {
        "stream": "V1 verify (independent recomputation)",
        "scope": {"u_t_symbols": a["u_t_symbols"], "sessions": a["sessions"], "user_rule_configs": a["configs"],
                  "focus_symbols": a["focus"], "grid_correction_subset_configs": g["subset_configs"]},
        "a_trade_by_trade": {"all_U_T_trades_A3": trades_total, "identical": identical,
                             "focus": {k: {x: v[x] for x in ("n_ref", "n_mine", "fully_identical")}
                                       for k, v in a["focus_compare"].items()},
                             "MU_time_member_days": a["MU_time_member_days"],
                             "bar_check": a["bar_check"],
                             "my_window_stats": {k: v["my_window_stats"] for k, v in ac.items()}},
        "b_time": b,
        "c_core": {"baseline_0bp": cs["base_0bp"], "kslot_R_N4_0bp": cs["kslot4_0bp"],
                   "baseline_10bp": cs["base_10bp"], "kslot_R_N4_10bp": cs["kslot4_10bp"],
                   "price_cache_live_vs_A1_snapshot": c["price_diff_live_vs_a1_snapshot"],
                   "live_cache_results_equal_snapshot": c["live"]["base_0bp"]["mine"] == cs["base_0bp"]["mine"]
                   and c["live"]["kslot4_0bp"]["mine"] == cs["kslot4_0bp"]["mine"]},
        "d_combo": d,
        "e_lookahead": e,
        "f_sndk_split_stitch": f,
        "g_grid_sndk_correction_nostop_subset": g,
        "h_shortlist_excluding_stitch_trade": load("task_h_shortlist_excl_span"),
        "discrepancies": [
            {"id": "SNDK_split_stitch", "severity": "material for A3 CONF/Q/OCTNOV magnitudes; not for A1/A5 headlines",
             "what": "SNDK 1-min parts before 2026-10-29 are not adjusted for the 8:1 split (ratio 8.00 to Yahoo daily close "
                     "on 207 of 234 sessions through 10-28, 1.00 from 10-29). Trades held across 10-28->10-29 book about -87%; "
                     "EMAs are distorted for weeks after.",
             "evidence": {"a3_shortlist_configs_hit": f["a3_shortlist_sndk"]["spanning_stitch"],
                          "user_rule_fix": {k: {w: (v["U_T_window_stats_unfixed"][w]["mean_net_pct"],
                                                    v["U_T_window_stats_fixed"][w]["mean_net_pct"])
                                                for w in ("CONF", "Q", "Y26", "OCTNOV")}
                                            for k, v in f["user_rule_sndk_fix"].items()},
                          "grid_nostop_share_CONF_pos": [g["share_CONF_pos_raw"], g["share_CONF_pos_fixed"]],
                          "grid_nostop_share_Q_pos": [g["share_Q_pos_raw"], g["share_Q_pos_fixed"]],
                          "grid_nostop_median_CONF_pct": [g["median_CONF_raw_pct"], g["median_CONF_fixed_pct"]],
                          "a5_selected_trades_changed": d.get("sndk_split_fixed", {}).get("selected_changed_vs_unfixed")}},
            {"id": "half_day_2026_11_27_and_2025_12_24", "severity": "negligible",
             "what": "common.minute labels 13:00-15:59 ET after-hours prints as regular on early-close days; reg 40-min bars "
                     "get 4 extra bars (NVDA 10 vs 6), 29 entry + 3 exit fills in the A3 shortlist were charged 0.10% instead "
                     "of 0.25%, and A5's session close is 16:00 instead of 13:00.",
             "evidence": {k: {"changed_entries": v["only_ref"], "exit_changes": v["exit_fill_mismatch"],
                              "window_mean_net_pct_fixed": v["window_mean_net_pct_halfday_fixed"]}
                          for k, v in a["halfday_fix"].items()}},
            {"id": "bar_end_rule", "severity": "none",
             "what": "common.bars sets the last bar's end to last printed minute+1 (mine: session clock close). Differs on "
                     "illiquid evening bars and early-close days; no trade changed (all 1,617 user-rule trades identical)."},
            {"id": "A5_sizing_and_marks", "severity": "none",
             "what": "my simpler account (sizing at last daily mark, exchange close on 11/27) vs A5 (intraday mark): "
                     "Y26 60.02 vs 60.04, Q -13.58 vs -13.57, max daily close gap 0.09%."},
            {"id": "my_first_daily_mark_version", "severity": "my bug, fixed",
             "what": "marking sleeve positions with Yahoo daily prices mixed split-adjusted daily prices with unadjusted "
                     "SNDK minute entries (Y26 59.6 and sleeve contribution -1.0%p instead of -3.4%p); minute marks fixed it."},
        ],
        "not_checked": ["A3 stop/maxhold configs (9,600 of 12,800 U_T configs) for the SNDK stitch",
                        "A3 U_B/U_AI/U_R12 universes, rolling-forward and placebo results after the SNDK fix",
                        "A5 placebo draws (P1/P2) that may sample SNDK across the stitch",
                        "HON (6/26->6/29 462->233) and QURE jumps are outside U_T; not verified as real or artifact"],
    }
    with open(os.path.join(V.OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=str)
    print("ok", trades_total, identical)


if __name__ == "__main__":
    main()
