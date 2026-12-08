"""Stream V: assemble results/verify/summary.json from the verify outputs plus a few extra computed checks
(<= $2B contribution inside S1, 25bp/hold-Nov margins, KST clock time of each entry open)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v_sim as S  # noqa: E402

STUDY = HERE.parents[1]
OUT = STUDY / "results" / "verify"


def main():
    scr = json.loads((OUT / "screen_summary.json").read_text(encoding="utf-8"))
    own = json.loads((OUT / "ownership_summary.json").read_text(encoding="utf-8"))
    sw = json.loads((OUT / "switch_recompute.json").read_text(encoding="utf-8"))
    cr = json.loads((OUT / "critique.json").read_text(encoding="utf-8"))
    met = sw["metrics"]
    H2m = lambda v, mode="dec_rebuilt", c="10bp": met[f"{v}|{mode}|{c}"]["H2"]["ret"]  # noqa: E731
    margins = {v: {"10bp": 100 * (H2m(v) - H2m("S0L")), "25bp": 100 * (H2m(v, c="25bp") - H2m("S0L", c="25bp")),
                   "0bp": 100 * (H2m(v, c="0bp") - H2m("S0L", c="0bp")),
                   "hold_nov_10bp": 100 * (H2m(v, "hold_nov") - H2m("S0L", "hold_nov"))}
               for v in ["S0", "S1", "S2", "S3", "S0o", "S1o", "S2o", "S3o"]}
    # contribution of S1 holdings with cap <= $2B (the only names S1 adds to S0) in H2, 10bp
    d, signals, trade_open, lists, M, gate = S.setup()
    desk = S.desk_plan(M)
    plans, helds = {}, {}
    for v in ("S0", "S1", "S0L"):
        plans[v], helds[v] = S.basket_plan(M, lists[v], trade_open)
    sim = S.simulate(M, gate, desk, plans["S1"], 0.001)
    days = np.asarray(M.days)
    h = (days >= S.WIN["H2"][0]) & (days <= S.WIN["H2"][1])
    i0 = np.flatnonzero(h)[0]
    contrib = pd.Series(sim["pnl"][h].sum(axis=0) / sim["close"][i0 - 1], index=M.syms)
    small = {}
    for sig in signals:
        if sig < "2026-06-30":
            continue
        for s in helds["S1"][sig]:
            cap = float(d[(d.signal_date == sig) & (d.symbol == s)].cap_usd.iloc[0])
            if cap <= 2e9:
                small.setdefault(s, []).append(sig)
    le2b = {s: {"signals": v, "H2_contribution_pp": float(100 * contrib[s])} for s, v in small.items()}
    # KST clock time of each FINVIZ entry open (09:30 ET)
    kst = {dd: pd.Timestamp(f"{dd} 09:30", tz=ZoneInfo("America/New_York")).tz_convert(ZoneInfo("Asia/Seoul")).strftime("%H:%M")
           for dd in cr["execution_entry_days"]}
    summary = {
        "stream": "V verify", "date": "2026-12-08",
        "a_screen_recompute": {
            "signals": ["2026-02-27", "2026-08-31", "2026-11-30"], "rows": scr["rows"], "unique_names": scr["unique_names"],
            "sample_why": scr["why"],
            "sources": "Alpaca SIP daily (build used Yahoo), SEC companyfacts + submissions fetched fresh, SEC 13F bulk archives",
            "numeric_max_rel_diff": {k: v["max"] for k, v in scr["numeric_rel_diff"].items()},
            "flag_mismatches": {k: v["n"] for k, v in scr["flag_mismatch"].items()},
            "filed_or_period_mismatch": len(scr["filed_mismatch"]) + scr["period_mismatch_n"],
            "country_mismatch": len(scr["country_mismatch"]), "debt_method_mismatch": len(scr["debt_method_mismatch"]),
            "ownership": {k: own[k] for k in ("rows", "upper_shares_compared", "upper_shares_rel_diff_median",
                                              "upper_shares_rel_diff_max", "denominator_rel_diff_max",
                                              "build_pass_but_upper_le_40", "build_fail_but_upper_gt_40")}},
        "b_switch_recompute": {
            "gate_mismatch_vs_test": len(sw["gate_mismatch_vs_test"]), "gate_off_sessions": sw["gate_off_sessions"],
            "basket_rows_compared": sw["basket_rows_compared"], "basket_mismatch": len(sw["basket_mismatch_vs_test"]),
            "repro_S0L_0bp_holdnov_vs_validation_ledger": sw["repro_S0L_0bp_holdnov_vs_ledger"],
            "repro_desk_only_vs_ledger_base_max_rel_err": sw["repro_desk_only_0bp_vs_ledger_base"]["max_rel_err"],
            "max_abs_diff_pp_vs_test_all_windows": sw["compare_max_abs_diff_pp"], "worst": sw["compare_worst"],
            "verify_10bp_dec_rebuilt_pct": {v: {w: round(100 * met[f"{v}|dec_rebuilt|10bp"][w]["ret"], 2) for w in ("Y26", "H1", "H2", "Q4", "OPEN")}
                                            for v in ("S0L", "S0", "S1", "S3", "S3o", "S2")},
            "H2_margin_vs_S0L_pp": margins},
        "c_critique": {
            "n_of_8_beating_S0L_H2_10bp": cr["n_variants_beating_S0L_H2_10bp"],
            "reality_check_best_of_8": cr["reality_check_best_of_8"],
            "bootstrap": {v: {k: cr["H2_decomposition"][v][k] for k in ("block5_bootstrap_P_margin_gt0", "block5_bootstrap_margin_p5_p95_pp",
                                                                          "daily_excess_t_gate_off")} for v in cr["H2_decomposition"]},
            "month_diff_pp": {v: cr["H2_decomposition"][v]["month_diff_pp"] for v in cr["H2_decomposition"]},
            "leave_one_month_out_pp": {v: cr["H2_decomposition"][v]["leave_one_month_out_margin_pp"] for v in cr["H2_decomposition"]},
            "episodes_10bp": cr["episodes_10bp"],
            "concentration": cr["concentration"],
            "S1_le2b_names_H2": le2b,
            "drop_variant_unique_top_names": json.loads((OUT / "drop_xncr.json").read_text(encoding="utf-8")),
            "exposure": cr["exposure"],
            "execution": cr["execution"], "entry_open_KST": kst,
            "roster": cr["roster"] | {"adds_missing_from_universe": len(cr["roster"]["adds_missing_from_universe"])},
            "roster_adds_intrusions_upper_bound": cr["roster_adds_intrusions_upper_bound"],
            "resim_with_2026_adds": {k: {kk: vv for kk, vv in v.items() if kk != "changed_baskets"} for k, v in cr["resim_with_2026_adds"].items()}},
        "files": ["code/verify/v_sources.py", "code/verify/v_screen.py", "code/verify/v_own.py", "code/verify/v_sim.py",
                  "code/verify/v_critique.py", "code/verify/v_drop_xncr.py", "code/verify/v_summary.py", "results/verify/screen_fieldcheck.csv",
                  "results/verify/ownership_check.csv", "results/verify/switch_compare.csv", "results/verify/execution_check.csv",
                  "results/verify/roster_adds_screen.csv", "results/verify/critique.json"]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({"margins": margins, "le2b": le2b, "kst": kst}, indent=1))


if __name__ == "__main__":
    main()
