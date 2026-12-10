"""verify2_fills.py 결과의 세부 집계(요청 없음): 목표 체결의 두께·시각, 진입 호가 나이, 기한 bid 차이, H2 합성.
결과: ../verify/verify2_fills_detail.json
사용: py verify2_fills_detail.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import finalists as F
from verify2_fills import CONFIGS

V = Path(__file__).resolve().parent.parent / "verify"


def main():
    t = pd.read_csv(V / "verify2_fills_trades.csv")
    s = json.load(open(V / "verify2_fills.json", encoding="utf-8"))["results"]
    out = {}
    for cfg, g in t.groupby("cfg"):
        r = {}
        for part, h in g.groupby("part"):
            tp = h[h.kind_q == 1]
            same_min = (tp.exit_bar_q == tp.exit_bar_print).mean() if len(tp) else np.nan
            r[part] = {
                "n": int(len(h)),
                "tp_fills_quote": int(len(tp)),
                "tp_fill_same_minute_as_engine": float(same_min),
                "tp_fill_later_than_engine": int((tp.exit_bar_q > tp.exit_bar_print).sum()),
                "tp_fill_via_bid": int((tp.fill_via == "bid").sum()),
                "tp_fill_print_notional_lt_2000usd": int(((tp.fill_via == "print") & (tp.fill_notional_gt < 2000)).sum()),
                "tp_fill_print_single_print_above": int(((tp.fill_via == "print") & (tp.fill_n_gt == 1)).sum()),
                "tp_fill_print_notional_median_usd": float(tp.loc[tp.fill_via == "print", "fill_notional_gt"].median()),
                "entry_quote_age_s_median": float(h.q_entry_age_s.median()),
                "entry_quote_age_s_p90": float(h.q_entry_age_s.quantile(0.9)),
                "entry_slip_vs_open_bp_mean": float(h.entry_slip.mean() * 1e4),
                "entry_half_spread_bp_median": float(h.half_spread.median() * 1e4),
                "deadline_exits": int((h.kind_q == 0).sum()),
                "deadline_bid_exits": int((h.dl_kind == "bid").sum()),
                "deadline_close_vs_bid_bp_mean": float(h.dl_close_vs_bid.mean() * 1e4) if h.dl_close_vs_bid.notna().any() else None,
                "deadline_exit_mean_ret_quote": float(h.loc[h.kind_q == 0, "ret_q"].mean()) if (h.kind_q == 0).any() else None,
                "deadline_exit_mean_ret_print_same_entries": float(h.loc[h.kind_q == 0, "ret_print"].mean()) if (h.kind_q == 0).any() else None,
                "tp_ret_quote_mean": float(tp.ret_q.mean()) if len(tp) else None,
            }
        q4 = s[cfg]["Q4_quote_seq"]
        q3 = s[cfg].get("Q3_sample", {})
        if q3:
            pop = F.sim(F.spec_from_id(CONFIGS[cfg]), lo=F.W["Q3"][0], hi=F.W["Q3"][1]).ret.to_numpy()
            adj = float(np.prod(1 + pop + q3["mean_diff"]) - 1)    # 엔진 Q3 순차 거래마다 표본 짝 차이 평균을 더함
            r["H2_quote_estimate"] = {
                "Q3_pop_print_cum": float(np.prod(1 + pop) - 1), "Q3_pop_cum_adjusted": adj, "Q4_quote_seq_cum": q4["cum"],
                "H2_cum": float((1 + adj) * (1 + q4["cum"]) - 1),
                "H2_engine_cum": float((1 + q3["pop_print_cum"]) * (1 + s[cfg]["Q4_engine_print_seq"]["cum"]) - 1)}
        out[cfg] = r
    json.dump(out, open(V / "verify2_fills_detail.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
