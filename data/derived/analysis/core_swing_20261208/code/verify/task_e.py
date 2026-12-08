"""(e) lookahead: minutes after 2026-10-01 (ET) removed, bars/EMAs rebuilt, user-rule trades recomputed for
NVDA and SNDK in the 4 configs. Every trade that is closed before the cut, and every entry before the cut, must be
identical to the full-data run."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vlib as V  # noqa: E402
import task_a as TA  # noqa: E402

CUT = "2026-10-01"
SYMS = ("NVDA", "SNDK")


def key(df):
    return [(int(r.entry_fill), int(r.exit_fill), r.reason, round(float(r.entry_px), 6), round(float(r.exit_px), 6))
            for r in df.itertuples()]


def main():
    cut_ns = V.et_naive_to_utc("2026-10-02", 0)
    res = {"cut_last_day_kept": CUT, "symbols": list(SYMS), "configs": {}}
    for cid, (sess, exe) in TA.CFGS.items():
        r = {}
        for s in SYMS:
            Mf = V.load_minutes(s)
            Mt = V.truncate(Mf, CUT)
            full = V.trades_frame(V.run_rule(s, Mf, V.build_bars(Mf, sess), exe=exe, sess=sess, member=V.time_member))
            trunc = V.trades_frame(V.run_rule(s, Mt, V.build_bars(Mt, sess), exe=exe, sess=sess, member=V.time_member))
            f_closed = full[(full["exit_fill"] < cut_ns) & (full["reason"] != "mtm")]
            t_closed = trunc[(trunc["exit_fill"] < cut_ns) & (trunc["reason"] != "mtm")]
            f_ent = sorted(int(x) for x in full["entry_fill"] if x < cut_ns)
            t_ent = sorted(int(x) for x in trunc["entry_fill"] if x < cut_ns)
            r[s] = {"closed_before_cut_full": int(len(f_closed)), "closed_before_cut_trunc": int(len(t_closed)),
                    "closed_identical": key(f_closed) == key(t_closed),
                    "entries_before_cut_identical": f_ent == t_ent, "entries_before_cut": len(f_ent),
                    "open_at_cut_in_trunc_mtm": int((trunc["reason"] == "mtm").sum()),
                    "trades_after_cut_full": int((full["entry_fill"] >= cut_ns).sum())}
        res["configs"][cid] = r
    res["all_identical"] = all(v["closed_identical"] and v["entries_before_cut_identical"]
                               for c in res["configs"].values() for v in c.values())
    with open(os.path.join(V.OUT, "task_e.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
