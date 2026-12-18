"""BRIEF §6 같은지 확인 (가): 새 엔진 + 3세대 Alpaca 5분봉 캐시 → U51 상위 3이 3세대 결과와 같은가.
실행: py parity_alpaca.py → ../results/main/parity_alpaca.json"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E  # noqa: E402

A2 = os.path.join(E.F, "accel2", "results", "indep")
CASES = {2026: ("sip5m", "picks_2026.csv", "2026-05-08", "2026-12-16"),
         2025: ("sip5m_2025", "picks_2025.csv", "2025-03-10", "2025-12-30")}


def main():
    st = E.symbols_table()
    u51 = sorted(st.loc[st.semi51, "symbol"])
    out = {}
    for y, (folder, ref, a, b) in CASES.items():
        panel = E.from_alpaca5m(os.path.join(E.CACHE, folder), u51 + ["SPY"], E.HALF)
        rows_ = np.array([i for i, t in enumerate(panel.T) if t in set(u51)])
        rows, picks = E.run(panel, lambda i: rows_, kmax=3)
        new = picks[(picks.entry_date >= a) & (picks.entry_date <= b)]
        old = pd.read_csv(os.path.join(A2, ref))
        old = old[(old.entry_date >= a) & (old.entry_date <= b)]
        ns = new.groupby("entry_date")["ticker"].apply(lambda s: tuple(s))
        os_ = old.sort_values(["entry_date", "rank"]).groupby("entry_date")["ticker"].apply(lambda s: tuple(s))
        common = ns.index.intersection(os_.index)
        diff = [d for d in common if ns[d] != os_[d]]
        m = new.merge(old, on=["entry_date", "rank"], suffixes=("_n", "_o"))
        m = m[m.ticker_n == m.ticker_o]
        dret = (m.ret_n - m.ret_o).abs()
        ds2 = (m.S2_n - m.S2_o).abs()
        out[str(y)] = {"days_new": len(ns), "days_ref": len(os_), "common": len(common), "pick_mismatch_days": len(diff),
                       "mismatch_rate": round(len(diff) / max(len(common), 1), 4), "mismatch_dates": diff[:20],
                       "max_abs_ret_diff": float(dret.max()), "max_abs_S2_diff": float(ds2.max()),
                       "only_new": sorted(set(ns.index) - set(os_.index))[:10], "only_ref": sorted(set(os_.index) - set(ns.index))[:10]}
        print(y, json.dumps(out[str(y)], ensure_ascii=False))
    os.makedirs(E.OUT, exist_ok=True)
    json.dump(out, open(os.path.join(E.OUT, "parity_alpaca.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
