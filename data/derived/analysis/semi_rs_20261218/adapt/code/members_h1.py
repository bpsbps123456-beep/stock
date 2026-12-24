"""2026년 1~6월 결정일의 나스닥 상위 100 멤버와 가속 순위(9세대 갈아타기 연구의 준비 구간 입력).
exit/code/members.py와 같은 정의(5세대 엔진). 출력 ../results/members_h1.json {결정일: {entry, members[100], ranking[10]}}. 실행: py members_h1.py
"""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(F, "wide", "code"))
import engine as E  # noqa: E402

FIRST, LAST = "2025-12-31", "2026-06-29"


def main():
    st = E.symbols_table()
    nas = st.loc[st.src.isin(["nasdaq_active", "nasdaq_inactive"]), "symbol"].astype(str).tolist()
    d = pd.read_parquet(os.path.join(E.CACHE, "alp1d_wide_raw.parquet"), columns=["symbol", "date", "Volume", "VWAP", "Close"])
    d = d[(d.date >= "2025-11-25") & (d.date <= "2026-07-05") & d.symbol.isin(nas)]
    d["dv"] = d.Volume * d.VWAP.fillna(d.Close)
    med = d.pivot(index="date", columns="symbol", values="dv").fillna(0).rolling(20, min_periods=1).median()
    rk = med[med.index >= FIRST].rank(axis=1, ascending=False, method="min").min()
    panel = E.from_yahoo(sorted(rk.index[rk <= 400]) + ["SPY", "QQQ", "SOXX"])
    fns, _ = E.member_fns(panel)
    picks = pd.read_csv(os.path.join(F, "wide", "results", "main", "picks_N100.csv"))
    out = {}
    for i, day in enumerate(panel.days):
        t = str(day)
        if not (FIRST <= t <= LAST):
            continue
        mem = sorted(panel.T[a] for a in fns["N100"](i))
        p = picks[picks.decision_date == t].sort_values("rank")
        assert len(mem) == 100 and len(p) == 10 and set(p.ticker) <= set(mem), (t, len(mem), len(p))
        out[t] = {"entry": p.entry_date.iloc[0], "members": mem, "ranking": p.ticker.tolist(), "src": "engine"}
    json.dump(out, open(os.path.join(os.path.dirname(HERE), "results", "members_h1.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(len(out), min(out), max(out), "합집합", len({m for v in out.values() for m in v["members"]}))


if __name__ == "__main__":
    main()
