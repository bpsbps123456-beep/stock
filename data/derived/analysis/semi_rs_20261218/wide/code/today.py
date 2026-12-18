"""설명용(BRIEF §6 '오늘 예'): 12/17 결정분(12/18 시가 진입) 유니버스별 상위 10과 ANT·PLTR·AAOI·ALAB·CRDO 순위,
그리고 지난 결정일에 ANT·PLTR이 상위 3에 든 횟수. 장중 성적은 실행 시각의 Yahoo 5분봉(15분 지연)으로 따로 붙인다.
실행: py today.py [--live]  → ../results/main/today.json"""
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E  # noqa: E402

WATCH = ["ANT", "PLTR", "AAOI", "ALAB", "CRDO", "ANET", "NVDA", "MU"]


def main():
    st = E.symbols_table()
    panel = E.from_yahoo(st["symbol"].tolist())
    fns, DV = E.member_fns(panel)
    R, LR = E.bar_returns(panel)
    i = panel.days.index(date(2026, 12, 17))
    out = {"decision": "2026-12-17", "entry": str(panel.days[i + 1]), "universes": {}}
    for U in E.UNIVERSES:
        M = fns[U](i)
        s2, s0 = E.score(panel, R, LR, M, i)
        tk = np.array([panel.T[a] for a in M])
        cand = np.where(np.isfinite(s2))[0]
        order = cand[np.lexsort((tk[cand], -s0[cand], -s2[cand]))]
        rank = {tk[a]: r for r, a in enumerate(order, 1)}
        top = [{"rank": r, "ticker": tk[a], "S2": round(float(s2[a]), 4), "ret2d_rel": round(float(s0[a]), 4),
                "dv20_musd": round(float(DV[M[a], i]) / 1e6, 1), "close": round(float(panel.LC[M[a], i]), 2)}
               for r, a in enumerate(order[:10], 1)]
        out["universes"][U] = {"members": int(len(M)), "valid": int(len(cand)), "top10": top,
                               "watch_rank": {w: rank.get(w) for w in WATCH}}
    if "--live" in sys.argv:
        import yfinance as yf
        names = sorted({t["ticker"] for u in out["universes"].values() for t in u["top10"][:3]} | set(WATCH) | {"QQQ", "SOXX"})
        d = yf.download(names, period="1d", interval="5m", prepost=False, auto_adjust=False, group_by="ticker",
                        progress=False, threads=True)
        live = {}
        for n in names:
            try:
                x = d[n].dropna(how="all")
                live[n] = {"open": round(float(x["Open"].iloc[0]), 3), "last": round(float(x["Close"].iloc[-1]), 3),
                           "ret_pct": round((float(x["Close"].iloc[-1]) / float(x["Open"].iloc[0]) - 1) * 100, 2),
                           "as_of_et": str(x.index[-1].tz_convert("America/New_York"))}
            except Exception:  # noqa: BLE001
                live[n] = None
        out["live_12_18"] = live
        for U, v in out["universes"].items():
            rs = [live[t["ticker"]]["ret_pct"] for t in v["top10"][:3] if live.get(t["ticker"])]
            v["top3_live_avg_pct"] = round(float(np.mean(rs)), 2) if rs else None
    json.dump(out, open(os.path.join(E.OUT, "today.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for U, v in out["universes"].items():
        print(U, v["members"], [t["ticker"] for t in v["top10"][:5]], v["watch_rank"], v.get("top3_live_avg_pct"))


if __name__ == "__main__":
    main()
