"""7월 이후 결정일마다 나스닥 상위 100 멤버와 가속 순위를 꺼내 저장한다(7세대 매도 시점 연구 입력).

- 결정 2026-06-30~12-17: 5세대 엔진(wide/code/engine.py)의 멤버·순위를 그대로 쓴다(33결정일 데스크와 일치 확인됨).
- 결정 2026-12-18부터: 데스크가 개장 전에 잠근 기록(semi_accel/n100/picks/<t>.json)을 그대로 쓴다(실시간 표본).
가격은 여기서 다루지 않는다. 출력: ../results/members_h2.json {결정일: {entry, members[100], ranking[상위 10], src}}
실행: py members.py
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.dirname(os.path.dirname(HERE))
ROOT = os.path.abspath(os.path.join(F, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(F, "wide", "code"))
import engine as E  # noqa: E402

import pandas as pd  # noqa: E402

FIRST, LAST = "2026-06-30", "2026-12-17"


def main():
    st = E.symbols_table()
    nas = st.loc[st.src.isin(["nasdaq_active", "nasdaq_inactive"]), "symbol"].astype(str).tolist()
    # 7월 이후 거래대금 상위 100에 들 수 없는 종목까지 읽을 필요가 없다: 원본 일봉 DV20 최대 순위 400 안만 읽는다(멤버 집합은 같음)
    d = pd.read_parquet(os.path.join(E.CACHE, "alp1d_wide_raw.parquet"), columns=["symbol", "date", "Volume", "VWAP", "Close"])
    d = d[(d.date >= "2026-05-25") & d.symbol.isin(nas)]
    d["dv"] = d.Volume * d.VWAP.fillna(d.Close)
    med = d.pivot(index="date", columns="symbol", values="dv").fillna(0).rolling(20, min_periods=1).median()
    rk = med[med.index >= FIRST].rank(axis=1, ascending=False, method="min").min()
    keep = sorted(rk.index[rk <= 400]) + ["SPY", "QQQ", "SOXX"]
    panel = E.from_yahoo(keep)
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
    for f in sorted(glob.glob(os.path.join(ROOT, "data/derived/desk/semi_accel/n100/picks/*.json"))):
        r = json.load(open(f, encoding="utf-8"))
        rk = [x["ticker"] for x in sorted(r["ranking"], key=lambda x: x["rank"])]
        assert rk[:3] == [x["ticker"] for x in r["picks"]]
        out[r["decision_date"]] = {"entry": r["entry_date"], "members": sorted(set(rk) | set(r["missing"])),
                                   "ranking": rk[:10], "src": "desk_locked", "locked_at": r["locked_at"]}
    p = os.path.join(os.path.dirname(HERE), "results", "members_h2.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    u = sorted({m for v in out.values() for m in v["members"]})
    print(len(out), "결정일", min(out), max(out), "멤버 합집합", len(u))


if __name__ == "__main__":
    main()
