"""설명용(검토자 M2·M3·m1 재현, 2026-12-19): 넓힐수록 가장 출렁이는 종목을 고르는가.
- 순위에서 B는 지워진다: B는 봉마다 모든 종목에 같아서 S2·S0W2를 같은 만큼 옮긴다 → B 없이 잰 순위와 같은지 확인.
- 고른 종목의 직전 20세션 변동성(일 종가 로그수익 표준편차)이 그날 유니버스 안에서 몇 백분위인지.
- 고른 날 수익의 중앙값, EW를 이긴 비율.
실행: py diag_vol.py → ../results/main/diag_vol.json"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine as E  # noqa: E402


def main():
    st = E.symbols_table()
    panel = E.from_yahoo(st["symbol"].tolist())
    fns, DV = E.member_fns(panel)
    R, LR = E.bar_returns(panel)
    LC = panel.LC
    with np.errstate(invalid="ignore", divide="ignore"):
        dlr = np.full_like(LC, np.nan)
        dlr[:, 1:] = np.log(LC[:, 1:] / LC[:, :-1])
    days = panel.days
    zeroB = np.zeros_like(R)
    out = {}
    for U in E.UNIVERSES:
        pct, topdec, same, n = [], [], 0, 0
        picks = pd.read_csv(os.path.join(E.OUT, f"picks_{U}.csv"))
        picks = picks[(picks["rank"] <= 3) & (picks.entry_date >= "2025-03-10") & (picks.entry_date <= "2026-12-17")]
        byd = picks.groupby("decision_date")["ticker"].apply(list)
        for i in range(24, len(days) - 1):
            d = str(days[i])
            if d not in byd.index:
                continue
            M = fns[U](i)
            vol = np.nanstd(dlr[M, i - 19:i + 1], axis=1)
            ok = np.isfinite(vol) & (np.sum(np.isfinite(dlr[M, i - 19:i + 1]), axis=1) >= 10)
            tk = [panel.T[a] for a in M]
            for t in byd[d]:
                j = tk.index(t)
                if ok[j]:
                    pct.append(float((vol[ok] < vol[j]).mean()))
            # B 없이 잰 순위(10일에 한 번)
            if i % 10 == 0:
                s2a, s0a = E.score(panel, R, LR, M, i)
                # B=0: LR 그대로 — score 안의 B를 0으로 만들기 위해 R을 nan 없는 같은 모양 0 행렬로 바꿔 B만 0이 되게 한다
                old = np.arange(panel.off[i - 3], panel.off[i - 1])
                rec = np.arange(panel.off[i - 1], panel.off[i + 1])
                X = LR[np.ix_(M, np.concatenate([old, rec]))]
                valid = np.isfinite(X).all(axis=1) & panel.P[M, i - 3:i + 1].all(axis=1)
                no = len(old)
                s2b = np.where(valid, E.slope(X[:, no:]) - E.slope(X[:, :no]), np.nan)
                s0b = X[:, no:].sum(axis=1)
                ta = np.array(tk)
                def top3(s2, s0):
                    c = np.where(np.isfinite(s2))[0]
                    return list(ta[c[np.lexsort((ta[c], -s0[c], -s2[c]))][:3]])
                same += top3(s2a, s0a) == top3(s2b, s0b)
                n += 1
        d3 = pd.read_parquet(os.path.join(E.OUT, f"daily_{U}_K3.parquet"))
        y26 = d3[d3.index >= "2026-01-02"]
        out[U] = {"pick_vol_pct_mean": round(float(np.mean(pct)), 3),
                  "share_top_vol_decile": round(float(np.mean(np.array(pct) >= 0.9)) * 100, 1),
                  "rank_same_without_B": f"{same}/{n}",
                  "Y26_median_day_ret_pct": round(float(y26.ret.median()) * 100, 3),
                  "Y26_hit_vs_ew_pct": round(float((y26.ret > y26.ew).mean()) * 100, 1)}
        print(U, out[U], flush=True)
    json.dump(out, open(os.path.join(E.OUT, "diag_vol.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
