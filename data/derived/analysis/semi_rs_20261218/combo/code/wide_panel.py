"""10세대 확인용 종목표: 결정일마다 나스닥 거래대금 1~500위의 가속 점수·전날 하루 수익·다음 시가→시가 수익(2025-03~2026-12). 성적은 출력하지 않는다.
출력 ../../cache/combo/wide.parquet (Git 제외). 입력은 5세대 엔진(wide/code/engine.py)의 야후 60분봉 판. 실행: py -W ignore wide_panel.py"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(F, "wide", "code"))
import engine as E  # noqa: E402


def main():
    st = E.symbols_table()
    nas = st.loc[st.src.isin(["nasdaq_active", "nasdaq_inactive"]), "symbol"].astype(str).tolist()
    d = pd.read_parquet(os.path.join(E.CACHE, "alp1d_wide_raw.parquet"), columns=["symbol", "date", "Volume", "VWAP", "Close"])
    d = d[d.symbol.isin(nas)]
    d["dv"] = d.Volume * d.VWAP.fillna(d.Close)
    med = d.pivot(index="date", columns="symbol", values="dv").fillna(0).rolling(20, min_periods=1).median()
    rk = med[med.index >= "2025-03-01"].rank(axis=1, ascending=False, method="min").min()
    panel = E.from_yahoo(sorted(rk.index[rk <= 700]) + ["SPY", "QQQ", "SOXX"])
    print("판", len(panel.T), len(panel.days), flush=True)
    fns, DV = E.member_fns(panel)
    R, LR = E.bar_returns(panel)
    LCr = np.full_like(panel.LC, np.nan)
    LCr[:, 1:] = panel.LC[:, 1:] / panel.LC[:, :-1] - 1
    T = np.array(panel.T)
    out = []
    for i in range(4, len(panel.days) - 1):
        e = i + 1
        M = fns["N500"](i)
        o = np.lexsort((T[M], -DV[M, i]))
        dvr = np.empty(len(M), int)
        dvr[o] = np.arange(1, len(M) + 1)
        s2, s0 = E.score(panel, R, LR, M, i)
        ent = panel.O9[M, e]
        if e + 1 < len(panel.days):
            x1, x2 = panel.O9[M, e + 1], panel.FO[M, e + 1]
            ex = np.where(np.isfinite(x1), x1, np.where(np.isfinite(x2), x2, panel.LC[M, e]))
        else:
            ex = np.full(len(M), np.nan)
        out.append(pd.DataFrame({"t": str(panel.days[i]), "e": str(panel.days[e]), "ticker": T[M], "dvr": dvr, "s2": s2, "s0": s0,
                                 "ret1": np.where(panel.P[M, i] & panel.P[M, i - 1], LCr[M, i], np.nan), "r_next": ex / ent - 1,
                                 "r_h1": panel.C[M, panel.off[e]] / ent - 1}))          # 산 날 첫 60분봉 종가(10:30 ET), 덧붙임 되풀이용
    p = pd.concat(out, ignore_index=True)
    p.to_parquet(os.path.join(F, "cache", "combo", "wide.parquet"), index=False)
    pk = pd.read_csv(os.path.join(F, "wide", "results", "main", "picks_N500.csv"))
    q = p[p.s2.notna()].sort_values(["t", "s2", "s0", "ticker"], ascending=[True, False, False, True])
    a = q.groupby("t").head(3).groupby("t").ticker.apply(list)
    b = pk[pk["rank"] <= 3].groupby("decision_date").ticker.apply(list)
    c = [t for t in b.index if t in a.index]
    print("행", len(p), p.t.min(), p.t.max(), "하루", p.groupby("t").size().min(), "상위 3이 5세대와 다른 결정일", sum(a[t] != b[t] for t in c), "/", len(c))


if __name__ == "__main__":
    main()
