"""장세 검증용 입력 표(임시 폴더에만 저장). 상위 100(wide.parquet 구성)·반도체 51·AI 115의 순위·전날 수익·다음 시가·10:30 수익을 5세대 엔진으로 만들고,
10:00 ET 수익은 5분봉·1분봉이 있는 종목만 붙인다. 시가 보정판(open_fix)도 함께. 실행: py -W ignore regime_build.py <출력 폴더>"""
import glob
import os
import sys

import numpy as np
import pandas as pd

F = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, os.path.join(F, "wide", "code"))
import engine as E  # noqa: E402

out = sys.argv[1]
w = pd.read_parquet(os.path.join(F, "cache/combo/wide.parquet"))
w = w[w.dvr <= 100]
st = E.symbols_table()
U = {"U51": st.loc[st.semi51, "symbol"].tolist(), "U115": st.loc[st.ai115, "symbol"].tolist()}
panel = E.from_yahoo(sorted(set(w.ticker) | set(U["U51"]) | set(U["U115"]) | {"SPY", "QQQ", "SOXX"}))
R, LR = E.bar_returns(panel)
T = np.array(panel.T)
ix = {s: i for i, s in enumerate(T)}
O2, nfix = E.open_fix(panel)
print("판", len(T), len(panel.days), "시가 보정 칸", nfix)
mem = {t: [ix[s] for s in g.ticker] for t, g in w.groupby("t")}
rows = []
for i in range(4, len(panel.days) - 2):
    e, t = i + 1, str(panel.days[i])
    for u in ("N100", "U51", "U115"):
        M = np.array(sorted(mem[t]) if u == "N100" else sorted(ix[s] for s in U[u] if s in ix))
        s2, s0 = E.score(panel, R, LR, M, i)
        d = {"u": u, "t": t, "e": str(panel.days[e]), "ticker": T[M], "s2": s2, "s0": s0,
             "ret1": np.where(panel.P[M, i] & panel.P[M, i - 1], panel.LC[M, i] / panel.LC[M, i - 1] - 1, np.nan)}
        h1 = panel.C[M, panel.off[e]]
        for nm, O in (("", panel.O9), ("_fix", O2)):
            ent, x1, x2 = O[M, e], O[M, e + 1], panel.FO[M, e + 1]
            ex = np.where(np.isfinite(x1), x1, np.where(np.isfinite(x2), x2, panel.LC[M, e]))
            d["r_next" + nm], d["r_h1" + nm] = ex / ent - 1, h1 / ent - 1
        rows.append(pd.DataFrame(d))
p = pd.concat(rows, ignore_index=True)
p = p.sort_values(["u", "e", "s2", "s0", "ticker"], ascending=[True, True, False, False, True], kind="mergesort")
p["rank"] = np.where(p.s2.notna(), p.groupby(["u", "e"]).cumcount() + 1, 9999)

# 10:00 ET 수익 = 09:55 5분봉(또는 09:59 1분봉) 종가 / 정규장 첫 봉 시가. 앞에 적은 자료가 우선
def five(d, sym):
    t = d.t.dt.tz_convert("America/New_York")
    k = t.dt.hour * 60 + t.dt.minute
    z = pd.DataFrame({"ticker": sym, "e": t.dt.strftime("%Y-%m-%d"), "k": k, "o": d.o, "c": d.c, "v": d.v})
    z = z[(z.k >= 570) & (z.k < 600) & (z.v > 0)].sort_values(["ticker", "e", "k"])
    g = z.groupby(["ticker", "e"]).agg(o=("o", "first"), c=("c", "last"), k0=("k", "first")).reset_index()
    g["r10"] = g.c / g.o - 1
    return g[["ticker", "e", "r10", "k0"]]

keep = set(p.ticker)
src = []
for f in ("cache/adapt/bars1m_open_h1.parquet", "cache/exit/bars1m_open.parquet", "cache/exit/bars5m_risk.parquet"):
    d = pd.read_parquet(os.path.join(F, f), columns=["symbol", "t", "o", "c", "v"])
    d = d[d.symbol.isin(keep)]
    src.append(five(d, d.symbol).assign(src=os.path.basename(f)))
for c in ("sip5m_2025", "sip5m"):
    for f in glob.glob(os.path.join(F, "cache", c, "*.parquet")):
        s = os.path.basename(f)[:-8]
        if s in keep:
            d = pd.read_parquet(f, columns=["Open", "Close", "Volume"])
            src.append(five(pd.DataFrame({"t": d.index.to_series().reset_index(drop=True), "o": d.Open.to_numpy(), "c": d.Close.to_numpy(), "v": d.Volume.to_numpy()}), s).assign(src=c))
q = pd.concat(src, ignore_index=True).drop_duplicates(["ticker", "e"])
p = p.merge(q, on=["ticker", "e"], how="left")
p.to_parquet(os.path.join(out, "regime_base.parquet"), index=False)
a = p[(p["rank"] <= 3) & (p.e >= "2025-03-20")]
z = pd.cut(pd.to_datetime(a.e), pd.to_datetime(["2025-03-01", "2025-12-31", "2026-04-30", "2026-06-30", "2026-12-31"]))
print("상위 3의 10:00 가격이 있는 비율"); print(a.r10.notna().groupby([a.u, z]).mean().unstack().round(3).to_string())
print("10:30 결측", a.r_h1.isna().groupby(a.u).mean().to_dict())
for u in ("U51", "U115"):
    k = pd.read_csv(os.path.join(F, f"wide/results/main/picks_{u}.csv"))
    m = k[k["rank"] <= 3].merge(p[(p.u == u)], left_on=["entry_date", "rank"], right_on=["e", "rank"], how="left")
    print(u, "순위 파일과 다른 칸", int((m.ticker_x != m.ticker_y).sum()), "/", len(m), "수익 차 최대", float((m.ret - m.r_next).abs().max()))
m = w.merge(p[p.u == "N100"], on=["e", "ticker"], suffixes=("", "_n"))
print("wide와 비교 행", len(m), float((m.r_next - m.r_next_n).abs().max()), float((m.r_h1 - m.r_h1_n).abs().max()), "보정으로 바뀐 상위3 행", int(((a.r_next - a.r_next_fix).abs() > 1e-4).sum()), "/", len(a))
